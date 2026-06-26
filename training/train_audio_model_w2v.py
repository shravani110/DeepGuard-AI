"""
DeepGuard AI - Audio Model Trainer (wav2vec2 transfer-learning variant)

Training a CNN from scratch on raw spectrograms tends to memorize the
specific voices in datasets/audio rather than learning a general "AI
voice clone" concept. This script instead extracts frozen embeddings
from a pretrained speech foundation model (facebook/wav2vec2-base,
trained on 960h of real human speech) and trains only a small classifier
head on top. The frozen backbone already encodes general acoustic/
phonetic structure, so the classifier head has a much better chance of
learning "sounds synthetic" rather than "sounds like a specific person".

Usage:
    python training/train_audio_model_w2v.py --epochs 40

Saves the classifier head to models/audio_w2v_head.pt and metrics to
models/audio_w2v_training_report.json. The wav2vec2 backbone itself is
downloaded once from Hugging Face and cached by `transformers` — it is
not modified or re-saved.
"""

import argparse
import json
import os
import random
import sys
import time

import librosa
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "datasets", "audio")
MODEL_DIR = os.path.join(ROOT_DIR, "models")

WAV2VEC2_NAME = "facebook/wav2vec2-base"
SAMPLE_RATE = 16000
MAX_SECONDS = 6.0
MAX_SAMPLES = int(SAMPLE_RATE * MAX_SECONDS)
SEED = 42


def list_audio_files(class_dir, max_files=0):
    files = sorted(
        f for f in os.listdir(class_dir)
        if f.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a"))
    )
    if max_files and max_files > 0:
        random.Random(SEED).shuffle(files)
        files = files[:max_files]
    return [os.path.join(class_dir, f) for f in files]


def load_waveform(file_path, max_samples=MAX_SAMPLES):
    y, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True, duration=MAX_SECONDS)
    if len(y) == 0:
        y = np.zeros(max_samples, dtype=np.float32)
    if len(y) >= max_samples:
        y = y[:max_samples]
    else:
        y = np.pad(y, (0, max_samples - len(y)))
    return y.astype(np.float32)


class EmbeddingDataset(Dataset):
    """
    Wraps precomputed (embedding, label) pairs and applies cheap embedding-
    space augmentation (gaussian noise + same-class mixup) on the fly. This
    avoids re-running the expensive wav2vec2 backbone forward pass for every
    augmented copy — on CPU that forward pass dominates runtime, so doing
    augmentation after the backbone instead of before it is ~100x faster
    while still discouraging the classifier head from memorizing exact
    embedding vectors.
    """

    def __init__(self, embeddings, labels, augment=False, augment_copies=1, noise_std=0.05):
        self.embeddings = embeddings  # (N, 768) tensor
        self.labels = labels  # (N,) tensor
        self.augment = augment
        self.augment_copies = augment_copies if augment else 1
        self.noise_std = noise_std

    def __len__(self):
        return len(self.embeddings) * self.augment_copies

    def __getitem__(self, idx):
        base_idx = idx % len(self.embeddings)
        embed = self.embeddings[base_idx]
        label = self.labels[base_idx]

        if self.augment:
            embed = embed + torch.randn_like(embed) * self.noise_std

            # Mixup with another random same-class embedding.
            same_class = (self.labels == label).nonzero(as_tuple=True)[0]
            if len(same_class) > 1:
                other_idx = same_class[random.randint(0, len(same_class) - 1)].item()
                lam = random.uniform(0.6, 1.0)
                embed = lam * embed + (1 - lam) * self.embeddings[other_idx]

        return embed, label


class ClassifierHead(nn.Module):
    """Small MLP on top of frozen wav2vec2 mean-pooled embeddings."""

    def __init__(self, embed_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.net(x)


def embed_file(backbone, feature_extractor, file_path, device):
    """Loads one file and returns its (768,) mean-pooled wav2vec2 embedding."""
    y = load_waveform(file_path)
    inputs = feature_extractor([y], sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
    input_values = inputs["input_values"].to(device)
    with torch.no_grad():
        out = backbone(input_values).last_hidden_state  # (1, T', 768)
    return out.mean(dim=1).squeeze(0).cpu()  # (768,)


def precompute_embeddings(backbone, feature_extractor, pairs, device):
    embeddings, labels = [], []
    for file_path, label in pairs:
        embeddings.append(embed_file(backbone, feature_extractor, file_path, device))
        labels.append(label)
    return torch.stack(embeddings), torch.tensor(labels, dtype=torch.long)


def build_dataset(max_files_per_class):
    real_files = list_audio_files(os.path.join(DATA_DIR, "real"), max_files_per_class)
    fake_files = list_audio_files(os.path.join(DATA_DIR, "fake"), max_files_per_class)

    if not real_files or not fake_files:
        print("ERROR: need at least one file in both datasets/audio/real and datasets/audio/fake")
        sys.exit(1)

    pairs = [(f, 0) for f in real_files] + [(f, 1) for f in fake_files]
    random.Random(SEED).shuffle(pairs)
    return pairs, len(real_files), len(fake_files)


def split_train_test(pairs, test_ratio=0.2):
    n_test = max(1, int(len(pairs) * test_ratio))
    return pairs[n_test:], pairs[:n_test]


def evaluate(head, loader, device):
    head.eval()
    tp = tn = fp = fn = 0
    with torch.no_grad():
        for embeds, y in loader:
            embeds, y = embeds.to(device), y.to(device)
            preds = head(embeds).argmax(dim=1)
            for p, t in zip(preds.tolist(), y.tolist()):
                if p == 1 and t == 1:
                    tp += 1
                elif p == 0 and t == 0:
                    tn += 1
                elif p == 1 and t == 0:
                    fp += 1
                else:
                    fn += 1

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {
            "true_negative_real_as_real": tn,
            "false_positive_real_as_fake": fp,
            "false_negative_fake_as_real": fn,
            "true_positive_fake_as_fake": tp,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Train DeepGuard AI's wav2vec2-based voice-clone detector.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-files-per-class", type=int, default=0)
    args = parser.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"Loading dataset from {DATA_DIR} ...")
    pairs, n_real, n_fake = build_dataset(args.max_files_per_class)
    print(f"Found {n_real} real / {n_fake} fake audio files ({len(pairs)} total).")

    train_pairs, test_pairs = split_train_test(pairs)
    print(f"Train: {len(train_pairs)} files | Test: {len(test_pairs)} files")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading pretrained backbone {WAV2VEC2_NAME} (frozen) ...")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(WAV2VEC2_NAME)
    backbone = Wav2Vec2Model.from_pretrained(WAV2VEC2_NAME).to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    print("Precomputing wav2vec2 embeddings for all files (one forward pass each)...")
    train_embeds, train_labels = precompute_embeddings(backbone, feature_extractor, train_pairs, device)
    test_embeds, test_labels = precompute_embeddings(backbone, feature_extractor, test_pairs, device)

    augment_copies = max(1, 200 // max(1, len(train_pairs)))
    train_loader = DataLoader(
        EmbeddingDataset(train_embeds, train_labels, augment=True, augment_copies=augment_copies),
        batch_size=args.batch_size, shuffle=True,
    )
    test_loader = DataLoader(
        EmbeddingDataset(test_embeds, test_labels), batch_size=args.batch_size, shuffle=False,
    )

    head = ClassifierHead().to(device)

    class_counts = [n_real, n_fake]
    weights = torch.tensor([1.0 / c if c > 0 else 0.0 for c in class_counts], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)

    start_time = time.time()
    history = []

    for epoch in range(1, args.epochs + 1):
        head.train()
        running_loss = 0.0
        for embeds, y in train_loader:
            embeds, y = embeds.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = head(embeds)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y)

        epoch_loss = running_loss / len(train_loader.dataset)
        test_metrics = evaluate(head, test_loader, device)
        history.append({"epoch": epoch, "train_loss": round(epoch_loss, 4), **test_metrics})
        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch}/{args.epochs} | loss={epoch_loss:.4f} | "
                  f"test_acc={test_metrics['accuracy']:.4f} | test_f1={test_metrics['f1_score']:.4f}")

    elapsed = round(time.time() - start_time, 1)
    final_metrics = history[-1]

    checkpoint_path = os.path.join(MODEL_DIR, "audio_w2v_head.pt")
    torch.save(head.state_dict(), checkpoint_path)

    report = {
        "backbone": WAV2VEC2_NAME,
        "dataset": {
            "real_files": n_real,
            "fake_files": n_fake,
            "train_files": len(train_pairs),
            "test_files": len(test_pairs),
            "augment_copies_per_train_file": augment_copies,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "elapsed_seconds": elapsed,
            "device": str(device),
        },
        "final_test_metrics": final_metrics,
        "epoch_history": history,
        "checkpoint_path": os.path.relpath(checkpoint_path, ROOT_DIR),
    }

    report_path = os.path.join(MODEL_DIR, "audio_w2v_training_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n--- Training complete ---")
    print(f"Checkpoint saved to: {checkpoint_path}")
    print(f"Report saved to:     {report_path}")
    print(json.dumps(final_metrics, indent=2))


if __name__ == "__main__":
    main()
