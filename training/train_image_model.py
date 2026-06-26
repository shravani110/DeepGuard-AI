"""
DeepGuard AI - Image Model Trainer

Fine-tunes a ResNet18 to distinguish real photos from deepfake images,
using the files in datasets/image/real and datasets/image/fake.

Usage:
    python training/train_image_model.py --epochs 5 --max-files-per-class 800

--max-files-per-class 0 means "use every file" (slow on CPU with large
datasets). Pass a positive number to subsample for a quicker run.

Saves the trained weights to models/image_resnet18.pt and metrics
(accuracy, precision, recall, F1, confusion matrix) to
models/image_training_report.json.
"""

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "datasets", "image")
MODEL_DIR = os.path.join(ROOT_DIR, "models")

IMAGE_SIZE = 224
SEED = 42

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def list_image_files(class_dir, max_files=0):
    files = sorted(
        f for f in os.listdir(class_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    )
    if max_files and max_files > 0:
        random.Random(SEED).shuffle(files)
        files = files[:max_files]
    return [os.path.join(class_dir, f) for f in files]


class FaceDataset(Dataset):
    def __init__(self, file_label_pairs, transform):
        self.file_label_pairs = file_label_pairs
        self.transform = transform

    def __len__(self):
        return len(self.file_label_pairs)

    def __getitem__(self, idx):
        file_path, label = self.file_label_pairs[idx]
        image = Image.open(file_path).convert("RGB")
        tensor = self.transform(image)
        return tensor, torch.tensor(label, dtype=torch.long)


def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def build_dataset(max_files_per_class):
    real_files = list_image_files(os.path.join(DATA_DIR, "real"), max_files_per_class)
    fake_files = list_image_files(os.path.join(DATA_DIR, "fake"), max_files_per_class)

    if not real_files or not fake_files:
        print("ERROR: need at least one file in both datasets/image/real and datasets/image/fake")
        sys.exit(1)

    pairs = [(f, 0) for f in real_files] + [(f, 1) for f in fake_files]
    random.Random(SEED).shuffle(pairs)
    return pairs, len(real_files), len(fake_files)


def split_train_test(pairs, test_ratio=0.2):
    n_test = max(1, int(len(pairs) * test_ratio))
    return pairs[n_test:], pairs[:n_test]


def evaluate(model, loader, device):
    model.eval()
    tp = tn = fp = fn = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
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
    parser = argparse.ArgumentParser(description="Train the DeepGuard AI deepfake image detector.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-files-per-class", type=int, default=800,
                         help="0 = use all files (slow on CPU); >0 subsamples each class")
    parser.add_argument("--freeze-backbone", action="store_true",
                         help="Freeze ResNet18 conv layers, only train the final FC layer (faster)")
    args = parser.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"Loading dataset from {DATA_DIR} ...")
    pairs, n_real, n_fake = build_dataset(args.max_files_per_class)
    print(f"Found {n_real} real / {n_fake} fake images ({len(pairs)} total).")

    train_pairs, test_pairs = split_train_test(pairs)
    print(f"Train: {len(train_pairs)} files | Test: {len(test_pairs)} files")

    train_loader = DataLoader(
        FaceDataset(train_pairs, TRAIN_TRANSFORM), batch_size=args.batch_size,
        shuffle=True, num_workers=0,
    )
    test_loader = DataLoader(
        FaceDataset(test_pairs, EVAL_TRANSFORM), batch_size=args.batch_size,
        shuffle=False, num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)

    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr,
    )

    start_time = time.time()
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)

        epoch_loss = running_loss / len(train_pairs)
        test_metrics = evaluate(model, test_loader, device)
        history.append({"epoch": epoch, "train_loss": round(epoch_loss, 4), **test_metrics})
        print(f"Epoch {epoch}/{args.epochs} | loss={epoch_loss:.4f} | "
              f"test_acc={test_metrics['accuracy']:.4f} | test_f1={test_metrics['f1_score']:.4f}")

    elapsed = round(time.time() - start_time, 1)
    final_metrics = history[-1]

    checkpoint_path = os.path.join(MODEL_DIR, "image_resnet18.pt")
    torch.save(model.state_dict(), checkpoint_path)

    report = {
        "dataset": {
            "real_files": n_real,
            "fake_files": n_fake,
            "train_files": len(train_pairs),
            "test_files": len(test_pairs),
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "froze_backbone": args.freeze_backbone,
            "elapsed_seconds": elapsed,
            "device": str(device),
        },
        "final_test_metrics": final_metrics,
        "epoch_history": history,
        "checkpoint_path": os.path.relpath(checkpoint_path, ROOT_DIR),
    }

    report_path = os.path.join(MODEL_DIR, "image_training_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n--- Training complete ---")
    print(f"Checkpoint saved to: {checkpoint_path}")
    print(f"Report saved to:     {report_path}")
    print(json.dumps(final_metrics, indent=2))


if __name__ == "__main__":
    main()
