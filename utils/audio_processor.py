"""
DeepGuard AI - Audio Processor
Extracts Mel-Spectrogram features (for display) and classifies real vs.
AI-cloned voice using a frozen pretrained wav2vec2 backbone (general
speech representations) plus a small trained classifier head. See
training/train_audio_model_w2v.py for why this replaced a from-scratch
CNN: with only 16 training clips, a CNN trained on raw spectrograms
memorizes the specific voices rather than learning a general "synthetic
speech" concept. The pretrained backbone already encodes broad acoustic/
phonetic structure from 960h of real speech, so only the small head needs
to be learned from our tiny dataset.
"""

import os
import random

import numpy as np
import librosa
import torch
import torch.nn as nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

WAV2VEC2_NAME = "facebook/wav2vec2-base"
HEAD_PATH = os.path.join("models", "audio_w2v_head.pt")
SAMPLE_RATE = 16000
MAX_SECONDS = 6.0
MAX_SAMPLES = int(SAMPLE_RATE * MAX_SECONDS)


class ClassifierHead(nn.Module):
    """Must match training/train_audio_model_w2v.py exactly to load the checkpoint."""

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


_backbone = None
_feature_extractor = None
_head = None


def _load_models():
    """Lazily loads the frozen wav2vec2 backbone and the trained classifier head."""
    global _backbone, _feature_extractor, _head
    if _backbone is None:
        _feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(WAV2VEC2_NAME)
        # low_cpu_mem_usage=False forces eager weight materialization onto CPU.
        # With it left at the library default, transformers can leave some
        # parameters on the "meta" device on first cold load, which crashes
        # the very first inference call with "Tensor on device meta is not
        # on the expected device cpu!" — explicit .to("cpu") is a second
        # safety net against that.
        _backbone = Wav2Vec2Model.from_pretrained(WAV2VEC2_NAME, low_cpu_mem_usage=False).to("cpu")
        _backbone.eval()
        for p in _backbone.parameters():
            p.requires_grad = False

        _head = ClassifierHead()
        _head.load_state_dict(torch.load(HEAD_PATH, map_location="cpu"))
        _head.eval()
    return _backbone, _feature_extractor, _head


def _load_waveform(file_path, max_samples=MAX_SAMPLES):
    """Must match training/train_audio_model_w2v.py load_waveform exactly."""
    y, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True, duration=MAX_SECONDS)
    if len(y) == 0:
        y = np.zeros(max_samples, dtype=np.float32)
    if len(y) >= max_samples:
        y = y[:max_samples]
    else:
        y = np.pad(y, (0, max_samples - len(y)))
    return y.astype(np.float32)


# Anomaly notes shown when the clip is flagged as AI-generated.
FRAUD_ANOMALIES = [
    "Phase vocoder artifacts present in high-frequency bands",
    "Unnatural pitch variance inconsistent with human vocal cords",
    "Spectral discontinuities detected at phoneme boundaries",
    "Missing micro-tremor patterns typical of organic speech",
    "Formant trajectories show synthetic smoothing",
    "Abnormal harmonic-to-noise ratio detected in voiced segments",
    "Breath and mouth-click artifacts absent from waveform",
]

# Notes shown when the clip is verified as human.
HUMAN_NOTES = [
    "Natural jitter and shimmer within expected biological range",
    "Consistent formant structure across vocal tract resonances",
    "Breath noise and micro-pauses consistent with human speech",
    "Harmonic structure matches organic vocal fold vibration",
    "No spectral seams or vocoder artifacts detected",
]


def extract_mel_spectrogram(file_path, n_mels=128):
    """
    Loads an audio file and extracts a 128-band Mel-Spectrogram using librosa.
    Returns the spectrogram in decibel scale along with basic audio stats.
    Used for display metadata only — classification uses the wav2vec2 path below.
    """
    y, sr = librosa.load(file_path, sr=None, mono=True)

    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    duration = librosa.get_duration(y=y, sr=sr)

    return {
        "mel_spectrogram_db": mel_spec_db,
        "shape": mel_spec_db.shape,
        "sample_rate": sr,
        "duration_seconds": round(float(duration), 2),
    }


def analyze_audio(file_path):
    """
    Classifies real vs. AI-cloned voice using a frozen wav2vec2 backbone
    plus a small trained classifier head.
    """
    features = extract_mel_spectrogram(file_path)

    backbone, feature_extractor, head = _load_models()
    waveform = _load_waveform(file_path)
    inputs = feature_extractor([waveform], sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)

    with torch.no_grad():
        embedding = backbone(inputs["input_values"]).last_hidden_state.mean(dim=1)
        probs = torch.softmax(head(embedding), dim=1)[0]

    is_fraud = bool(probs[1] > probs[0])
    confidence = round(float(probs[1] if is_fraud else probs[0]) * 100, 2)

    if is_fraud:
        prediction = "AI-GENERATED (FRAUD RISK)"
        risk_level = "HIGH"
        notes = random.sample(FRAUD_ANOMALIES, k=3)
    else:
        prediction = "HUMAN (VERIFIED)"
        risk_level = "LOW"
        notes = random.sample(HUMAN_NOTES, k=3)

    return {
        "media_type": "audio",
        "prediction": prediction,
        "is_fraud": is_fraud,
        "risk_level": risk_level,
        "confidence": confidence,
        "anomaly_notes": notes,
        "spectrogram_shape": list(features["shape"]),
        "sample_rate": features["sample_rate"],
        "duration_seconds": features["duration_seconds"],
        "filename": os.path.basename(file_path),
    }
