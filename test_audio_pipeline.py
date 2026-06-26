"""
Smoke tests for the DeepGuard AI audio pipeline.
Generates a synthetic tone, runs it through the real Mel-Spectrogram
extractor and the demo-mode classifier, and checks the output contract.

Run with:
    pytest test_audio_pipeline.py -v
"""

import os

import numpy as np
import pytest
import soundfile as sf

from utils.audio_processor import analyze_audio, extract_mel_spectrogram

SAMPLE_RATE = 16000
DURATION_SECONDS = 2


@pytest.fixture
def sample_wav(tmp_path):
    """Creates a short synthetic sine-wave WAV file for testing."""
    t = np.linspace(0, DURATION_SECONDS, SAMPLE_RATE * DURATION_SECONDS)
    tone = 0.3 * np.sin(2 * np.pi * 220 * t)

    file_path = tmp_path / "sample_voice.wav"
    sf.write(file_path, tone, SAMPLE_RATE)
    return str(file_path)


def test_extract_mel_spectrogram_shape(sample_wav):
    features = extract_mel_spectrogram(sample_wav, n_mels=128)

    assert features["mel_spectrogram_db"].shape[0] == 128
    assert features["sample_rate"] == SAMPLE_RATE
    assert features["duration_seconds"] == pytest.approx(DURATION_SECONDS, abs=0.1)


def test_extract_mel_spectrogram_is_db_scaled(sample_wav):
    features = extract_mel_spectrogram(sample_wav)
    mel_db = features["mel_spectrogram_db"]

    # power_to_db output should be <= 0 dB relative to its own max (ref=np.max)
    assert mel_db.max() <= 1e-6
    assert np.isfinite(mel_db).all()


def test_analyze_audio_output_contract(sample_wav):
    result = analyze_audio(sample_wav)

    assert result["media_type"] == "audio"
    assert result["prediction"] in ("AI-GENERATED (FRAUD RISK)", "HUMAN (VERIFIED)")
    assert isinstance(result["is_fraud"], bool)
    assert result["risk_level"] in ("HIGH", "LOW")
    assert 50.0 <= result["confidence"] <= 100.0
    assert len(result["anomaly_notes"]) == 3
    assert result["spectrogram_shape"][0] == 128
    assert result["sample_rate"] == SAMPLE_RATE
    assert result["filename"] == os.path.basename(sample_wav)


def test_analyze_audio_fraud_consistency(sample_wav):
    result = analyze_audio(sample_wav)

    if result["is_fraud"]:
        assert result["prediction"] == "AI-GENERATED (FRAUD RISK)"
        assert result["risk_level"] == "HIGH"
    else:
        assert result["prediction"] == "HUMAN (VERIFIED)"
        assert result["risk_level"] == "LOW"


def test_analyze_audio_runs_many_times_without_error(sample_wav):
    # Demo mode randomizes the verdict each call; run several times to make
    # sure both branches (fraud / human) execute cleanly.
    for _ in range(10):
        result = analyze_audio(sample_wav)
        assert result["confidence"] >= 50.0
