"""
Smoke tests for the DeepGuard AI image pipeline.
Generates a synthetic test image, runs it through the demo-mode deepfake
classifier, and checks the output contract (including Grad-CAM heatmap
generation when a deepfake is flagged).

Run with:
    pytest test_image_pipeline.py -v
"""

import os

import pytest
from PIL import Image

from utils.image_processor import HEATMAP_DIR, analyze_image, generate_heatmap, predict_image

IMAGE_SIZE = (300, 300)


@pytest.fixture
def sample_image(tmp_path):
    """Creates a simple synthetic RGB image for testing."""
    file_path = tmp_path / "sample_face.jpg"
    img = Image.new("RGB", IMAGE_SIZE, color=(120, 150, 180))
    img.save(file_path)
    return str(file_path)


def test_analyze_image_output_contract(sample_image):
    result = analyze_image(sample_image)

    assert result["media_type"] == "image"
    assert result["prediction"] in ("DEEPFAKE", "REAL")
    assert isinstance(result["is_fraud"], bool)
    assert result["risk_level"] in ("HIGH", "LOW")
    assert 50.0 <= result["confidence"] <= 100.0
    assert len(result["anomaly_notes"]) == 3
    assert result["filename"] == os.path.basename(sample_image)


def test_analyze_image_fraud_consistency(sample_image):
    result = analyze_image(sample_image)

    if result["is_fraud"]:
        assert result["prediction"] == "DEEPFAKE"
        assert result["risk_level"] == "HIGH"
        assert result["heatmap_url"] is not None
    else:
        assert result["prediction"] == "REAL"
        assert result["risk_level"] == "LOW"
        assert result["heatmap_url"] is None


def test_deepfake_heatmap_is_written_to_disk(sample_image, tmp_path):
    # The classifier is deterministic, so we exercise the Grad-CAM heatmap
    # machinery directly rather than relying on a particular verdict: run
    # the model to get the input tensor, then generate and save the overlay.
    image = Image.open(sample_image).convert("RGB")
    _, _, tensor = predict_image(image)

    heatmap_path = str(tmp_path / "heatmap_test.jpg")
    generate_heatmap(image, tensor, heatmap_path)

    assert os.path.exists(heatmap_path)
    with Image.open(heatmap_path) as heatmap_img:
        assert heatmap_img.size == IMAGE_SIZE


def test_analyze_image_runs_many_times_without_error(sample_image):
    for _ in range(10):
        result = analyze_image(sample_image)
        assert result["confidence"] >= 50.0
