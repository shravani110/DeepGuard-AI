"""
DeepGuard AI - Multi-Modal Fraud Prevention System
Flask backend: handles file uploads and routes them to the audio or
image forensic processors. Database-free, demo-mode inference.
"""

import os
import time
import uuid

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from utils.audio_processor import _load_models as _load_audio_models
from utils.audio_processor import analyze_audio
from utils.image_processor import _load_model as _load_image_model
from utils.image_processor import analyze_image

MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB
HEATMAP_MAX_AGE_SECONDS = 3600  # stale Grad-CAM heatmaps older than this get swept

ALLOWED_AUDIO_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "m4a"}
ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}

UPLOAD_DIR = os.path.join("static", "uploads")
HEATMAP_DIR = os.path.join("static", "heatmaps")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(HEATMAP_DIR, exist_ok=True)

# Eager-load both models at boot rather than on each worker's first request.
# This surfaces any cold-start failure (e.g. transformers occasionally
# leaving a tensor on the "meta" device on first load) at startup instead of
# on a real user's first analysis.
_load_image_model()
_load_audio_models()


def _sweep_stale_heatmaps():
    """Deletes Grad-CAM heatmaps older than HEATMAP_MAX_AGE_SECONDS."""
    now = time.time()
    try:
        for name in os.listdir(HEATMAP_DIR):
            path = os.path.join(HEATMAP_DIR, name)
            if os.path.isfile(path) and now - os.path.getmtime(path) > HEATMAP_MAX_AGE_SECONDS:
                os.remove(path)
    except OSError:
        pass


def get_extension(filename):
    return filename.rsplit(".", 1)[1].lower() if "." in filename else ""


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request."}), 400

    file = request.files["file"]
    media_type = request.form.get("media_type", "")

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    extension = get_extension(file.filename)

    if media_type == "audio":
        if extension not in ALLOWED_AUDIO_EXTENSIONS:
            return jsonify({"error": f"Unsupported audio format: .{extension}"}), 400
    elif media_type == "image":
        if extension not in ALLOWED_IMAGE_EXTENSIONS:
            return jsonify({"error": f"Unsupported image format: .{extension}"}), 400
    else:
        return jsonify({"error": "Invalid or missing media_type. Use 'audio' or 'image'."}), 400

    safe_name = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex[:10]}_{safe_name}"
    save_path = os.path.join(UPLOAD_DIR, unique_name)
    file.save(save_path)

    try:
        if media_type == "audio":
            result = analyze_audio(save_path)
        else:
            result = analyze_image(save_path)
    except Exception as exc:
        return jsonify({"error": f"Analysis failed: {exc}"}), 500
    finally:
        # The original upload isn't needed past analysis — image/audio
        # previews are rendered client-side, and the heatmap (if any) is
        # already saved separately. Don't let static/uploads grow forever.
        if os.path.exists(save_path):
            os.remove(save_path)
        _sweep_stale_heatmaps()

    return jsonify(result), 200


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "File exceeds the 100MB upload limit."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, host="0.0.0.0", port=port)
