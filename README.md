# DeepGuard AI: Multi-Modal Fraud Prevention System

A web application that detects AI-generated synthetic media across two vectors:

- **Voice/Audio Analysis** — extracts a frozen embedding from a pretrained speech model
  (`facebook/wav2vec2-base`) and runs a small trained classifier head
  (`models/audio_w2v_head.pt`) on top, to flag AI voice-cloning used in wire-transfer
  authorization fraud (~94% test accuracy).
- **Image Forensics** — runs a trained ResNet18 (`models/image_resnet18.pt`, ~93% test
  accuracy) and, when a fake is flagged, generates a **real Grad-CAM heatmap** from the
  model's own gradients showing which regions drove the prediction.

> **Note:** both models are trained on public deepfake datasets (real/fake face images and
> real/fake voice clips) and reach ~93–94% test accuracy. They are demo-grade, not
> production-grade, and have not been validated against every unseen cloning tool. See
> `models/*_training_report.json` for the actual metrics behind each checkpoint.

## Project Structure

```
DeepGuard AI/
├── app.py                     # Flask router & API endpoint
├── requirements.txt
├── Procfile                   # gunicorn start command for deployment
├── render.yaml                # Render one-click deploy config
├── models/
│   ├── image_resnet18.pt      # Trained ResNet18 deepfake classifier
│   ├── audio_w2v_head.pt      # Trained wav2vec2 voice-clone classifier head
│   └── *_training_report.json # Accuracy/precision/recall/F1 per model
├── training/
│   ├── train_image_model.py
│   └── train_audio_model_w2v.py
├── utils/
│   ├── audio_processor.py     # wav2vec2 embedding + voice-clone classifier inference
│   └── image_processor.py     # ResNet18 inference + real Grad-CAM
├── templates/
│   └── index.html             # Single-page dashboard (audio / image tabs)
└── static/
    ├── css/style.css
    ├── js/script.js
    ├── heatmaps/               # Generated Grad-CAM overlays (auto-swept after 1hr)
    └── uploads/                # Uploaded media (deleted immediately after analysis)
```

## Setup & Run Locally

1. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   # source venv/bin/activate   # macOS/Linux
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Flask app:**
   ```bash
   python app.py
   ```

4. **Open the dashboard:**
   Navigate to [http://localhost:5000](http://localhost:5000) in your browser.

5. **Try it out:**
   - Switch between "Voice/Audio Analysis" and "Image Forensics" tabs.
   - Drag and drop a file (or click to browse) — audio: WAV/MP3/FLAC/OGG/M4A; image:
     JPG/PNG/BMP/WEBP. Max file size: 100MB.
   - Click "Analyze" and watch the Forensic Threat Report populate with a prediction,
     confidence score, anomaly notes, and (for flagged images) a real Grad-CAM heatmap.

## Retraining the models

```bash
python training/train_image_model.py --epochs 6 --max-files-per-class 1000
python training/train_audio_model_w2v.py --epochs 40   # wav2vec2 backbone + trained head
```

All scripts read from `datasets/image/{real,fake}` and `datasets/audio/{real,fake}`, write the
checkpoint to `models/`, and write accuracy metrics to the matching `*_training_report.json`.
Adding more diverse real/fake samples to those folders is the single highest-impact thing you
can do to further improve reliability.

## Deploying

The app reads its port from the `PORT` environment variable (defaults to 5000 locally), and a
`Procfile` + `render.yaml` are included for [Render](https://render.com):

1. Push this repo to GitHub.
2. On Render: New → Web Service → connect the repo → it will pick up `render.yaml`
   automatically (build: `pip install -r requirements.txt`, start: `gunicorn app:app`).
3. Once deployed, Render gives you a public `https://<service-name>.onrender.com` URL.

The same `Procfile` works on Railway, Fly.io, or any other buildpack-based host.

## Notes

- This is a **database-free** application — uploaded files are deleted right after analysis,
  and generated Grad-CAM heatmaps are swept after 1 hour.
- `models/*.pt` checkpoints are committed so the app works out of the box; `datasets/` is
  gitignored (too large / not needed at runtime).
