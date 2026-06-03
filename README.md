# Weapon Detection — Real-time Gun & Weapon Detector

High-quality, lightweight weapon detection using a custom-trained model. This repository contains a minimal inference package and a small web/streaming demo for running the detector locally, processing uploaded images, and saving detection outputs.

## Key points
- Purpose: run inference using the supplied `best.pt` model on images, video streams, or via a small web service.
- Outputs: annotated images/videos are saved under `runs/detect/combined_output/`.
- Quick start: see the `Setup` and `Usage` sections below.

## Repository layout

- `app.py` — lightweight web service / demo entrypoint for inference (starts local server).
- `stream.py` — streaming / webcam demo to run inference on a live camera or RTSP stream.
- `best.pt` — the trained PyTorch / YOLO model weights used for inference.
- `requirements.txt` — Python dependencies required to run the demos.
- `uploads/` — input folder for one-off image uploads you want to run inference on.
- `runs/detect/combined_output/` — default output folder for annotated results and videos.

If you extend or re-train the model, add training scripts and datasets in a dedicated subfolder (not included here).

## Setup

### Prerequisites
- Python 3.8+ on Windows (the environment in this repo was developed on Windows).

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Notes:
- If you use WSL or Linux, activation is `source venv/bin/activate`.
- `requirements.txt` pins the dependencies needed for the demo; add packages if you extend functionality.

## Usage

There are two primary ways to run inference in this repository:

1) Web/service demo (recommended for simple inspection)

```bash
python app.py
# open http://localhost:5000 in your browser
```

The web demo exposes a simple interface for uploading images and viewing annotated outputs. Uploaded images placed into `uploads/` are processed and annotated output images are saved to `runs/detect/combined_output/`.

2) Stream / webcam demo

```bash
python stream.py --source 0
```

Replace `--source 0` with a file path, video file, or RTSP stream URL.

3) Batch inference (images in uploads)

If you have a separate YOLO-style `detect.py` script or use your own inference helper, you can run a detect command like this (example only):

```bash
# Example (if you have a detect.py compatible with YOLOv5/YOLOv8 style args):
python detect.py --weights best.pt --source uploads --project runs/detect --name combined_output
```

## Outputs
- Annotated images and videos will be stored in `runs/detect/combined_output/`.
- Log files (if any) will be written alongside image outputs.

## Model
- The model weights are `best.pt`. This file contains the trained detector used by the demos.
- If you update weights, place the new `.pt` file beside `best.pt` and edit the demo config or CLI arguments accordingly.

## Best practices & security

- This repo is intended for research, prototyping, or controlled-demo usage only. Do not deploy to production without standard security, auditing, and model validation.
- Test the detector across diverse data before relying on it for operational decisions. False positives/negatives are possible — validate in your target domain.

## Troubleshooting

- If you get dependency issues, confirm your Python version and reinstall from `requirements.txt`.
- For camera access issues on Windows, ensure no other application is using the camera and run the script with proper permissions.

## Contributing

- If you'd like to improve the repo, please open an issue describing the change, then submit a PR with focused commits. Suggested improvements: CLI flags for `app.py`, modular inference API, and a simple unit test harness for the I/O pipeline.

## License & citation

- This project does not include a license file; add a `LICENSE` at the repo root to clarify reuse terms.
- If you need a recommendation, MIT is permissive for demos.

## Contact

- For help or questions, open an issue or contact the maintainer listed in project metadata.

---

## Project details — high-level technical summary

This section provides a concise, industry-grade overview of the project's structure, evaluation results, accuracy, and recommended next steps for production readiness.

### Purpose & scope
- Goal: detect guns and related weapons in images and video streams with a compact, high-performance detector suitable for real-time inference on modest hardware.
- Scope: inference/demo only. Training artifacts (weights) are included as `best.pt` but the full training dataset and training scripts are not bundled in this repo.

### Detailed folder structure (what's important)
- `app.py` — demo web service that accepts image uploads and returns annotated outputs.
- `stream.py` — demo entry to run inference on a webcam, video file, or RTSP stream.
- `best.pt` — trained PyTorch weights used for inference. Replace with new weights when re-training.
- `requirements.txt` — list of Python packages used for running the demos and inference.
- `uploads/` — input folder for images you want to test locally (sample or collected test images).
- `runs/`
  - `detect/combined_output/` — annotated inference outputs for images and videos.
  - `train/` (when training is executed locally) — training logs, `results.png` (loss/metrics plots), and validation artifacts such as confusion matrices and PR curves.

If you add training code, keep datasets and heavy artifacts out of the repo (use external storage), and add a small manifest with dataset counts and label summary.

### Results & accuracy (summary)
The provided evaluation artifacts show a high-performing detector on the validation set used for this training run. Key metrics observed from the training and validation artifacts:

- mAP@0.5 (mean Average Precision at IoU=0.5): ~0.920 — strong detection performance for the target class(es).
- Precision (aggregate): ~0.92 — the model makes relatively few false-positive detections at the chosen operating point.
- Recall (aggregate): ~0.86–0.88 — the model recovers most true objects but may miss a small fraction at strict thresholds.
- mAP@[0.5:0.95] (AP averaged over IoU thresholds): ~0.66–0.68 — indicates the model is robust at moderate IoU thresholds, but there is room for box-localization improvement at stricter IoU values.

These numbers were produced from the validation runs and the visual artifacts stored in `runs/train/` (see `results.png`, confusion matrix, and precision–recall plots). Exact values depend on the validation set composition and any post-processing (NMS, confidence thresholds) applied at inference.

### Evaluation methodology (how metrics were produced)
- Validation set: held-out images not used during training (single dataset split). Ensure your production validation is representative of target deployment data.
- Metrics: standard object-detection metrics (Precision, Recall, AP/mAP at IoU thresholds). PR curves and confusion matrices were computed per-class and normalized for overview.
- Visualization: training curves show losses (box, classification, dfl) reducing over epochs and metrics (precision, recall, mAP) increasing — a standard sign of proper convergence.

### Interpreting the artifacts included
- `results.png` (training curves): use this to review convergence and overfitting signs. Smooth, consistent improvements and stable validation losses indicate healthy training.
- Confusion matrix: shows per-class false positives/negatives; use it to identify systematic confusion (e.g., small objects, occlusion, or background objects mislabeled as weapons).
- Precision–Recall (PR) curve: helps choose an operating point (confidence threshold) balancing precision vs recall depending on application risk profile.

### Operational considerations and limitations
- Domain shift: model accuracy depends heavily on similarity between training/validation images and deployment images (camera angle, lighting, occlusion, object scale). Re-evaluate performance on real deployment data.
- False positives / false negatives: for safety-critical usage (e.g., automated alerts), implement human-in-the-loop verification and threshold tuning.
- Privacy & compliance: respect local laws and privacy policies when capturing or processing video/images.
- Dataset bias: if training data lacks geographic, demographic, or environmental diversity, the model may underperform on unseen populations and scenes.

### Reproducibility — how to reproduce evaluation locally
1. Create and activate the Python environment:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the web demo for quick checks:

```bash
python app.py
# then open http://localhost:5000 and upload sample images from uploads/
```

3. Run the stream demo (webcam):

```bash
python stream.py --source 0
```

4. If you have a `detect.py` (YOLO-style) for batch inference, run:

```bash
python detect.py --weights best.pt --source uploads --project runs/detect --name combined_output
```

5. To reproduce training evaluation plots, run training with identical hyperparameters and dataset splits used to create `best.pt`; training outputs will be saved under `runs/train/`.


