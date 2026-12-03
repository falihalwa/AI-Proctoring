# AI Proctoring MVP (100% Local Object Detection)

A lightweight, 100% local AI proctoring dashboard powered by **Ultralytics YOLO11s**, **OpenCV**, and **Streamlit**. All inference runs locally on your machine with zero cloud API calls.

---

## Features

- **5 Automated Violation Rules**
  - `cell_phone`: Phone detected in frame.
  - `book`: Book or notes detected in frame.
  - `multiple_persons`: More than one valid person detected.
  - `no_person`: No valid person visible in frame.
  - `extra_screen`: Combined `tv` + `laptop` count exceeds 1.
  - *Wall poster filter*: Only `person` detections covering **>= 5% of frame area** are counted.
- **Smooth Preview + Lightweight Background Inference**
  - Main thread renders webcam/video preview smoothly (~25–30 FPS) with cached bounding boxes.
  - Background worker thread runs YOLO11s (`imgsz=960`) and temporal validation strictly at **2 FPS** so the UI never freezes.
- **Temporal Filtering & Cooldown**
  - 5-second sliding window (`10` samples at `2 FPS`) with **10-second cooldown** per violation type to prevent alert spam.
  - Standard violations require **>= 3 occurrences** in the window.
  - `cell_phone` uses heightened sensitivity: default confidence `0.35`, requiring **>= 2 occurrences** in 5 seconds (or **instant confirmation in 1 frame** when confidence `>= 0.65`).
- **Interactive Streamlit Dashboard**
  - Switch between **Live Webcam** (supports multiple camera indices, including laptop webcam and phone camera via Windows Phone Link) and **Upload Video** (`.mp4`, `.avi`).
  - Real-time confidence threshold sliders (`cell phone`, `book`, `person`).
  - Live status banner (**AMAN** / **MENCURIGAKAN**), actual FPS & violation counters, automatic evidence screenshots (`evidence/`), and JSON logging (`logs/violations.json`).

---

## Prerequisites

- **Python 3.10+** (tested on Python 3.13)
- **~1.5 GB free disk space** (for Python virtual environment dependencies + local YOLO weights)
- A webcam (built-in, USB, or phone via Windows Phone Link) or sample `.mp4` / `.avi` video
- **Internet connection for initial setup only** (to install packages and auto-download `yolo11s.pt` ~18 MB on first run; completely offline afterwards)

---

## Project Structure

```text
AI Proctoring/
├── app.py               # Streamlit dashboard, threaded preview & 2 FPS YOLO worker
├── config.py            # Centralized configuration (model, thresholds, FPS, temporal rules)
├── detector.py          # YOLO inference, class/area filtering, trigger checks & box drawing
├── tracker.py           # Thread-safe sliding window, cooldown, screenshot & JSON log writer
├── requirements.txt     # Python dependencies
├── evidence/            # Saved JPEG violation screenshots (auto-created at runtime)
└── logs/
    └── violations.json  # Persisted violation event log (auto-created at runtime)
```

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd "AI Proctoring"
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

*(On Windows without activating `.venv`, you can also run `.\.venv\Scripts\streamlit.exe run app.py` directly.)*

Open your browser at **http://localhost:8501**. On the first launch, Ultralytics will automatically download `yolo11s.pt` (~18 MB) into the project root.

---

## Usage Guide

1. **Choose Input Mode** in the sidebar:
   - **Live Webcam**: Select your camera under **Sumber Kamera** (`Kamera 0` is usually the built-in laptop webcam; `Kamera 1` is typically an external webcam or phone camera connected via **Windows Phone Link**).
   - **Upload Video**: Upload an `.mp4` or `.avi` file.
2. **Adjust Confidence Sliders (Optional)**: Tune detection sensitivity for `Cell Phone`, `Book`, and `Person` in real time.
3. **Click `Start Monitoring`**:
   - Left column shows the live status banner, annotated video feed, actual preview FPS (with YOLO inference latency), and total violation count.
   - Right column (**Evidence Feed**) displays confirmed violations newest-first with timestamps, confidence scores, and evidence thumbnails.
4. **Click `Stop Monitoring`** to cleanly stop the background thread and release the webcam resource.
5. **Click `Clear Logs & Evidence`** to wipe `evidence/`, reset `logs/violations.json`, and clear tracker memory.

---

## Configuration & Tuning

All core parameters live in [`config.py`](config.py):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `MODEL_NAME` | `"yolo11s.pt"` | Pre-trained COCO YOLO model |
| `INFERENCE_IMGSZ` | `960` | Input resolution for YOLO inference (higher improves small-object detection) |
| `DISPLAY_FPS` | `30` | Target preview frame rate |
| `INFERENCE_FPS` | `2` | Locked background YOLO & tracker sampling rate |
| `CLASS_CONFIDENCE_THRESHOLDS` | `cell phone: 0.35`, `book: 0.50`, `person: 0.60`, `tv/laptop: 0.55` | Minimum confidence per COCO class |
| `PERSON_MIN_AREA_RATIO` | `0.05` | Minimum bounding box area (5% of frame) for a valid person |
| `SLIDING_WINDOW_SECONDS` | `5.0` | Sliding window duration (`10` samples at `2 FPS`) |
| `MIN_VIOLATION_OCCURRENCES` | `3` | Default hits required in window to confirm a violation |
| `CELL_PHONE_MIN_OCCURRENCES` | `2` | Hits required in window to confirm `cell_phone` |
| `CELL_PHONE_INSTANT_CONFIDENCE` | `0.65` | Confidence threshold for instant 1-frame `cell_phone` confirmation |
| `COOLDOWN_SECONDS` | `10.0` | Minimum wait time before logging the same violation type again |

> **CPU Performance Tip:** Running `yolo11s.pt` at `imgsz=960` on CPU takes ~100–250 ms per inference depending on your processor. If CPU usage feels too high during long sessions, lower `INFERENCE_IMGSZ` to `640` or switch `MODEL_NAME` to `"yolo11n.pt"` in `config.py`.

---

## Troubleshooting

- **Camera fails to open / Phone Link camera not showing**:
  - Ensure your phone is connected in Windows **Settings -> Bluetooth & devices -> Mobile devices -> Manage devices -> Use as a connected camera**.
  - Try switching **Sumber Kamera** between `Kamera 0` and `Kamera 1` in the sidebar, and make sure no other app is locking the webcam.
- **False positives on `cell_phone`**:
  - Because `cell_phone` defaults to `0.35` for better small-object recall, dark rectangular items (wallets, power banks, remotes) may occasionally trigger it. Raise the **Cell Phone** slider in the sidebar to `0.40`–`0.45`.
- **Resetting evidence between test sessions**:
  - Use the **Clear Logs & Evidence** button in the sidebar to clear screenshots and `logs/violations.json` safely.
