"""Centralized configuration for the local AI Proctoring MVP."""

from pathlib import Path
from typing import Dict, Tuple

# Base directories and output paths
BASE_DIR: Path = Path(__file__).resolve().parent
EVIDENCE_DIR: Path = BASE_DIR / "evidence"
LOGS_DIR: Path = BASE_DIR / "logs"
VIOLATIONS_LOG_PATH: Path = LOGS_DIR / "violations.json"

# Konfigurasi model YOLO (100% lokal pre-trained COCO) dan resolusi inferensi
MODEL_NAME: str = "yolo11s.pt"
MODEL_PATH: str = str(BASE_DIR / MODEL_NAME)
INFERENCE_IMGSZ: int = 960

# Laju frame: preview halus (~30 FPS), inferensi & tracker dikunci di 2 FPS
DISPLAY_FPS: int = 30
DISPLAY_INTERVAL_SECONDS: float = 1.0 / DISPLAY_FPS
INFERENCE_FPS: int = 2
INFERENCE_INTERVAL_SECONDS: float = 1.0 / INFERENCE_FPS
SAMPLING_FPS: int = INFERENCE_FPS
FRAME_INTERVAL_SECONDS: float = 1.0 / SAMPLING_FPS

# Target COCO class IDs and labels
CLASS_ID_PERSON: int = 0
CLASS_ID_TV: int = 62
CLASS_ID_LAPTOP: int = 63
CLASS_ID_CELL_PHONE: int = 67
CLASS_ID_BOOK: int = 73

TARGET_CLASSES: Dict[int, str] = {
    CLASS_ID_PERSON: "person",
    CLASS_ID_TV: "tv",
    CLASS_ID_LAPTOP: "laptop",
    CLASS_ID_CELL_PHONE: "cell phone",
    CLASS_ID_BOOK: "book",
}

# Threshold confidence minimum per COCO class ID
CLASS_CONFIDENCE_THRESHOLDS: Dict[int, float] = {
    CLASS_ID_CELL_PHONE: 0.35,
    CLASS_ID_BOOK: 0.50,
    CLASS_ID_PERSON: 0.60,
    CLASS_ID_TV: 0.55,
    CLASS_ID_LAPTOP: 0.55,
}

# Lowest threshold passed to YOLO inference before per-class filtering
MIN_DETECTION_CONFIDENCE: float = min(CLASS_CONFIDENCE_THRESHOLDS.values())

# Minimum bounding-box area ratio for a valid person (5% of total frame area)
PERSON_MIN_AREA_RATIO: float = 0.05

# Violation types tracked by the engine
VIOLATION_CELL_PHONE: str = "cell_phone"
VIOLATION_BOOK: str = "book"
VIOLATION_MULTIPLE_PERSONS: str = "multiple_persons"
VIOLATION_NO_PERSON: str = "no_person"
VIOLATION_EXTRA_SCREEN: str = "extra_screen"

VIOLATION_TYPES: Tuple[str, ...] = (
    VIOLATION_CELL_PHONE,
    VIOLATION_BOOK,
    VIOLATION_MULTIPLE_PERSONS,
    VIOLATION_NO_PERSON,
    VIOLATION_EXTRA_SCREEN,
)

# Parameter temporal: sliding window 5 detik (10 sampel pada 2 FPS), cooldown 10 detik
SLIDING_WINDOW_SECONDS: float = 5.0
SLIDING_WINDOW_FRAMES: int = int(SLIDING_WINDOW_SECONDS * SAMPLING_FPS)
MIN_VIOLATION_OCCURRENCES: int = 3
COOLDOWN_SECONDS: float = 10.0

# Aturan khusus cell_phone: min 2x dalam 5 detik, atau langsung valid 1 frame jika conf >= 0.65
CELL_PHONE_MIN_OCCURRENCES: int = 2
CELL_PHONE_INSTANT_CONFIDENCE: float = 0.65

MIN_OCCURRENCES_BY_VIOLATION: Dict[str, int] = {
    VIOLATION_CELL_PHONE: CELL_PHONE_MIN_OCCURRENCES,
}
INSTANT_CONFIDENCE_BY_VIOLATION: Dict[str, float] = {
    VIOLATION_CELL_PHONE: CELL_PHONE_INSTANT_CONFIDENCE,
}

# BGR colors for OpenCV bounding boxes per class ID
CLASS_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    CLASS_ID_PERSON: (0, 200, 0),       # Green
    CLASS_ID_CELL_PHONE: (0, 0, 255),   # Red
    CLASS_ID_BOOK: (0, 140, 255),       # Orange
    CLASS_ID_TV: (255, 165, 0),         # Blue-cyan
    CLASS_ID_LAPTOP: (255, 100, 0),     # Blue
}
