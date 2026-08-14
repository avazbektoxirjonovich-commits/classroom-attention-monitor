"""
config.py — System-wide configuration and thresholds
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Tuple

BASE_DIR     = Path(__file__).parent
DATA_DIR     = BASE_DIR / "data"
STUDENTS_DIR = DATA_DIR / "students"
SESSIONS_DIR = DATA_DIR / "sessions"
EXPORTS_DIR  = DATA_DIR / "exports"
LOGS_DIR     = BASE_DIR / "logs"
MODELS_DIR   = BASE_DIR / "models"

for d in [DATA_DIR, STUDENTS_DIR, SESSIONS_DIR, EXPORTS_DIR, LOGS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "classroom_monitor.db"

# ── Camera ────────────────────────────────────────────────────────────────────
@dataclass
class CameraConfig:
    source: object = 0       # 0=webcam | "rtsp://..." = IP cam
    width:  int = 1280
    height: int = 720
    fps:    int = 30

CAMERA = CameraConfig()

# ── Detection Thresholds ──────────────────────────────────────────────────────
@dataclass
class ThresholdConfig:
    eye_closed_seconds:     float = 5.0
    eye_aspect_ratio:       float = 0.25
    head_drop_pitch_deg:    float = 25.0
    no_movement_seconds:    float = 8.0
    downward_gaze_seconds:  float = 3.0
    downward_pitch_deg:     float = 30.0
    phone_confidence:       float = 0.45
    phone_alert_seconds:    float = 10.0
    attention_yaw_min:      float = -25.0
    attention_yaw_max:      float =  25.0
    attention_pitch_min:    float = -20.0
    attention_pitch_max:    float =  15.0
    sideways_yaw_deg:       float = 35.0
    behind_yaw_deg:         float = 60.0
    distraction_window_s:   float = 30.0
    face_tolerance:         float = 0.50
    face_model:             str   = "hog"
    min_face_size:          int   = 60
    processing_fps:         int   = 10
    alert_cooldown_s:       float = 30.0

THRESHOLDS = ThresholdConfig()

# ── Colors BGR for OpenCV ─────────────────────────────────────────────────────
@dataclass
class ColorConfig:
    attentive:  tuple = (50, 200, 50)
    distracted: tuple = (0, 180, 255)
    sleeping:   tuple = (30, 30, 210)
    phone:      tuple = (30, 30, 210)
    unknown:    tuple = (130, 130, 130)
    text:       tuple = (240, 240, 240)
    accent:     tuple = (0, 165, 255)

COLORS = ColorConfig()

# ── YOLO ──────────────────────────────────────────────────────────────────────
YOLO_MODEL   = "yolov8n.pt"
YOLO_CLASSES = {67: "cell phone", 73: "book", 63: "laptop"}

# ── MediaPipe ─────────────────────────────────────────────────────────────────
MP_FACE_MESH = dict(
    max_num_faces=10,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FILE         = LOGS_DIR / "monitor.log"
LOG_MAX_BYTES    = 10 * 1024 * 1024
LOG_BACKUP_COUNT = 5
