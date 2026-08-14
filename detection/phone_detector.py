"""
detection/phone_detector.py — Phone / object detection via YOLOv8
"""

import time
import numpy as np
from pathlib import Path
from config import THRESHOLDS, YOLO_MODEL, YOLO_CLASSES
from utils.logger import get_logger

log = get_logger("phone_detector")


class PhoneDetector:
    """Wraps YOLOv8 for phone/object detection."""

    def __init__(self):
        self._model = None
        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
            self._model = YOLO(YOLO_MODEL)
            log.info(f"YOLOv8 loaded: {YOLO_MODEL}")
        except Exception as e:
            log.error(f"YOLOv8 load failed: {e}. Phone detection disabled.")
            self._model = None

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Returns list of detections:
          {"class": str, "confidence": float, "bbox": (x1,y1,x2,y2), "class_id": int}
        """
        if self._model is None:
            return []
        try:
            results = self._model(frame, verbose=False, conf=THRESHOLDS.phone_confidence)
            detections = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id in YOLO_CLASSES:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        detections.append({
                            "class":      YOLO_CLASSES[cls_id],
                            "class_id":   cls_id,
                            "confidence": float(box.conf[0]),
                            "bbox":       (x1, y1, x2, y2),
                        })
            return detections
        except Exception as e:
            log.debug(f"YOLO detect error: {e}")
            return []


class PhoneUsageTracker:
    """Tracks per-student phone usage timing."""

    def __init__(self, student_id: str):
        self.student_id = student_id

    def update(self, phone_in_frame: bool, downward_gaze: bool, state) -> dict:
        """
        phone_in_frame : YOLO detected phone near student
        downward_gaze  : head pose shows looking down
        state          : StudentState (mutated in-place)
        """
        now = time.time()
        phone_suspected = phone_in_frame or downward_gaze

        if phone_suspected:
            if state.phone_start is None:
                state.phone_start = now
                log.debug(f"[{self.student_id}] Phone suspected start")

            if state.downward_since is None and downward_gaze:
                state.downward_since = now

            duration = now - state.phone_start
            alert = duration >= THRESHOLDS.phone_alert_seconds
            return {"phone_active": True, "duration_s": duration, "alert": alert}

        else:
            if state.phone_start is not None:
                dur = now - state.phone_start
                state.phone_total_s += dur
                if dur >= THRESHOLDS.downward_gaze_seconds:
                    state.phone_events += 1
                    log.info(f"[{self.student_id}] Phone event recorded ({dur:.1f}s)")
                state.phone_start   = None
                state.phone_detected = False

            state.downward_since = None
            return {"phone_active": False, "duration_s": 0.0, "alert": False}
