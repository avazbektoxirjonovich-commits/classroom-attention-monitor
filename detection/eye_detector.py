"""
detection/eye_detector.py — Eye Aspect Ratio (EAR) and sleep detection
Uses MediaPipe Face Mesh landmarks.
"""

import time
import math
import numpy as np
from config import THRESHOLDS
from utils.logger import get_logger

log = get_logger("eye_detector")

# MediaPipe eye landmark indices (left / right)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]


def _eye_aspect_ratio(landmarks, indices, w: int, h: int) -> float:
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]

    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    # Vertical distances
    v1 = dist(pts[1], pts[5])
    v2 = dist(pts[2], pts[4])
    # Horizontal distance
    hz = dist(pts[0], pts[3])

    if hz < 1e-6:
        return 0.0
    return (v1 + v2) / (2.0 * hz)


def compute_ear(landmarks, frame_w: int, frame_h: int) -> float:
    """Return average EAR for both eyes."""
    left  = _eye_aspect_ratio(landmarks, LEFT_EYE,  frame_w, frame_h)
    right = _eye_aspect_ratio(landmarks, RIGHT_EYE, frame_w, frame_h)
    return (left + right) / 2.0


class EyeSleepDetector:
    """Tracks per-student eye closure and sleep state."""

    def __init__(self, student_id: str):
        self.student_id = student_id
        self._eyes_closed_since: float | None = None
        self._sleep_triggered = False

    def update(self, ear: float, state) -> dict:
        """
        Update state with latest EAR.
        Returns dict with keys: eyes_closed, sleep_triggered, closed_duration_s
        """
        now = time.time()
        eyes_closed = ear < THRESHOLDS.eye_aspect_ratio

        if eyes_closed:
            if self._eyes_closed_since is None:
                self._eyes_closed_since = now
            closed_dur = now - self._eyes_closed_since

            # Accumulate closed time into state
            state.eyes_closed_since = self._eyes_closed_since

            # Check sleep threshold
            if closed_dur >= THRESHOLDS.eye_closed_seconds and not self._sleep_triggered:
                self._sleep_triggered = True
                state.sleep_events += 1
                if state.sleep_start is None:
                    state.sleep_start = self._eyes_closed_since
                log.info(f"[{self.student_id}] Sleep detected (EAR={ear:.3f}, {closed_dur:.1f}s)")
                return {"eyes_closed": True, "sleep_triggered": True, "closed_duration_s": closed_dur}

            return {"eyes_closed": True, "sleep_triggered": False, "closed_duration_s": closed_dur}

        else:
            # Eyes opened
            if self._eyes_closed_since is not None:
                closed_dur = now - self._eyes_closed_since
                state.eyes_closed_total_s += closed_dur

                if state.sleep_start is not None:
                    state.sleep_total_s += now - state.sleep_start
                    state.sleep_start = None

            self._eyes_closed_since = None
            self._sleep_triggered = False
            state.eyes_closed_since = None
            state.last_movement = now

            return {"eyes_closed": False, "sleep_triggered": False, "closed_duration_s": 0.0}
