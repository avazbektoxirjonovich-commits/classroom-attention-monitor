"""
detection/future_modules.py — Future upgrade stubs
Planned: emotion detection, hand-raise, cheating, attendance QR
"""

import numpy as np
from utils.logger import get_logger

log = get_logger("future_modules")


# ══════════════════════════════════════════════════════════════════════════════
# FUTURE 1: Emotion Detection  (DeepFace / FER)
# ══════════════════════════════════════════════════════════════════════════════
class EmotionDetector:
    """
    Detects student emotion: happy, sad, angry, surprised, confused, neutral.
    Uses DeepFace library.

    Install: pip install deepface
    """

    def __init__(self):
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from deepface import DeepFace
                self._model = DeepFace
                log.info("EmotionDetector: DeepFace loaded")
            except ImportError:
                log.warning("DeepFace not installed: pip install deepface")

    def detect(self, face_crop: np.ndarray) -> dict:
        """
        Returns: {"emotion": str, "confidence": float, "all": dict}
        """
        self._load()
        if self._model is None:
            return {"emotion": "unknown", "confidence": 0.0, "all": {}}
        try:
            result = self._model.analyze(
                face_crop, actions=["emotion"], enforce_detection=False, silent=True
            )
            if isinstance(result, list):
                result = result[0]
            emotion = result.get("dominant_emotion", "neutral")
            scores  = result.get("emotion", {})
            conf    = scores.get(emotion, 0.0) / 100.0
            return {"emotion": emotion, "confidence": round(conf, 3), "all": scores}
        except Exception as e:
            log.debug(f"Emotion detection error: {e}")
            return {"emotion": "unknown", "confidence": 0.0, "all": {}}


# ══════════════════════════════════════════════════════════════════════════════
# FUTURE 2: Hand Raise Detection  (MediaPipe Pose)
# ══════════════════════════════════════════════════════════════════════════════
class HandRaiseDetector:
    """
    Detects when a student raises their hand above shoulder level.
    Uses MediaPipe Pose landmarks.

    Usage: feed pose_landmarks from mp.solutions.pose
    """

    def detect(self, pose_landmarks, frame_h: int) -> bool:
        """
        Returns True if either wrist is above nose level.
        """
        if pose_landmarks is None:
            return False
        try:
            lm = pose_landmarks.landmark
            import mediapipe as mp
            PoseLandmark = mp.solutions.pose.PoseLandmark

            nose_y        = lm[PoseLandmark.NOSE].y
            left_wrist_y  = lm[PoseLandmark.LEFT_WRIST].y
            right_wrist_y = lm[PoseLandmark.RIGHT_WRIST].y

            # In normalized coords, smaller y = higher on screen
            return left_wrist_y < nose_y or right_wrist_y < nose_y
        except Exception:
            return False


# ══════════════════════════════════════════════════════════════════════════════
# FUTURE 3: Cheating Detection (Exam Mode)
# ══════════════════════════════════════════════════════════════════════════════
class CheatingDetector:
    """
    Detects suspicious behavior during exams:
    - Looking at neighbor's paper (sustained sideways gaze)
    - Whispering (mouth movement + nearby student)
    - Phone/cheat-sheet in hand (YOLO)
    - Covering answer sheet with hand

    Combines head pose yaw + YOLO + proximity analysis.
    """

    SIDE_YAW_THRESHOLD = 40.0      # degrees
    SUSTAINED_SECONDS  = 4.0

    def __init__(self):
        from detection.phone_detector import PhoneDetector
        self._phone_det = PhoneDetector()
        self._side_start: dict[str, float] = {}

    def update(self, student_id: str, yaw: float, phone_dets: list,
               timestamp: float) -> dict:
        """
        Returns: {"cheating_suspected": bool, "reason": str}
        """
        import time
        reasons = []

        # Sustained sideways gaze
        if abs(yaw) >= self.SIDE_YAW_THRESHOLD:
            if student_id not in self._side_start:
                self._side_start[student_id] = timestamp
            elif timestamp - self._side_start[student_id] >= self.SUSTAINED_SECONDS:
                reasons.append("sustained_sideways_gaze")
        else:
            self._side_start.pop(student_id, None)

        # Phone/cheat sheet detected
        if phone_dets:
            reasons.append("object_detected_in_hand")

        if reasons:
            log.warning(f"[{student_id}] Cheating suspected: {reasons}")

        return {
            "cheating_suspected": bool(reasons),
            "reason": ", ".join(reasons) if reasons else "none",
        }


# ══════════════════════════════════════════════════════════════════════════════
# FUTURE 4: Attendance System (QR + Face)
# ══════════════════════════════════════════════════════════════════════════════
class AttendanceSystem:
    """
    Dual-mode attendance:
    1. Face recognition auto-attendance (first face detection = present)
    2. QR code scan per student (cv2.QRCodeDetector)

    Stores: student_id, timestamp, method in database.
    """

    def __init__(self):
        self._marked: dict[str, float] = {}     # student_id → timestamp
        self._qr_detector = None

    def _get_qr(self):
        if self._qr_detector is None:
            import cv2
            self._qr_detector = cv2.QRCodeDetector()
        return self._qr_detector

    def mark_by_face(self, student_id: str, timestamp: float, db=None) -> bool:
        """Auto-mark attendance when face first recognized."""
        if student_id in self._marked or student_id == "unknown":
            return False
        self._marked[student_id] = timestamp
        log.info(f"✅ Attendance (face): {student_id}")
        if db:
            db.log_event(0, student_id, "ATTENDANCE",
                         detail=f"auto_face@{timestamp:.0f}")
        return True

    def scan_qr(self, frame, db=None) -> str | None:
        """Scan QR code from frame, return student_id if valid."""
        qr = self._get_qr()
        import cv2
        data, _, _ = qr.detectAndDecode(frame)
        if data and data.startswith("STU:"):
            student_id = data[4:]
            import time
            self.mark_by_face(student_id, time.time(), db)
            return student_id
        return None

    def get_present_ids(self) -> list[str]:
        return list(self._marked.keys())
