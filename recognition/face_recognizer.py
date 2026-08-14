"""
recognition/face_recognizer.py — Student face registration + real-time recognition
Uses the `face_recognition` library (dlib under the hood).
"""

import os
import cv2
import pickle
import numpy as np
from pathlib import Path
from config import STUDENTS_DIR, THRESHOLDS
from utils.logger import get_logger

log = get_logger("face_recognizer")
ENCODINGS_FILE = STUDENTS_DIR / "_encodings.pkl"


class FaceRecognizer:
    """
    Register students by capturing face encodings from photos or webcam.
    At runtime, match detected faces to registered students.
    """

    def __init__(self):
        self._fr = None          # face_recognition module (lazy import)
        self.known_encodings: list[np.ndarray] = []
        self.known_ids:   list[str] = []
        self.known_names: list[str] = []
        self._load_encodings()

    def _import_fr(self):
        if self._fr is None:
            try:
                import face_recognition as fr
                self._fr = fr
            except ImportError:
                log.error("face_recognition not installed. Run: python install.py")
                raise
        return self._fr

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load_encodings(self):
        if ENCODINGS_FILE.exists():
            try:
                with open(ENCODINGS_FILE, "rb") as f:
                    data = pickle.load(f)
                self.known_encodings = data["encodings"]
                self.known_ids       = data["ids"]
                self.known_names     = data["names"]
                log.info(f"Loaded {len(self.known_ids)} student encodings")
            except Exception as e:
                log.error(f"Failed to load encodings: {e}")

    def _save_encodings(self):
        ENCODINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(ENCODINGS_FILE, "wb") as f:
            pickle.dump({
                "encodings": self.known_encodings,
                "ids":       self.known_ids,
                "names":     self.known_names,
            }, f)
        log.info(f"Saved {len(self.known_ids)} encodings → {ENCODINGS_FILE}")

    # ── Registration ──────────────────────────────────────────────────────────

    def register_from_photos(self, student_id: str, name: str, photo_dir: str) -> int:
        """
        Encode all .jpg/.png images in photo_dir.
        Returns number of faces encoded.
        """
        fr = self._import_fr()
        photo_path = Path(photo_dir)
        if not photo_path.exists():
            log.error(f"Photo dir not found: {photo_dir}")
            return 0

        count = 0
        for img_file in photo_path.glob("*"):
            if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            img = cv2.imread(str(img_file))
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encs = fr.face_encodings(rgb)
            if encs:
                self.known_encodings.append(encs[0])
                self.known_ids.append(student_id)
                self.known_names.append(name)
                count += 1

        if count:
            self._save_encodings()
        log.info(f"Registered {name} ({student_id}): {count} face(s)")
        return count

    def register_from_webcam(self, student_id: str, name: str,
                              num_samples: int = 10) -> int:
        """Capture N frames from webcam for enrollment."""
        fr = self._import_fr()
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            log.error("Webcam not accessible")
            return 0

        save_dir = STUDENTS_DIR / student_id
        save_dir.mkdir(parents=True, exist_ok=True)

        captured, count = 0, 0
        log.info(f"Capturing {num_samples} samples for {name}. Press Q to cancel.")

        while captured < num_samples:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            locs = fr.face_locations(rgb, model=THRESHOLDS.face_model)
            encs = fr.face_encodings(rgb, locs)

            if encs:
                self.known_encodings.append(encs[0])
                self.known_ids.append(student_id)
                self.known_names.append(name)
                captured += 1

                # Save image for audit
                img_path = save_dir / f"sample_{captured:03d}.jpg"
                cv2.imwrite(str(img_path), frame)

                cv2.putText(frame, f"Captured {captured}/{num_samples}",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            cv2.imshow(f"Registering: {name}", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        if captured:
            self._save_encodings()
        log.info(f"Registered {name}: {captured} samples")
        return captured

    # ── Recognition ───────────────────────────────────────────────────────────

    def identify_faces(self, rgb_frame: np.ndarray) -> list[dict]:
        """
        Returns list of:
          {"student_id": str, "name": str, "bbox": (top,right,bottom,left),
           "confidence": float}
        bbox is in MediaPipe / OpenCV (top, right, bottom, left) order.
        """
        if not self.known_encodings:
            return []

        fr = self._import_fr()
        try:
            locs = fr.face_locations(rgb_frame, model=THRESHOLDS.face_model)
            encs = fr.face_encodings(rgb_frame, locs)
        except Exception as e:
            log.debug(f"Face encoding error: {e}")
            return []

        results = []
        for enc, loc in zip(encs, locs):
            distances = fr.face_distance(self.known_encodings, enc)
            if len(distances) == 0:
                continue
            best_idx  = int(np.argmin(distances))
            best_dist = float(distances[best_idx])

            if best_dist <= THRESHOLDS.face_tolerance:
                results.append({
                    "student_id": self.known_ids[best_idx],
                    "name":       self.known_names[best_idx],
                    "bbox":       loc,          # (top, right, bottom, left)
                    "confidence": round(1.0 - best_dist, 3),
                })
            else:
                results.append({
                    "student_id": "unknown",
                    "name":       "Unknown",
                    "bbox":       loc,
                    "confidence": 0.0,
                })

        return results
