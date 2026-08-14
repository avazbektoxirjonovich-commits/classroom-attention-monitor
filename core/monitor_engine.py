"""
core/monitor_engine.py — Central real-time processing pipeline
Ties together: camera → face recognition → head pose → eye/phone/attention
               → state update → alert → DB log → frame overlay
"""

import time
import threading
import cv2
import numpy as np
import mediapipe as mp
from collections import defaultdict

from config import CAMERA, THRESHOLDS, COLORS, MP_FACE_MESH
from core.student_state import StudentState, AttentionStatus, HeadPose
from core.alert_manager import AlertManager
from detection.head_pose import HeadPoseEstimator
from detection.eye_detector import EyeSleepDetector, compute_ear
from detection.phone_detector import PhoneDetector, PhoneUsageTracker
from detection.attention_analyzer import AttentionAnalyzer
from recognition.face_recognizer import FaceRecognizer
from database.db_manager import DBManager
from utils.logger import get_logger

log = get_logger("monitor_engine")


class MonitorEngine:
    """
    Main engine. Call .start() to begin, .stop() to end.
    Access .student_states (dict[student_id → StudentState]) for dashboard.
    """

    def __init__(self):
        log.info("Initializing MonitorEngine…")

        self.db           = DBManager()
        self.recognizer   = FaceRecognizer()
        self.phone_det    = PhoneDetector()
        self.pose_est     = HeadPoseEstimator()
        self.attention    = AttentionAnalyzer()
        self.alert_mgr    = AlertManager()

        # Per-student helpers (created on first sight)
        self._eye_dets:   dict[str, EyeSleepDetector]   = {}
        self._phone_trks: dict[str, PhoneUsageTracker]  = {}
        self._session_ids: dict[str, int]               = {}

        # Live state (thread-safe read by dashboard)
        self.student_states: dict[str, StudentState] = {}
        self._lock = threading.Lock()

        # Control
        self._running  = False
        self._cap      = None
        self.latest_frame: np.ndarray | None = None

        # MediaPipe
        self._mp_face_mesh = mp.solutions.face_mesh.FaceMesh(**MP_FACE_MESH)
        self._mp_drawing   = mp.solutions.drawing_utils

        # FPS tracking
        self._frame_count = 0
        self._fps_time    = time.time()
        self._current_fps = 0.0

        # Re-ID: run face recognition every N frames (heavy op)
        self._reid_interval = 15   # frames
        self._reid_counter  = 0

        log.info("MonitorEngine ready ✓")

    # ── Public API ─────────────────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._cap = self._open_camera()
        thread = threading.Thread(target=self._loop, daemon=True)
        thread.start()
        log.info("Monitoring started")
        return thread

    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()
        # Close all open sessions
        with self._lock:
            for sid, state in self.student_states.items():
                sess_id = self._session_ids.get(sid)
                if sess_id:
                    self.db.close_session(sess_id, state)
        log.info("Monitoring stopped")

    def get_frame(self) -> np.ndarray | None:
        return self.latest_frame

    def get_states_snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {k: v.summary_dict() for k, v in self.student_states.items()}

    # ── Internal pipeline ──────────────────────────────────────────────────────

    def _open_camera(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(CAMERA.source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA.height)
        cap.set(cv2.CAP_PROP_FPS,          CAMERA.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera: {CAMERA.source}")
        log.info(f"Camera opened: {CAMERA.source} "
                 f"({CAMERA.width}x{CAMERA.height} @ {CAMERA.fps}fps)")
        return cap

    def _loop(self):
        prev_time = time.time()

        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                log.warning("Frame grab failed — retrying…")
                time.sleep(0.05)
                continue

            now = time.time()
            dt  = now - prev_time
            prev_time = now

            # Throttle processing FPS
            if self._frame_count % max(1, int(CAMERA.fps / THRESHOLDS.processing_fps)):
                self._frame_count += 1
                continue

            # Process frame
            annotated = self._process_frame(frame, now, dt)

            # Update FPS display
            self._frame_count += 1
            if now - self._fps_time >= 1.0:
                self._current_fps = self._frame_count / (now - self._fps_time)
                self._frame_count = 0
                self._fps_time    = now

            with self._lock:
                self.latest_frame = annotated

    def _process_frame(self, frame: np.ndarray, now: float, dt: float) -> np.ndarray:
        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── YOLOv8 object detection ───────────────────────────────────────────
        yolo_dets = self.phone_det.detect(frame)
        phone_boxes = [d["bbox"] for d in yolo_dets if d["class"] == "cell phone"]

        # ── Face recognition (every N frames) ─────────────────────────────────
        if self._reid_counter % self._reid_interval == 0:
            self._last_reid = self.recognizer.identify_faces(rgb)
        self._reid_counter += 1
        recognized = getattr(self, "_last_reid", [])

        # ── MediaPipe face mesh ────────────────────────────────────────────────
        mp_result = self._mp_face_mesh.process(rgb)

        active_ids: set[str] = set()

        if mp_result.multi_face_landmarks:
            faces = list(mp_result.multi_face_landmarks)

            # Match MP faces to recognized students by bbox proximity
            for face_idx, landmarks in enumerate(faces):
                # Estimate face bounding box from landmarks
                xs = [lm.x * w for lm in landmarks.landmark]
                ys = [lm.y * h for lm in landmarks.landmark]
                fx1, fy1 = int(min(xs)), int(min(ys))
                fx2, fy2 = int(max(xs)), int(max(ys))
                face_cx  = (fx1 + fx2) / 2
                face_cy  = (fy1 + fy2) / 2

                # Find matching recognized face
                student_id, name, conf = "unknown", "Unknown", 0.0
                for rec in recognized:
                    top, right, bottom, left = rec["bbox"]
                    rec_cx = (left + right) / 2
                    rec_cy = (top + bottom) / 2
                    dist = ((face_cx - rec_cx)**2 + (face_cy - rec_cy)**2) ** 0.5
                    face_w = fx2 - fx1
                    if dist < face_w * 0.5:
                        student_id = rec["student_id"]
                        name       = rec["name"]
                        conf       = rec["confidence"]
                        break

                # Skip tiny faces
                if (fx2 - fx1) < THRESHOLDS.min_face_size:
                    continue

                # Ensure state object exists
                state = self._ensure_state(student_id, name)
                active_ids.add(student_id)

                # Update bbox
                state.bbox = (fx1, fy1, fx2, fy2)
                state.face_confidence = conf
                state.last_seen = now
                state.frames_tracked += 1

                # ── Head pose ─────────────────────────────────────────────────
                pitch, yaw, roll = self.pose_est.estimate(landmarks.landmark, w, h)
                if pitch is not None:
                    state.head_pose = HeadPose(pitch=pitch, yaw=yaw, roll=roll)

                # ── EAR / eye closure ─────────────────────────────────────────
                ear = compute_ear(landmarks.landmark, w, h)
                state.ear = ear
                eye_det = self._eye_dets[student_id]
                eye_result = eye_det.update(ear, state)

                # ── Phone detection ────────────────────────────────────────────
                phone_nearby = self._phone_near_face(phone_boxes, fx1, fy1, fx2, fy2)
                downward     = pitch is not None and pitch < -THRESHOLDS.downward_pitch_deg
                phone_trk    = self._phone_trks[student_id]
                phone_result = phone_trk.update(phone_nearby, downward, state)
                state.phone_detected = phone_result["phone_active"]

                # ── Attention analysis ─────────────────────────────────────────
                new_status = self.attention.analyze(
                    state, pitch, yaw, roll, ear, eye_result, phone_result
                )
                self.attention.update_distracted_time(state, dt)

                # ── Alerts ────────────────────────────────────────────────────
                sess_id = self._session_ids.get(student_id)
                self.alert_mgr.check_and_fire(state, self.db, sess_id)

                # ── DB frame log (every 30 processed frames) ──────────────────
                if state.frames_tracked % 30 == 0 and sess_id:
                    self.db.log_frame(
                        session_id=sess_id,
                        student_id=student_id,
                        status=state.status.name,
                        pitch=pitch or 0.0,
                        yaw=yaw or 0.0,
                        ear=ear,
                        phone=state.phone_detected,
                    )

        # ── Draw annotations ──────────────────────────────────────────────────
        annotated = self._draw_frame(frame.copy(), active_ids, yolo_dets, w, h)
        return annotated

    def _ensure_state(self, student_id: str, name: str) -> StudentState:
        if student_id not in self.student_states:
            state = StudentState(student_id=student_id, name=name)
            self.student_states[student_id] = state
            self._eye_dets[student_id]   = EyeSleepDetector(student_id)
            self._phone_trks[student_id] = PhoneUsageTracker(student_id)
            # Open DB session
            if student_id != "unknown":
                try:
                    sess_id = self.db.open_session(student_id)
                    self._session_ids[student_id] = sess_id
                except Exception as e:
                    log.error(f"DB open_session error: {e}")
            log.info(f"New student tracked: {name} ({student_id})")
        else:
            # Update name if recognition improved
            if name != "Unknown":
                self.student_states[student_id].name = name
        return self.student_states[student_id]

    def _phone_near_face(self, phone_boxes: list, fx1, fy1, fx2, fy2) -> bool:
        """Check if any detected phone overlaps with face region (expanded)."""
        expand = (fx2 - fx1)
        rx1, ry1 = fx1 - expand, fy1 - expand
        rx2, ry2 = fx2 + expand, fy2 + expand * 3   # extend downward (lap area)
        for (px1, py1, px2, py2) in phone_boxes:
            # Overlap check
            if px1 < rx2 and px2 > rx1 and py1 < ry2 and py2 > ry1:
                return True
        return False

    # ── Drawing ───────────────────────────────────────────────────────────────

    def _draw_frame(self, frame: np.ndarray, active_ids: set,
                    yolo_dets: list, w: int, h: int) -> np.ndarray:
        # Draw student boxes
        with self._lock:
            states_copy = dict(self.student_states)

        for sid, state in states_copy.items():
            x1, y1, x2, y2 = state.bbox
            if x2 - x1 < 10:
                continue

            color = {
                AttentionStatus.ATTENTIVE:  COLORS.attentive,
                AttentionStatus.DISTRACTED: COLORS.distracted,
                AttentionStatus.SLEEPING:   COLORS.sleeping,
                AttentionStatus.PHONE_USE:  COLORS.phone,
                AttentionStatus.UNKNOWN:    COLORS.unknown,
            }.get(state.status, COLORS.unknown)

            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Name + status label
            label  = f"{state.name} | {state.status.name}"
            label2 = (f"Att:{state.attention_pct():.0f}%  "
                      f"EAR:{state.ear:.2f}  "
                      f"P:{state.head_pose.pitch:.0f}° Y:{state.head_pose.yaw:.0f}°")

            cv2.rectangle(frame, (x1, y1 - 50), (x2, y1), color, -1)
            cv2.putText(frame, label,  (x1 + 4, y1 - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
            cv2.putText(frame, label2, (x1 + 4, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255,255,255), 1)

        # YOLO detections
        for det in yolo_dets:
            bx1, by1, bx2, by2 = det["bbox"]
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 80, 255), 1)
            cv2.putText(frame, f"{det['class']} {det['confidence']:.2f}",
                        (bx1, by1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 80, 255), 1)

        # HUD overlay
        self._draw_hud(frame, w, h)
        return frame

    def _draw_hud(self, frame: np.ndarray, w: int, h: int):
        total = len(self.student_states)
        att   = sum(1 for s in self.student_states.values()
                    if s.status == AttentionStatus.ATTENTIVE)
        dist  = sum(1 for s in self.student_states.values()
                    if s.status == AttentionStatus.DISTRACTED)
        sleep = sum(1 for s in self.student_states.values()
                    if s.status in (AttentionStatus.SLEEPING, AttentionStatus.PHONE_USE))

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (320, 90), (20, 20, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        cv2.putText(frame, f"ClassroomMonitor  FPS:{self._current_fps:.1f}",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS.accent, 1)
        cv2.putText(frame, f"Students: {total}  Att: {att}  Dist: {dist}  Alert: {sleep}",
                    (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS.text, 1)

        pct = (att / total * 100) if total else 0
        cv2.putText(frame, f"Class Focus: {pct:.0f}%",
                    (8, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS.attentive, 1)

        cv2.putText(frame, "Q = quit  |  R = register  |  S = snapshot",
                    (8, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)
