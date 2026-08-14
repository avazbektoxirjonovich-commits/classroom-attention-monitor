"""
detection/head_pose.py — Head pose estimation via MediaPipe Face Mesh
Returns pitch, yaw, roll in degrees.
"""

import math
import numpy as np
import cv2
from utils.logger import get_logger

log = get_logger("head_pose")

# Canonical 3D model points (nose, chin, left eye, right eye, left mouth, right mouth)
MODEL_POINTS = np.array([
    (0.0,    0.0,     0.0),
    (0.0,   -63.6,   -12.5),
    (-43.3,  32.7,   -26.0),
    (43.3,   32.7,   -26.0),
    (-28.9, -28.9,   -24.1),
    (28.9,  -28.9,   -24.1),
], dtype=np.float64)

# MediaPipe landmark indices for the 6 model points above
MP_LANDMARK_IDS = [1, 152, 226, 446, 57, 287]


class HeadPoseEstimator:
    def __init__(self):
        self._camera_matrix = None
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    def _get_camera_matrix(self, frame_w: int, frame_h: int) -> np.ndarray:
        if self._camera_matrix is not None:
            return self._camera_matrix
        focal = frame_w
        cx, cy = frame_w / 2, frame_h / 2
        self._camera_matrix = np.array([
            [focal, 0,  cx],
            [0,  focal,  cy],
            [0,     0,    1],
        ], dtype=np.float64)
        return self._camera_matrix

    def estimate(self, landmarks, frame_w: int, frame_h: int):
        """
        Parameters
        ----------
        landmarks : mediapipe NormalizedLandmarkList
        frame_w, frame_h : frame dimensions

        Returns
        -------
        pitch, yaw, roll : float (degrees)  or  None, None, None on failure
        """
        try:
            img_pts = np.array([
                (landmarks[i].x * frame_w, landmarks[i].y * frame_h)
                for i in MP_LANDMARK_IDS
            ], dtype=np.float64)

            cam = self._get_camera_matrix(frame_w, frame_h)
            ok, rvec, tvec = cv2.solvePnP(
                MODEL_POINTS, img_pts, cam, self._dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            if not ok:
                return None, None, None

            rmat, _ = cv2.Rodrigues(rvec)
            proj = np.hstack((rmat, tvec))
            _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
            pitch = float(euler[0])
            yaw   = float(euler[1])
            roll  = float(euler[2])

            # Normalize angles
            pitch = (pitch + 180) % 360 - 180
            yaw   = (yaw   + 180) % 360 - 180
            roll  = (roll  + 180) % 360 - 180

            return pitch, yaw, roll

        except Exception as e:
            log.debug(f"Head pose error: {e}")
            return None, None, None
