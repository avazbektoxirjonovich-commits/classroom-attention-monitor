"""
core/student_state.py — Per-student runtime state and history
"""

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


class AttentionStatus(Enum):
    ATTENTIVE   = auto()
    DISTRACTED  = auto()
    SLEEPING    = auto()
    PHONE_USE   = auto()
    UNKNOWN     = auto()


@dataclass
class HeadPose:
    pitch: float = 0.0   # + = up, - = down
    yaw:   float = 0.0   # + = right, - = left
    roll:  float = 0.0


@dataclass
class StudentState:
    """Mutable runtime state for one tracked student."""

    student_id:   str = "unknown"
    name:         str = "Unknown"
    track_id:     int = -1

    # ── Status ────────────────────────────────────────────────────────────────
    status: AttentionStatus = AttentionStatus.UNKNOWN
    head_pose: HeadPose = field(default_factory=HeadPose)

    # ── Eye tracking ──────────────────────────────────────────────────────────
    ear: float = 1.0                     # Eye Aspect Ratio
    eyes_closed_since: Optional[float] = None
    eyes_closed_total_s: float = 0.0

    # ── Sleep detection ───────────────────────────────────────────────────────
    sleep_events: int = 0
    sleep_start:  Optional[float] = None
    sleep_total_s: float = 0.0
    last_movement: float = field(default_factory=time.time)

    # ── Phone detection ───────────────────────────────────────────────────────
    phone_detected: bool = False
    phone_start:    Optional[float] = None
    phone_total_s:  float = 0.0
    phone_events:   int = 0
    downward_since: Optional[float] = None

    # ── Attention tracking ────────────────────────────────────────────────────
    attentive_since:   Optional[float] = None
    attentive_total_s: float = 0.0
    session_start:     float = field(default_factory=time.time)

    # ── Distraction tracking ──────────────────────────────────────────────────
    distracted_total_s: float = 0.0
    distraction_events: int = 0
    sideways_events:    int = 0
    distraction_timestamps: list = field(default_factory=list)

    # ── Bounding box (x1,y1,x2,y2) ───────────────────────────────────────────
    bbox: tuple = (0, 0, 0, 0)
    face_confidence: float = 0.0

    # ── Alert tracking ────────────────────────────────────────────────────────
    last_sleep_alert:   float = 0.0
    last_phone_alert:   float = 0.0
    last_distract_alert: float = 0.0

    # ── Frame of last detection ───────────────────────────────────────────────
    last_seen: float = field(default_factory=time.time)
    frames_tracked: int = 0

    # ─────────────────────────────────────────────────────────────────────────
    def session_duration(self) -> float:
        return time.time() - self.session_start

    def attention_pct(self) -> float:
        dur = self.session_duration()
        if dur < 1:
            return 0.0
        return round((self.attentive_total_s / dur) * 100, 1)

    def distraction_pct(self) -> float:
        dur = self.session_duration()
        if dur < 1:
            return 0.0
        return round((self.distracted_total_s / dur) * 100, 1)

    def participation_score(self) -> float:
        """0–100 composite score."""
        att   = self.attention_pct()
        sleep = min(self.sleep_events * 10, 40)
        phone = min(self.phone_events * 8, 30)
        distr = min(self.distraction_events * 2, 20)
        return max(0.0, round(att - sleep - phone - distr, 1))

    def status_color_hex(self) -> str:
        return {
            AttentionStatus.ATTENTIVE:  "#32C832",
            AttentionStatus.DISTRACTED: "#FFB400",
            AttentionStatus.SLEEPING:   "#DC143C",
            AttentionStatus.PHONE_USE:  "#DC143C",
            AttentionStatus.UNKNOWN:    "#888888",
        }[self.status]

    def summary_dict(self) -> dict:
        return {
            "student_id":        self.student_id,
            "name":              self.name,
            "status":            self.status.name,
            "attention_pct":     self.attention_pct(),
            "distraction_pct":   self.distraction_pct(),
            "sleep_events":      self.sleep_events,
            "sleep_total_s":     round(self.sleep_total_s, 1),
            "phone_events":      self.phone_events,
            "phone_total_s":     round(self.phone_total_s, 1),
            "distraction_events": self.distraction_events,
            "participation_score": self.participation_score(),
            "session_duration_s":  round(self.session_duration(), 1),
        }
