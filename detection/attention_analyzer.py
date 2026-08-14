"""
detection/attention_analyzer.py — Attention, distraction, and status logic
Combines head pose + EAR + phone signals into a unified AttentionStatus.
"""

import time
from core.student_state import AttentionStatus, StudentState
from config import THRESHOLDS
from utils.logger import get_logger

log = get_logger("attention_analyzer")


class AttentionAnalyzer:
    """Stateless: receives latest signals, returns status + events."""

    def analyze(
        self,
        state: StudentState,
        pitch: float,
        yaw: float,
        roll: float,
        ear: float,
        eye_result: dict,
        phone_result: dict,
    ) -> AttentionStatus:
        """
        Determine current attention status and mutate state accumulators.
        Priority: SLEEPING > PHONE_USE > DISTRACTED > ATTENTIVE
        """
        now = time.time()

        # ── 1. Sleep ──────────────────────────────────────────────────────────
        if eye_result.get("sleep_triggered"):
            self._transition(state, AttentionStatus.SLEEPING, now)
            return AttentionStatus.SLEEPING

        eyes_closed = eye_result.get("eyes_closed", False)
        head_dropped = pitch is not None and pitch < -THRESHOLDS.head_drop_pitch_deg

        if eyes_closed and head_dropped:
            closed_dur = eye_result.get("closed_duration_s", 0)
            if closed_dur >= THRESHOLDS.eye_closed_seconds * 0.5:
                self._transition(state, AttentionStatus.SLEEPING, now)
                return AttentionStatus.SLEEPING

        # ── 2. Phone ──────────────────────────────────────────────────────────
        if phone_result.get("phone_active"):
            self._transition(state, AttentionStatus.PHONE_USE, now)
            return AttentionStatus.PHONE_USE

        # ── 3. Attention check ────────────────────────────────────────────────
        if pitch is None or yaw is None:
            # No valid pose — treat as unknown (don't penalize)
            return state.status

        looking_front = (
            THRESHOLDS.attention_yaw_min  <= yaw   <= THRESHOLDS.attention_yaw_max and
            THRESHOLDS.attention_pitch_min <= pitch <= THRESHOLDS.attention_pitch_max and
            ear >= THRESHOLDS.eye_aspect_ratio
        )

        # ── 4. Distraction checks ─────────────────────────────────────────────
        sideways  = abs(yaw) >= THRESHOLDS.sideways_yaw_deg
        behind    = abs(yaw) >= THRESHOLDS.behind_yaw_deg
        down_gaze = pitch < -THRESHOLDS.downward_pitch_deg

        if sideways or behind or down_gaze:
            self._record_distraction(state, now, sideways=sideways, behind=behind)
            self._transition(state, AttentionStatus.DISTRACTED, now)
            return AttentionStatus.DISTRACTED

        if looking_front:
            self._transition(state, AttentionStatus.ATTENTIVE, now)
            return AttentionStatus.ATTENTIVE

        # Default: remain in current status
        return state.status

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _transition(self, state: StudentState, new_status: AttentionStatus, now: float):
        if state.status == new_status:
            # Accumulate time in current status
            if new_status == AttentionStatus.ATTENTIVE and state.attentive_since:
                state.attentive_total_s += now - state.attentive_since
                state.attentive_since = now
            elif new_status == AttentionStatus.DISTRACTED:
                pass  # tracked by distraction timestamps
            return

        # Finalize old status accumulators
        if state.status == AttentionStatus.ATTENTIVE and state.attentive_since:
            state.attentive_total_s += now - state.attentive_since
            state.attentive_since = None

        # Start new status
        state.status = new_status

        if new_status == AttentionStatus.ATTENTIVE:
            state.attentive_since = now
        elif new_status == AttentionStatus.DISTRACTED:
            state.distraction_events += 1

    def _record_distraction(self, state: StudentState, now: float,
                             sideways: bool, behind: bool):
        state.distraction_timestamps.append(now)
        # Keep window clean
        cutoff = now - THRESHOLDS.distraction_window_s
        state.distraction_timestamps = [
            t for t in state.distraction_timestamps if t >= cutoff
        ]
        if sideways:
            state.sideways_events += 1

    def update_distracted_time(self, state: StudentState, delta_s: float):
        if state.status == AttentionStatus.DISTRACTED:
            state.distracted_total_s += delta_s
