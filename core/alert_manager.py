"""
core/alert_manager.py — Teacher alert notifications (sound + log)
"""

import time
import threading
from core.student_state import AttentionStatus
from config import THRESHOLDS
from utils.logger import get_logger

log = get_logger("alert_manager")


class AlertManager:
    """Thread-safe alert dispatcher with per-student cooldowns."""

    def __init__(self):
        self._lock = threading.Lock()

    def check_and_fire(self, state, db=None, session_id: int = None):
        """
        Evaluate state, fire alerts if thresholds crossed and cooldown passed.
        db / session_id optional — used to log events to database.
        """
        now = time.time()

        # ── Sleep alert ───────────────────────────────────────────────────────
        if state.status == AttentionStatus.SLEEPING:
            if now - state.last_sleep_alert >= THRESHOLDS.alert_cooldown_s:
                state.last_sleep_alert = now
                msg = f"🔴 SLEEP ALERT: {state.name} appears to be sleeping!"
                self._fire(msg, "SLEEP", state, db, session_id, now)

        # ── Phone alert ───────────────────────────────────────────────────────
        elif state.status == AttentionStatus.PHONE_USE:
            phone_dur = (now - state.phone_start) if state.phone_start else 0
            if phone_dur >= THRESHOLDS.phone_alert_seconds:
                if now - state.last_phone_alert >= THRESHOLDS.alert_cooldown_s:
                    state.last_phone_alert = now
                    msg = (f"📱 PHONE ALERT: {state.name} has been on phone "
                           f"for {phone_dur:.0f}s")
                    self._fire(msg, "PHONE", state, db, session_id, now)

        # ── Distraction alert ─────────────────────────────────────────────────
        elif state.status == AttentionStatus.DISTRACTED:
            recent = [t for t in state.distraction_timestamps
                      if now - t <= THRESHOLDS.distraction_window_s]
            if len(recent) >= 5:  # 5 distraction events in window
                if now - state.last_distract_alert >= THRESHOLDS.alert_cooldown_s:
                    state.last_distract_alert = now
                    msg = f"🟡 DISTRACTION: {state.name} is repeatedly distracted"
                    self._fire(msg, "DISTRACTED", state, db, session_id, now)

    def _fire(self, message: str, event_type: str, state,
              db, session_id, now: float):
        with self._lock:
            log.warning(message)
            self._play_sound_async(event_type)

            if db and session_id:
                try:
                    db.log_event(
                        session_id=session_id,
                        student_id=state.student_id,
                        event_type=event_type,
                        detail=message,
                    )
                except Exception as e:
                    log.error(f"DB log_event error: {e}")

    def _play_sound_async(self, event_type: str):
        """Non-blocking beep using thread."""
        def _beep():
            try:
                import winsound
                freq = 1000 if event_type == "SLEEP" else 800
                winsound.Beep(freq, 300)
            except ImportError:
                try:
                    import subprocess
                    subprocess.run(["beep"], capture_output=True)
                except Exception:
                    print("\a", end="", flush=True)   # terminal bell

        threading.Thread(target=_beep, daemon=True).start()
