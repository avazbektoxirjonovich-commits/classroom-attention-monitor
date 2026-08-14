"""
database/db_manager.py — SQLite via SQLAlchemy ORM
Tables: students, sessions, events, frame_logs 
"""

import time
import datetime
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import (
    create_engine, Column, Integer, Float, String,
    DateTime, Text, Boolean, ForeignKey, Index
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

from config import DB_PATH
from utils.logger import get_logger

log = get_logger("db_manager")
Base = declarative_base()


# ── ORM Models ────────────────────────────────────────────────────────────────

class Student(Base):
    __tablename__ = "students"
    id         = Column(String(64), primary_key=True)
    name       = Column(String(128), nullable=False)
    registered = Column(DateTime, default=datetime.datetime.utcnow)
    photo_dir  = Column(String(256))
    active     = Column(Boolean, default=True)
    sessions   = relationship("Session", back_populates="student")


class Session(Base):
    __tablename__ = "sessions"
    id              = Column(Integer, primary_key=True, autoincrement=True)
    student_id      = Column(String(64), ForeignKey("students.id"))
    date            = Column(String(20))   # YYYY-MM-DD
    start_time      = Column(DateTime, default=datetime.datetime.utcnow)
    end_time        = Column(DateTime)
    duration_s      = Column(Float, default=0)
    attentive_s     = Column(Float, default=0)
    distracted_s    = Column(Float, default=0)
    sleep_s         = Column(Float, default=0)
    phone_s         = Column(Float, default=0)
    sleep_events    = Column(Integer, default=0)
    phone_events    = Column(Integer, default=0)
    distract_events = Column(Integer, default=0)
    attention_pct   = Column(Float, default=0)
    participation   = Column(Float, default=0)
    student         = relationship("Student", back_populates="sessions")
    events          = relationship("Event", back_populates="session")

    __table_args__ = (
        Index("idx_session_date", "date"),
        Index("idx_session_student", "student_id"),
    )


class Event(Base):
    __tablename__ = "events"
    id         = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("sessions.id"))
    student_id = Column(String(64))
    timestamp  = Column(DateTime, default=datetime.datetime.utcnow)
    event_type = Column(String(32))   # SLEEP / PHONE / DISTRACTED / ATTENTIVE
    duration_s = Column(Float, default=0)
    detail     = Column(Text)
    session    = relationship("Session", back_populates="events")

    __table_args__ = (Index("idx_event_student_time", "student_id", "timestamp"),)


class FrameLog(Base):
    """High-frequency per-frame telemetry (optional, can be disabled)."""
    __tablename__ = "frame_logs"
    id         = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer)
    student_id = Column(String(64))
    timestamp  = Column(Float)   # Unix timestamp for speed
    status     = Column(String(20))
    pitch      = Column(Float)
    yaw        = Column(Float)
    ear        = Column(Float)
    phone      = Column(Boolean, default=False)

    __table_args__ = (Index("idx_frame_student", "student_id"),)


# ── Manager ───────────────────────────────────────────────────────────────────

class DBManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init()
        return cls._instance

    def _init(self):
        db_url = f"sqlite:///{DB_PATH}"
        self.engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            echo=False,
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        log.info(f"Database ready: {DB_PATH}")

    @contextmanager
    def session_scope(self):
        sess = self.Session()
        try:
            yield sess
            sess.commit()
        except Exception as e:
            sess.rollback()
            log.error(f"DB error: {e}")
            raise
        finally:
            sess.close()

    # ── Students ──────────────────────────────────────────────────────────────

    def register_student(self, student_id: str, name: str, photo_dir: str = "") -> bool:
        with self.session_scope() as sess:
            existing = sess.get(Student, student_id)
            if existing:
                existing.name = name
                log.info(f"Student updated: {student_id} → {name}")
            else:
                sess.add(Student(id=student_id, name=name, photo_dir=photo_dir))
                log.info(f"Student registered: {student_id} → {name}")
        return True

    def get_all_students(self) -> list:
        with self.session_scope() as sess:
            rows = sess.query(Student).filter_by(active=True).all()
            return [{"id": s.id, "name": s.name, "photo_dir": s.photo_dir} for s in rows]

    # ── Sessions ──────────────────────────────────────────────────────────────

    def open_session(self, student_id: str) -> int:
        today = datetime.date.today().isoformat()
        with self.session_scope() as sess:
            s = Session(
                student_id=student_id,
                date=today,
                start_time=datetime.datetime.utcnow(),
            )
            sess.add(s)
            sess.flush()
            sid = s.id
        return sid

    def close_session(self, session_id: int, state) -> None:
        with self.session_scope() as sess:
            s = sess.get(Session, session_id)
            if not s:
                return
            s.end_time      = datetime.datetime.utcnow()
            s.duration_s    = state.session_duration()
            s.attentive_s   = state.attentive_total_s
            s.distracted_s  = state.distracted_total_s
            s.sleep_s       = state.sleep_total_s
            s.phone_s       = state.phone_total_s
            s.sleep_events  = state.sleep_events
            s.phone_events  = state.phone_events
            s.distract_events = state.distraction_events
            s.attention_pct = state.attention_pct()
            s.participation = state.participation_score()

    # ── Events ────────────────────────────────────────────────────────────────

    def log_event(self, session_id: int, student_id: str,
                  event_type: str, duration_s: float = 0, detail: str = "") -> None:
        with self.session_scope() as sess:
            sess.add(Event(
                session_id=session_id,
                student_id=student_id,
                event_type=event_type,
                duration_s=duration_s,
                detail=detail,
                timestamp=datetime.datetime.utcnow(),
            ))

    # ── Frame telemetry ───────────────────────────────────────────────────────

    def log_frame(self, session_id: int, student_id: str,
                  status: str, pitch: float, yaw: float, ear: float, phone: bool) -> None:
        with self.session_scope() as sess:
            sess.add(FrameLog(
                session_id=session_id,
                student_id=student_id,
                timestamp=time.time(),
                status=status,
                pitch=pitch,
                yaw=yaw,
                ear=ear,
                phone=phone,
            ))

    # ── Reports ───────────────────────────────────────────────────────────────

    def get_sessions_by_date(self, date: str) -> list:
        with self.session_scope() as sess:
            rows = (
                sess.query(Session)
                .filter_by(date=date)
                .all()
            )
            return [
                {
                    "student_id":      r.student_id,
                    "attention_pct":   r.attention_pct,
                    "sleep_events":    r.sleep_events,
                    "phone_events":    r.phone_events,
                    "distract_events": r.distract_events,
                    "participation":   r.participation,
                    "duration_s":      r.duration_s,
                }
                for r in rows
            ]

    def get_student_history(self, student_id: str, days: int = 30) -> list:
        cutoff = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
        with self.session_scope() as sess:
            rows = (
                sess.query(Session)
                .filter(Session.student_id == student_id, Session.date >= cutoff)
                .order_by(Session.date)
                .all()
            )
            return [
                {"date": r.date, "attention_pct": r.attention_pct,
                 "participation": r.participation, "duration_s": r.duration_s}
                for r in rows
            ]
