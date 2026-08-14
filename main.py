"""
main.py — ClassroomMonitor CLI entry point

Usage:
  python main.py --monitor          Start real-time monitoring
  python main.py --register         Register a new studentpython -c "print('HELLO WORKING')"
  python main.py --report           Generate today's report
  python main.py --demo             Run with simulated data (no camera needed)
"""

import argparse
import sys
import time
import json
import datetime
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def run_monitor():
    """Launch real-time monitoring with OpenCV window."""
    import cv2
    from core.monitor_engine import MonitorEngine

    engine = MonitorEngine()
    thread = engine.start()

    STATE_FILE = Path("data/sessions/live_state.json")
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("\n🎓 ClassroomMonitor — Live Mode")
    print("   Q = quit   |   S = snapshot   |   R = register student")
    print("   Dashboard: streamlit run dashboard/streamlit_app.py\n")

    try:
        while True:
            frame = engine.get_frame()

            if frame is not None:
                cv2.imshow("ClassroomMonitor — Teacher View", frame)

            # Write live state for dashboard
            snapshot = engine.get_states_snapshot()
            try:
                STATE_FILE.write_text(json.dumps(snapshot, indent=2))
            except Exception:
                pass

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                if frame is not None:
                    cv2.imwrite(f"data/sessions/snapshot_{ts}.jpg", frame)
                    print(f"  📸 Snapshot saved: snapshot_{ts}.jpg")
            elif key == ord('r'):
                run_register()
                engine.recognizer._load_encodings()

    except KeyboardInterrupt:
        print("\n  Stopping…")
    finally:
        engine.stop()
        cv2.destroyAllWindows()
        print("  ✓ Session saved to database.")


def run_register():
    """Interactive student registration."""
    from database.db_manager import DBManager
    from recognition.face_recognizer import FaceRecognizer

    db   = DBManager()
    rec  = FaceRecognizer()

    print("\n── Register Student ───────────────────────────────────────")
    student_id = input("  Student ID  : ").strip()
    name       = input("  Full Name   : ").strip()
    if not student_id or not name:
        print("  ✗ ID and name required.")
        return

    method = input("  Source [1=Webcam  2=Photos]: ").strip()

    count = 0
    if method == "2":
        photo_dir = input("  Photo folder path: ").strip()
        count = rec.register_from_photos(student_id, name, photo_dir)
    else:
        n = input("  Samples to capture [10]: ").strip()
        n = int(n) if n.isdigit() else 10
        count = rec.register_from_webcam(student_id, name, n)

    if count > 0:
        db.register_student(student_id, name,
                            str(Path("data/students") / student_id))
        print(f"  ✓ Registered {name} with {count} face sample(s).\n")
    else:
        print("  ✗ No faces captured. Try again.\n")


def run_report(date: str = None):
    """Generate CSV, charts and PDF for given date."""
    from reports.report_generator import ReportGenerator

    rgen = ReportGenerator()
    date = date or datetime.date.today().isoformat()

    print(f"\n── Generating reports for {date} ──")

    csv_path = rgen.export_csv(date)
    print(f"  ✓ CSV  : {csv_path}")

    charts = rgen.generate_charts(date)
    for c in charts:
        print(f"  ✓ Chart: {c}")

    pdf_path = rgen.export_pdf(date)
    if pdf_path:
        print(f"  ✓ PDF  : {pdf_path}")
    print()


def run_demo():
    """Simulate data without camera — useful for testing dashboard."""
    import random
    from database.db_manager import DBManager
    from core.student_state import StudentState, AttentionStatus

    db = DBManager()
    STATE_FILE = Path("data/sessions/live_state.json")

    students = [
        ("S001", "Alibek Yusupov"),
        ("S002", "Nodira Karimova"),
        ("S003", "Jasur Toshmatov"),
        ("S004", "Malika Rahimova"),
        ("S005", "Otabek Mirzayev"),
    ]

    # Register demo students
    for sid, name in students:
        db.register_student(sid, name)

    print("\n🎓 ClassroomMonitor — Demo Mode (no camera)")
    print("   Dashboard: streamlit run dashboard/streamlit_app.py")
    print("   Press Ctrl+C to stop\n")

    states = {}
    for sid, name in students:
        s = StudentState(student_id=sid, name=name)
        import time as t
        s.session_start = t.time() - random.randint(300, 1200)
        s.attentive_total_s = random.randint(100, 900)
        s.distracted_total_s = random.randint(50, 300)
        s.sleep_events = random.randint(0, 3)
        s.phone_events = random.randint(0, 2)
        s.distraction_events = random.randint(1, 10)
        states[sid] = s

    try:
        while True:
            # Randomly update status
            for sid, state in states.items():
                r = random.random()
                if r < 0.60:
                    state.status = AttentionStatus.ATTENTIVE
                    state.attentive_total_s += 3
                elif r < 0.80:
                    state.status = AttentionStatus.DISTRACTED
                    state.distracted_total_s += 3
                elif r < 0.92:
                    state.status = AttentionStatus.PHONE_USE
                    state.phone_events += random.choice([0, 0, 0, 1])
                else:
                    state.status = AttentionStatus.SLEEPING
                    state.sleep_events += random.choice([0, 0, 0, 1])

            # Write live state
            snapshot = {sid: s.summary_dict() for sid, s in states.items()}
            STATE_FILE.write_text(json.dumps(snapshot, indent=2))
            time.sleep(3)

    except KeyboardInterrupt:
        print("\n  Demo stopped.")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="ClassroomMonitor — AI Attention Monitoring System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --monitor          Real-time webcam monitoring
  python main.py --register         Register a student
  python main.py --report           Generate today's report
  python main.py --report 2025-01-15  Report for specific date
  python main.py --demo             Demo mode (no camera)
        """
    )
    parser.add_argument("--monitor",  action="store_true", help="Start monitoring")
    parser.add_argument("--register", action="store_true", help="Register a student")
    parser.add_argument("--report",   nargs="?", const="today", metavar="DATE",
                        help="Generate report (YYYY-MM-DD or omit for today)")
    parser.add_argument("--demo",     action="store_true", help="Demo mode")

    args = parser.parse_args()

    if args.monitor:
        run_monitor()
    elif args.register:
        run_register()
    elif args.report is not None:
        date = None if args.report == "today" else args.report
        run_report(date)
    elif args.demo:
        run_demo()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
