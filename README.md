# Classroom Attention Monitor

**A multi-signal computer-vision system that detects sleep, phone use, and distraction in a classroom in real time, with a live teacher dashboard and per-student reports.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-detection-00FFFF)
![MediaPipe](https://img.shields.io/badge/MediaPipe-pose%2Feye-00897B)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

[English](README.md) | [O'zbek](README.uz.md)

## Description

A single camera feed is fused across three independent signal sources — object detection, head pose, and eye state — into a per-student attention status, logged to a relational database and surfaced on a live dashboard.

## Demo

![Demo](docs/gifs/demo.gif)

Captured against the real running Streamlit dashboard (`streamlit run dashboard/streamlit_app.py`), reading the project's existing local `data/classroom_monitor.db` and `data/sessions/live_state.json`. **The camera/detection screens (live bounding boxes, sleep/phone-use events firing) could not be captured** — this pass had no physical webcam available, and the local database had no historical detection events logged (0 rows), only a synthetic in-memory "unknown" session used during earlier manual testing. No video: no screen-recording tooling available either.

## Screenshots

| Feature | Preview |
|---|---|
| Live Monitor dashboard | ![Live Monitor](docs/screenshots/01-dashboard.png) |
| Analytics (honest empty state — no logged events) | ![Analytics](docs/screenshots/02-analytics.png) |
| Report Generator | ![Reports](docs/screenshots/03-reports.png) |
| Student registration | ![Students](docs/screenshots/04-students.png) |

## Features — implemented

- YOLOv8-based phone detection and tracking
- MediaPipe head-pose estimation (pitch/yaw/roll)
- Eye-aspect-ratio (EAR) based sleep detection
- Multi-signal fusion into a single `AttentionStatus` per student (`detection/attention_analyzer.py`)
- Face-based student enrollment and real-time identification
- SQLAlchemy-backed relational schema: students, sessions, events
- Live Streamlit dashboard (4 pages)
- CSV/PDF report export with Matplotlib charts

## Features — stubbed, not yet implemented

`detection/future_modules.py` contains scaffolding, not working code, for: emotion detection, hand-raise detection, cheating detection, and QR-code attendance. These are listed openly here rather than presented as working features.

## Architecture

See [docs/architecture/system-architecture.svg](docs/architecture/system-architecture.svg).

```
Camera
    ↓
YOLOv8 (phone detection)      MediaPipe (head pose / eye state)
    ↓                              ↓
              Attention Analyzer (signal fusion)
                       ↓
                   Events
                       ↓
                  Database (SQLAlchemy)
                    ↙        ↘
              Dashboard    PDF Report
```

## Tech Stack

| Layer | Technology |
|---|---|
| Object detection | Ultralytics YOLOv8 |
| Pose / eye analysis | MediaPipe |
| Face recognition | `recognition/face_recognizer.py` |
| Database | SQLAlchemy (SQLite) |
| Dashboard | Streamlit |
| Reports | Matplotlib, CSV, PDF export |

## Database

`database/db_manager.py` — students, sessions, and events tables via SQLAlchemy ORM. The shipped `data/classroom_monitor.db` in this repository is empty except for one test run under a placeholder "Unknown" student id; no real student data is included.

## Testing

No automated tests currently exist for this project.

## Security & Privacy

- No real student face photos, session recordings, or database contents are included in this repository — `data/students/`, `data/sessions/`, and `data/exports/` are git-ignored (only `.gitkeep` placeholders are tracked).
- Model weights (`*.pt`) are git-ignored; `ultralytics` downloads them automatically on first run.

## Installation

```bash
git clone <this-repository>
cd classroom_monitor
python install.py   # installs dependencies and prompts for camera setup
python main.py
```

## Project Structure

```
classroom_monitor/
├── core/            # monitor_engine, student_state, alert_manager
├── detection/        # head_pose, eye_detector, phone_detector, attention_analyzer, future_modules (stubs)
├── recognition/       # face_recognizer
├── database/          # SQLAlchemy ORM
├── dashboard/          # Streamlit app
├── reports/            # CSV/PDF/chart generation
├── data/                # students/ sessions/ exports/ — git-ignored
├── config.py  install.py  main.py
└── requirements.txt
```

## Roadmap

- [ ] Implement the currently-stubbed modules (emotion, hand-raise, cheating, QR attendance)
- [ ] Add automated tests
- [ ] Capture real screenshots/GIF against a demo session with consented, non-identifying footage

## License

MIT — see [LICENSE](LICENSE).
