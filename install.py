"""
install.py — Automatic dependency installer for ClassroomMonitor
Run this FIRST before anything else: python install.py
"""

import subprocess
import sys
import os
import platform

def run(cmd, desc=""):
    print(f"  ⟳  {desc or cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ⚠  Warning: {result.stderr.strip()[:120]}")
    else:
        print(f"  ✓  Done")
    return result.returncode == 0

def pip_install(pkg, desc=None):
    return run(f"{sys.executable} -m pip install {pkg} --quiet", desc or f"Installing {pkg}")

def main():
    print("\n" + "="*60)
    print("  ClassroomMonitor — Auto Installer")
    print("="*60 + "\n")

    system = platform.system()
    python_version = sys.version_info
    print(f"  Python  : {python_version.major}.{python_version.minor}.{python_version.micro}")
    print(f"  OS      : {system}")
    print(f"  Arch    : {platform.machine()}\n")

    if python_version < (3, 8):
        print("  ✗ Python 3.8+ required. Please upgrade Python.")
        sys.exit(1)

    # Upgrade pip first
    print("[ Step 1 ] Upgrading pip...")
    run(f"{sys.executable} -m pip install --upgrade pip --quiet", "Upgrading pip")

    # Core packages
    print("\n[ Step 2 ] Installing core packages...")
    core = [
        ("numpy>=1.24",         "NumPy — array processing"),
        ("opencv-python>=4.8",  "OpenCV — video & image processing"),
        ("Pillow>=10.0",        "Pillow — image utilities"),
        ("scipy>=1.10",         "SciPy — scientific computing"),
    ]
    for pkg, desc in core:
        pip_install(f'"{pkg}"', desc)

    # MediaPipe
    print("\n[ Step 3 ] Installing MediaPipe...")
    pip_install("mediapipe>=0.10", "MediaPipe — face mesh, pose, hands")

    # YOLOv8
    print("\n[ Step 4 ] Installing Ultralytics YOLOv8...")
    pip_install("ultralytics>=8.0", "Ultralytics — YOLOv8 object detection")

    # Face Recognition (cmake needed first on some systems)
    print("\n[ Step 5 ] Installing Face Recognition...")
    pip_install("cmake", "CMake — build dependency for dlib")
    pip_install("dlib", "dlib — face detection backend")
    pip_install("face-recognition>=1.3", "face-recognition — student ID system")

    # Database
    print("\n[ Step 6 ] Installing Database packages...")
    pip_install("sqlalchemy>=2.0", "SQLAlchemy — database ORM")

    # Dashboard — Streamlit
    print("\n[ Step 7 ] Installing Streamlit Dashboard...")
    pip_install("streamlit>=1.28", "Streamlit — web dashboard")
    pip_install("streamlit-autorefresh", "Streamlit autorefresh — live updates")
    pip_install("plotly>=5.15",     "Plotly — interactive charts")
    pip_install("pandas>=2.0",      "Pandas — data analysis")

    # Reporting
    print("\n[ Step 8 ] Installing Report packages...")
    pip_install("reportlab>=4.0",   "ReportLab — PDF report generation")
    pip_install("matplotlib>=3.7",  "Matplotlib — chart generation")
    pip_install("seaborn>=0.12",    "Seaborn — statistical charts")

    # Utilities
    print("\n[ Step 9 ] Installing utilities...")
    pip_install("imutils>=0.5",     "imutils — OpenCV helpers")
    pip_install("tqdm>=4.65",       "tqdm — progress bars")
    pip_install("python-dotenv",    "python-dotenv — env config")
    pip_install("psutil>=5.9",      "psutil — system resource monitoring")
    pip_install("playsound",        "playsound — alert sounds")

    # GPU check
    print("\n[ Step 10 ] Checking GPU support...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓  CUDA GPU detected: {torch.cuda.get_device_name(0)}")
        else:
            print("  ℹ  No CUDA GPU — CPU mode will be used (still works fine)")
    except ImportError:
        pip_install("torch torchvision --index-url https://download.pytorch.org/whl/cpu",
                    "PyTorch (CPU) — optional GPU acceleration")

    # Download YOLO model
    print("\n[ Step 11 ] Pre-downloading YOLOv8 nano model...")
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        print("  ✓  YOLOv8n model ready")
    except Exception as e:
        print(f"  ⚠  YOLO model will be downloaded on first run: {e}")

    # Create required folders
    print("\n[ Step 12 ] Creating project folders...")
    folders = [
        "data/students", "data/sessions", "data/exports",
        "logs", "models"
    ]
    for f in folders:
        os.makedirs(f, exist_ok=True)
        print(f"  ✓  {f}/")

    # Final summary
    print("\n" + "="*60)
    print("  ✅  Installation Complete!")
    print("="*60)
    print("""
  HOW TO RUN:
  ───────────
  1. Register students first:
     python main.py --register

  2. Start monitoring (webcam):
     python main.py --monitor

  3. Open live dashboard:
     streamlit run dashboard/streamlit_app.py

  4. Generate reports:
     python main.py --report

  ℹ  For RTSP camera: edit config.py → CAMERA.source = "rtsp://..."
""")

if __name__ == "__main__":
    main()
