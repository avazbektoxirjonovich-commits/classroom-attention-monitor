"""
people_counter.py — Real-time classroom people counter
YOLOv8 (yolov8n.pt) orqali kadrda nechta odam borligini sanaydi.

Ishga tushirish:
    python people_counter.py                  # webcam (standart)
    python people_counter.py --source 1       # 2-kamera
    python people_counter.py --source video.mp4
    python people_counter.py --source rtsp://192.168.1.100/stream
"""

import sys
import cv2
import time
import argparse
from pathlib import Path

# classroom_monitor modullarini import qilish uchun path
sys.path.insert(0, str(Path(__file__).parent))


# ── Sozlamalar ────────────────────────────────────────────────────────────────
CONFIDENCE   = 0.40      # aniqlik chegarasi (0-1)
PERSON_CLASS = 0         # COCO: 0 = person
COLORS = {
    "box":    (50,  205, 50),   # yashil boks
    "label":  (255, 255, 255),  # oq yozuv
    "panel":  (20,   20, 20),   # qora panel
    "accent": (0,   200, 100),  # yashil aksent
    "red":    (30,   30, 200),  # ko'p odam (>20)
}


def draw_panel(frame, count: int, max_count: int, fps: int):
    """Ekranning yuqorisiga statistika paneli chizadi."""
    h, w = frame.shape[:2]
    panel_h = 85

    # Yarim shaffof qora panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), COLORS["panel"], -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Asosiy son — katta va ko'zga tashlanadigan
    num_color = COLORS["red"] if count > 20 else COLORS["accent"]
    num_text = str(count)
    (nw, _), _ = cv2.getTextSize(num_text, cv2.FONT_HERSHEY_SIMPLEX, 2.6, 4)
    cv2.putText(frame, num_text, (28, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 2.6, num_color, 4, cv2.LINE_AA)

    # Yonidagi yozuvlar
    x_lbl = 28 + nw + 16
    cv2.putText(frame, "ODAMLAR SONI", (x_lbl, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Maks: {max_count}   FPS: {fps}", (x_lbl, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 1, cv2.LINE_AA)

    # Pastki aksent chizig'i
    line_color = COLORS["red"] if count > 20 else COLORS["accent"]
    cv2.rectangle(frame, (0, panel_h - 3), (w, panel_h), line_color, -1)

    # O'ng tomonda vaqt
    ts = time.strftime("%H:%M:%S")
    (tw, _), _ = cv2.getTextSize(ts, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(frame, ts, (w - tw - 16, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)

    # Qo'llanma (pastki chap)
    cv2.putText(frame, "Q-chiqish  |  S-snapshot  |  B-boks on/off",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, (100, 100, 100), 1, cv2.LINE_AA)


def draw_boxes(frame, people: list[tuple], show_boxes: bool):
    """Har bir aniq­langan odamni belgilaydi."""
    if not show_boxes:
        return
    for i, (x1, y1, x2, y2, conf) in enumerate(people, 1):
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS["box"], 2)

        label = f"#{i}  {conf:.0%}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        lx, ly = x1, max(y1 - 2, lh + 4)
        cv2.rectangle(frame, (lx, ly - lh - 4), (lx + lw + 6, ly), COLORS["box"], -1)
        cv2.putText(frame, label, (lx + 3, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLORS["label"], 1, cv2.LINE_AA)


def run(source=0, confidence=CONFIDENCE):
    """Asosiy tsikl."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics o'rnatilmagan. Quyidagini bajaring:")
        print("       pip install ultralytics")
        return

    # Model yuklash — yolov8n.pt allaqachon bor
    model_path = Path(__file__).parent / "yolov8n.pt"
    if not model_path.exists():
        print("yolov8n.pt topilmadi, internet orqali yuklanmoqda…")
        model_path = "yolov8n.pt"

    print(f"\nYOLOv8 yuklanmoqda: {model_path}")
    model = YOLO(str(model_path))
    print("Model tayyor.")

    # Kamera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Kamera/video ochilmadi: {source}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"\nOdamlar sanagichi ishlamoqda — manba: {source}")
    print("Q = chiqish  |  S = snapshot  |  B = boks on/off\n")

    fps_counter = 0
    fps_start   = time.time()
    fps         = 0
    max_count   = 0
    show_boxes  = True

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # FPS hisoblash
        fps_counter += 1
        elapsed = time.time() - fps_start
        if elapsed >= 1.0:
            fps         = fps_counter
            fps_counter = 0
            fps_start   = time.time()

        # YOLOv8 — faqat odam classi
        results = model(frame, verbose=False, conf=confidence, classes=[PERSON_CLASS])

        people = []
        for r in results:
            for box in r.boxes:
                if int(box.cls[0]) == PERSON_CLASS:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf_val = float(box.conf[0])
                    people.append((x1, y1, x2, y2, conf_val))

        count     = len(people)
        max_count = max(max_count, count)

        # Chizish
        draw_boxes(frame, people, show_boxes)
        draw_panel(frame, count, max_count, fps)

        cv2.imshow("Odamlar sanagichi — Dars zali", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            ts    = time.strftime("%Y%m%d_%H%M%S")
            fname = f"snapshot_{ts}_n{count}.jpg"
            cv2.imwrite(fname, frame)
            print(f"  Snapshot saqlandi: {fname}  (son: {count})")
        elif key == ord('b'):
            show_boxes = not show_boxes
            print(f"  Bokslar: {'yoqildi' if show_boxes else "o'chirildi"}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n  Sessiya tugadi.")
    print(f"  Maksimal odamlar soni: {max_count}")


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dars zalida odamlar sonini sanaydi (YOLOv8)"
    )
    parser.add_argument(
        "--source", default=0,
        help="Kamera indeksi (0,1...) yoki video/RTSP URL (standart: 0)"
    )
    parser.add_argument(
        "--conf", type=float, default=CONFIDENCE,
        help=f"Aniqlik chegarasi 0-1 (standart: {CONFIDENCE})"
    )
    parser.add_argument(
        "--no-boxes", action="store_true",
        help="Boks va raqamlarni ko'rsatmaslik"
    )
    args = parser.parse_args()

    # source: raqam bo'lsa int ga aylantir
    source = args.source
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    run(source=source, confidence=args.conf)