# Classroom Attention Monitor

**Sinfxonada uyqu, telefondan foydalanish va e'tiborsizlikni real vaqtda aniqlaydigan ko'p signalli computer-vision tizimi, jonli o'qituvchi paneli va har bir talaba bo'yicha hisobotlar bilan.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-detection-00FFFF)
![MediaPipe](https://img.shields.io/badge/MediaPipe-pose%2Feye-00897B)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Litsenziya](https://img.shields.io/badge/litsenziya-MIT-blue)

[English](README.md) | [O'zbek](README.uz.md)

## Tavsif

Bitta kamera oqimi uchta mustaqil signal manbasi — obyekt aniqlash, bosh burchagi va ko'z holati — orqali birlashtirilib, har bir talaba uchun e'tibor holatiga aylantiriladi, relyatsion bazaga yoziladi va jonli panelda ko'rsatiladi.

## Demo

![Demo](docs/gifs/demo.gif)

Real ishlab turgan Streamlit panelidan (`streamlit run dashboard/streamlit_app.py`) yozib olingan, loyihaning mavjud lokal `data/classroom_monitor.db` va `data/sessions/live_state.json` fayllaridan foydalanib. **Kamera/aniqlash ekranlari (jonli bounding box'lar, uyqu/telefon hodisalari) yozib olinmadi** — bu safar fizik veb-kamera mavjud emas edi, va lokal bazada hech qanday aniqlash hodisasi qayd etilmagan (0 qator), faqat oldingi qo'lda test qilishdan qolgan sinxron "unknown" sessiya bor edi. Video yo'q: skrin-yozish vositasi ham mavjud emas.

## Skrinshotlar

| Xususiyat | Ko'rinish |
|---|---|
| Live Monitor paneli | ![Live Monitor](docs/screenshots/01-dashboard.png) |
| Analitika (halol bo'sh holat — qayd etilgan hodisa yo'q) | ![Analitika](docs/screenshots/02-analytics.png) |
| Hisobot generatori | ![Hisobotlar](docs/screenshots/03-reports.png) |
| Talaba ro'yxatga olish | ![Talabalar](docs/screenshots/04-students.png) |

## Xususiyatlar — amalga oshirilgan

- YOLOv8 asosida telefon aniqlash va kuzatish
- MediaPipe bosh burchagi (pitch/yaw/roll) aniqlash
- Ko'z-nisbat (EAR) asosida uyqu aniqlash
- Ko'p signalni bitta `AttentionStatus`ga birlashtirish (`detection/attention_analyzer.py`)
- Yuz orqali talabani ro'yxatga olish va real vaqtda aniqlash
- SQLAlchemy asosidagi relyatsion sxema: talabalar, sessiyalar, hodisalar
- Jonli Streamlit paneli (4 sahifa)
- Matplotlib grafiklari bilan CSV/PDF hisobot eksporti

## Xususiyatlar — hali amalga oshirilmagan (stub)

`detection/future_modules.py` faylida hissiyot aniqlash, qo'l ko'tarishni aniqlash, ko'chirishni aniqlash va QR-kod orqali davomat uchun faqat asos (ishlaydigan kod emas) mavjud. Bular ishlaydigan xususiyat sifatida emas, ochiqchasiga shu yerda qayd etilmoqda.

## Arxitektura

[docs/architecture/system-architecture.svg](docs/architecture/system-architecture.svg) ga qarang.

```
Kamera
    ↓
YOLOv8 (telefon aniqlash)      MediaPipe (bosh burchagi / ko'z holati)
    ↓                              ↓
              Attention Analyzer (signallarni birlashtirish)
                       ↓
                   Hodisalar
                       ↓
                  Baza (SQLAlchemy)
                    ↙        ↘
              Dashboard    PDF Hisobot
```

## Texnologiyalar

| Qatlam | Texnologiya |
|---|---|
| Obyekt aniqlash | Ultralytics YOLOv8 |
| Poza/ko'z tahlili | MediaPipe |
| Yuzni tanish | `recognition/face_recognizer.py` |
| Baza | SQLAlchemy (SQLite) |
| Panel | Streamlit |
| Hisobotlar | Matplotlib, CSV, PDF eksport |

## Xavfsizlik va maxfiylik

- Bu repo'da real talaba fotosuratlari, sessiya yozuvlari yoki baza tarkibi yo'q — `data/students/`, `data/sessions/`, `data/exports/` git tomonidan e'tiborga olinmaydi (faqat `.gitkeep` belgilari kuzatiladi).
- Model og'irliklari (`*.pt`) git'da yo'q; `ultralytics` birinchi ishga tushirishda ularni avtomatik yuklab oladi.

## O'rnatish

```bash
git clone <this-repository>
cd classroom_monitor
python install.py   # bog'liqliklarni o'rnatadi, kamera sozlamalarini so'raydi
python main.py
```

## Loyiha strukturasi

```
classroom_monitor/
├── core/            # monitor_engine, student_state, alert_manager
├── detection/        # head_pose, eye_detector, phone_detector, attention_analyzer, future_modules (stub)
├── recognition/       # face_recognizer
├── database/          # SQLAlchemy ORM
├── dashboard/          # Streamlit ilova
├── reports/            # CSV/PDF/grafik generatsiyasi
├── data/                # students/ sessions/ exports/ — git'da yo'q
├── config.py  install.py  main.py
└── requirements.txt
```

## Roadmap

- [ ] Hozircha stub bo'lgan modullarni amalga oshirish (hissiyot, qo'l ko'tarish, ko'chirish, QR davomat)
- [ ] Avtomatlashtirilgan testlar qo'shish
- [ ] Roziligi olingan, shaxsni aniqlamaydigan demo material bilan real skrinshot/GIF yozib olish

## Litsenziya

MIT — qarang [LICENSE](LICENSE).
