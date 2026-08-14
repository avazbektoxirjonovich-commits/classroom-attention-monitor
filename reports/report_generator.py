"""
reports/report_generator.py — Daily CSV, PDF and chart reports
"""

import csv
import datetime
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from config import EXPORTS_DIR
from database.db_manager import DBManager
from utils.logger import get_logger

log = get_logger("report_generator")


class ReportGenerator:
    def __init__(self):
        self.db = DBManager()

    # ── CSV ───────────────────────────────────────────────────────────────────

    def export_csv(self, date: str = None) -> Path:
        date = date or datetime.date.today().isoformat()
        sessions = self.db.get_sessions_by_date(date)

        out = EXPORTS_DIR / f"report_{date}.csv"
        fieldnames = [
            "student_id", "attention_pct", "sleep_events", "phone_events",
            "distract_events", "participation", "duration_s",
        ]
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sessions)

        log.info(f"CSV report saved: {out}")
        return out

    # ── Charts ────────────────────────────────────────────────────────────────

    def generate_charts(self, date: str = None) -> list[Path]:
        date = date or datetime.date.today().isoformat()
        sessions = self.db.get_sessions_by_date(date)
        if not sessions:
            log.warning("No data for charts")
            return []

        paths = []
        paths.append(self._attention_bar(sessions, date))
        paths.append(self._distraction_pie(sessions, date))
        paths.append(self._participation_ranking(sessions, date))
        return [p for p in paths if p]

    def _attention_bar(self, sessions: list, date: str) -> Path:
        ids  = [s["student_id"] for s in sessions]
        atts = [s["attention_pct"] for s in sessions]
        colors = ["#32C832" if a >= 70 else "#FFB400" if a >= 40 else "#DC143C"
                  for a in atts]

        fig, ax = plt.subplots(figsize=(max(8, len(ids)*0.8), 5))
        bars = ax.bar(ids, atts, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_title(f"Attention % per Student — {date}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Student ID")
        ax.set_ylabel("Attention %")
        ax.set_ylim(0, 105)
        ax.axhline(70, color="#32C832", linestyle="--", alpha=0.4, label="Good (70%)")
        ax.axhline(40, color="#FFB400", linestyle="--", alpha=0.4, label="Fair (40%)")

        for bar, val in zip(bars, atts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{val:.0f}%", ha="center", va="bottom", fontsize=9)

        ax.legend()
        fig.tight_layout()
        path = EXPORTS_DIR / f"attention_bar_{date}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def _distraction_pie(self, sessions: list, date: str) -> Path:
        total_dur   = sum(s["duration_s"] for s in sessions) or 1
        total_sleep = sum(s.get("sleep_events", 0) for s in sessions)
        total_phone = sum(s.get("phone_events", 0) for s in sessions)
        total_dist  = sum(s.get("distract_events", 0) for s in sessions)

        labels = ["Attentive", "Distracted", "Sleeping", "Phone Use"]
        att_s  = sum(s["attention_pct"] * s["duration_s"] / 100 for s in sessions)
        sizes  = [att_s, total_dist * 30, total_sleep * 60, total_phone * 20]
        total_pie = sum(sizes) or 1
        sizes = [max(0, s) / total_pie * 100 for s in sizes]

        colors = ["#32C832", "#FFB400", "#DC143C", "#8B0000"]

        fig, ax = plt.subplots(figsize=(6, 6))
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors,
            autopct="%1.1f%%", startangle=140,
            wedgeprops=dict(edgecolor="white", linewidth=1.5)
        )
        ax.set_title(f"Classroom Focus Distribution — {date}", fontweight="bold")
        fig.tight_layout()
        path = EXPORTS_DIR / f"focus_pie_{date}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def _participation_ranking(self, sessions: list, date: str) -> Path:
        sorted_s = sorted(sessions, key=lambda x: x["participation"], reverse=True)
        ids    = [s["student_id"] for s in sorted_s]
        scores = [s["participation"] for s in sorted_s]

        fig, ax = plt.subplots(figsize=(max(8, len(ids)*0.8), 5))
        palette = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(ids)))
        bars = ax.barh(ids, scores, color=palette[::-1])
        ax.set_title(f"Participation Score Ranking — {date}", fontweight="bold")
        ax.set_xlabel("Score (0–100)")
        ax.set_xlim(0, 105)
        for bar, val in zip(bars, scores):
            ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}", va="center", fontsize=9)
        fig.tight_layout()
        path = EXPORTS_DIR / f"participation_rank_{date}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    # ── PDF ───────────────────────────────────────────────────────────────────

    def export_pdf(self, date: str = None) -> Path:
        date = date or datetime.date.today().isoformat()
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib import colors as rl_colors
            from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                            Paragraph, Spacer, Image as RLImage)
            from reportlab.lib.styles import getSampleStyleSheet
        except ImportError:
            log.error("reportlab not installed — PDF skipped")
            return None

        sessions = self.db.get_sessions_by_date(date)
        charts   = self.generate_charts(date)

        out = EXPORTS_DIR / f"report_{date}.pdf"
        doc = SimpleDocTemplate(str(out), pagesize=A4)
        styles = getSampleStyleSheet()
        story  = []

        # Title
        story.append(Paragraph(f"Classroom Attention Report — {date}",
                                styles["Title"]))
        story.append(Spacer(1, 20))

        # Table
        data = [["Student", "Attention %", "Sleep", "Phone", "Distract", "Score"]]
        for s in sessions:
            data.append([
                s["student_id"],
                f"{s['attention_pct']:.1f}%",
                s["sleep_events"],
                s["phone_events"],
                s["distract_events"],
                f"{s['participation']:.1f}",
            ])

        tbl = Table(data, colWidths=[100, 80, 60, 60, 70, 60])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#2C3E50")),
            ("TEXTCOLOR",  (0, 0), (-1, 0), rl_colors.white),
            ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",   (0, 0), (-1, -1), 9),
            ("GRID",       (0, 0), (-1, -1), 0.5, rl_colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [rl_colors.HexColor("#F8F9FA"), rl_colors.white]),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 20))

        # Charts
        for chart_path in charts:
            if chart_path and chart_path.exists():
                story.append(RLImage(str(chart_path), width=450, height=270))
                story.append(Spacer(1, 12))

        doc.build(story)
        log.info(f"PDF report saved: {out}")
        return out
