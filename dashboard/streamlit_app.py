"""
dashboard/streamlit_app.py — Live Teacher Dashboard
Run: streamlit run dashboard/streamlit_app.py
"""

import sys
import time
import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from database.db_manager import DBManager
from reports.report_generator import ReportGenerator

st.set_page_config(
    page_title="ClassroomMonitor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

.metric-card {
    background: #1E1E2E;
    border-radius: 12px;
    padding: 16px 20px;
    border-left: 4px solid;
    margin-bottom: 8px;
}
.card-green  { border-color: #32C832; }
.card-yellow { border-color: #FFB400; }
.card-red    { border-color: #DC143C; }
.card-blue   { border-color: #4488FF; }

.status-attentive  { color: #32C832; font-weight: 700; }
.status-distracted { color: #FFB400; font-weight: 700; }
.status-sleeping   { color: #DC143C; font-weight: 700; }
.status-phone      { color: #DC143C; font-weight: 700; }
.status-unknown    { color: #888888; font-weight: 700; }

.student-card {
    background: #1a1a2e;
    border-radius: 10px;
    padding: 14px;
    margin: 6px 0;
    border: 1px solid #333;
}
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────

STATUS_EMOJI = {
    "ATTENTIVE":  "🟢",
    "DISTRACTED": "🟡",
    "SLEEPING":   "🔴",
    "PHONE_USE":  "🔴",
    "UNKNOWN":    "⚪",
}

@st.cache_resource
def get_db():
    return DBManager()

def status_color(s: str) -> str:
    return {"ATTENTIVE": "#32C832", "DISTRACTED": "#FFB400",
            "SLEEPING": "#DC143C", "PHONE_USE": "#DC143C"}.get(s, "#888")

# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🎓 ClassroomMonitor")
    st.markdown("---")
    page = st.radio("Navigate", ["📡 Live Monitor", "📊 Analytics", "📋 Reports", "👥 Students"])
    st.markdown("---")
    auto_refresh = st.toggle("Auto-refresh (3s)", value=True)
    if auto_refresh:
        try:
            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=3000, key="autorefresh")
        except ImportError:
            st.info("Install streamlit-autorefresh for live updates")
    st.markdown("---")
    selected_date = st.date_input("Report Date", datetime.date.today())

db = get_db()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LIVE MONITOR
# ══════════════════════════════════════════════════════════════════════════════
if page == "📡 Live Monitor":
    st.title("📡 Live Classroom Monitor")
    st.caption(f"Last updated: {datetime.datetime.now().strftime('%H:%M:%S')}")

    # Try to read live data from shared state file
    state_file = Path(__file__).parent.parent / "data" / "sessions" / "live_state.json"
    live_data = {}
    if state_file.exists():
        import json
        try:
            with open(state_file) as f:
                live_data = json.load(f)
        except Exception:
            pass

    if not live_data:
        st.info("⏳ No live data yet. Start the monitor with `python main.py --monitor`")
        st.markdown("#### How to start monitoring:")
        st.code("python main.py --monitor", language="bash")
        st.stop()

    students = list(live_data.values())
    total    = len(students)
    att_n    = sum(1 for s in students if s["status"] == "ATTENTIVE")
    dist_n   = sum(1 for s in students if s["status"] == "DISTRACTED")
    alert_n  = sum(1 for s in students if s["status"] in ("SLEEPING","PHONE_USE"))
    focus_pct = (att_n / total * 100) if total else 0

    # ── KPI row ───────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("👥 Students", total)
    c2.metric("🟢 Attentive", att_n)
    c3.metric("🟡 Distracted", dist_n)
    c4.metric("🔴 Alerts", alert_n)
    c5.metric("📈 Class Focus", f"{focus_pct:.0f}%")

    st.markdown("---")

    # ── Focus gauge ───────────────────────────────────────────────────────────
    gauge_col, cards_col = st.columns([1, 2])
    with gauge_col:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=focus_pct,
            title={"text": "Class Focus Level", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#32C832" if focus_pct >= 70 else
                                 "#FFB400" if focus_pct >= 40 else "#DC143C"},
                "steps": [
                    {"range": [0,  40], "color": "#2d1b1b"},
                    {"range": [40, 70], "color": "#2d2a1b"},
                    {"range": [70,100], "color": "#1b2d1b"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "value": 70},
            },
            number={"suffix": "%"},
        ))
        fig_gauge.update_layout(height=260, paper_bgcolor="rgba(0,0,0,0)",
                                 font_color="white")
        st.plotly_chart(fig_gauge, use_container_width=True)

    with cards_col:
        st.markdown("#### Student Status")
        for s in sorted(students, key=lambda x: x.get("attention_pct", 0), reverse=True):
            emoji = STATUS_EMOJI.get(s["status"], "⚪")
            color = status_color(s["status"])
            st.markdown(f"""
            <div class="student-card">
                <b style="color:{color}">{emoji} {s['name']}</b>
                &nbsp;|&nbsp; <span style="color:{color}">{s['status']}</span>
                &nbsp;|&nbsp; Attention: <b>{s.get('attention_pct', 0):.0f}%</b>
                &nbsp;|&nbsp; 💤 Sleep: {s.get('sleep_events',0)}
                &nbsp;|&nbsp; 📱 Phone: {s.get('phone_events',0)}
                &nbsp;|&nbsp; Score: <b>{s.get('participation_score',0):.0f}</b>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analytics":
    st.title("📊 Analytics")
    date_str = selected_date.isoformat()
    sessions = db.get_sessions_by_date(date_str)

    if not sessions:
        st.warning(f"No data for {date_str}")
        st.stop()

    df = pd.DataFrame(sessions)

    # Attention bar
    fig_att = px.bar(
        df, x="student_id", y="attention_pct",
        color="attention_pct",
        color_continuous_scale=["#DC143C", "#FFB400", "#32C832"],
        range_color=[0, 100],
        title=f"Attention % — {date_str}",
        labels={"attention_pct": "Attention %", "student_id": "Student"},
        template="plotly_dark",
    )
    fig_att.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig_att, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig_ev = px.bar(
            df, x="student_id",
            y=["sleep_events", "phone_events", "distract_events"],
            barmode="group",
            title="Event Counts per Student",
            labels={"value": "Count", "variable": "Event Type"},
            color_discrete_map={
                "sleep_events":   "#DC143C",
                "phone_events":   "#8B0000",
                "distract_events":"#FFB400",
            },
            template="plotly_dark",
        )
        st.plotly_chart(fig_ev, use_container_width=True)

    with col2:
        fig_score = px.bar(
            df.sort_values("participation", ascending=True),
            x="participation", y="student_id",
            orientation="h",
            title="Participation Score Ranking",
            color="participation",
            color_continuous_scale=["#DC143C","#FFB400","#32C832"],
            range_color=[0,100],
            template="plotly_dark",
        )
        fig_score.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_score, use_container_width=True)

    st.markdown("#### Raw Data")
    st.dataframe(df.style.background_gradient(subset=["attention_pct"],
                                               cmap="RdYlGn"), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: REPORTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Reports":
    st.title("📋 Report Generator")
    date_str = selected_date.isoformat()
    rgen = ReportGenerator()

    col1, col2, col3 = st.columns(3)
    if col1.button("📊 Generate Charts"):
        with st.spinner("Generating charts…"):
            paths = rgen.generate_charts(date_str)
        for p in paths:
            if p and p.exists():
                st.image(str(p))
        st.success(f"{len(paths)} charts saved to exports/")

    if col2.button("📄 Export CSV"):
        with st.spinner("Exporting CSV…"):
            p = rgen.export_csv(date_str)
        if p:
            st.download_button("Download CSV", p.read_bytes(),
                               file_name=p.name, mime="text/csv")

    if col3.button("📑 Export PDF"):
        with st.spinner("Generating PDF…"):
            p = rgen.export_pdf(date_str)
        if p and p.exists():
            st.download_button("Download PDF", p.read_bytes(),
                               file_name=p.name, mime="application/pdf")
        else:
            st.warning("PDF generation failed. Install: pip install reportlab")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: STUDENTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👥 Students":
    st.title("👥 Student Management")
    students = db.get_all_students()

    if students:
        df_s = pd.DataFrame(students)
        st.dataframe(df_s, use_container_width=True)
    else:
        st.info("No students registered yet.")

    st.markdown("---")
    st.markdown("#### Register New Student")
    with st.form("register_form"):
        s_id   = st.text_input("Student ID (unique)", placeholder="S001")
        s_name = st.text_input("Full Name", placeholder="Alibek Yusupov")
        s_dir  = st.text_input("Photo Folder (optional)", placeholder="data/students/S001")
        submitted = st.form_submit_button("Register")
        if submitted and s_id and s_name:
            db.register_student(s_id, s_name, s_dir)
            st.success(f"✅ Registered: {s_name} ({s_id})")
            st.rerun()

    st.markdown("---")
    st.markdown("#### Per-Student History")
    if students:
        sel = st.selectbox("Select student", [s["id"] for s in students])
        history = db.get_student_history(sel, days=30)
        if history:
            df_h = pd.DataFrame(history)
            fig_h = px.line(df_h, x="date", y=["attention_pct", "participation"],
                            title=f"30-Day Trend — {sel}",
                            template="plotly_dark",
                            color_discrete_map={"attention_pct": "#32C832",
                                                "participation": "#4488FF"})
            st.plotly_chart(fig_h, use_container_width=True)
