"""Doomscroll Detector — Dark modern Streamlit dashboard."""

from __future__ import annotations

import time
from datetime import datetime

import cv2
import streamlit as st

import database as db
from alerts import AlertManager
from detector import DoomscrollDetector

# ---------------------------------------------------------------------------
# Page setup & dark modern styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Doomscroll Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at 12% 10%, #161B2E 0%, #0B0E14 48%, #090C12 100%);
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1280px;
        }
        .dd-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 1rem 1.25rem;
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(124, 92, 255, 0.16), rgba(20, 25, 35, 0.9));
            border: 1px solid rgba(124, 92, 255, 0.28);
            margin-bottom: 1.1rem;
        }
        .dd-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F0F4F8;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .dd-sub {
            color: #9AA5B4;
            font-size: 0.9rem;
            margin-top: 0.15rem;
        }
        .dd-badge {
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
        }
        .dd-badge-live {
            background: rgba(239, 68, 68, 0.18);
            color: #FF8A8A;
            border: 1px solid rgba(239, 68, 68, 0.45);
        }
        .dd-badge-idle {
            background: rgba(148, 163, 184, 0.14);
            color: #CBD5E1;
            border: 1px solid rgba(148, 163, 184, 0.3);
        }
        .dd-card {
            background: rgba(20, 25, 35, 0.88);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
        }
        .dd-card-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #8B95A7;
            margin-bottom: 0.2rem;
        }
        .dd-card-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F1F5F9;
            line-height: 1.2;
        }
        .dd-card-accent { color: #A78BFA; }
        .dd-card-good { color: #4ADE80; }
        .dd-card-warn { color: #FBBF24; }
        .dd-card-bad { color: #F87171; }
        .dd-alert-banner {
            padding: 0.9rem 1.15rem;
            border-radius: 12px;
            background: linear-gradient(90deg, rgba(239, 68, 68, 0.24), rgba(249, 115, 22, 0.18));
            border: 1px solid rgba(248, 113, 113, 0.55);
            color: #FFE4E6;
            font-weight: 600;
            font-size: 1.02rem;
            margin: 0.75rem 0;
        }
        .dd-status-strip {
            padding: 0.55rem 0.9rem;
            border-radius: 10px;
            background: rgba(20, 25, 35, 0.8);
            border: 1px solid rgba(255, 255, 255, 0.06);
            color: #B4C0D0;
            font-size: 0.85rem;
            margin-top: 0.5rem;
        }
        .dd-camera-empty {
            height: 360px;
            border-radius: 16px;
            border: 1px dashed rgba(124, 92, 255, 0.4);
            background: rgba(17, 22, 32, 0.7);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            color: #94A3B8;
            text-align: center;
            padding: 1.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers & cached resources
# ---------------------------------------------------------------------------
db.init_db()


def fmt_duration(seconds: float) -> str:
    s = max(0, int(seconds))
    hrs, rem = divmod(s, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def fmt_time(iso_str: str | None) -> str:
    if not iso_str:
        return "Active"
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return iso_str


def render_kpi(placeholder, label: str, value: str, tone: str = "") -> None:
    tone_cls = f"dd-card-{tone}" if tone else ""
    placeholder.markdown(
        f"""
        <div class="dd-card">
            <div class="dd-card-label">{label}</div>
            <div class="dd-card-value {tone_cls}">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def score_tone(score: float) -> str:
    if score >= 85:
        return "good"
    if score >= 60:
        return "warn"
    return "bad"


@st.cache_resource(show_spinner="Loading YOLOv8n phone detector & MediaPipe hand tracker...")
def get_detector() -> DoomscrollDetector:
    return DoomscrollDetector()


# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "monitoring" not in st.session_state:
    st.session_state.monitoring = False
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "session_start" not in st.session_state:
    st.session_state.session_start = None
if "session_distractions" not in st.session_state:
    st.session_state.session_distractions = 0
if "last_elapsed_sec" not in st.session_state:
    st.session_state.last_elapsed_sec = 0
if "alert_manager" not in st.session_state:
    st.session_state.alert_manager = AlertManager(cooldown_sec=10.0, muted=False)
if "last_warning_msg" not in st.session_state:
    st.session_state.last_warning_msg = ""

alert_mgr: AlertManager = st.session_state.alert_manager


def finalize_active_session() -> None:
    sid = st.session_state.session_id
    if sid is None:
        return
    elapsed = (
        int(time.time() - st.session_state.session_start)
        if st.session_state.session_start is not None
        else int(st.session_state.last_elapsed_sec)
    )
    distractions = int(st.session_state.session_distractions)
    score = db.calculate_focus_score(elapsed, distractions)
    db.end_session(sid, elapsed, distractions, score)
    st.session_state.last_elapsed_sec = elapsed
    st.session_state.session_id = None
    st.session_state.session_start = None


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Controls")
    col_start, col_stop = st.columns(2)
    with col_start:
        if st.button(
            "Start",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.monitoring,
        ):
            st.session_state.session_id = db.start_session()
            st.session_state.session_start = time.time()
            st.session_state.session_distractions = 0
            st.session_state.last_elapsed_sec = 0
            st.session_state.last_warning_msg = ""
            st.session_state.monitoring = True
            st.rerun()

    with col_stop:
        if st.button(
            "Stop",
            use_container_width=True,
            disabled=not st.session_state.monitoring,
        ):
            alert_mgr.stop_alarm()
            st.session_state.monitoring = False
            finalize_active_session()
            st.rerun()

    if st.button(
        "🔇 Stop Alarm",
        type="primary",
        use_container_width=True,
        help="Immediately silence the continuous warning sound.",
    ):
        alert_mgr.stop_alarm()
        st.session_state.last_warning_msg = ""
        st.rerun()

    st.divider()
    st.markdown("### Alerts")
    muted = st.toggle("Mute warning sound", value=alert_mgr.muted)
    alert_mgr.set_muted(muted)

    cooldown_sec = st.slider(
        "Alert cooldown (seconds)",
        min_value=3,
        max_value=60,
        value=int(alert_mgr.cooldown_sec),
        step=1,
    )
    alert_mgr.set_cooldown(cooldown_sec)

    if st.button("Test alert sound", use_container_width=True):
        alert_mgr.play_sound()
        st.caption(f"Played via `{alert_mgr.audio_backend}`" if not muted else "Muted")

    st.divider()
    st.markdown("### Detection Tuning")
    usage_time_threshold = st.slider(
        "Usage time threshold (sec)",
        min_value=0.5,
        max_value=8.0,
        value=1.5,
        step=0.5,
        help="How long your hand must be near the phone before triggering an alert.",
    )
    min_frames = st.slider(
        "Consecutive frames required",
        min_value=2,
        max_value=20,
        value=4,
        step=1,
        help="Helps ignore brief glitches or a phone resting idle on your desk.",
    )
    phone_conf = st.slider(
        "Phone confidence",
        min_value=0.20,
        max_value=0.80,
        value=0.30,
        step=0.02,
    )
    camera_index = st.number_input("Webcam index", min_value=0, max_value=5, value=0)

    st.divider()
    st.caption("100% local processing. No video leaves your device.")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
badge_html = (
    '<span class="dd-badge dd-badge-live">● LIVE MONITORING</span>'
    if st.session_state.monitoring
    else '<span class="dd-badge dd-badge-idle">● STANDBY</span>'
)
st.markdown(
    f"""
    <div class="dd-header">
        <div>
            <h1 class="dd-title">Doomscroll Detector</h1>
            <div class="dd-sub">Local phone-usage guard with YOLOv8n &amp; MediaPipe hand tracking</div>
        </div>
        {badge_html}
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# KPI placeholders
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
kpi_timer = k1.empty()
kpi_total = k2.empty()
kpi_distractions = k3.empty()
kpi_focus = k4.empty()

totals_base = db.get_totals()
base_total_sec = totals_base["total_sec"]
if st.session_state.monitoring and st.session_state.session_start is not None:
    cur_elapsed = int(time.time() - st.session_state.session_start)
else:
    cur_elapsed = int(st.session_state.last_elapsed_sec)

cur_distractions = int(st.session_state.session_distractions)
cur_score = db.calculate_focus_score(cur_elapsed, cur_distractions)

render_kpi(kpi_timer, "Study Timer", fmt_duration(cur_elapsed), "accent")
render_kpi(kpi_total, "Total Study Time", fmt_duration(base_total_sec))
render_kpi(
    kpi_distractions,
    "Session Distractions",
    str(cur_distractions),
    "bad" if cur_distractions > 0 else "good",
)
render_kpi(kpi_focus, "Focus Score", f"{cur_score:.0f}%", score_tone(cur_score))

warning_slot = st.empty()
if st.session_state.last_warning_msg:
    warning_slot.markdown(
        f'<div class="dd-alert-banner">⚠️ {st.session_state.last_warning_msg}</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Live camera area
# ---------------------------------------------------------------------------
cam_col, info_col = st.columns([1.65, 1.0], gap="large")

with cam_col:
    frame_slot = st.empty()
    status_slot = st.empty()

with info_col:
    st.markdown("#### Recent Distractions")
    events_slot = st.empty()

st.markdown("#### Past Study Sessions")
sessions_slot = st.empty()


def render_history_tables() -> None:
    events = db.get_recent_events(limit=10)
    if events:
        event_rows = [
            {
                "Time": fmt_time(e["timestamp"]),
                "Warning": e["message"],
                "Conf": f"{e['confidence']:.0%}",
            }
            for e in events
        ]
        events_slot.dataframe(event_rows, use_container_width=True, hide_index=True)
    else:
        events_slot.info("No distractions logged yet. Keep up the great focus!")

    sessions = db.get_recent_sessions(limit=8)
    if sessions:
        sess_rows = [
            {
                "Session": f"#{s['id']}",
                "Started": fmt_time(s["start_time"]),
                "Duration": fmt_duration(s["duration_sec"]),
                "Distractions": s["distractions"],
                "Focus Score": f"{s['focus_score']:.1f}%",
            }
            for s in sessions
        ]
        sessions_slot.dataframe(sess_rows, use_container_width=True, hide_index=True)
    else:
        sessions_slot.info("No study sessions saved yet. Click Start to begin!")


render_history_tables()

# ---------------------------------------------------------------------------
# Monitoring loop (runs while monitoring == True)
# ---------------------------------------------------------------------------
if not st.session_state.monitoring:
    frame_slot.markdown(
        """
        <div class="dd-camera-empty">
            <div style="font-size: 2rem; margin-bottom: 0.4rem;">📷</div>
            <div style="font-size: 1.05rem; font-weight: 600; color: #E2E8F0;">
                Webcam is in standby
            </div>
            <div style="font-size: 0.88rem; margin-top: 0.25rem;">
                Click <b>Start</b> in the sidebar to begin local focus monitoring.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    status_slot.markdown(
        f'<div class="dd-status-strip">Audio backend: <b>{alert_mgr.audio_backend}</b> '
        f'&nbsp;|&nbsp; Cooldown: <b>{cooldown_sec}s</b> '
        f'&nbsp;|&nbsp; Threshold: <b>{usage_time_threshold:.1f}s</b> / <b>{min_frames} frames</b></div>',
        unsafe_allow_html=True,
    )
else:
    detector = get_detector()
    detector.update_settings(
        phone_conf=phone_conf,
        min_consecutive_frames=min_frames,
        usage_time_threshold_sec=usage_time_threshold,
    )
    detector.reset_tracking()

    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.error(
            f"Could not open webcam at index {camera_index}. "
            "Close other apps using the camera or try a different index in the sidebar."
        )
        st.session_state.monitoring = False
        finalize_active_session()
        st.stop()

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last_db_sync = time.monotonic()
    last_ui_sync = 0.0
    sid = st.session_state.session_id
    initial_total_minus_session = base_total_sec

    try:
        while st.session_state.monitoring:
            ret, frame = cap.read()
            if not ret:
                status_slot.warning("Failed to capture webcam frame.")
                break

            frame = cv2.flip(frame, 1)
            result = detector.process_frame(frame)

            # Trigger alert only when BOTH consecutive frames AND time threshold are met
            if result.alert_ready:
                msg = alert_mgr.trigger()
                if msg is not None:
                    st.session_state.session_distractions += 1
                    st.session_state.last_warning_msg = msg
                    db.log_event(sid, msg, result.best_confidence)
                    render_history_tables()

            # Show frame in RGB
            frame_rgb = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
            frame_slot.image(frame_rgb, channels="RGB", use_container_width=True)

            # Update KPIs & warning banner roughly 2x per second
            now_mono = time.monotonic()
            if now_mono - last_ui_sync >= 0.45:
                last_ui_sync = now_mono
                elapsed = int(time.time() - st.session_state.session_start)
                st.session_state.last_elapsed_sec = elapsed
                distractions = int(st.session_state.session_distractions)
                score = db.calculate_focus_score(elapsed, distractions)

                render_kpi(kpi_timer, "Study Timer", fmt_duration(elapsed), "accent")
                render_kpi(
                    kpi_total,
                    "Total Study Time",
                    fmt_duration(initial_total_minus_session + elapsed),
                )
                render_kpi(
                    kpi_distractions,
                    "Session Distractions",
                    str(distractions),
                    "bad" if distractions > 0 else "good",
                )
                render_kpi(
                    kpi_focus, "Focus Score", f"{score:.0f}%", score_tone(score)
                )

                active_msg = alert_mgr.get_active_message(display_sec=4.5)
                if active_msg:
                    warning_slot.markdown(
                        f'<div class="dd-alert-banner">⚠️ {active_msg}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    warning_slot.empty()

                status_slot.markdown(
                    f'<div class="dd-status-strip">'
                    f'Phone visible: <b>{"Yes" if result.phone_visible else "No"}</b>'
                    f' &nbsp;|&nbsp; Hand near phone: <b>{"Yes" if result.hand_near_phone else "No"}</b>'
                    f' &nbsp;|&nbsp; Streak: <b>{result.consecutive_frames}/{min_frames} frames</b>'
                    f' &nbsp;|&nbsp; Usage: <b>{result.usage_duration_sec:.1f}/{usage_time_threshold:.1f}s</b>'
                    f' &nbsp;|&nbsp; Hands: <b>{result.hand_backend}</b>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # Periodically save live session metrics to SQLite
            if sid is not None and (now_mono - last_db_sync) >= 5.0:
                last_db_sync = now_mono
                elapsed = int(time.time() - st.session_state.session_start)
                distractions = int(st.session_state.session_distractions)
                db.update_session(sid, elapsed, distractions)

            # Small yield to keep CPU usage gentle
            time.sleep(0.02)
    finally:
        cap.release()
