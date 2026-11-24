"""Interactive Streamlit Dashboard for Edge AI Motor Bearing Anomaly Detection.

Features:
  - Real-time auto-refresh of live streaming results from `results/demo/live.csv`.
  - Direct live query of Modbus TCP PLC registers (HR0..HR8) and coils (0..1).
  - Clean, modern, unified dark styling and KPI metric cards.
  - Streaming anomaly score timeline with decision threshold line (Altair).
  - Thin state strip indicator under the score timeline.
  - Live PLC Tag monitor table with maintenance request badge and heartbeat check.
  - Context signals panel (phase current RMS, stepped temperature) - context only.
  - Collapsible Recent windows table, Playlist summary, and Model metadata.
  - Neutral info bar reflecting real run mode (Docker or Native).
  - Mandatory statement: "Anomaly detection only. Fault type not classified. Not real edge hardware."
"""
from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from src.dashboard.components import (
    build_current_chart,
    build_score_chart,
    build_state_strip,
    build_temp_chart,
    compute_mode_text,
    html_block,
    is_stream_live,
    state_badge_html,
    state_strip_legend_html,
    prepare_plot_df,
    _format_mem,
)
from src.inference.bearing_roles import get_bearing_info
from src.plc.plc_simulator import PlcClient

# Paths
LIVE_CSV = Path(os.environ.get("EDGE_LIVE_CSV", str(ROOT / "results" / "demo" / "live.csv")))
SUMMARY_CSV = Path(os.environ.get("EDGE_SUMMARY_CSV", str(ROOT / "results" / "demo" / "playlist_summary.csv")))
RUN_INFO_JSON = Path(os.environ.get("EDGE_RUN_INFO_JSON", str(ROOT / "results" / "demo" / "run_info.json")))
MODEL_JSON = ROOT / "results" / "models" / "anomaly_vib_v1.json"
MODEL_NPZ = ROOT / "results" / "models" / "anomaly_vib_v1.npz"

st.set_page_config(
    page_title="Bearing Condition Monitor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Single clearly separated CSS block
st.markdown(
    html_block("""
    <style>
    /* Hide the Streamlit status widget (bicycle/running animation) */
    [data-testid="stStatusWidget"] {
        display: none !important;
    }

    /* Overall font and styling */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* Top header row */
    .header-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.75rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #334155;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .header-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
    }
    .chip-group {
        display: flex;
        gap: 0.5rem;
        align-items: center;
        flex-wrap: wrap;
    }
    .status-chip {
        padding: 0.25rem 0.65rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid #475569;
        background-color: #1e293b;
        color: #cbd5e1;
        white-space: nowrap;
    }
    .chip-online {
        border-color: #059669;
        color: #34d399;
        background-color: rgba(5, 150, 105, 0.15);
    }
    .chip-offline {
        border-color: #dc2626;
        color: #f87171;
        background-color: rgba(220, 38, 38, 0.15);
    }
    .chip-idle {
        border-color: #64748b;
        color: #94a3b8;
        background-color: rgba(100, 116, 139, 0.15);
    }

    /* Slim neutral info bar */
    .info-bar {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-left: 4px solid #3b82f6;
        padding: 0.55rem 0.9rem;
        border-radius: 6px;
        color: #cbd5e1;
        font-size: 0.825rem;
        margin-bottom: 1rem;
        line-height: 1.4;
    }
    .info-bar-muted {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-left: 4px solid #64748b;
        padding: 0.55rem 0.9rem;
        border-radius: 6px;
        color: #94a3b8;
        font-size: 0.825rem;
        margin-bottom: 1rem;
        line-height: 1.4;
    }

    /* KPI Cards */
    .kpi-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.2);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        height: 100%;
        min-height: 140px;
    }
    .kpi-card-idle {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.2);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        height: 100%;
        min-height: 140px;
        opacity: 0.5;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.25rem;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: auto;
        line-height: 1.4;
    }

    /* Badges */
    .badge {
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.75rem;
        display: inline-block;
        letter-spacing: 0.025em;
    }
    .badge-normal {
        background-color: #065f46;
        color: #6ee7b7;
        border: 1px solid #059669;
    }
    .badge-warning {
        background-color: #78350f;
        color: #fcd34d;
        border: 1px solid #d97706;
    }
    .badge-alarm {
        background-color: #7f1d1d;
        color: #fca5a5;
        border: 1px solid #dc2626;
    }
    .badge-role-test {
        background-color: #1e3a8a;
        color: #93c5fd;
        border: 1px solid #2563eb;
    }
    .badge-role-seen {
        background-color: #374151;
        color: #e5e7eb;
        border: 1px solid #4b5563;
    }

    /* Section Subheadings */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-top: 1rem;
        margin-bottom: 0.2rem;
    }
    .section-caption {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-bottom: 0.75rem;
    }

    /* PLC neutral card */
    .plc-offline-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1rem;
        color: #94a3b8;
    }
    .plc-offline-card h4 {
        color: #cbd5e1;
        margin: 0 0 0.5rem 0;
        font-size: 0.95rem;
    }
    .plc-offline-card p {
        margin: 0;
        font-size: 0.8rem;
        line-height: 1.5;
    }
    .plc-offline-card code {
        background-color: #0f172a;
        padding: 0.15rem 0.4rem;
        border-radius: 3px;
        font-size: 0.75rem;
    }

    /* PLC Tag table styling */
    .plc-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.8rem;
    }
    .plc-table th {
        text-align: left;
        padding: 0.4rem 0.6rem;
        background-color: #0f172a;
        color: #94a3b8;
        border-bottom: 1px solid #334155;
    }
    .plc-table td {
        padding: 0.4rem 0.6rem;
        border-bottom: 1px solid #1e293b;
        color: #e2e8f0;
    }
    </style>
    """),
    unsafe_allow_html=True,
)


def load_model_info() -> dict:
    if MODEL_JSON.exists():
        try:
            with MODEL_JSON.open("r", encoding="utf-8") as f:
                data = json.load(f)
            npz_size = MODEL_NPZ.stat().st_size if MODEL_NPZ.exists() else 0
            json_size = MODEL_JSON.stat().st_size
            data["size_kb"] = round((npz_size + json_size) / 1024, 2)
            return data
        except Exception:
            return {}
    return {}


def load_run_info() -> dict:
    if RUN_INFO_JSON.exists():
        try:
            with RUN_INFO_JSON.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def load_live_data_tail(n_rows: int = 120) -> pd.DataFrame:
    """Read only the last n_rows of live.csv for performance."""
    if not LIVE_CSV.exists():
        return pd.DataFrame()
    try:
        with open(LIVE_CSV, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                return pd.DataFrame()
            lines = []
            for row in reader:
                if row:
                    lines.append(row)
                if len(lines) > n_rows * 2:
                    lines = lines[-n_rows:]
        lines = lines[-n_rows:]
        if not lines:
            return pd.DataFrame(columns=header)
        df = pd.DataFrame(lines, columns=header)
        return df
    except Exception:
        try:
            df = pd.read_csv(LIVE_CSV)
            return df.tail(n_rows)
        except Exception:
            return pd.DataFrame()


def query_plc(host: str = "127.0.0.1", port: int = 5020, timeout: float = 1.0) -> dict | None:
    if os.environ.get("EDGE_DASH_NO_PLC", "0") == "1":
        return None
    try:
        client = PlcClient(host=host, port=port, timeout=timeout)
        if client.connect():
            tags = client.read_all()
            client.close()
            return tags
    except Exception as exc:
        import logging
        logging.getLogger(__name__).debug("PLC query failed: %r", exc)
    return None


def _safe_float(val, default: float = float("nan")) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("### Dashboard Controls")
default_auto_refresh = os.environ.get("STREAMLIT_TEST_MODE", "0") != "1"
auto_refresh = st.sidebar.checkbox("Auto Refresh (1 Hz)", value=default_auto_refresh)

refresh_interval = st.sidebar.slider("Refresh Interval (s)", 0.5, 5.0, 1.0)
st.sidebar.markdown("---")
st.sidebar.markdown("### PLC Connection")
plc_host = st.sidebar.text_input("PLC Host", value="127.0.0.1")
plc_port = st.sidebar.number_input("PLC Port", value=5020, step=1)

# ── Load State & Data ─────────────────────────────────────────────────────────
model_info = load_model_info()
run_info = load_run_info()
live_df = load_live_data_tail(120)
plc_tags = query_plc(host=plc_host, port=int(plc_port))

# Track heartbeat timestamp in session_state for 3-second staleness check
current_time = time.time()
if "last_hb_val" not in st.session_state:
    st.session_state["last_hb_val"] = None
    st.session_state["last_hb_time"] = current_time

if plc_tags is not None and "heartbeat" in plc_tags:
    curr_hb = plc_tags["heartbeat"]
    if curr_hb != st.session_state["last_hb_val"]:
        st.session_state["last_hb_val"] = curr_hb
        st.session_state["last_hb_time"] = current_time

hb_age = current_time - st.session_state["last_hb_time"]
hb_alive = (plc_tags is not None) and (hb_age < 3.0)

# ── Stream liveness & mode text ───────────────────────────────────────────────
stream_live = is_stream_live(live_df)
mode_info = compute_mode_text(run_info, stream_live)

# Default / Fallback Values
latest_bearing = "N/A"
latest_score = 0.0
threshold = float(model_info.get("threshold", 18.95))
latest_health = 100.0
latest_state = 0
latest_latency = 0.0
window_idx = 0
latest_group = "N/A"
latest_role = "N/A"
latest_role_note = ""
latest_condition = "N/A"

if not live_df.empty:
    last_row = live_df.iloc[-1]
    latest_bearing = str(last_row.get("bearing", "N/A"))
    latest_condition = str(last_row.get("condition", "N/A"))
    latest_score = _safe_float(last_row.get("anomaly_score", 0.0), 0.0)
    threshold = _safe_float(last_row.get("threshold", threshold), threshold)
    latest_health = _safe_float(last_row.get("health_pct", 100.0), 100.0)
    latest_state = int(_safe_float(last_row.get("alarm_state", 0), 0))
    latest_latency = _safe_float(last_row.get("latency_us", 0.0), 0.0)
    window_idx = int(_safe_float(last_row.get("window_index", 0), 0))
    latest_group = str(last_row.get("group", ""))
    latest_role = str(last_row.get("p2_role", ""))
    latest_role_note = str(last_row.get("role_note", ""))

if latest_bearing != "N/A" and (not latest_role or latest_role == "N/A"):
    info = get_bearing_info(latest_bearing)
    latest_group = str(info["group"])
    latest_role = str(info["p2_role"])
    latest_role_note = str(info["role_note"])

# Direct PLC override if connected
if plc_tags is not None:
    latest_health = float(plc_tags.get("health_pct", latest_health))
    latest_score = float(plc_tags.get("anomaly_score", latest_score))
    latest_state = int(plc_tags.get("alarm_state", latest_state))
    latest_latency = float(plc_tags.get("latency_us", latest_latency))
    window_idx = int(plc_tags.get("window_index", window_idx))

# ── Header Row ────────────────────────────────────────────────────────────────
plc_chip_class = "chip-online" if plc_tags is not None else "chip-offline"
plc_chip_label = "PLC Online" if plc_tags is not None else "PLC Offline"

mode_chip_class = "" if stream_live else " chip-idle"
mode_chip_text = mode_info["chip_text"]
pl_val = run_info.get("playlist", "test") if run_info else "test"

st.markdown(
    html_block(f"""
    <div class="header-container">
        <h1 class="header-title">Bearing Condition Monitor</h1>
        <div class="chip-group">
            <span class="status-chip {plc_chip_class}">● {plc_chip_label}</span>
            <span class="status-chip{mode_chip_class}">{mode_chip_text}</span>
            <span class="status-chip">Playlist: {pl_val}</span>
        </div>
    </div>
    """),
    unsafe_allow_html=True,
)

# ── Slim Info Bar ─────────────────────────────────────────────────────────────
if stream_live:
    st.markdown(
        html_block(f'<div class="info-bar">{mode_info["info_bar"]}</div>'),
        unsafe_allow_html=True,
    )
else:
    idle_text = "No data is arriving. Start the runner."
    last_run = mode_info["last_run_text"]
    extra = f"<br><span style='font-size:0.75rem;color:#64748b;'>{last_run}</span>" if last_run else ""
    st.markdown(
        html_block(f'<div class="info-bar-muted">{idle_text}{extra}</div>'),
        unsafe_allow_html=True,
    )

# ── Five KPI Metric Cards ─────────────────────────────────────────────────────
kpi_card_class = "kpi-card" if stream_live else "kpi-card-idle"
kpi_prefix = "" if stream_live else '<span style="font-size:0.65rem;color:#64748b;">Last values</span><br>'

c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    role_badge_html = ""
    if latest_role.lower() == "test":
        role_badge_html = '<span class="badge badge-role-test">TEST</span>'
    elif latest_role.lower() == "train":
        role_badge_html = '<span class="badge badge-role-seen">TRAINING</span>'
    elif latest_role.lower() == "val":
        role_badge_html = '<span class="badge badge-role-seen">VALIDATION</span>'

    grp_cond = f"{latest_group}" + (f" &bull; {latest_condition}" if latest_condition and latest_condition != "N/A" else "")
    st.markdown(
        html_block(f"""
        <div class="{kpi_card_class}">
            <div>
                {kpi_prefix}
                <div class="kpi-label">Monitored Bearing</div>
                <div class="kpi-value">{latest_bearing} {role_badge_html}</div>
            </div>
            <div class="kpi-sub">{grp_cond}<br>Window #{window_idx:05d}</div>
        </div>
        """),
        unsafe_allow_html=True,
    )

with c2:
    health_color = '#10b981' if latest_health >= 70 else ('#f59e0b' if latest_health >= 50 else '#ef4444')
    st.markdown(
        html_block(f"""
        <div class="{kpi_card_class}">
            <div>
                {kpi_prefix}
                <div class="kpi-label">Health Index</div>
                <div class="kpi-value">{latest_health:.1f}%</div>
            </div>
            <div class="kpi-sub">
                <div style="background-color:#334155; border-radius:4px; height:8px; width:100%; overflow:hidden; margin-bottom:4px;">
                    <div style="background-color:{health_color}; height:100%; width:{max(0.0, min(100.0, latest_health))}%;"></div>
                </div>
                Display mapping: 50% at threshold, not a probability
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

with c3:
    diff_val = latest_score - threshold
    diff_sign = "+" if diff_val >= 0 else ""
    st.markdown(
        html_block(f"""
        <div class="{kpi_card_class}">
            <div>
                {kpi_prefix}
                <div class="kpi-label">Anomaly Score</div>
                <div class="kpi-value">{latest_score:.2f}</div>
            </div>
            <div class="kpi-sub">
                Threshold: <strong>{threshold:.2f}</strong> ({diff_sign}{diff_val:.2f})<br>
                Ledoit-Wolf Mahalanobis distance
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

with c4:
    state_names = {0: "NORMAL", 1: "WARNING", 2: "ALARM"}
    badge_disp = state_badge_html(latest_state)
    st.markdown(
        html_block(f"""
        <div class="{kpi_card_class}">
            <div>
                {kpi_prefix}
                <div class="kpi-label">Alarm State Machine</div>
                <div class="kpi-value" style="font-size: 1.25rem; margin-top: 0.35rem;">{badge_disp}</div>
            </div>
            <div class="kpi-sub">
                3-window debounce &amp; recovery<br>
                Modbus coil 0 &amp; coil 1 trigger
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

with c5:
    st.markdown(
        html_block(f"""
        <div class="{kpi_card_class}">
            <div>
                {kpi_prefix}
                <div class="kpi-label">Inference Latency</div>
                <div class="kpi-value">{latest_latency:.0f} &micro;s</div>
            </div>
            <div class="kpi-sub">
                Desktop emulation timing<br>
                Budget: 250,000 &micro;s (0.25 s window)
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

# ── Main Row: Anomaly Score Chart + PLC Tag Monitor ───────────────────────────
col_chart, col_plc = st.columns([2, 1])

with col_chart:
    st.markdown('<div class="section-header">Anomaly Score Timeline</div>', unsafe_allow_html=True)

    if not live_df.empty:
        df_plot = prepare_plot_df(live_df, threshold)
        main_chart = build_score_chart(df_plot, height=260)
        st.altair_chart(main_chart, use_container_width=True)

        # Thin state strip under the score timeline
        state_strip = build_state_strip(df_plot)
        st.altair_chart(state_strip, use_container_width=True)
        st.markdown(state_strip_legend_html(), unsafe_allow_html=True)
    else:
        st.info("Waiting for stream. Start the runner (e.g. run_edge_demo.py or docker runner).")

with col_plc:
    st.markdown('<div class="section-header">PLC Modbus Register Panel</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Direct read from 127.0.0.1:5020 (HR0..HR8, Coils 0..1).</div>', unsafe_allow_html=True)

    if plc_tags is not None:
        hb_color = "#10b981" if hb_alive else "#ef4444"
        hb_status_text = "Alive" if hb_alive else "Stale (>3s)"
        st.markdown(
            html_block(f"""
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; padding:6px 10px; background-color:#1e293b; border-radius:6px; border:1px solid #334155;">
                <span style="font-size:0.8rem; color:#94a3b8;">Heartbeat Monitor:</span>
                <span style="font-size:0.8rem; font-weight:600; color:{hb_color};">● HR0 {hb_status_text}</span>
            </div>
            """),
            unsafe_allow_html=True,
        )

        role_desc_map = {0: "0 (TEST)", 1: "1 (VALIDATION)", 2: "2 (TRAINING)"}
        maint_badge = '<span class="badge badge-alarm">TRIGGERED</span>' if plc_tags.get("maintenance_request") else '<span class="badge badge-normal">OFF</span>'
        alarm_coil_badge = '<span class="badge badge-alarm">ON</span>' if plc_tags.get("alarm_coil") else '<span class="badge badge-normal">OFF</span>'

        rms_i1_plc = plc_tags.get("rms_i1", 0.0)
        temp_plc = plc_tags.get("temp", 0.0)
        role_c = plc_tags.get("role_code", 0)

        rows_html = [
            f"<tr><td>HR0: Heartbeat</td><td><strong>{plc_tags.get('heartbeat', 0)}</strong></td><td>Cyclic scan counter</td></tr>",
            f"<tr><td>HR1: Window</td><td><strong>{plc_tags.get('window_index', 0)}</strong></td><td>Stream index % 65536</td></tr>",
            f"<tr><td>HR2: Health (x10)</td><td><strong>{int(plc_tags.get('health_pct', 0) * 10)}</strong></td><td>{plc_tags.get('health_pct', 0):.1f}%</td></tr>",
            f"<tr><td>HR3: Score (x100)</td><td><strong>{int(plc_tags.get('anomaly_score', 0) * 100)}</strong></td><td>{plc_tags.get('anomaly_score', 0):.2f}</td></tr>",
            f"<tr><td>HR4: State</td><td><strong>{plc_tags.get('alarm_state', 0)}</strong></td><td>{state_names.get(plc_tags.get('alarm_state', 0), '')}</td></tr>",
            f"<tr><td>HR5: Latency</td><td><strong>{plc_tags.get('latency_us', 0)} &micro;s</strong></td><td>Emulation timing</td></tr>",
            f"<tr><td>HR6: Current x1000</td><td><strong>{int(round(rms_i1_plc * 1000))}</strong></td><td>RMS Phase 1={rms_i1_plc:.3f}</td></tr>",
            f"<tr><td>HR7: Temp x10</td><td><strong>{int(round(temp_plc * 10))}</strong></td><td>Temp={temp_plc:.1f} (1 Hz)</td></tr>",
            f"<tr><td>HR8: Role Code</td><td><strong>{role_c}</strong></td><td>{role_desc_map.get(role_c, str(role_c))}</td></tr>",
            f"<tr><td>Coil 0: Alarm</td><td colspan='2'>{alarm_coil_badge}</td></tr>",
            f"<tr><td>Coil 1: Maintenance</td><td colspan='2'>{maint_badge} (latched if Alarm &ge; 2s)</td></tr>",
        ]
        table_html = f"""
        <table class="plc-table">
            <thead>
                <tr><th>Tag</th><th>Value</th><th>Meaning</th></tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>
        """
        st.markdown(html_block(table_html), unsafe_allow_html=True)
    else:
        st.markdown(
            html_block("""
            <div class="plc-offline-card">
                <h4>PLC simulator not reachable</h4>
                <p>Start it with: <code>python src/plc/plc_simulator.py</code><br>
                (add <code>--host 0.0.0.0 --port 5020</code> when the engine runs in Docker)</p>
            </div>
            """),
            unsafe_allow_html=True,
        )

# ── Context Signals Section ───────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">Context signals</div>', unsafe_allow_html=True)
st.markdown('<div class="section-caption">Shown for monitoring context. The anomaly decision uses vibration only.</div>', unsafe_allow_html=True)

ctx1, ctx2 = st.columns(2)

with ctx1:
    st.markdown("**Phase Current RMS**")
    if not live_df.empty and "rms_i1" in live_df.columns:
        df_ctx = prepare_plot_df(live_df, threshold) if live_df is not None else pd.DataFrame()
        cur_chart = build_current_chart(df_ctx)
        if cur_chart is not None:
            st.altair_chart(cur_chart, use_container_width=True)
            c_plot = df_ctx
            latest_i1 = _safe_float(pd.to_numeric(c_plot["rms_i1"], errors="coerce").dropna().iloc[-1] if not pd.to_numeric(c_plot["rms_i1"], errors="coerce").dropna().empty else float("nan"))
            latest_i2 = _safe_float(pd.to_numeric(c_plot.get("rms_i2"), errors="coerce").dropna().iloc[-1] if "rms_i2" in c_plot.columns and not pd.to_numeric(c_plot["rms_i2"], errors="coerce").dropna().empty else float("nan"))
            st.caption(f"Latest values: Phase 1 = {latest_i1:.4f} | Phase 2 = {latest_i2:.4f}")
        else:
            st.info("No current data available in recent windows.")
    else:
        st.info("No current data yet. Waiting for runner...")

with ctx2:
    st.markdown("**Bearing Temperature**")
    if not live_df.empty and "temp" in live_df.columns:
        df_ctx = prepare_plot_df(live_df, threshold) if live_df is not None else pd.DataFrame()
        temp_chart = build_temp_chart(df_ctx)
        if temp_chart is not None:
            st.altair_chart(temp_chart, use_container_width=True)
            valid_t = pd.to_numeric(df_ctx["temp"], errors="coerce").dropna()
            latest_t = _safe_float(valid_t.iloc[-1]) if not valid_t.empty else float("nan")
            st.caption(f"One sample per second; units not stated in file. Latest = {latest_t:.2f}")
        else:
            st.info("No temperature samples recorded in recent windows.")
    else:
        st.info("No temperature data yet. Waiting for runner...")

# ── Collapsible Expanders ─────────────────────────────────────────────────────
st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

with st.expander("Recent Windows Log (live.csv)", expanded=False):
    if not live_df.empty:
        recent_df = live_df.tail(15).iloc[::-1].copy()
        cols_to_drop = [c for c in ["note"] if c in recent_df.columns]
        recent_df = recent_df.drop(columns=cols_to_drop)

        # Add coloured state badges
        if "alarm_state" in recent_df.columns:
            recent_df["alarm_state"] = pd.to_numeric(recent_df["alarm_state"], errors="coerce").fillna(0).astype(int)
            recent_df["state"] = recent_df["alarm_state"].map({0: "NORMAL", 1: "WARNING", 2: "ALARM"}).fillna("NORMAL")

        # Format numeric floats to 2 decimals
        num_cols = ["anomaly_score", "threshold", "health_pct", "rms_i1", "rms_i2", "temp"]
        for nc in num_cols:
            if nc in recent_df.columns:
                recent_df[nc] = pd.to_numeric(recent_df[nc], errors="coerce").map(lambda x: f"{x:.2f}" if pd.notnull(x) else "\u2014")
        if "latency_us" in recent_df.columns:
            recent_df["latency_us"] = pd.to_numeric(recent_df["latency_us"], errors="coerce").map(lambda x: f"{x:.0f}" if pd.notnull(x) else "\u2014")
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
    else:
        st.info("Waiting for stream events...")

with st.expander("Playlist Execution Summary", expanded=False):
    st.markdown("> One recording per bearing/condition. Not a performance measure; see engine_p2_eval.csv for the full test result.")
    st.markdown("Detection performance is reported only for **TEST** bearings.")
    if SUMMARY_CSV.exists():
        try:
            sum_df = pd.read_csv(SUMMARY_CSV)
            if not sum_df.empty:
                sort_cols = [c for c in ["p2_role", "bearing", "condition"] if c in sum_df.columns]
                if sort_cols:
                    sum_df = sum_df.sort_values(by=sort_cols)
                st.dataframe(sum_df, use_container_width=True, hide_index=True)

                if "flagged_fraction" in sum_df.columns and "bearing" in sum_df.columns:
                    sum_df["flagged_fraction"] = pd.to_numeric(sum_df["flagged_fraction"], errors="coerce").fillna(0.0)
                    role_col = "p2_role" if "p2_role" in sum_df.columns else "role"
                    bar_chart = alt.Chart(sum_df).mark_bar().encode(
                        y=alt.Y("bearing:N", title="Bearing", sort=None),
                        x=alt.X("flagged_fraction:Q", title="Flagged Fraction", scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color(f"{role_col}:N", title="Role", scale=alt.Scale(scheme="category10")),
                        tooltip=["bearing", "condition", "flagged_fraction"],
                    ).properties(height=max(180, len(sum_df) * 18))
                    st.altair_chart(bar_chart, use_container_width=True)
            else:
                st.info("Playlist summary file is empty.")
        except Exception:
            st.info("Unable to parse playlist_summary.csv.")
    else:
        st.info("No playlist summary recorded yet.")

with st.expander("Exported Model Metadata", expanded=False):
    if model_info:
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f"**Model Type:** `{model_info.get('model_type', 'Ledoit-Wolf Mahalanobis')}`")
            st.markdown(f"**Threshold (Q95):** `{model_info.get('threshold', 18.95):.4f}`")
            st.markdown(f"**Sampling Rate:** `{model_info.get('fs_nominal_hz', 64000)} Hz`")
            st.markdown(f"**Window Size:** `{model_info.get('window_samples', 16000)} samples (0.25 s)`")
        with m2:
            st.markdown(f"**Model Artifact Size:** `{model_info.get('size_kb', 4.31)} KB`")
            tb = ", ".join(model_info.get("train_healthy_bearings", []))
            st.markdown(f"**Train Bearings:** `{tb}`")
            st.markdown(f"**Vibration Features:** `{len(model_info.get('feature_names', []))}`")
    else:
        st.warning("Model metadata not found at `results/models/anomaly_vib_v1.json`")

# ── Auto Refresh ──────────────────────────────────────────────────────────────
if auto_refresh and os.environ.get("EDGE_DASH_NO_REFRESH", "0") != "1":
    time.sleep(refresh_interval)
    st.rerun()
