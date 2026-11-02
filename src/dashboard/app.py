"""Task C – Interactive Streamlit Dashboard for Edge AI Motor Anomaly Detection.

Features:
  - Real-time auto-refresh of live streaming results from `results/demo/live.csv`.
  - Direct live query of Modbus TCP PLC registers (HR0..HR8) and coils (0..1).
  - Health percentage gauge / metric and Alarm State badge (NORMAL, WARNING, ALARM).
  - Role badge (TEST vs VALIDATION/TRAINING).
  - Streaming anomaly score timeline with decision threshold line.
  - Live PLC Tag monitor table (including HR6/HR7 context registers and HR8 role code).
  - Context signals panel (phase current RMS, temperature) – not used in anomaly decision.
  - Collapsible per-bearing summary table from `results/demo/playlist_summary.csv`.
  - Edge model metadata panel (training split, threshold, memory footprint).
  - Mandatory Disclaimer: "Anomaly detection only. Fault type not classified.
                         Windows desktop emulation, not edge hardware."
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.inference.bearing_roles import get_bearing_info
from src.plc.plc_simulator import PlcClient

# Paths
LIVE_CSV = ROOT / "results" / "demo" / "live.csv"
SUMMARY_CSV = ROOT / "results" / "demo" / "playlist_summary.csv"
MODEL_JSON = ROOT / "results" / "models" / "anomaly_vib_v1.json"
MODEL_NPZ = ROOT / "results" / "models" / "anomaly_vib_v1.npz"

st.set_page_config(
    page_title="Edge AI PLC Anomaly Detection",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for industrial / premium UI styling
st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e222d 0%, #252b3b 100%);
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #363d4e;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        text-align: center;
    }
    .badge-normal {
        background-color: #27ae60;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .badge-warning {
        background-color: #f39c12;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .badge-alarm {
        background-color: #e74c3c;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
        animation: pulse 1.5s infinite;
    }
    .badge-role-test {
        background-color: #2b6cb0;
        color: white;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: bold;
        font-size: 0.8rem;
        display: inline-block;
        margin-top: 4px;
    }
    .badge-role-seen {
        background-color: #d69e2e;
        color: #1a202c;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: bold;
        font-size: 0.8rem;
        display: inline-block;
        margin-top: 4px;
    }
    .disclaimer-banner {
        background-color: #1a202c;
        border-left: 4px solid #3182ce;
        padding: 10px 16px;
        margin-bottom: 20px;
        border-radius: 4px;
        color: #a0aec0;
        font-size: 0.9rem;
    }
    .context-banner {
        background-color: #1a2030;
        border-left: 4px solid #805ad5;
        padding: 10px 16px;
        margin-bottom: 10px;
        border-radius: 4px;
        color: #b794f4;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_model_info() -> dict:
    if MODEL_JSON.exists():
        with MODEL_JSON.open("r", encoding="utf-8") as f:
            data = json.load(f)
            npz_size = MODEL_NPZ.stat().st_size if MODEL_NPZ.exists() else 0
            json_size = MODEL_JSON.stat().st_size
            data["size_kb"] = round((npz_size + json_size) / 1024, 2)
            return data
    return {}


def load_live_data(n_rows: int = 100) -> pd.DataFrame:
    if not LIVE_CSV.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(LIVE_CSV)
        return df.tail(n_rows)
    except Exception:
        return pd.DataFrame()


def query_plc(host: str = "127.0.0.1", port: int = 5020) -> dict | None:
    try:
        client = PlcClient(host=host, port=port)
        if client.connect():
            tags = client.read_all()
            client.close()
            return tags
    except Exception:
        pass
    return None


def _safe_float(val, default: float = float("nan")) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


# Sidebar
st.sidebar.title("⚡ System Controls")
auto_refresh = st.sidebar.checkbox("Auto Refresh (1 Hz)", value=True)
refresh_interval = st.sidebar.slider("Refresh interval (seconds)", 0.5, 5.0, 1.0)
st.sidebar.markdown("---")

model_info = load_model_info()
st.sidebar.subheader("📦 Exported Model Info")
if model_info:
    st.sidebar.markdown(f"**Model Type:** `{model_info.get('model_type', 'Mahalanobis')}`")
    st.sidebar.markdown(f"**Threshold (Q95):** `{model_info.get('threshold', 18.95):.4f}`")
    st.sidebar.markdown(f"**Features:** `{len(model_info.get('feature_names', []))} vibration features`")
    st.sidebar.markdown(f"**Sampling Rate:** `{model_info.get('fs_nominal_hz', 64000)} Hz`")
    st.sidebar.markdown(f"**Window Size:** `{model_info.get('window_samples', 16000)} samples (0.25 s)`")
    st.sidebar.markdown(f"**Model Artifact Size:** `{model_info.get('size_kb', 4.31)} KB`")
    train_bearings = ", ".join(model_info.get("train_healthy_bearings", []))
    st.sidebar.markdown(f"**Train Bearings:** `{train_bearings}`")
else:
    st.sidebar.warning("Model metadata not found at `results/models/`")

st.sidebar.markdown("---")
plc_host = st.sidebar.text_input("PLC Host", value="127.0.0.1")
plc_port = st.sidebar.number_input("PLC Port", value=5020, step=1)

# Header & Disclaimer
st.title("⚡ Edge AI Motor Anomaly Detection")
st.markdown(
    """
    <div class="disclaimer-banner">
        ⚠️ <strong>CRITICAL OPERATIONAL NOTICE:</strong> Anomaly detection only. Fault type not classified.
        Windows desktop emulation, not edge hardware.
    </div>
    """,
    unsafe_allow_html=True,
)

# Fetch live data
live_df = load_live_data(100)
plc_tags = query_plc(host=plc_host, port=int(plc_port))

# Fallback values if live data or PLC is disconnected
latest_bearing = "N/A"
latest_score = 0.0
threshold = model_info.get("threshold", 18.95)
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
    latest_score = float(last_row.get("anomaly_score", 0.0))
    threshold = float(last_row.get("threshold", threshold))
    latest_health = float(last_row.get("health_pct", 100.0))
    latest_state = int(last_row.get("alarm_state", 0))
    latest_latency = float(last_row.get("latency_us", 0.0))
    window_idx = int(last_row.get("window_index", 0))
    latest_group = str(last_row.get("group", ""))
    latest_role = str(last_row.get("p2_role", ""))
    latest_role_note = str(last_row.get("role_note", ""))

# Fall back to role helper if not in CSV row
if latest_bearing != "N/A" and (not latest_role or latest_role == "N/A"):
    info = get_bearing_info(latest_bearing)
    latest_group = str(info["group"])
    latest_role = str(info["p2_role"])
    latest_role_note = str(info["role_note"])

# Overwrite with direct PLC tags if connected
if plc_tags is not None:
    latest_health = plc_tags["health_pct"]
    latest_score = plc_tags["anomaly_score"]
    latest_state = plc_tags["alarm_state"]
    latest_latency = plc_tags["latency_us"]
    window_idx = plc_tags["window_index"]

# Top KPI Metric Cards
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

with kpi1:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    bearing_display = f"{latest_bearing} ({latest_condition})" if latest_condition and latest_condition != "N/A" else latest_bearing
    st.metric("Monitored Bearing", bearing_display)
    if latest_role == "test":
        role_badge = '<span class="badge-role-test">TEST</span>'
    elif latest_group == "artificial":
        role_badge = f'<span class="badge-role-seen">{latest_role.upper()}: damaged windows not used</span>'
    elif latest_role == "train":
        role_badge = '<span class="badge-role-seen">TRAINING: fitted on healthy data</span>'
    elif latest_role == "val":
        role_badge = '<span class="badge-role-seen">VALIDATION: threshold set on healthy data</span>'
    elif latest_role in ("val", "train"):
        role_badge = f'<span class="badge-role-seen">{latest_role.upper()}</span>'
    else:
        role_badge = ""
    if role_badge:
        st.markdown(role_badge, unsafe_allow_html=True)
    cond_str = f" | Cond: {latest_condition}" if latest_condition and latest_condition != "N/A" else ""
    st.caption(f"Group: {latest_group}{cond_str} | Win: #{window_idx:05d}")
    if latest_role_note:
        st.caption(f"_{latest_role_note}_")
    st.markdown('</div>', unsafe_allow_html=True)

with kpi2:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    health_delta = f"{latest_health - 100.0:.1f}%" if latest_health < 100.0 else "0.0%"
    st.metric("Health Condition", f"{latest_health:.1f}%", delta=health_delta, delta_color="normal")
    st.caption("Display mapping (50% at threshold)")
    st.markdown('</div>', unsafe_allow_html=True)

with kpi3:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    score_delta = f"{latest_score - threshold:+.2f} vs Thresh"
    st.metric("Anomaly Score", f"{latest_score:.2f}", delta=score_delta, delta_color="inverse")
    st.caption(f"Threshold: {threshold:.2f}")
    st.markdown('</div>', unsafe_allow_html=True)

with kpi4:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    state_badges = {
        0: '<span class="badge-normal">NORMAL (0)</span>',
        1: '<span class="badge-warning">WARNING (1)</span>',
        2: '<span class="badge-alarm">ALARM (2)</span>',
    }
    badge_html = state_badges.get(latest_state, f'<span class="badge-warning">{latest_state}</span>')
    st.markdown(f"**Alarm State Machine**<br>{badge_html}", unsafe_allow_html=True)
    st.caption("3-window debounce & recovery")
    st.markdown('</div>', unsafe_allow_html=True)

with kpi5:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Inference Latency", f"{latest_latency:.0f} µs")
    plc_status = "🟢 ONLINE" if plc_tags is not None else "🔴 OFFLINE"
    st.caption(f"PLC Simulator: {plc_status}")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Main Section: Timeline and PLC registers
col_chart, col_plc = st.columns([2, 1])

with col_chart:
    st.subheader("📈 Streaming Anomaly Score Timeline")
    if not live_df.empty:
        chart_data = live_df.copy()
        chart_data["Threshold"] = threshold
        chart_data["Window"] = chart_data.index
        st.line_chart(
            chart_data.set_index("Window")[["anomaly_score", "Threshold"]],
            height=320,
            use_container_width=True,
        )
    else:
        st.info("No streaming data recorded yet in `results/demo/live.csv`. Start the edge demo runner to view live timelines.")

with col_plc:
    st.subheader("🏭 PLC Modbus TCP Monitor")
    if plc_tags is not None:
        rms_i1_plc = plc_tags.get("rms_i1", 0.0)
        temp_plc = plc_tags.get("temp", 0.0)
        role_code_plc = plc_tags.get("role_code", 0)
        role_desc_map = {0: "0 (TEST)", 1: "1 (VALIDATION)", 2: "2 (TRAINING)"}
        plc_table = pd.DataFrame([
            {"Register / Coil": "HR0: Heartbeat", "Value": plc_tags["heartbeat"], "Description": "Cyclic 16-bit scan counter"},
            {"Register / Coil": "HR1: Window Counter", "Value": plc_tags["window_index"], "Description": "Stream window index % 65536"},
            {"Register / Coil": "HR2: Health Condition (x10)", "Value": int(plc_tags["health_pct"] * 10), "Description": f"{plc_tags['health_pct']:.1f}%"},
            {"Register / Coil": "HR3: Anomaly Score (x100)", "Value": int(plc_tags["anomaly_score"] * 100), "Description": f"{plc_tags['anomaly_score']:.2f}"},
            {"Register / Coil": "HR4: Alarm State", "Value": plc_tags["alarm_state"], "Description": {0: "NORMAL", 1: "WARNING", 2: "ALARM"}.get(plc_tags["alarm_state"], "")},
            {"Register / Coil": "HR5: Latency (µs)", "Value": plc_tags["latency_us"], "Description": "Measured window latency"},
            {"Register / Coil": "HR6: Current RMS×1000", "Value": int(round(rms_i1_plc * 1000)), "Description": f"Phase 1 RMS={rms_i1_plc:.3f} (context only)"},
            {"Register / Coil": "HR7: Temperature×10", "Value": int(round(temp_plc * 10)), "Description": f"Temp={temp_plc:.1f} units not stated; 1 Hz (context only)"},
            {"Register / Coil": "HR8: Role Code", "Value": role_code_plc, "Description": role_desc_map.get(role_code_plc, str(role_code_plc))},
            {"Register / Coil": "Coil 0: Alarm Bit", "Value": "ON" if plc_tags["alarm_coil"] else "OFF", "Description": "Asserted when State == 2"},
            {"Register / Coil": "Coil 1: Maintenance Req", "Value": "TRIGGERED" if plc_tags["maintenance_request"] else "CLEAR", "Description": "Latched if Alarm >= 2s"},
        ])
        st.table(plc_table.set_index("Register / Coil"))
    else:
        st.warning(f"PLC Simulator is currently disconnected at `{plc_host}:{plc_port}`. Start `src/plc/plc_simulator.py` to activate live Modbus registers.")

# ── Context Signals Section ───────────────────────────────────────────────────
st.markdown("---")
st.subheader("📡 Context signals for the same window (not used in the anomaly decision)")
st.markdown(
    """
    <div class="context-banner">
        ℹ️ Phase current and temperature are read from the <strong>same recording file and the same 0.25 s window</strong>
        as the vibration signal. They are shown here for situational awareness only and do
        <strong>not</strong> influence the anomaly score, health percentage, alarm state or decision threshold.
        Temperature assumption: one sample per ~1 second (nominal 1 Hz; 4–5 samples per recording).
        Units not stated in file.
    </div>
    """,
    unsafe_allow_html=True,
)

ctx_col1, ctx_col2, ctx_col3 = st.columns([2, 1, 1])

with ctx_col1:
    st.markdown("**Phase Current RMS over recent windows**")
    if not live_df.empty and "rms_i1" in live_df.columns:
        ctx_chart = live_df.copy()
        ctx_chart["Window"] = ctx_chart.index
        ctx_chart["rms_i1"] = pd.to_numeric(ctx_chart["rms_i1"], errors="coerce")
        ctx_chart["rms_i2"] = pd.to_numeric(ctx_chart["rms_i2"], errors="coerce")
        valid = ctx_chart[["rms_i1", "rms_i2"]].dropna(how="all")
        if not valid.empty:
            st.line_chart(
                ctx_chart.set_index("Window")[["rms_i1", "rms_i2"]],
                height=220,
                use_container_width=True,
            )
        else:
            st.info("No current data yet (context columns not present in this CSV batch).")
    else:
        st.info("No current data yet. Context columns appear after the first window from the updated runner.")

with ctx_col2:
    st.markdown("**Latest Current RMS**")
    latest_rms_i1 = float("nan")
    latest_rms_i2 = float("nan")
    if not live_df.empty and "rms_i1" in live_df.columns:
        latest_rms_i1 = _safe_float(live_df["rms_i1"].dropna().iloc[-1] if not live_df["rms_i1"].dropna().empty else float("nan"))
        latest_rms_i2 = _safe_float(live_df["rms_i2"].dropna().iloc[-1] if not live_df["rms_i2"].dropna().empty else float("nan"))
    if plc_tags is not None and "rms_i1" in plc_tags:
        latest_rms_i1 = plc_tags["rms_i1"]
    rms1_str = f"{latest_rms_i1:.4f}" if not math.isnan(latest_rms_i1) else "—"
    rms2_str = f"{latest_rms_i2:.4f}" if not math.isnan(latest_rms_i2) else "—"
    st.metric("RMS Phase 1", rms1_str)
    st.metric("RMS Phase 2", rms2_str)

with ctx_col3:
    st.markdown("**Latest Temperature**")
    latest_temp = float("nan")
    if not live_df.empty and "temp" in live_df.columns:
        temp_series = pd.to_numeric(live_df["temp"], errors="coerce").dropna()
        if not temp_series.empty:
            latest_temp = float(temp_series.iloc[-1])
    if plc_tags is not None and "temp" in plc_tags and plc_tags["temp"] != 0.0:
        latest_temp = plc_tags["temp"]
    temp_str = f"{latest_temp:.2f}" if not math.isnan(latest_temp) else "—"
    st.metric("Temperature", temp_str)
    st.caption("units not stated in file; 1 Hz, 4 to 5 samples per recording")

# ── Collapsible Per-Bearing Playlist Summary ──────────────────────────────────
if SUMMARY_CSV.exists():
    try:
        summary_df = pd.read_csv(SUMMARY_CSV)
        if not summary_df.empty:
            st.markdown("---")
            with st.expander("📊 Playlist Execution Summary (Per-Bearing / Per-Condition)", expanded=True):
                st.markdown("> **Note:** Detection performance is reported only for **TEST** bearings.")
                st.caption("One recording per bearing/condition. Not a performance measure; see engine_p2_eval.csv for the full test result.")
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
    except Exception as exc:
        pass

# Bottom Section: Recent CSV log
st.subheader("📋 Recent Stream Windows (live.csv)")
if not live_df.empty:
    st.dataframe(
        live_df.tail(15).sort_index(ascending=False),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.text("Waiting for stream events...")

# Auto refresh handler
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()
