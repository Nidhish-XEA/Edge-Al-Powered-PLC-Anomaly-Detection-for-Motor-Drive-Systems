"""Pure helper functions for the Bearing Condition Monitor dashboard.

These functions build Altair chart specifications, compute display values,
and format mode/status text.  They have NO Streamlit dependency and can be
imported and unit-tested without a running Streamlit session.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
import re
import textwrap
from typing import Any

import altair as alt
import pandas as pd


def html_block(s: str) -> str:
    """Format an HTML string so it has NO leading indentation and NO blank lines.
    
    This ensures Streamlit markdown never interprets indented lines as Markdown code blocks.
    """
    lines = [line.strip() for line in s.splitlines()]
    return "\n".join(line for line in lines if line)


# ── colour constants ──────────────────────────────────────────────────────────
STATE_COLOURS = {"NORMAL": "#10b981", "WARNING": "#f59e0b", "ALARM": "#ef4444"}
STATE_DOMAIN = list(STATE_COLOURS.keys())
STATE_RANGE  = list(STATE_COLOURS.values())


# ── dataframe prep ────────────────────────────────────────────────────────────

def prepare_plot_df(df: pd.DataFrame, threshold_default: float = 18.95) -> pd.DataFrame:
    """Add computed columns needed by all charts.

    * ``time_sec`` – (window_index − 1) × 0.25, **restarted at 0** for every
      recording change.
    * ``state_label`` – NORMAL / WARNING / ALARM.
    * ``boundary`` – True at the first row of each new recording.
    * ``rec_label`` – "<bearing> (<condition>)" for boundary annotation.
    """
    if df.empty:
        return df
    out = df.copy()
    out["anomaly_score"] = pd.to_numeric(out.get("anomaly_score"), errors="coerce")
    out["threshold"] = pd.to_numeric(
        out.get("threshold", threshold_default), errors="coerce"
    ).fillna(threshold_default)
    out["health_pct"] = pd.to_numeric(out.get("health_pct", 100.0), errors="coerce")
    out["alarm_state"] = (
        pd.to_numeric(out.get("alarm_state", 0), errors="coerce").fillna(0).astype(int)
    )
    out["state_label"] = (
        out["alarm_state"].map({0: "NORMAL", 1: "WARNING", 2: "ALARM"}).fillna("NORMAL")
    )

    # Compute per-recording time_sec: (window_index - 1) * 0.25, restart at 0
    w_idx = pd.to_numeric(out["window_index"], errors="coerce").fillna(1)
    out["time_sec"] = (w_idx - 1) * 0.25

    # Detect recording boundaries and restart time_sec
    if "recording" in out.columns and len(out) > 1:
        rec_series = out["recording"].astype(str)
        boundary = rec_series != rec_series.shift(1)
        boundary.iloc[0] = False
        out["boundary"] = boundary

        # Restart time_sec at 0 for each recording
        groups = boundary.cumsum()
        out["time_sec"] = out.groupby(groups)["time_sec"].transform(
            lambda s: (pd.to_numeric(df.loc[s.index, "window_index"], errors="coerce").fillna(1) - 1) * 0.25
        )
        # Recalculate: within each group, start from 0
        for g in groups.unique():
            mask = groups == g
            vals = pd.to_numeric(df.loc[mask, "window_index"], errors="coerce").fillna(1)
            out.loc[mask, "time_sec"] = (vals - vals.iloc[0]) * 0.25
    else:
        out["boundary"] = False

    bearing_col = out["bearing"].astype(str) if "bearing" in out.columns else pd.Series("", index=out.index)
    cond_col = out["condition"].astype(str) if "condition" in out.columns else pd.Series("", index=out.index)
    out["rec_label"] = bearing_col + " (" + cond_col + ")"

    out["row_order"] = range(len(out))
    return out


# ── score chart ───────────────────────────────────────────────────────────────

def build_score_chart(df_plot: pd.DataFrame, height: int = 260) -> alt.LayerChart:
    """Build the anomaly-score timeline chart.

    X axis: 'Time in recording (s)', with vertical rules where recording changes.
    Legend: above the chart, horizontal, left-aligned.
    Threshold: dashed line with text label at right end.
    """
    color_scale = alt.Scale(domain=STATE_DOMAIN, range=STATE_RANGE)

    base = alt.Chart(df_plot).encode(
        x=alt.X("time_sec:Q", title="Time in recording (s)"),
    )

    score_line = base.mark_line(color="#60a5fa", strokeWidth=2).encode(
        y=alt.Y("anomaly_score:Q", title="Anomaly Score", scale=alt.Scale(zero=False)),
    )

    score_points = base.mark_circle(size=45).encode(
        y=alt.Y("anomaly_score:Q"),
        color=alt.Color(
            "state_label:N",
            scale=color_scale,
            legend=alt.Legend(title="State", orient="top", direction="horizontal"),
        ),
        tooltip=[
            alt.Tooltip("bearing:N", title="Bearing"),
            alt.Tooltip("condition:N", title="Condition"),
            alt.Tooltip("time_sec:Q", title="Time in Rec (s)", format=".2f"),
            alt.Tooltip("anomaly_score:Q", title="Anomaly Score", format=".2f"),
            alt.Tooltip("threshold:Q", title="Threshold", format=".2f"),
            alt.Tooltip("health_pct:Q", title="Health (%)", format=".1f"),
            alt.Tooltip("state_label:N", title="Alarm State"),
        ],
    )

    # Threshold dashed line
    thresh_val = float(df_plot["threshold"].iloc[0]) if not df_plot.empty else 18.95
    thresh_line = alt.Chart(pd.DataFrame({"y": [thresh_val]})).mark_rule(
        color="#f87171", strokeDash=[6, 4], strokeWidth=1.5
    ).encode(y="y:Q")

    # Threshold label at right end
    thresh_text = alt.Chart(pd.DataFrame({
        "x": [float(df_plot["time_sec"].max())] if not df_plot.empty else [0],
        "y": [thresh_val],
        "label": [f"T={thresh_val:.2f}"],
    })).mark_text(
        align="right", baseline="bottom", dx=-4, dy=-4,
        color="#f87171", fontSize=11, fontWeight="bold",
    ).encode(x="x:Q", y="y:Q", text="label:N")

    # Vertical rules at recording boundaries
    boundary_df = df_plot[df_plot["boundary"] == True]  # noqa: E712
    layers = [score_line, score_points, thresh_line, thresh_text]

    if not boundary_df.empty:
        vrules = alt.Chart(boundary_df).mark_rule(
            color="#94a3b8", strokeDash=[4, 4], strokeWidth=1,
        ).encode(x="time_sec:Q")

        vrule_labels = alt.Chart(boundary_df).mark_text(
            align="left", baseline="top", dx=4, dy=4,
            color="#94a3b8", fontSize=10,
        ).encode(x="time_sec:Q", y=alt.value(0), text="rec_label:N")

        layers.extend([vrules, vrule_labels])

    return alt.layer(*layers).properties(height=height)


# ── state strip ───────────────────────────────────────────────────────────────

def build_state_strip(df_plot: pd.DataFrame) -> alt.Chart:
    """Thin colour strip: one tick per window, NORMAL/WARNING/ALARM coloured."""
    color_scale = alt.Scale(domain=STATE_DOMAIN, range=STATE_RANGE)
    return alt.Chart(df_plot).mark_rect(height=10).encode(
        x=alt.X("time_sec:Q", axis=alt.Axis(labels=False, ticks=False, title=None)),
        color=alt.Color("state_label:N", scale=color_scale, legend=None),
        tooltip=[
            alt.Tooltip("bearing:N", title="Bearing"),
            alt.Tooltip("window_index:Q", title="Window #"),
            alt.Tooltip("state_label:N", title="State"),
        ],
    ).properties(height=14)


# ── current RMS chart ─────────────────────────────────────────────────────────

def build_current_chart(df_plot: pd.DataFrame, height: int = 180) -> alt.Chart | None:
    """Phase current RMS line chart (phase 1 & 2)."""
    if df_plot.empty or "rms_i1" not in df_plot.columns:
        return None
    c_plot = df_plot.copy()
    c_plot["rms_i1"] = pd.to_numeric(c_plot["rms_i1"], errors="coerce")
    c_plot["rms_i2"] = pd.to_numeric(c_plot.get("rms_i2"), errors="coerce")

    melted = c_plot.melt(
        id_vars=["time_sec"],
        value_vars=["rms_i1", "rms_i2"],
        var_name="Phase",
        value_name="Current_RMS",
    ).dropna()

    if melted.empty:
        return None

    return alt.Chart(melted).mark_line(strokeWidth=1.8).encode(
        x=alt.X("time_sec:Q", title="Time in recording (s)"),
        y=alt.Y("Current_RMS:Q", title="Current RMS (units not stated in file)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "Phase:N",
            scale=alt.Scale(domain=["rms_i1", "rms_i2"], range=["#38bdf8", "#818cf8"]),
            legend=alt.Legend(title="Channel", orient="top", direction="horizontal"),
        ),
        tooltip=[
            alt.Tooltip("time_sec:Q", title="Time in Rec (s)", format=".2f"),
            alt.Tooltip("Phase:N", title="Channel"),
            alt.Tooltip("Current_RMS:Q", title="RMS", format=".4f"),
        ],
    ).properties(height=height)


# ── temperature chart ─────────────────────────────────────────────────────────

def build_temp_chart(df_plot: pd.DataFrame, height: int = 180) -> alt.Chart | None:
    """Step-line temperature chart."""
    if df_plot.empty or "temp" not in df_plot.columns:
        return None
    t_plot = df_plot.copy()
    t_plot["temp"] = pd.to_numeric(t_plot["temp"], errors="coerce")
    valid_t = t_plot.dropna(subset=["temp"])
    if valid_t.empty:
        return None

    return alt.Chart(valid_t).mark_line(
        interpolate="step-after", color="#fb923c", strokeWidth=2
    ).encode(
        x=alt.X("time_sec:Q", title="Time in recording (s)"),
        y=alt.Y("temp:Q", title="Temperature (units not stated in file)", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("time_sec:Q", title="Time in Rec (s)", format=".2f"),
            alt.Tooltip("temp:Q", title="Temperature", format=".2f"),
        ],
    ).properties(height=height)


# ── mode / status text ────────────────────────────────────────────────────────

def _format_mem(raw: Any) -> str:
    """Convert memory strings like '512m' to '512 MB'."""
    if raw is None:
        return "512 MB"
    s = str(raw).strip().lower()
    if s.endswith("m"):
        return f"{s[:-1]} MB"
    if s.endswith("g"):
        return f"{s[:-1]} GB"
    return str(raw)


def compute_mode_text(
    run_info: dict,
    stream_live: bool,
) -> dict[str, str]:
    """Return dict with keys: chip_text, info_bar, last_run_text.

    When stream_live is False, chip_text = 'Stream idle' and the info bar
    shows a 'no data' message; last_run_text gives the previous run summary.
    """
    mode_val = run_info.get("mode", "native") if run_info else "native"
    cpus_val = run_info.get("cpus")
    mem_raw = run_info.get("memory_limit")
    mem_str = _format_mem(mem_raw)
    cpus_str = f"{cpus_val} CPU" if cpus_val else "1 CPU"
    started = run_info.get("started_at", "") if run_info else ""

    if mode_val == "docker":
        run_desc = f"Docker, {cpus_str}, {mem_str}"
        info_live = (
            f"Anomaly detection only. Fault type not classified. "
            f"Edge emulation: Docker container, {cpus_str}, {mem_str}. "
            f"Not real edge hardware."
        )
    else:
        run_desc = "Desktop"
        info_live = (
            "Anomaly detection only. Fault type not classified. "
            "Desktop emulation. Not real edge hardware."
        )

    if stream_live:
        return {
            "chip_text": run_desc,
            "info_bar": info_live,
            "last_run_text": "",
        }
    else:
        last_run = f"Last run: {run_desc}" if run_info else ""
        if started:
            last_run += f", started {started}"
        return {
            "chip_text": "Stream idle",
            "info_bar": (
                "Anomaly detection only. Fault type not classified. "
                "Not real edge hardware."
            ),
            "last_run_text": last_run,
        }


def parse_iso_timestamp(ts_str: str) -> datetime | None:
    """Parse ISO 8601 timestamp string into a timezone-aware datetime.
    
    If the string lacks an offset/timezone, it is treated as local time.
    """
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        # datetime.fromisoformat handles '+05:30', 'Z', etc. in Python 3.11+
        # Handle trailing Z
        s = ts_str.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            # Treat offset-less legacy timestamp as local time
            dt = dt.astimezone()
        return dt
    except Exception:
        return None


def is_stream_live(df: pd.DataFrame, now: datetime | None = None) -> bool:
    """True if the last timestamp in live data is less than 10 s old."""
    if df.empty or "timestamp" not in df.columns:
        return False
    try:
        ts_val = df["timestamp"].iloc[-1]
        last_dt = parse_iso_timestamp(str(ts_val))
        if last_dt is None:
            return False
        if now is None:
            now = datetime.now().astimezone()
        elif now.tzinfo is None:
            now = now.astimezone()
        delta = (now - last_dt).total_seconds()
        return 0.0 <= delta < 10.0
    except Exception:
        return False


# ── state badge HTML ──────────────────────────────────────────────────────────

def state_badge_html(state: int) -> str:
    """Return an HTML badge span for alarm state 0/1/2."""
    badges = {
        0: '<span class="badge badge-normal">NORMAL</span>',
        1: '<span class="badge badge-warning">WARNING</span>',
        2: '<span class="badge badge-alarm">ALARM</span>',
    }
    return badges.get(state, f'<span class="badge badge-warning">{state}</span>')


def state_strip_legend_html() -> str:
    """Tiny inline legend for the state strip."""
    return (
        '<span style="font-size:0.7rem;color:#94a3b8;">'
        '<span style="color:#10b981;">■</span> NORMAL '
        '<span style="color:#f59e0b;">■</span> WARNING '
        '<span style="color:#ef4444;">■</span> ALARM'
        '</span>'
    )
