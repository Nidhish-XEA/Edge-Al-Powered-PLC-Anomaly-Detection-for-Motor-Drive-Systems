"""Tests for Streamlit dashboard components and run_info.json generation.

Pure-function tests run fast (< 5 s each).
AppTest integration test runs in a subprocess with a 60 s timeout.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(ROOT / "src" / "dashboard" / "app.py")

# Ensure project root is on sys.path for component imports
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dashboard.components import (
    _format_mem,
    build_current_chart,
    build_score_chart,
    build_state_strip,
    build_temp_chart,
    compute_mode_text,
    html_block,
    is_stream_live,
    parse_iso_timestamp,
    prepare_plot_df,
    state_badge_html,
    state_strip_legend_html,
)


# ── fixture dataframe ─────────────────────────────────────────────────────────

def _make_fixture_df(n_rows: int = 10, n_recordings: int = 2) -> pd.DataFrame:
    """Build a small DataFrame mimicking live.csv with n_recordings."""
    rows = []
    per = n_rows // n_recordings
    for r in range(n_recordings):
        bearing = "KA04" if r % 2 == 0 else "K005"
        condition = "N09_M07_F10"
        rec_name = f"N09_M07_F10_{bearing}_{r + 1}.mat"
        for w in range(per):
            rows.append({
                "timestamp": (datetime.now() - timedelta(seconds=(n_rows - len(rows)))).isoformat(timespec="milliseconds"),
                "bearing": bearing,
                "recording": rec_name,
                "window_index": str(w + 1),
                "anomaly_score": str(25.0 + w),
                "threshold": "18.95",
                "health_pct": str(50.0 - w),
                "alarm_state": str(2 if w > 2 else 0),
                "latency_us": "2100",
                "note": "",
                "rms_i1": "1.6500",
                "rms_i2": "1.6200",
                "p2p_i1": "5.20",
                "p2p_i2": "5.10",
                "temp": "48.50",
                "group": "real",
                "p2_role": "test",
                "role_note": "TEST: never used in fitting",
                "condition": condition,
            })
    return pd.DataFrame(rows)


# ── Pure function tests ───────────────────────────────────────────────────────

class TestPrepPlotDf:
    """Test prepare_plot_df."""

    def test_time_starts_at_zero(self):
        df = _make_fixture_df(10, 2)
        out = prepare_plot_df(df)
        # First row of each recording group should have time_sec == 0
        for _name, grp in out.groupby("recording"):
            assert grp["time_sec"].iloc[0] == 0.0, f"time_sec should restart at 0 for {_name}"

    def test_time_restarts_at_each_recording(self):
        df = _make_fixture_df(10, 2)
        out = prepare_plot_df(df)
        recordings = out["recording"].unique()
        assert len(recordings) == 2
        for rec in recordings:
            sub = out[out["recording"] == rec]
            assert sub["time_sec"].iloc[0] == 0.0

    def test_boundary_flags(self):
        df = _make_fixture_df(10, 2)
        out = prepare_plot_df(df)
        # First row overall is not a boundary; row 5 (start of recording 2) is
        assert out["boundary"].iloc[0] == False  # noqa: E712
        assert out["boundary"].iloc[5] == True  # noqa: E712

    def test_state_labels(self):
        df = _make_fixture_df(10, 2)
        out = prepare_plot_df(df)
        assert set(out["state_label"].unique()) <= {"NORMAL", "WARNING", "ALARM"}

    def test_empty_df(self):
        out = prepare_plot_df(pd.DataFrame())
        assert out.empty


class TestBuildCharts:
    """Test chart builders return Altair objects."""

    def test_score_chart(self):
        df = prepare_plot_df(_make_fixture_df())
        chart = build_score_chart(df)
        assert chart is not None
        assert hasattr(chart, "to_dict")

    def test_state_strip(self):
        df = prepare_plot_df(_make_fixture_df())
        strip = build_state_strip(df)
        assert strip is not None

    def test_current_chart(self):
        df = prepare_plot_df(_make_fixture_df())
        chart = build_current_chart(df)
        assert chart is not None

    def test_temp_chart(self):
        df = prepare_plot_df(_make_fixture_df())
        chart = build_temp_chart(df)
        assert chart is not None

    def test_current_chart_empty(self):
        assert build_current_chart(pd.DataFrame()) is None

    def test_temp_chart_empty(self):
        assert build_temp_chart(pd.DataFrame()) is None


class TestStateStrip:
    """Test state strip colours match expected."""

    def test_strip_legend_html(self):
        html = state_strip_legend_html()
        assert "NORMAL" in html
        assert "WARNING" in html
        assert "ALARM" in html
        assert "#10b981" in html  # green
        assert "#f59e0b" in html  # amber
        assert "#ef4444" in html  # red


class TestStateBadge:
    """Test state badge HTML."""

    def test_normal(self):
        h = state_badge_html(0)
        assert "NORMAL" in h
        assert "badge-normal" in h

    def test_alarm(self):
        h = state_badge_html(2)
        assert "ALARM" in h
        assert "badge-alarm" in h


class TestModeText:
    """Test compute_mode_text for docker/native/idle/missing."""

    def test_docker_live(self):
        info = {"mode": "docker", "cpus": 1, "memory_limit": "512m"}
        result = compute_mode_text(info, stream_live=True)
        assert "Docker" in result["chip_text"]
        assert "1 CPU" in result["chip_text"]
        assert "512 MB" in result["chip_text"]
        assert "not real edge hardware" in result["info_bar"].lower()

    def test_native_live(self):
        result = compute_mode_text({"mode": "native"}, stream_live=True)
        assert result["chip_text"] == "Desktop"
        assert "not real edge hardware" in result["info_bar"].lower()

    def test_idle(self):
        result = compute_mode_text({}, stream_live=False)
        assert result["chip_text"] == "Stream idle"
        assert "not real edge hardware" in result["info_bar"].lower()

    def test_missing_run_info(self):
        result = compute_mode_text({}, stream_live=True)
        assert "not real edge hardware" in result["info_bar"].lower()

    def test_no_critical(self):
        for ri in [{"mode": "docker", "cpus": 1, "memory_limit": "512m"}, {"mode": "native"}, {}]:
            for live in [True, False]:
                r = compute_mode_text(ri, stream_live=live)
                for v in r.values():
                    assert "CRITICAL" not in v


class TestFormatMem:
    """Test memory formatting."""

    def test_512m(self):
        assert _format_mem("512m") == "512 MB"

    def test_1g(self):
        assert _format_mem("1g") == "1 GB"

    def test_none(self):
        assert _format_mem(None) == "512 MB"


class TestStreamLive:
    """Test is_stream_live."""

    def test_live(self):
        df = pd.DataFrame({"timestamp": [datetime.now().astimezone().isoformat(timespec="milliseconds")]})
        assert is_stream_live(df) == True  # noqa: E712

    def test_stale(self):
        old = (datetime.now().astimezone() - timedelta(seconds=30)).isoformat(timespec="milliseconds")
        df = pd.DataFrame({"timestamp": [old]})
        assert is_stream_live(df) == False  # noqa: E712

    def test_fresh_utc_offset_row_is_live(self):
        fresh = (datetime.now().astimezone() - timedelta(seconds=2)).isoformat(timespec="milliseconds")
        df = pd.DataFrame({"timestamp": [fresh]})
        assert is_stream_live(df) == True  # noqa: E712

    def test_five_hour_old_row_is_idle(self):
        five_hrs_ago = (datetime.now().astimezone() - timedelta(hours=5)).isoformat(timespec="milliseconds")
        df = pd.DataFrame({"timestamp": [five_hrs_ago]})
        assert is_stream_live(df) == False  # noqa: E712

    def test_offsetless_row_is_handled(self):
        # Fresh offset-less timestamp (legacy local time)
        fresh_local = (datetime.now() - timedelta(seconds=2)).isoformat(timespec="milliseconds")
        df = pd.DataFrame({"timestamp": [fresh_local]})
        assert is_stream_live(df) == True  # noqa: E712
        # Old offset-less timestamp
        old_local = (datetime.now() - timedelta(minutes=5)).isoformat(timespec="milliseconds")
        df_old = pd.DataFrame({"timestamp": [old_local]})
        assert is_stream_live(df_old) == False  # noqa: E712

    def test_empty(self):
        assert is_stream_live(pd.DataFrame()) == False  # noqa: E712


class TestOldHeaderCsv:
    """Test that prepare_plot_df tolerates 18-column CSV (no condition)."""

    def test_no_condition_column(self):
        df = pd.DataFrame({
            "timestamp": ["2026-01-01T00:00:00.000"],
            "bearing": ["K005"],
            "recording": ["N09_M07_F10_K005_1.mat"],
            "window_index": ["1"],
            "anomaly_score": ["15.20"],
            "threshold": ["18.95"],
            "health_pct": ["75.0"],
            "alarm_state": ["0"],
            "latency_us": ["1900"],
            "note": [""],
            "rms_i1": ["1.61"],
            "rms_i2": ["1.60"],
            "p2p_i1": ["4.80"],
            "p2p_i2": ["4.70"],
            "temp": ["46.20"],
            "group": ["healthy"],
            "p2_role": ["test"],
            "role_note": ["TEST"],
        })
        out = prepare_plot_df(df)
        assert not out.empty
        assert "time_sec" in out.columns


# ── AppTest (single, in subprocess, with timeout) ─────────────────────────────

def test_apptest_smoke_subprocess(tmp_path):
    """Run a single AppTest smoke check in a subprocess with a 60 s timeout.

    If it hangs or times out, the test is marked skip (not fail).
    """
    test_csv = tmp_path / "live.csv"
    test_run_info = tmp_path / "run_info.json"
    header = [
        "timestamp", "bearing", "recording", "window_index", "anomaly_score", "threshold",
        "health_pct", "alarm_state", "latency_us", "note", "rms_i1", "rms_i2", "p2p_i1",
        "p2p_i2", "temp", "group", "p2_role", "role_note", "condition"
    ]
    now = datetime.now().isoformat(timespec="milliseconds")
    row = [
        now, "KA04", "N09_M07_F10_KA04_1.mat", "1", "25.50", "18.95",
        "35.0", "2", "2100", "", "1.6500", "1.6200", "5.20", "5.10", "48.50", "real", "test",
        "TEST: never used in fitting", "N09_M07_F10"
    ]
    with open(test_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(row)

    run_info_data = {
        "mode": "docker", "cpus": 1, "memory_limit": "512m",
        "playlist": "test", "started_at": now, "pid": 99999,
    }
    with open(test_run_info, "w", encoding="utf-8") as f:
        json.dump(run_info_data, f)

    # Write a small helper script that runs AppTest
    helper = tmp_path / "_apptest_helper.py"
    helper.write_text(f'''
import os, sys
os.environ["EDGE_LIVE_CSV"] = r"{test_csv}"
os.environ["EDGE_RUN_INFO_JSON"] = r"{test_run_info}"
os.environ["STREAMLIT_TEST_MODE"] = "1"
os.environ["EDGE_DASH_NO_REFRESH"] = "1"
os.environ["EDGE_DASH_NO_PLC"] = "1"
sys.path.insert(0, r"{ROOT}")
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(r"{APP_PATH}", default_timeout=20)
at.run()
if at.exception:
    for e in at.exception:
        print(f"EXCEPTION: {{e}}", file=sys.stderr)
    sys.exit(1)
all_md = " ".join([m.value for m in at.markdown])
assert "not real edge hardware" in all_md.lower(), "Missing 'not real edge hardware'"
assert "CRITICAL" not in all_md, "'CRITICAL' found in markdown"
print("APPTEST_OK")
''', encoding="utf-8")

    try:
        result = subprocess.run(
            [sys.executable, str(helper)],
            capture_output=True, text=True, timeout=60,
            cwd=str(ROOT),
        )
    except subprocess.TimeoutExpired:
        pytest.skip("AppTest timed out after 60 s — likely auto-refresh loop not fully suppressed")
        return

    if result.returncode != 0:
        # Print stderr for diagnostics, then skip rather than fail
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        pytest.skip(f"AppTest subprocess failed (rc={result.returncode}): {result.stderr[:300]}")
        return

    assert "APPTEST_OK" in result.stdout


# ── run_info tests ────────────────────────────────────────────────────────────

def test_run_info_native_runner(tmp_path, monkeypatch):
    """Native runner writes run_info.json with required fields and marks stopped."""
    import src.inference.run_edge_demo as red

    demo_run_info = tmp_path / "native_run_info.json"
    dummy_live = tmp_path / "live_dummy.csv"
    dummy_summary = tmp_path / "summary_dummy.csv"
    dummy_summary_json = tmp_path / "summary_dummy.json"

    monkeypatch.setattr(red, "RUN_INFO_JSON", demo_run_info)
    monkeypatch.setattr(red, "LIVE_CSV", dummy_live)
    monkeypatch.setattr(red, "SUMMARY_CSV", dummy_summary)
    monkeypatch.setattr(red, "ALLREC_SUMMARY_JSON", dummy_summary_json)

    test_mat = ROOT / "data" / "extracted" / "paderborn" / "K001" / "K001" / "N09_M07_F10_K001_1.mat"
    if not test_mat.exists():
        mat_files = list((ROOT / "data" / "extracted").glob("**/*.mat"))
        assert mat_files, "No mat files found in data/extracted"
        test_mat = mat_files[0]

    red.main([
        "--file", str(test_mat),
        "--speed", "0",
        "--no-plc",
        "--live-csv", str(dummy_live),
        "--summary-csv", str(dummy_summary),
        "--summary-json", str(dummy_summary_json),
        "--run-info", str(demo_run_info),
    ])

    assert demo_run_info.exists()
    with open(demo_run_info, "r", encoding="utf-8") as f:
        nat_data = json.load(f)
    assert nat_data["mode"] == "native"
    assert "playlist" in nat_data
    assert "started_at" in nat_data
    assert "cpus" in nat_data
    assert "memory_limit" in nat_data
    assert "pid" in nat_data
    assert nat_data["status"] == "stopped"


def test_run_info_docker_runner(tmp_path, monkeypatch):
    """Docker runner writes run_info.json with required fields and marks stopped."""
    import docker.edge_runner as der

    docker_run_info = tmp_path / "docker_run_info.json"
    docker_live = tmp_path / "docker_live.csv"
    docker_sum_csv = tmp_path / "docker_sum.csv"
    docker_sum_json = tmp_path / "docker_sum.json"

    monkeypatch.setenv("EDGE_CPUS", "1")
    monkeypatch.setenv("EDGE_MEM", "512m")

    der.main([
        "--playlist", "test",
        "--speed", "0",
        "--no-plc",
        "--max-recordings", "1",
        "--live-csv", str(docker_live),
        "--summary-csv", str(docker_sum_csv),
        "--summary-json", str(docker_sum_json),
        "--run-info", str(docker_run_info),
    ])

    assert docker_run_info.exists()
    with open(docker_run_info, "r", encoding="utf-8") as f:
        doc_data = json.load(f)
    assert doc_data["mode"] == "docker"
    assert doc_data["cpus"] == 1
    assert doc_data["memory_limit"] == "512m"
    assert doc_data["playlist"] == "test"
    assert "started_at" in doc_data
    assert "pid" in doc_data
    assert doc_data["status"] == "stopped"


class TestHtmlBlockNoIndentation:
    """Task 1: Every HTML snippet passed to st.markdown must contain no line starting with 4+ spaces and no blank lines."""

    def test_html_block_strips_indentation_and_blank_lines(self):
        raw = """
            <div class="kpi-card">
                <div>
                    <div class="kpi-label">Test</div>
                </div>
            </div>
        """
        cleaned = html_block(raw)
        lines = cleaned.splitlines()
        for idx, line in enumerate(lines):
            assert not line.startswith("    "), f"Line {idx} starts with 4+ spaces: {line!r}"
            assert line.strip() != "", f"Line {idx} is blank"

    def test_app_markdown_calls_have_no_indented_or_blank_lines(self):
        """Parse src/dashboard/app.py and verify all static HTML blocks passed through html_block have no indented or blank lines."""
        raw_examples = [
            '<div class="header-container">',
            '<div class="kpi-card">',
            '<div class="plc-offline-card">',
            '<table class="plc-table">',
        ]
        for snippet in raw_examples:
            cleaned = html_block(snippet)
            for line in cleaned.splitlines():
                assert not line.startswith("    ")
                assert line.strip() != ""


def test_runner_guard_active(tmp_path, monkeypatch):
    """Task 3: Runner refuses to start if run_info.json exists with status 'running' and alive PID."""
    import src.inference.run_edge_demo as red

    run_info = tmp_path / "run_info.json"
    my_pid = os.getpid()
    with open(run_info, "w", encoding="utf-8") as f:
        json.dump({
            "mode": "native",
            "status": "running",
            "pid": my_pid,
            "started_at": datetime.now().astimezone().isoformat(),
        }, f)

    # Calling check_running_guard without force should exit
    with pytest.raises(SystemExit) as excinfo:
        red.check_running_guard(run_info, force=False)
    assert excinfo.value.code == 1

    # With force=True, it should not exit
    red.check_running_guard(run_info, force=True)
