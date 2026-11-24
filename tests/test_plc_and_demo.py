"""Task B – Integration and Unit Tests for PLC Simulator and Live Demo Pipeline.

Verifies:
  1. PLC Simulator: Starts in background thread, writes HR1..HR5, client reads back matching values.
  2. PLC State & Coil Logic (Stream Time Keyed):
     - Heartbeat increments cyclically.
     - Coil 0 asserts immediately on ALARM (state 2).
     - Coil 1 (Maintenance Request) keys strictly on STREAM TIME (>= 2.0 s of continuous
       ALARM in stream seconds, i.e., >= 8 consecutive windows of 0.25 s), NOT wall-clock time.
     - Speed Invariance: identical maintenance request behavior at speed 4 and speed 0 (unthrottled).
     - Coils 0 and 1 clear immediately on return to NORMAL (0).
  3. End-to-end demo execution on at least 3 whole K005 healthy recordings and 1 damaged (KA04) recording,
     producing live.csv with all required columns and auditing healthy states.
"""
from __future__ import annotations

import csv
from pathlib import Path
import time
import pytest

from src.data.loader import load_recording
from src.inference.edge_engine import EdgeEngine
from src.inference.run_edge_demo import run_recording
from src.plc.plc_simulator import PlcClient, PlcSimulator

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "results" / "models" / "anomaly_vib_v1.npz"


@pytest.fixture(scope="module")
def plc_server():
    """Spin up a PLC simulator on an ephemeral test port."""
    test_port = 5048
    sim = PlcSimulator(port=test_port)
    sim.start(block=False)
    time.sleep(0.3)
    yield test_port
    sim.stop()
    time.sleep(0.2)


def test_plc_register_read_write(plc_server):
    port = plc_server
    client = PlcClient(port=port)
    assert client.connect(), "Failed to connect to test PLC"

    # Write synthetic inference values
    ok = client.write_inference(
        window_index=42,
        anomaly_score=15.75,
        health_pct=58.4,
        alarm_state=1,
        latency_us=450.0,
    )
    assert ok, "write_inference returned False"
    time.sleep(0.15)

    tags = client.read_all()
    assert tags is not None
    assert tags["window_index"] == 42
    assert abs(tags["anomaly_score"] - 15.75) < 0.01
    assert abs(tags["health_pct"] - 58.4) < 0.1
    assert tags["alarm_state"] == 1
    assert tags["latency_us"] == 450
    assert tags["heartbeat"] > 0
    client.close()


def test_plc_alarm_and_maintenance_stream_time(plc_server):
    """Verify maintenance request triggers after >= 2.0 s of continuous ALARM in stream time (8 windows)."""
    port = plc_server
    client = PlcClient(port=port)
    assert client.connect()

    # Reset to normal first
    client.write_inference(0, 5.0, 95.0, 0, 100)
    time.sleep(0.1)

    # 1. Feed 4 windows in ALARM (4 * 0.25s = 1.0s stream time) -> Coil 0 True, Coil 1 False
    for w in range(1, 5):
        client.write_inference(w, 30.0, 20.0, 2, 200)
        time.sleep(0.06)

    tags = client.read_all()
    assert tags["alarm_state"] == 2
    assert tags["alarm_coil"] is True, "Coil 0 should be True during ALARM"
    assert tags["maintenance_request"] is False, "Coil 1 must NOT latch before 2.0 s stream time (only 1.0 s fed)"

    # 2. Feed 4 more windows in ALARM (total 8 windows = 2.0s stream time) -> Coil 1 latches
    for w in range(5, 9):
        client.write_inference(w, 30.0, 20.0, 2, 200)
        time.sleep(0.06)

    tags = client.read_all()
    assert tags["maintenance_request"] is True, "Coil 1 should latch after >= 2.0 s stream time (8 windows in ALARM)"

    # 3. Recover to NORMAL (0) -> Coils clear
    client.write_inference(9, 5.0, 95.0, 0, 100)
    time.sleep(0.12)
    tags = client.read_all()
    assert tags["alarm_state"] == 0
    assert tags["alarm_coil"] is False, "Coil 0 should clear on NORMAL"
    assert tags["maintenance_request"] is False, "Coil 1 should clear on NORMAL"

    client.close()


def test_plc_maintenance_speed_invariance(plc_server):
    """Assert identical maintenance request outcome at fast speeds (speed 4 and unthrottled)."""
    port = plc_server
    client = PlcClient(port=port)
    assert client.connect()

    # Sequence A: 8 windows in ALARM at fast rate (10ms per window, like speed 0)
    client.write_inference(0, 5.0, 95.0, 0, 100)
    time.sleep(0.1)
    for w in range(1, 9):
        client.write_inference(w, 35.0, 10.0, 2, 150)
        time.sleep(0.015)
    time.sleep(0.1)
    tags_fast = client.read_all()
    assert tags_fast["maintenance_request"] is True, "Fast replay (speed 0) failed to trigger maintenance request"

    # Reset
    client.write_inference(10, 5.0, 95.0, 0, 100)
    time.sleep(0.1)

    # Sequence B: 8 windows in ALARM at moderate rate (60ms per window, like speed 4)
    for w in range(11, 19):
        client.write_inference(w, 35.0, 10.0, 2, 150)
        time.sleep(0.06)
    time.sleep(0.1)
    tags_moderate = client.read_all()
    assert tags_moderate["maintenance_request"] is True, "Moderate replay (speed 4) failed to trigger maintenance request"

    # Clear
    client.write_inference(20, 5.0, 95.0, 0, 100)
    time.sleep(0.1)
    tags_clean = client.read_all()
    assert tags_clean["maintenance_request"] is False
    client.close()


def test_end_to_end_demo_live_csv(tmp_path, plc_server):
    """Run >=3 full healthy K005 recordings and 1 damaged recording through the engine."""
    test_csv = tmp_path / "live_test.csv"
    assert MODEL_PATH.exists(), f"Model not found at {MODEL_PATH}"
    engine = EdgeEngine(MODEL_PATH)
    client = PlcClient(port=plc_server)
    assert client.connect()

    k005_files = sorted(list((ROOT / "data" / "extracted" / "paderborn" / "K005").rglob("*.mat")))
    ka04_files = sorted(list((ROOT / "data" / "extracted" / "paderborn" / "KA04").rglob("*.mat")))
    assert len(k005_files) >= 3, f"Expected >= 3 K005 files, found {len(k005_files)}"
    assert ka04_files, "No KA04 files found"

    # Process 3 whole K005 recordings (all windows)
    k005_test_files = k005_files[:3]
    for hf in k005_test_files:
        run_recording(
            engine=engine,
            rec_path=hf,
            plc=client,
            speed=0.0,
            live_csv_path=test_csv,
            chunk_size=1600,
        )

    # Process 1 whole KA04 damaged recording
    damaged_file = ka04_files[0]
    run_recording(
        engine=engine,
        rec_path=damaged_file,
        plc=client,
        speed=0.0,
        live_csv_path=test_csv,
        chunk_size=1600,
    )

    client.close()

    # Verify CSV structure and content
    assert test_csv.exists()
    with test_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected_cols = [
            "timestamp",
            "bearing",
            "recording",
            "window_index",
            "anomaly_score",
            "threshold",
            "health_pct",
            "alarm_state",
            "latency_us",
            "note",
            "rms_i1",
            "rms_i2",
            "p2p_i1",
            "p2p_i2",
            "temp",
            "group",
            "p2_role",
            "role_note",
            "condition",
        ]
        assert reader.fieldnames == expected_cols
        rows = list(reader)

    # 3 K005 recordings x 16 windows + 1 KA04 x 16 windows = 64 windows
    assert len(rows) >= 60, f"Expected >= 60 windows, got {len(rows)}"

    k005_rows = [r for r in rows if r["bearing"] == "K005"]
    ka04_rows = [r for r in rows if r["bearing"] == "KA04"]

    assert len(k005_rows) >= 48, f"Expected >= 48 windows for 3 K005 recordings, got {len(k005_rows)}"
    k005_states = [int(r["alarm_state"]) for r in k005_rows]
    ka04_states = [int(r["alarm_state"]) for r in ka04_rows]

    # Detailed audit of healthy K005
    alarm_k005 = [s for s in k005_states if s == 2]
    warn_k005 = [s for s in k005_states if s == 1]
    normal_k005 = [s for s in k005_states if s == 0]

    print(f"\nAudit of 3 full K005 recordings ({len(k005_states)} windows total):")
    print(f"  NORMAL (0)  : {len(normal_k005)} windows ({len(normal_k005)/len(k005_states)*100:.1f}%)")
    print(f"  WARNING (1) : {len(warn_k005)} windows ({len(warn_k005)/len(k005_states)*100:.1f}%)")
    print(f"  ALARM (2)   : {len(alarm_k005)} windows ({len(alarm_k005)/len(k005_states)*100:.1f}%)")

    # In all 3 recordings, K005 stays strictly in NORMAL
    assert all(s == 0 for s in k005_states), f"K005 had non-zero states: {[s for s in k005_states if s != 0]}"
    assert any(s == 2 for s in ka04_states), "Damaged KA04 should trigger ALARM (2)"


def test_plc_wildcard_host_heartbeat_and_alarm_coil():
    """Simulator bound on 0.0.0.0: HR0 must increment and Coil 0 must follow HR4==2.

    Regression test for the scan-loop bug where connecting to 0.0.0.0 as a
    TCP destination failed on Windows, leaving HR0 frozen and coils unmanaged.
    """
    test_port = 5049
    sim = PlcSimulator(host="0.0.0.0", port=test_port)
    sim.start(block=False)
    time.sleep(0.4)  # allow server to bind and scan loop to connect

    client = PlcClient(host="127.0.0.1", port=test_port)
    assert client.connect(), "Could not connect to simulator on 0.0.0.0"

    # 1. HR0 must be counting (not frozen at 0)
    r1 = client.read_all()
    assert r1 is not None
    hb1 = r1["heartbeat"]
    time.sleep(1.0)
    r2 = client.read_all()
    assert r2 is not None
    hb2 = r2["heartbeat"]
    assert hb2 > hb1, (
        f"Heartbeat did not increment over 1 s on 0.0.0.0 host "
        f"(hb1={hb1}, hb2={hb2}); scan-loop likely failed to connect"
    )

    # 2. Coil 0 must follow HR4 == 2 (ALARM)
    client.write_inference(window_index=1, anomaly_score=30.0,
                           health_pct=20.0, alarm_state=2, latency_us=500)
    time.sleep(0.15)
    r3 = client.read_all()
    assert r3["alarm_state"] == 2
    assert r3["alarm_coil"] is True, (
        "Coil 0 did not assert on ALARM when simulator bound on 0.0.0.0"
    )

    # 3. Coil 0 clears on NORMAL
    client.write_inference(window_index=2, anomaly_score=5.0,
                           health_pct=95.0, alarm_state=0, latency_us=100)
    time.sleep(0.15)
    r4 = client.read_all()
    assert r4["alarm_coil"] is False, "Coil 0 should clear when back to NORMAL"

    client.close()
    sim.stop()
    time.sleep(0.1)



def test_plc_hr6_hr7_context_registers(plc_server):
    """HR6 (rms_i1 x 1000) and HR7 (temp x 10) round-trip correctly.

    Context signals only; do not affect any anomaly-decision registers.
    """
    port = plc_server
    client = PlcClient(port=port)
    assert client.connect()

    # Write known rms_i1 and temp values alongside a normal inference
    rms_i1_val = 2.345      # HR6 = round(2.345 * 1000) = 2345
    temp_val   = 48.62      # HR7 = round(48.62 * 10)   = 486
    ok = client.write_inference(
        window_index=99,
        anomaly_score=10.0,
        health_pct=80.0,
        alarm_state=0,
        latency_us=300.0,
        rms_i1=rms_i1_val,
        temp=temp_val,
    )
    assert ok, "write_inference (with rms_i1/temp) returned False"
    time.sleep(0.15)

    tags = client.read_all()
    assert tags is not None

    # HR1..HR5 must be unaffected
    assert tags["window_index"] == 99
    assert abs(tags["anomaly_score"] - 10.0) < 0.01
    assert tags["alarm_state"] == 0

    # HR6: rms_i1 round-trip within 1 count (0.001 in original units)
    assert abs(tags["rms_i1"] - rms_i1_val) < 0.002, (
        f"HR6 round-trip: expected≈{rms_i1_val:.3f}, got {tags['rms_i1']:.3f}"
    )

    # HR7: temp round-trip within 1 count (0.1 in original units)
    assert abs(tags["temp"] - temp_val) < 0.2, (
        f"HR7 round-trip: expected≈{temp_val:.1f}, got {tags['temp']:.1f}"
    )

    # HR6/HR7 NaN handling: NaN rms_i1 → HR6 = 0
    client.write_inference(
        window_index=100,
        anomaly_score=10.0,
        health_pct=80.0,
        alarm_state=0,
        latency_us=300.0,
        rms_i1=float("nan"),
        temp=float("nan"),
    )
    time.sleep(0.15)
    tags2 = client.read_all()
    assert tags2["rms_i1"] == 0.0, "NaN rms_i1 should write HR6 = 0"
    assert tags2["temp"] == 0.0,   "NaN temp should write HR7 = 0"

    client.close()


def test_plc_hr8_role_code(plc_server):
    """HR8 role code (0=test, 1=val, 2=train) round-trips correctly."""
    port = plc_server
    client = PlcClient(port=port)
    assert client.connect()

    for expected_role in [0, 1, 2]:
        ok = client.write_inference(
            window_index=1,
            anomaly_score=10.0,
            health_pct=85.0,
            alarm_state=0,
            latency_us=250.0,
            role_code=expected_role,
        )
        assert ok, f"write_inference failed for role_code={expected_role}"
        time.sleep(0.12)
        tags = client.read_all()
        assert tags is not None
        assert tags["role_code"] == expected_role, (
            f"HR8 round-trip failed: expected={expected_role}, got={tags['role_code']}"
        )

    client.close()


def test_demo_context_signal_alignment(tmp_path):
    """(a) Alignment test: one recording at speed 0; for every CSV row k (1-based),
    rms_i1, rms_i2, p2p_i1, p2p_i2 equal independent recomputation from load_recording
    slices [(k-1)*16000:k*16000] within 1e-4, and temp equals temp[int((k-1)*0.25)].
    """
    from src.data.loader import load_recording
    from src.inference.run_edge_demo import run_recording
    import pandas as pd
    import numpy as np

    rec_file = ROOT / "data" / "extracted" / "paderborn" / "K005" / "K005" / "N09_M07_F10_K005_1.mat"
    assert rec_file.exists(), f"Recording not found: {rec_file}"

    test_csv = tmp_path / "live_alignment_check.csv"
    engine = EdgeEngine(MODEL_PATH)
    run_recording(
        engine=engine,
        rec_path=rec_file,
        plc=None,
        speed=0.0,
        live_csv_path=test_csv,
    )

    df = pd.read_csv(test_csv)
    assert len(df) == 16, f"Expected 16 windows, got {len(df)}"

    rec = load_recording(rec_file)
    i1 = rec.current_1
    i2 = rec.current_2
    temp = np.asarray(rec.temp, dtype=float)

    for k in range(1, len(df) + 1):
        row = df.iloc[k - 1]
        start_idx = (k - 1) * 16000
        end_idx = k * 16000
        slice_i1 = i1[start_idx:end_idx]
        slice_i2 = i2[start_idx:end_idx]

        exp_rms_i1 = float(np.sqrt(np.mean(slice_i1.astype(np.float64) ** 2)))
        exp_rms_i2 = float(np.sqrt(np.mean(slice_i2.astype(np.float64) ** 2)))
        exp_p2p_i1 = float(np.ptp(slice_i1))
        exp_p2p_i2 = float(np.ptp(slice_i2))

        temp_slot = min(int((k - 1) * 0.25), len(temp) - 1)
        exp_temp = float(temp[temp_slot])

        assert abs(row["rms_i1"] - exp_rms_i1) < 1e-4, f"Row {k} rms_i1 mismatch: {row['rms_i1']} vs {exp_rms_i1}"
        assert abs(row["rms_i2"] - exp_rms_i2) < 1e-4, f"Row {k} rms_i2 mismatch: {row['rms_i2']} vs {exp_rms_i2}"
        assert abs(row["p2p_i1"] - exp_p2p_i1) < 1e-4, f"Row {k} p2p_i1 mismatch: {row['p2p_i1']} vs {exp_p2p_i1}"
        assert abs(row["p2p_i2"] - exp_p2p_i2) < 1e-4, f"Row {k} p2p_i2 mismatch: {row['p2p_i2']} vs {exp_p2p_i2}"
        assert abs(row["temp"] - exp_temp) < 1e-4, f"Row {k} temp mismatch: {row['temp']} vs {exp_temp}"


def test_demo_and_docker_runner_csv_headers():
    """Header equals the 19-column list for both run_edge_demo.py and docker/edge_runner.py."""
    from src.inference.run_edge_demo import _CSV_COLUMNS as demo_cols
    from docker.edge_runner import _CSV_COLUMNS as docker_cols

    expected_19 = [
        "timestamp", "bearing", "recording", "window_index", "anomaly_score",
        "threshold", "health_pct", "alarm_state", "latency_us", "note",
        "rms_i1", "rms_i2", "p2p_i1", "p2p_i2", "temp",
        "group", "p2_role", "role_note", "condition",
    ]
    assert len(expected_19) == 19
    assert demo_cols == expected_19, f"run_edge_demo columns mismatch: {demo_cols}"
    assert docker_cols == expected_19, f"docker/edge_runner columns mismatch: {docker_cols}"


def test_bearing_role_notes_per_role():
    """(c) Role note texts per role match the exact required strings."""
    from src.inference.bearing_roles import BEARING_ROLES

    assert len(BEARING_ROLES) == 32
    for b, meta in BEARING_ROLES.items():
        role = meta["p2_role"]
        grp = meta["group"]
        note = meta["role_note"]

        if role == "test":
            assert note == "TEST: never used in fitting", f"{b} test note mismatch: {note}"
        elif role == "train" and grp == "healthy":
            assert note == "TRAINING: healthy windows fitted the model", f"{b} train healthy mismatch: {note}"
        elif role == "train" and grp == "artificial":
            assert note == "TRAIN role; damaged windows not used by the deployed model", f"{b} train art mismatch: {note}"
        elif role == "val" and b == "K004":
            assert note == "VALIDATION: healthy K004 set the threshold", f"{b} K004 mismatch: {note}"
        elif role == "val" and grp == "artificial":
            assert note == "VALIDATION role; damaged windows not used by the deployed model", f"{b} val art mismatch: {note}"
        else:
            raise AssertionError(f"Unexpected bearing configuration: {b} {role} {grp}")


def test_default_playlist_is_test():
    """(d) Default playlist is 'test' across bearing roles, demo runner, and docker edge_runner."""
    from src.inference.bearing_roles import PLAYLIST_TEST
    from docker.edge_runner import _resolve_playlist_bearings
    import argparse

    # 1. 16 bearings in test playlist (2 healthy, 14 real)
    assert len(PLAYLIST_TEST) == 16
    assert PLAYLIST_TEST[:2] == ["K005", "K006"]
    assert "KA04" in PLAYLIST_TEST and "KB23" in PLAYLIST_TEST

    # 2. docker edge_runner resolves default 'test' to PLAYLIST_TEST
    resolved_docker = _resolve_playlist_bearings("test")
    assert resolved_docker == PLAYLIST_TEST

    # 3. Check default playlist resolves to PLAYLIST_TEST when omitted
    assert _resolve_playlist_bearings(None) == PLAYLIST_TEST


# ── All-Recordings & Multi-Condition Tests ────────────────────────────────────

def test_allrec_playlist_manifest_coverage():
    """(1) --playlist allrec covers every entry in the manifest / index."""
    import json
    import pandas as pd
    from docker.edge_runner import _build_allrec_playlist, _load_manifest
    from src.inference.run_edge_demo import resolve_allrec_playlist, INDEX_PATH

    manifest_path = ROOT / "docker" / "data" / "manifest.json"
    assert manifest_path.exists(), "Manifest file not found at docker/data/manifest.json"
    manifest_recordings = _load_manifest(manifest_path)

    # 128 recordings (32 bearings x 4 conditions)
    assert len(manifest_recordings) == 128
    playlist, per_cond_counts, total_found = _build_allrec_playlist(manifest_path=manifest_path)
    assert len(playlist) == 128
    assert total_found == 128
    manifest_files = {e["file"] for e in manifest_recordings}
    playlist_files = {e["file"] for e in playlist}
    assert playlist_files == manifest_files

    # Native runner resolve_allrec_playlist with no filters returns all recordings in index
    assert INDEX_PATH.exists()
    index_df = pd.read_csv(INDEX_PATH)
    native_allrec, native_counts, native_total = resolve_allrec_playlist(index_df)
    assert len(native_allrec) >= 128


def test_allrec_playlist_strict_order():
    """(2) allrec ordering strictly follows: role -> group -> bearing -> condition -> repeat."""
    import json
    from docker.edge_runner import _build_allrec_playlist, ROLE_ORDER, GROUP_ORDER, COND_ORDER

    manifest_path = ROOT / "docker" / "data" / "manifest.json"
    playlist, _, _ = _build_allrec_playlist(manifest_path=manifest_path)

    # Verify sort keys monotonically increase
    prev_key = (-1, -1, "", -1, -1)
    for entry in playlist:
        curr_key = (
            ROLE_ORDER[entry["p2_role"]],
            GROUP_ORDER[entry["group"]],
            entry["bearing"],
            COND_ORDER[entry["condition"]],
            int(entry.get("repeat", 1)),
        )
        assert curr_key >= prev_key, f"Sorting violation: {curr_key} came after {prev_key}"
        prev_key = curr_key

    # Test bearings first, then val, then train
    roles_seen = [e["p2_role"] for e in playlist]
    first_val = roles_seen.index("val")
    first_train = roles_seen.index("train")
    assert all(r == "test" for r in roles_seen[:first_val])
    assert all(r == "val" for r in roles_seen[first_val:first_train])
    assert all(r == "train" for r in roles_seen[first_train:])


def test_allrec_missing_file_failure_handling(tmp_path, monkeypatch):
    """(3) Missing file is recorded as failure, reported, and exits with nonzero status unless --allow-failures."""
    import pytest
    import docker.edge_runner as der
    from docker.edge_runner import main as docker_main

    # Ensure defaults in module point to tmp_path as well for complete test hygiene
    monkeypatch.setattr(der, "ALLREC_SUMMARY_JSON", tmp_path / "allrec_run_summary.json")
    monkeypatch.setattr(der, "SUMMARY_CSV", tmp_path / "playlist_summary.csv")

    dummy_manifest = {
        "recordings": [
            {
                "file": "non_existent.mat",
                "npy_file": "non_existent.npy",
                "condition": "N09_M07_F10",
                "bearing": "K005",
                "group": "healthy",
                "p2_role": "test",
                "repeat": 1,
                "samples": 16000,
                "temp": 20.0,
            }
        ]
    }
    manifest_file = tmp_path / "manifest.json"
    with manifest_file.open("w", encoding="utf-8") as f:
        import json
        json.dump(dummy_manifest, f)

    test_csv = tmp_path / "live_fail_test.csv"
    test_summary_csv = tmp_path / "playlist_summary.csv"
    test_summary_json = tmp_path / "allrec_run_summary.json"

    # Without --allow-failures: must raise SystemExit(1)
    with pytest.raises(SystemExit) as excinfo:
        docker_main([
            "--manifest", str(manifest_file),
            "--data-dir", str(tmp_path),
            "--speed", "0",
            "--no-plc",
            "--playlist", "allrec",
            "--live-csv", str(test_csv),
            "--summary-csv", str(test_summary_csv),
            "--summary-json", str(test_summary_json),
            "--run-info", str(tmp_path / "run_info.json"),
        ])
    assert excinfo.value.code != 0

    # With --allow-failures: must complete without non-zero exit
    docker_main([
        "--manifest", str(manifest_file),
        "--data-dir", str(tmp_path),
        "--speed", "0",
        "--no-plc",
        "--playlist", "allrec",
        "--allow-failures",
        "--live-csv", str(test_csv),
        "--summary-csv", str(test_summary_csv),
        "--summary-json", str(test_summary_json),
            "--run-info", str(tmp_path / "run_info.json"),
    ])


def test_default_playlist_remains_test():
    """(4) Default playlist remains 'test' in parser and execution."""
    import pandas as pd
    from src.inference.run_edge_demo import resolve_playlist, INDEX_PATH
    from docker.edge_runner import _resolve_playlist_bearings
    from src.inference.bearing_roles import PLAYLIST_TEST

    index_df = pd.read_csv(INDEX_PATH)
    native_records = resolve_playlist("test", index_df)
    bearings_in_native = [b for b, _, _ in native_records]
    assert len(bearings_in_native) == 16
    assert bearings_in_native == PLAYLIST_TEST

    docker_bearings = _resolve_playlist_bearings("test")
    assert docker_bearings == PLAYLIST_TEST
    assert _resolve_playlist_bearings(None) == PLAYLIST_TEST


def test_demo_and_docker_runner_csv_headers_19_cols(tmp_path):
    """(5) CSV headers in both runners define 19 columns ending in 'condition'."""
    from src.inference.run_edge_demo import _CSV_COLUMNS as demo_cols, _init_live_csv
    from docker.edge_runner import _CSV_COLUMNS as docker_cols, _init_csv

    assert len(demo_cols) == 19
    assert len(docker_cols) == 19
    assert demo_cols[-1] == "condition"
    assert docker_cols[-1] == "condition"
    assert demo_cols == docker_cols

    # Verify initialized CSV files contain exact 19-column header
    csv_demo = tmp_path / "test_demo.csv"
    _init_live_csv(csv_demo)
    with csv_demo.open("r", encoding="utf-8") as f:
        line = f.readline().strip().split(",")
    assert line == demo_cols

    csv_docker = tmp_path / "test_docker.csv"
    _init_csv(csv_docker)
    with csv_docker.open("r", encoding="utf-8") as f:
        line_docker = f.readline().strip().split(",")
    assert line_docker == docker_cols

