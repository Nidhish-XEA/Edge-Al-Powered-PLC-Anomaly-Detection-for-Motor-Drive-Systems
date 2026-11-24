"""Task B – Modbus TCP PLC Simulator and Client Helper.

Simulates an industrial PLC hosting Modbus holding registers and coils:
  - HR0: Heartbeat (cyclic 16-bit counter updated by the 50 ms scan loop, ~20 Hz)
  - HR1: Window counter (low 16-bit: window_index % 65536)
  - HR2: Health percentage x 10 (0..1000)
  - HR3: Anomaly score x 100 (clipped to 0..65535)
  - HR4: Alarm state (0 = NORMAL, 1 = WARNING, 2 = ALARM)
  - HR5: Last latency in microseconds (clipped to 0..65535)
  - HR6: Phase-current RMS (channel 1) x 1000 (clipped 0..65535)
         Context signal only – NOT used in anomaly decision.
  - HR7: Bearing temperature x 10 (clipped 0..65535; 0 if NaN)
         Context signal only – NOT used in anomaly decision.
         Units not stated in file; 1 Hz, 4 to 5 samples per recording.
  - HR8: Role code (0 = test, 1 = validation, 2 = training)
         Metadata only – NOT used in anomaly decision.
  - Coil 0: Alarm bit (1 if alarm_state == 2, else 0)
  - Coil 1: Maintenance request (latched 1 if alarm_state stays 2 for >= 2.0 s;
            cleared when alarm_state returns to NORMAL = 0)

All events are logged to `results/demo/plc_events.log`.
"""
from __future__ import annotations

import argparse
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from pymodbus.client import ModbusTcpClient
from pymodbus.datastore import ModbusDeviceContext, ModbusSequentialDataBlock, ModbusServerContext
from pymodbus.server import ServerStop, StartTcpServer

ROOT = Path(__file__).resolve().parents[2]
LOG_FILE = ROOT / "results" / "demo" / "plc_events.log"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5020
SCAN_INTERVAL_S: float = 0.05  # 50 ms nominal cycle (~20 Hz)

logger = logging.getLogger("plc_simulator")


def log_plc_event(message: str) -> None:
    """Append a timestamped event line to the PLC events log and console."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    line = f"[{ts}] [PLC] {message}"
    logger.info(message)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


class PlcSimulator:
    """Industrial PLC Simulator running a Modbus TCP Server with a 100ms scan loop."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
        self.host = host
        self.port = port
        self._stop_event = threading.Event()
        self._server_thread: threading.Thread | None = None
        self._scan_thread: threading.Thread | None = None

        # Data blocks: allocate 16 registers and 10 coils (HR0..HR8 used)
        self._hr_block = ModbusSequentialDataBlock(1, [0] * 16)
        self._co_block = ModbusSequentialDataBlock(1, [0] * 10)
        self._device = ModbusDeviceContext(hr=self._hr_block, co=self._co_block)
        self._context = ModbusServerContext(devices=self._device, single=True)

        self._heartbeat = 0
        self._last_alarm_state = 0
        self._last_window_idx = -1
        self._consecutive_alarm_stream_s = 0.0

    def start(self, block: bool = False) -> None:
        """Start the Modbus TCP server and internal scan loop."""
        log_plc_event(f"Starting PLC Simulator Modbus TCP server on {self.host}:{self.port}")
        self._stop_event.clear()

        self._server_thread = threading.Thread(
            target=StartTcpServer,
            kwargs={"context": self._context, "address": (self.host, self.port)},
            daemon=True,
            name="ModbusTcpServerThread",
        )
        self._server_thread.start()

        # Brief delay to allow socket bind
        time.sleep(0.15)

        self._scan_thread = threading.Thread(
            target=self._scan_loop,
            daemon=True,
            name="PlcScanLoopThread",
        )
        self._scan_thread.start()
        log_plc_event("PLC Simulator scan loop started (50 ms interval, stream-time keyed)")

        if block:
            try:
                while not self._stop_event.is_set():
                    time.sleep(0.5)
            except KeyboardInterrupt:
                self.stop()

    def _scan_loop(self) -> None:
        """Periodic PLC scan cycle (50 ms interval, keyed on stream time)."""
        # When the server binds to a wildcard address (0.0.0.0 / ::) the
        # internal client must connect to the loopback address instead;
        # connecting to 0.0.0.0 as a destination fails on Windows.
        _WILDCARDS = {"0.0.0.0", "::", ""}
        scan_host = "127.0.0.1" if self.host in _WILDCARDS else self.host
        client = ModbusTcpClient(scan_host, port=self.port)
        retry_count = 0
        while not client.connect() and not self._stop_event.is_set():
            time.sleep(0.05)
            retry_count += 1
            if retry_count > 30:
                logger.error("Scan loop client failed to connect to Modbus server.")
                return

        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                # 1. Increment and write heartbeat HR0
                self._heartbeat = (self._heartbeat + 1) % 65536
                client.write_register(0, self._heartbeat)

                # 2. Read HR0..HR8 (window counter at HR1, alarm state at HR4)
                res_hr = client.read_holding_registers(0, count=9)
                if res_hr and not res_hr.isError():
                    window_idx = res_hr.registers[1]
                    alarm_state = res_hr.registers[4]

                    # Track stream time: each window represents 0.25 s of stream time
                    if window_idx != self._last_window_idx:
                        delta_w = (window_idx - self._last_window_idx) % 65536 if self._last_window_idx >= 0 else 1
                        self._last_window_idx = window_idx
                        if alarm_state == 2:
                            self._consecutive_alarm_stream_s += delta_w * 0.25
                        else:
                            self._consecutive_alarm_stream_s = 0.0

                    # Check state transition for logging
                    if alarm_state != self._last_alarm_state:
                        state_names = {0: "NORMAL", 1: "WARNING", 2: "ALARM"}
                        log_plc_event(
                            f"Alarm state changed: {state_names.get(self._last_alarm_state, str(self._last_alarm_state))} "
                            f"-> {state_names.get(alarm_state, str(alarm_state))}"
                        )
                        self._last_alarm_state = alarm_state

                    # 3. Read current coils
                    res_co = client.read_coils(0, count=2)
                    coils = res_co.bits if (res_co and not res_co.isError()) else [False, False]
                    coil_alarm = bool(coils[0])
                    coil_maint = bool(coils[1])

                    new_coil_alarm = (alarm_state == 2)
                    new_coil_maint = coil_maint

                    if alarm_state == 2:
                        # Maintenance request triggers after >= 2.0 s of continuous stream time in ALARM (>= 8 windows)
                        if self._consecutive_alarm_stream_s >= 2.0 and not coil_maint:
                            new_coil_maint = True
                            log_plc_event("MAINTENANCE REQUEST TRIGGERED: Alarm persisted >= 2.0s of stream time")
                    elif alarm_state == 0:
                        self._consecutive_alarm_stream_s = 0.0
                        if coil_maint:
                            new_coil_maint = False
                            log_plc_event("MAINTENANCE REQUEST CLEARED: State returned to NORMAL")
                    else:  # WARNING (1)
                        self._consecutive_alarm_stream_s = 0.0

                    # Write coils if updated
                    if new_coil_alarm != coil_alarm:
                        client.write_coil(0, new_coil_alarm)
                    if new_coil_maint != coil_maint:
                        client.write_coil(1, new_coil_maint)

            except Exception as e:
                logger.warning("Scan loop error: %s", e)

            elapsed = time.perf_counter() - t0
            sleep_time = max(0.002, SCAN_INTERVAL_S - elapsed)
            time.sleep(sleep_time)

        client.close()

    def stop(self) -> None:
        """Stop the simulator and server."""
        log_plc_event("Stopping PLC Simulator...")
        self._stop_event.set()
        try:
            ServerStop()
        except Exception:
            pass
        log_plc_event("PLC Simulator stopped cleanly.")


class PlcClient:
    """Helper client to read/write PLC registers and coils via Modbus TCP."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 3.0):
        self.host = host
        self.port = port
        self.client = ModbusTcpClient(self.host, port=self.port, timeout=timeout)

    def connect(self) -> bool:
        return bool(self.client.connect())

    def close(self) -> None:
        self.client.close()

    def write_inference(
        self,
        window_index: int,
        anomaly_score: float,
        health_pct: float,
        alarm_state: int,
        latency_us: float,
        rms_i1: float = float("nan"),
        temp: float = float("nan"),
        role_code: int = 0,
    ) -> bool:
        """Write edge inference results to HR1..HR8.

        HR1..HR5 carry the anomaly-decision outputs (unchanged).
        HR6 = phase-current RMS channel 1 × 1000 (clipped 0..65535).
        HR7 = bearing temperature × 10 (clipped 0..65535; 0 if NaN).
        HR8 = role code (0 = test, 1 = validation, 2 = training).
        HR6..HR8 are context/metadata signals only – not used in anomaly decision.
        """
        import math
        hr1_win = int(window_index) % 65536
        hr2_hpct = int(round(health_pct * 10))
        hr3_score = min(65535, max(0, int(round(anomaly_score * 100))))
        hr4_alarm = int(alarm_state)
        hr5_lat = min(65535, max(0, int(round(latency_us))))
        hr6_rms = 0 if math.isnan(rms_i1) else min(65535, max(0, int(round(rms_i1 * 1000))))
        hr7_temp = 0 if math.isnan(temp) else min(65535, max(0, int(round(temp * 10))))
        hr8_role = int(role_code) % 65536

        try:
            res = self.client.write_registers(1, [hr1_win, hr2_hpct, hr3_score, hr4_alarm, hr5_lat, hr6_rms, hr7_temp, hr8_role])
            return not res.isError()
        except Exception as e:
            logger.error("Failed to write registers: %s", e)
            return False

    def read_all(self) -> dict[str, Any] | None:
        """Read all holding registers HR0..HR8 and coils 0..1."""
        try:
            res_hr = self.client.read_holding_registers(0, count=9)
            res_co = self.client.read_coils(0, count=2)
            if res_hr.isError() or res_co.isError():
                return None

            regs = res_hr.registers
            coils = res_co.bits

            return {
                "heartbeat": regs[0],
                "window_index": regs[1],
                "health_pct": regs[2] / 10.0,
                "anomaly_score": regs[3] / 100.0,
                "alarm_state": regs[4],
                "latency_us": regs[5],
                # Context signals (not used in anomaly decision)
                "rms_i1": regs[6] / 1000.0,
                "temp": regs[7] / 10.0,
                # Metadata
                "role_code": regs[8],
                "alarm_coil": bool(coils[0]),
                "maintenance_request": bool(coils[1]),
            }
        except Exception as e:
            logger.debug("Failed to read from PLC: %s", e)
            return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Modbus TCP PLC Simulator.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port (default: 5020)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sim = PlcSimulator(host=args.host, port=args.port)
    print(f"Starting PLC Simulator on {args.host}:{args.port}. Press Ctrl+C to stop.")
    sim.start(block=True)


if __name__ == "__main__":
    main()
