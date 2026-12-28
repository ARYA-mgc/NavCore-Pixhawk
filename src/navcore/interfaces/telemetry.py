"""Telemetry recording, hardware time synchronization, loop timing, and evaluation."""

from __future__ import annotations

from collections import deque
import csv
import json
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from navcore.math_utils import compute_ape, compute_rpe


class TimeSynchronizer:
    """Computes bounded dt from hardware timestamps with system clock fallback."""

    def __init__(self, default_dt: float = 0.01) -> None:
        self.default_dt = float(default_dt)
        self._last_msg_time_us = 0
        self._last_sys_time_s = 0.0
        self._initialized = False
        self.latency_s = 0.0
        self._alpha = 0.1

    def compute_dt(self, msg: Any) -> float:
        now_s = time.monotonic()
        msg_time_us = 0
        if hasattr(msg, "time_usec") and msg.time_usec > 0:
            msg_time_us = int(msg.time_usec)
        elif hasattr(msg, "time_boot_ms") and msg.time_boot_ms > 0:
            msg_time_us = int(msg.time_boot_ms) * 1000

        if not self._initialized:
            self._last_msg_time_us = msg_time_us
            self._last_sys_time_s = now_s
            self._initialized = True
            return self.default_dt

        dt = self.default_dt
        sys_dt = now_s - self._last_sys_time_s
        if msg_time_us > 0 and self._last_msg_time_us > 0:
            dt_us = msg_time_us - self._last_msg_time_us
            if 0 < dt_us < 1_000_000:
                dt = dt_us / 1_000_000.0
            elif 0.001 < sys_dt < 1.0:
                dt = sys_dt
            inst_lat = max(0.0, sys_dt - dt)
            self.latency_s = self._alpha * inst_lat + (1.0 - self._alpha) * self.latency_s
        elif 0.001 < sys_dt < 1.0:
            dt = sys_dt

        dt = max(0.001, min(0.5, dt))
        self._last_msg_time_us = msg_time_us
        self._last_sys_time_s = now_s
        return dt

    def reset(self) -> None:
        self._initialized = False
        self.latency_s = 0.0


class LoopMonitor:
    """Tracks real-time loop execution time and overruns."""

    def __init__(self, target_dt: float = 0.01) -> None:
        self.target_ms = target_dt * 1000.0
        self._samples: Deque[float] = deque(maxlen=10000)
        self.overrun_count = 0
        self.max_loop_ms = 0.0

    def record(self, loop_ms: float) -> None:
        self._samples.append(float(loop_ms))
        if loop_ms > self.max_loop_ms:
            self.max_loop_ms = float(loop_ms)
        if loop_ms > self.target_ms * 1.5:
            self.overrun_count += 1

    def get_stats(self) -> Dict[str, float]:
        if not self._samples:
            return {"avg_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "overruns": 0.0}
        arr = np.asarray(self._samples, dtype=np.float64)
        return {
            "avg_ms": float(np.mean(arr)),
            "p99_ms": float(np.percentile(arr, 99)),
            "max_ms": self.max_loop_ms,
            "overruns": float(self.overrun_count),
        }


class TelemetryRecorder:
    """Records CSV state snapshots and JSONL structured logs."""

    def __init__(self, output_dir: Path | str = "logs") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "navcore_state.csv"
        self.jsonl_path = self.output_dir / "navcore_events.jsonl"
        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._jsonl_file = self.jsonl_path.open("w", encoding="utf-8")
        self._writer = csv.writer(self._csv_file)
        self._writer.writerow(
            [
                "t_s",
                "pos_n",
                "pos_e",
                "pos_d",
                "vel_n",
                "vel_e",
                "vel_d",
                "roll_deg",
                "pitch_deg",
                "yaw_deg",
                "p_trace",
                "health",
                "flight_mode",
                "mbl_score",
            ]
        )

    def write(
        self,
        t_s: float,
        state: Dict[str, Any],
        p_trace: float,
        health_name: str,
        flight_mode: str,
        mbl_score: float = 0.0,
    ) -> None:
        pos = state["pos"]
        vel = state["vel"]
        att_deg = np.degrees(state["euler"])
        self._writer.writerow(
            [
                f"{t_s:.4f}",
                f"{pos[0]:.4f}",
                f"{pos[1]:.4f}",
                f"{pos[2]:.4f}",
                f"{vel[0]:.4f}",
                f"{vel[1]:.4f}",
                f"{vel[2]:.4f}",
                f"{att_deg[0]:.3f}",
                f"{att_deg[1]:.3f}",
                f"{att_deg[2]:.3f}",
                f"{p_trace:.4f}",
                health_name,
                flight_mode,
                f"{mbl_score:.4f}",
            ]
        )
        rec = {
            "t": round(t_s, 4),
            "pos": [float(v) for v in pos],
            "vel": [float(v) for v in vel],
            "euler_deg": [float(v) for v in att_deg],
            "p_trace": float(p_trace),
            "health": health_name,
            "mode": flight_mode,
            "mbl_score": float(mbl_score),
        }
        self._jsonl_file.write(json.dumps(rec) + "\n")

    def close(self) -> None:
        if not self._csv_file.closed:
            self._csv_file.flush()
            self._csv_file.close()
        if not self._jsonl_file.closed:
            self._jsonl_file.flush()
            self._jsonl_file.close()


class TrajectoryEvaluator:
    """Computes SITL trajectory accuracy metrics and saves summary reports/plots."""

    @staticmethod
    def evaluate(
        t_arr: np.ndarray,
        true_pos: np.ndarray,
        eskf_pos: np.ndarray,
        dr_pos: np.ndarray,
    ) -> Dict[str, float]:
        ape_eskf = compute_ape(eskf_pos, true_pos, align=False)
        ape_dr = compute_ape(dr_pos, true_pos, align=False)
        rpe_eskf = compute_rpe(eskf_pos, true_pos, delta=10)
        improvement_pct = (
            (ape_dr["rmse"] - ape_eskf["rmse"]) / max(ape_dr["rmse"], 1e-6) * 100.0
        )
        return {
            "duration_s": float(t_arr[-1] - t_arr[0]) if len(t_arr) > 1 else 0.0,
            "eskf_rmse_m": ape_eskf["rmse"],
            "eskf_max_err_m": ape_eskf["max"],
            "eskf_rpe_rmse_m": rpe_eskf["rmse"],
            "dr_rmse_m": ape_dr["rmse"],
            "improvement_pct": float(improvement_pct),
        }

    @staticmethod
    def save_sitl_plots(
        out_dir: Path | str,
        t_arr: np.ndarray,
        true_pos: np.ndarray,
        eskf_pos: np.ndarray,
        dr_pos: np.ndarray,
        mbl_scores: Optional[List[float]] = None,
    ) -> Path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        plot_path = dest / "sitl_navigation_report.png"

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        ax1, ax2, ax3, ax4 = axes.flat

        ax1.plot(true_pos[:, 1], true_pos[:, 0], "k-", linewidth=2.0, label="Ground Truth")
        ax1.plot(eskf_pos[:, 1], eskf_pos[:, 0], "b--", linewidth=1.6, label="ESKF + MBL + RL")
        ax1.plot(dr_pos[:, 1], dr_pos[:, 0], "r:", linewidth=1.2, alpha=0.7, label="Dead Reckon")
        ax1.set_title("2D Horizontal Trajectory (NE)")
        ax1.set_xlabel("East (m)")
        ax1.set_ylabel("North (m)")
        ax1.grid(True)
        ax1.legend()

        eskf_err = np.linalg.norm(eskf_pos - true_pos, axis=1)
        dr_err = np.linalg.norm(dr_pos - true_pos, axis=1)
        ax2.plot(t_arr, eskf_err, "b-", label="ESKF + MBL + RL")
        ax2.plot(t_arr, dr_err, "r--", alpha=0.7, label="Dead Reckon")
        ax2.set_title("3D Position Error Over Time")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Position Error (m)")
        ax2.grid(True)
        ax2.legend()

        ax3.plot(t_arr, -true_pos[:, 2], "k-", label="True Alt AGL")
        ax3.plot(t_arr, -eskf_pos[:, 2], "b--", label="Estimated Alt AGL")
        ax3.set_title("Altitude Tracking")
        ax3.set_xlabel("Time (s)")
        ax3.set_ylabel("Altitude (m)")
        ax3.grid(True)
        ax3.legend()

        if mbl_scores is not None and len(mbl_scores) == len(t_arr):
            ax4.plot(t_arr, mbl_scores, "m-", label="MBL Health Anomaly Score")
            ax4.set_title("MBL Health & Residual Score")
            ax4.set_xlabel("Time (s)")
            ax4.set_ylabel("Z-Score")
            ax4.grid(True)
            ax4.legend()
        else:
            ax4.axis("off")

        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        return plot_path
