"""Multi-rate and multi-drone SITL benchmark comparing ESKF+MBL+RL vs DeadReckon."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navcore.config import NoiseParams, VehicleProfile  # noqa: E402
from navcore.interfaces.telemetry import TrajectoryEvaluator  # noqa: E402
from navcore.learning.sitl_env import DroneNavSITLEnv, ScenarioConfig  # noqa: E402


def run_benchmark(vehicle_name: str, hz: int, duration_s: float = 20.0) -> dict:
    vehicle = VehicleProfile.from_name(vehicle_name)
    noise = NoiseParams.from_yaml()
    sc = ScenarioConfig(
        mission="figure8",
        duration_s=duration_s,
        dt=1.0 / hz,
        gps_outage_start_s=duration_s * 0.4,
        gps_outage_end_s=duration_s * 0.7,
        seed=99,
    )
    env = DroneNavSITLEnv(vehicle=vehicle, noise=noise, scenario=sc)
    env.reset(seed=99)

    t_hist, true_hist, eskf_hist, dr_hist = [], [], [], []
    t0 = time.monotonic()
    done = False
    steps = 0
    while not done:
        _, _, done, info = env.step()
        t_hist.append(info["t_s"])
        true_hist.append(env.true_pos.copy())
        eskf_hist.append(env.eskf.x[0:3].copy())
        dr_hist.append(env.dr.pos.copy())
        steps += 1
    elapsed = max(time.monotonic() - t0, 1e-6)

    metrics = TrajectoryEvaluator.evaluate(
        np.asarray(t_hist), np.asarray(true_hist), np.asarray(eskf_hist), np.asarray(dr_hist)
    )
    metrics["vehicle"] = vehicle_name  # type: ignore[assignment]
    metrics["hz"] = hz
    metrics["eff_hz"] = round(steps / elapsed, 1)
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark NavCore across drones and rates")
    p.add_argument("--duration", type=float, default=20.0)
    args = p.parse_args()

    results = []
    for v in ("quadcopter", "hexacopter", "fixed_wing_vtol"):
        for hz in (50, 100):
            results.append(run_benchmark(v, hz, duration_s=args.duration))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
