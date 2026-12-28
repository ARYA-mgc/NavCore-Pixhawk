"""End-to-end top-to-bottom Software-in-the-Loop (SITL) runner and report generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navcore.config import LearningConfig, NoiseParams, VehicleProfile  # noqa: E402
from navcore.interfaces.telemetry import TrajectoryEvaluator  # noqa: E402
from navcore.learning.sitl_env import DroneNavSITLEnv, ScenarioConfig  # noqa: E402
from navcore.learning.trainer import PPODynaTrainer  # noqa: E402
from navcore.sensors.aiding import SensorPacket  # noqa: E402
from navcore.system import NavCoreSystem  # noqa: E402
from navcore.math_utils import euler_to_quat, ned_to_wgs84, quat_to_dcm  # noqa: E402


def run_full_sitl(
    vehicle_name: str = "hexacopter",
    mission: str = "figure8",
    duration_s: float = 30.0,
    train_episodes: int = 6,
    out_dir: str = "results",
) -> dict:
    """Train MBL+RL policies, run closed-loop 6-DOF SITL, and verify NavCoreSystem."""
    t_wall0 = time.monotonic()
    vehicle = VehicleProfile.from_name(vehicle_name)
    noise = NoiseParams.from_yaml()
    learn_cfg = LearningConfig(checkpoint_dir="models")

    # Stage 1: Train MBL dynamics, MBL health autoencoder, and RL PPO policies
    trainer = PPODynaTrainer(vehicle=vehicle, noise=noise, cfg=learn_cfg, seed=42)
    train_summary = trainer.train(
        episodes=train_episodes,
        duration_s=10.0,
        save_checkpoints=True,
    )

    # Stage 2: Closed-loop 6-DOF evaluation across GPS outage, mag interference, and vibration
    scenario = ScenarioConfig(
        mission=mission,
        duration_s=duration_s,
        dt=0.01,
        gps_outage_start_s=duration_s * 0.35,
        gps_outage_end_s=duration_s * 0.65,
        mag_disturbance_start_s=duration_s * 0.20,
        mag_disturbance_end_s=duration_s * 0.28,
        vib_spike_start_s=duration_s * 0.72,
        vib_spike_end_s=duration_s * 0.82,
        seed=123,
    )
    env = DroneNavSITLEnv(
        vehicle=vehicle,
        noise=noise,
        scenario=scenario,
        mbl_dynamics=trainer.mbl_dynamics,
        mbl_health=trainer.mbl_health,
    )
    obs = env.reset(seed=123)

    t_arr = []
    true_pos = []
    eskf_pos = []
    dr_pos = []
    mbl_scores = []
    nees_list = []

    done = False
    while not done:
        f_act, _, _ = trainer.filter_agent.select_action(obs["filter"], deterministic=True)
        euler = env.eskf.state["euler"]
        pos_std = float(np.sqrt(max(np.trace(env.eskf.P[0:3, 0:3]), 0.0)))
        cmd, _, _, _, _ = trainer.guidance_agent.select_command(
            env.eskf.x[0:3],
            env.current_goal,
            env.eskf.x[3:6],
            euler,
            env.eskf.x[19:21],
            pos_std_m=pos_std,
            deterministic=True,
        )
        obs, _, done, info = env.step(filter_action=f_act, guidance_cmd=cmd)
        t_arr.append(info["t_s"])
        true_pos.append(env.true_pos.copy())
        eskf_pos.append(env.eskf.x[0:3].copy())
        dr_pos.append(env.dr.pos.copy())
        mbl_scores.append(info["mbl_score"])
        nees_list.append(info["nees"])

    t_np = np.asarray(t_arr)
    true_np = np.asarray(true_pos)
    eskf_np = np.asarray(eskf_pos)
    dr_np = np.asarray(dr_pos)

    eval_metrics = TrajectoryEvaluator.evaluate(t_np, true_np, eskf_np, dr_np)
    plot_path = TrajectoryEvaluator.save_sitl_plots(
        out_dir, t_np, true_np, eskf_np, dr_np, mbl_scores=mbl_scores
    )

    # Stage 3: Verify full NavCoreSystem sensor packet pipeline end-to-end
    nav_sys = NavCoreSystem(
        vehicle=vehicle,
        noise=noise,
        learning_cfg=learn_cfg,
        log_dir=Path(out_dir) / "sitl_logs",
    )
    nav_sys.load_checkpoints("models")
    rng = np.random.default_rng(7)
    r_id = quat_to_dcm(euler_to_quat(0.0, 0.0, 0.0))
    for k in range(350):
        t_k = k * 0.01
        acc_ch = np.tile([0.0, 0.0, -9.80665], (vehicle.imu_channels, 1)) + rng.normal(0.0, 0.03, (vehicle.imu_channels, 3))
        gyr_ch = rng.normal(0.0, 0.003, (vehicle.imu_channels, 3))
        mag = r_id.T @ np.array([0.4, 0.0, 0.3]) + rng.normal(0.0, 0.005, 3)
        lat, lon, alt = ned_to_wgs84(np.zeros(3), 13.0827, 80.2707, 50.0)
        pkt = SensorPacket(
            t_s=t_k,
            accel_channels=acc_ch,
            gyro_channels=gyr_ch,
            baro_alt_m=float(rng.normal(0.0, 0.1)) if k % 4 == 0 else None,
            mag_raw=mag if k % 5 == 0 else None,
            gps_lat_deg=lat if k % 20 == 0 else None,
            gps_lon_deg=lon if k % 20 == 0 else None,
            gps_alt_m=alt if k % 20 == 0 else None,
        )
        out = nav_sys.process_sensor_packet(pkt, goal_ned=np.array([5.0, 0.0, -5.0]))
    nav_sys.close()

    report = {
        "vehicle": vehicle.name,
        "mission": mission,
        "wall_time_s": round(time.monotonic() - t_wall0, 2),
        "training": train_summary.__dict__,
        "sitl_metrics": eval_metrics,
        "mean_nees": float(np.mean(nees_list)),
        "system_pipeline_initialized": bool(out.get("initialized", False)),
        "system_imu_count": int(nav_sys.counts["imu"]),
        "plot_path": str(plot_path),
    }

    report_path = Path(out_dir) / "sitl_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Run NavCore end-to-end SITL")
    p.add_argument("--vehicle", default="hexacopter")
    p.add_argument("--mission", default="figure8")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    res = run_full_sitl(
        vehicle_name=args.vehicle,
        mission=args.mission,
        duration_s=args.duration,
        train_episodes=args.episodes,
        out_dir=args.out_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
