"""Command-line entry point for NavCore-Pixhawk SITL and live MAVLink modes."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from navcore.config import LearningConfig, NoiseParams, VehicleProfile
from navcore.learning.sitl_env import DroneNavSITLEnv, ScenarioConfig
from navcore.learning.trainer import PPODynaTrainer
from navcore.interfaces.telemetry import TrajectoryEvaluator
from navcore.system import NavCoreSystem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NavCore-Pixhawk: Universal Drone ESKF + MBL + RL Navigation"
    )
    parser.add_argument(
        "--mode",
        choices=("sitl", "train", "mavlink"),
        default="sitl",
        help="Execution mode: closed-loop SITL, MBL+RL training, or live MAVLink.",
    )
    parser.add_argument(
        "--vehicle",
        default="hexacopter",
        help="Drone profile from config/vehicle_profiles.yaml.",
    )
    parser.add_argument("--mission", default="figure8", choices=("figure8", "square", "hover"))
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--hz", type=int, default=100)
    parser.add_argument("--connection", default="/dev/ttyAMA0")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--out-dir", default="results")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    vehicle = VehicleProfile.from_name(args.vehicle)
    noise = NoiseParams.from_yaml()
    learn_cfg = LearningConfig()

    if args.mode == "train":
        trainer = PPODynaTrainer(vehicle=vehicle, noise=noise, cfg=learn_cfg)
        summary = trainer.train(episodes=args.episodes, duration_s=min(args.duration, 15.0))
        print(json.dumps(summary.__dict__, indent=2))
        return

    if args.mode == "mavlink":
        sys_nav = NavCoreSystem(
            vehicle=vehicle,
            noise=noise,
            learning_cfg=learn_cfg,
            connection_string=args.connection,
            baud=args.baud,
            update_hz=args.hz,
        )
        sys_nav.load_checkpoints()
        sys_nav.run_live()
        return

    # Closed-loop SITL mode
    ckpt_dir = Path(learn_cfg.checkpoint_dir)
    if not (ckpt_dir / "rl_filter_tuner.pt").is_file():
        trainer = PPODynaTrainer(vehicle=vehicle, noise=noise, cfg=learn_cfg)
        trainer.train(episodes=max(4, args.episodes), duration_s=10.0)

    sc = ScenarioConfig(
        mission=args.mission,
        duration_s=args.duration,
        dt=1.0 / args.hz,
        gps_outage_start_s=args.duration * 0.35,
        gps_outage_end_s=args.duration * 0.65,
        mag_disturbance_start_s=args.duration * 0.20,
        mag_disturbance_end_s=args.duration * 0.28,
        vib_spike_start_s=args.duration * 0.72,
        vib_spike_end_s=args.duration * 0.82,
    )
    env = DroneNavSITLEnv(vehicle=vehicle, noise=noise, scenario=sc)
    tuner = None
    guidance = None
    from navcore.learning.rl_agents import RLFilterTunerAgent, RLGuidanceAgent

    tuner = RLFilterTunerAgent(hidden_dim=learn_cfg.rl_hidden_dim)
    guidance = RLGuidanceAgent(vehicle=vehicle, hidden_dim=learn_cfg.rl_hidden_dim)
    if (ckpt_dir / "mbl_dynamics.pt").is_file():
        env.mbl_dynamics.load(ckpt_dir / "mbl_dynamics.pt")
    if (ckpt_dir / "mbl_health.pt").is_file():
        env.mbl_health.load(ckpt_dir / "mbl_health.pt")
    if (ckpt_dir / "rl_filter_tuner.pt").is_file():
        tuner.load(ckpt_dir / "rl_filter_tuner.pt")
    if (ckpt_dir / "rl_guidance.pt").is_file():
        guidance.load(ckpt_dir / "rl_guidance.pt")

    obs = env.reset()
    t_hist = []
    true_hist = []
    eskf_hist = []
    dr_hist = []
    mbl_scores = []

    done = False
    while not done:
        f_act, _, _ = tuner.select_action(obs["filter"], deterministic=True)
        euler = env.eskf.state["euler"]
        pos_std = float((env.eskf.P[0, 0] + env.eskf.P[1, 1] + env.eskf.P[2, 2]) ** 0.5)
        cmd, _, _, _, _ = guidance.select_command(
            env.eskf.x[0:3],
            env.current_goal,
            env.eskf.x[3:6],
            euler,
            env.eskf.x[19:21],
            pos_std_m=pos_std,
            deterministic=True,
        )
        obs, _, done, info = env.step(filter_action=f_act, guidance_cmd=cmd)
        t_hist.append(info["t_s"])
        true_hist.append(env.true_pos.copy())
        eskf_hist.append(env.eskf.x[0:3].copy())
        dr_hist.append(env.dr.pos.copy())
        mbl_scores.append(info["mbl_score"])

    import numpy as np

    metrics = TrajectoryEvaluator.evaluate(
        np.asarray(t_hist),
        np.asarray(true_hist),
        np.asarray(eskf_hist),
        np.asarray(dr_hist),
    )
    plot_path = TrajectoryEvaluator.save_sitl_plots(
        args.out_dir,
        np.asarray(t_hist),
        np.asarray(true_hist),
        np.asarray(eskf_hist),
        np.asarray(dr_hist),
        mbl_scores=mbl_scores,
    )
    metrics["plot_path"] = str(plot_path)  # type: ignore[assignment]
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
