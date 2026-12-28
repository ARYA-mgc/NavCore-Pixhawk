"""Train MBL dynamics, MBL health monitor, and PPO RL policies across drone profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navcore.config import LearningConfig, NoiseParams, VehicleProfile  # noqa: E402
from navcore.learning.trainer import PPODynaTrainer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Train NavCore MBL and RL agents")
    p.add_argument("--vehicle", default="hexacopter")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--duration", type=float, default=12.0)
    p.add_argument("--checkpoint-dir", default="models")
    args = p.parse_args()

    vehicle = VehicleProfile.from_name(args.vehicle)
    noise = NoiseParams.from_yaml()
    cfg = LearningConfig(checkpoint_dir=args.checkpoint_dir)
    trainer = PPODynaTrainer(vehicle=vehicle, noise=noise, cfg=cfg)
    summary = trainer.train(episodes=args.episodes, duration_s=args.duration, save_checkpoints=True)
    print(json.dumps(summary.__dict__, indent=2))


if __name__ == "__main__":
    main()
