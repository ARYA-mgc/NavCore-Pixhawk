"""Tests for RL PPO agents, universal drone SITL environment, and Dyna-PPO trainer."""

from pathlib import Path
import numpy as np

from navcore.config import LearningConfig, NoiseParams, VehicleProfile
from navcore.learning.rl_agents import RLFilterTunerAgent, RLGuidanceAgent
from navcore.learning.sitl_env import DroneNavSITLEnv, ScenarioConfig
from navcore.learning.trainer import PPODynaTrainer


def test_rl_agents_shapes_and_numpy_export(tmp_path: Path):
    tuner = RLFilterTunerAgent(hidden_dim=32)
    obs = np.zeros(RLFilterTunerAgent.OBS_DIM, dtype=np.float32)
    act, lp, val = tuner.select_action(obs, deterministic=True)
    assert act.shape == (RLFilterTunerAgent.ACT_DIM,)
    assert np.isfinite(lp) and np.isfinite(val)
    scales = RLFilterTunerAgent.action_to_scales(act)
    assert all(0.2 < v < 10.0 for v in scales.values())

    weights = tuner.export_numpy_weights()
    assert "W0" in weights and "b0" in weights
    ckpt = tmp_path / "tuner.pt"
    tuner.save(ckpt)
    tuner.load(ckpt)

    guidance = RLGuidanceAgent(VehicleProfile.from_name("quadcopter"), hidden_dim=32)
    cmd, g_obs, g_act, _, _ = guidance.select_command(
        np.zeros(3),
        np.array([10.0, 5.0, -5.0]),
        np.zeros(3),
        np.zeros(3),
        np.zeros(2),
        pos_std_m=1.0,
    )
    assert cmd.shape == (4,)
    assert g_obs.shape == (RLGuidanceAgent.OBS_DIM,)
    assert g_act.shape == (RLGuidanceAgent.ACT_DIM,)


def test_sitl_env_across_multiple_drones():
    for v_name in ("quadcopter", "hexacopter", "fixed_wing_vtol"):
        vp = VehicleProfile.from_name(v_name)
        sc = ScenarioConfig(mission="square", duration_s=3.0, dt=0.02, gps_outage_start_s=1.0, gps_outage_end_s=2.0)
        env = DroneNavSITLEnv(vehicle=vp, noise=NoiseParams(), scenario=sc)
        obs = env.reset(seed=42)
        assert "filter" in obs and "guidance" in obs
        done = False
        while not done:
            obs, rew, done, info = env.step()
        assert np.all(np.isfinite(env.eskf.x))
        assert info["pos_err"] < 15.0


def test_ppo_dyna_trainer_runs_and_saves(tmp_path: Path):
    vp = VehicleProfile.from_name("hexacopter")
    cfg = LearningConfig(
        dynamics_hidden_dim=32,
        health_hidden_dim=16,
        rl_hidden_dim=32,
        checkpoint_dir=str(tmp_path / "models"),
    )
    trainer = PPODynaTrainer(vehicle=vp, noise=NoiseParams(), cfg=cfg, seed=7)
    summary = trainer.train(episodes=3, duration_s=4.0, decision_stride=5, save_checkpoints=True)
    assert summary.episodes == 3
    assert summary.mean_eskf_rmse_m < summary.mean_dr_rmse_m
    assert (tmp_path / "models" / "mbl_dynamics.pt").is_file()
    assert (tmp_path / "models" / "mbl_health.pt").is_file()
    assert (tmp_path / "models" / "rl_filter_tuner.pt").is_file()
    assert (tmp_path / "models" / "rl_guidance.pt").is_file()
