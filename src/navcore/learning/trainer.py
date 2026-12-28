"""Dyna-MBL + PPO Reinforcement Learning training and evaluation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

from navcore.config import LearningConfig, NoiseParams, VehicleProfile
from navcore.learning.mbl_dynamics import MBLDynamicsLearner
from navcore.learning.mbl_health import ModelBasedHealthMonitor
from navcore.learning.rl_agents import RLFilterTunerAgent, RLGuidanceAgent
from navcore.learning.sitl_env import DroneNavSITLEnv, ScenarioConfig

log = logging.getLogger("navcore.learning.trainer")


@dataclass
class TrainingSummary:
    """Metrics produced by a Dyna-MBL + PPO training session."""

    episodes: int
    mean_filter_return: float
    mean_guidance_return: float
    mean_eskf_rmse_m: float
    mean_dr_rmse_m: float
    final_mbl_loss: float
    checkpoint_dir: str


class _RolloutBuffer:
    def __init__(self) -> None:
        self.obs: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []

    def add(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        self.obs.append(obs.copy())
        self.actions.append(act.copy())
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.dones.append(bool(done))

    def clear(self) -> None:
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()


class PPODynaTrainer:
    """Trains MBL dynamics, MBL health autoencoder, and PPO RL agents in SITL."""

    def __init__(
        self,
        vehicle: VehicleProfile | None = None,
        noise: NoiseParams | None = None,
        cfg: LearningConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.vehicle = vehicle or VehicleProfile()
        self.noise = noise or NoiseParams()
        self.cfg = cfg or LearningConfig()
        self.seed = seed
        torch.manual_seed(seed)

        self.mbl_dynamics = MBLDynamicsLearner(
            vehicle=self.vehicle,
            hidden_dim=self.cfg.dynamics_hidden_dim,
            lr=self.cfg.mbl_lr,
            rls_forgetting=self.cfg.rls_forgetting_factor,
        )
        self.mbl_health = ModelBasedHealthMonitor(
            hidden_dim=self.cfg.health_hidden_dim,
            baseline_samples=120,
            cusum_drift=self.cfg.cusum_drift,
            cusum_threshold=self.cfg.cusum_threshold,
        )
        self.filter_agent = RLFilterTunerAgent(
            hidden_dim=self.cfg.rl_hidden_dim,
            lr=self.cfg.ppo_lr,
        )
        self.guidance_agent = RLGuidanceAgent(
            vehicle=self.vehicle,
            hidden_dim=self.cfg.rl_hidden_dim,
            lr=self.cfg.ppo_lr,
        )

    def _compute_gae(
        self,
        rewards: List[float],
        values: List[float],
        dones: List[bool],
        last_value: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(rewards)
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in range(n - 1, -1, -1):
            next_non_term = 0.0 if dones[t] else 1.0
            next_val = last_value if t == n - 1 else values[t + 1]
            delta = rewards[t] + self.cfg.gamma * next_val * next_non_term - values[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * next_non_term * gae
            adv[t] = gae
        returns = adv + np.asarray(values, dtype=np.float32)
        return adv, returns

    def _ppo_update(
        self,
        net,
        optimizer: torch.optim.Optimizer,
        buf: _RolloutBuffer,
        epochs: int = 4,
        batch_size: int = 64,
    ) -> float:
        if len(buf.obs) < 16:
            return 0.0

        adv_np, ret_np = self._compute_gae(buf.rewards, buf.values, buf.dones)
        adv_np = (adv_np - np.mean(adv_np)) / (np.std(adv_np) + 1e-8)

        obs_t = torch.from_numpy(np.stack(buf.obs).astype(np.float32))
        act_t = torch.from_numpy(np.stack(buf.actions).astype(np.float32))
        old_lp_t = torch.from_numpy(np.asarray(buf.log_probs, dtype=np.float32))
        adv_t = torch.from_numpy(adv_np)
        ret_t = torch.from_numpy(ret_np)

        n = obs_t.shape[0]
        rng = np.random.default_rng(self.seed + 11)
        last_loss = 0.0
        net.train()

        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                _, new_lp, entropy, val = net.get_action_and_value(obs_t[idx], act_t[idx])
                ratio = torch.exp(new_lp - old_lp_t[idx])
                pg1 = -adv_t[idx] * ratio
                pg2 = -adv_t[idx] * torch.clamp(ratio, 1.0 - self.cfg.ppo_clip, 1.0 + self.cfg.ppo_clip)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = F.mse_loss(val, ret_t[idx])
                ent_loss = entropy.mean()
                loss = pg_loss + self.cfg.value_coef * v_loss - self.cfg.entropy_coef * ent_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), self.cfg.max_grad_norm)
                optimizer.step()
                last_loss = float(loss.item())

        net.eval()
        return last_loss

    def _dyna_model_rollout(
        self,
        seed_states: List[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        buf_guidance: _RolloutBuffer,
        dt: float = 0.05,
    ) -> None:
        """Use learned MBL forward plant model to generate synthetic Dyna guidance rollouts."""
        if not seed_states:
            return
        horizon = self.cfg.dyna_rollout_horizon
        for pos, vel, quat, goal, wind in seed_states[:8]:
            p_cur = pos.copy()
            v_cur = vel.copy()
            euler = np.zeros(3, dtype=np.float64)
            for h_idx in range(horizon):
                cmd, obs, raw_act, lp, val = self.guidance_agent.select_command(
                    p_cur, goal, v_cur, euler, wind, pos_std_m=1.0, deterministic=False
                )
                p_next, v_next = self.mbl_dynamics.predict_next_kinematics(
                    p_cur, v_cur, quat, cmd, wind, dt
                )
                rew = -0.15 * float(np.linalg.norm(p_next - goal)) - 0.02 * float(np.linalg.norm(cmd[0:3]))
                buf_guidance.add(obs, raw_act, lp, rew, val, done=(h_idx == horizon - 1))
                p_cur, v_cur = p_next, v_next

    def train(
        self,
        episodes: int = 8,
        duration_s: float = 12.0,
        decision_stride: int = 5,
        save_checkpoints: bool = True,
    ) -> TrainingSummary:
        """Run integrated MBL + Dyna-PPO RL training in SITL."""
        filter_buf = _RolloutBuffer()
        guidance_buf = _RolloutBuffer()
        nominal_health_feats: List[np.ndarray] = []

        filter_returns: List[float] = []
        guidance_returns: List[float] = []
        eskf_rmses: List[float] = []
        dr_rmses: List[float] = []
        mbl_loss = 0.0

        missions = ["figure8", "square", "hover"]

        for ep in range(episodes):
            mission = missions[ep % len(missions)]
            sc = ScenarioConfig(
                mission=mission,
                duration_s=duration_s,
                dt=0.01,
                gps_outage_start_s=duration_s * 0.4,
                gps_outage_end_s=duration_s * 0.7,
                vib_spike_start_s=duration_s * 0.2 if ep % 2 == 1 else -1.0,
                vib_spike_end_s=duration_s * 0.35 if ep % 2 == 1 else -1.0,
                seed=self.seed + ep,
            )
            env = DroneNavSITLEnv(
                vehicle=self.vehicle,
                noise=self.noise,
                scenario=sc,
                mbl_dynamics=self.mbl_dynamics,
                mbl_health=self.mbl_health,
            )
            obs = env.reset(seed=self.seed + ep)
            ep_f_ret = 0.0
            ep_g_ret = 0.0
            ep_pos_sq: List[float] = []
            ep_dr_sq: List[float] = []
            dyna_seeds: List[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

            f_act = np.zeros(RLFilterTunerAgent.ACT_DIM, dtype=np.float64)
            cmd = np.zeros(4, dtype=np.float64)
            done = False
            step = 0

            while not done:
                if step % decision_stride == 0:
                    f_act, f_lp, f_val = self.filter_agent.select_action(obs["filter"], deterministic=False)
                    euler = env.eskf.state["euler"]
                    pos_std = float(np.sqrt(max(np.trace(env.eskf.P[0:3, 0:3]), 0.0)))
                    cmd, g_obs, g_act, g_lp, g_val = self.guidance_agent.select_command(
                        env.eskf.x[0:3],
                        env.current_goal,
                        env.eskf.x[3:6],
                        euler,
                        env.eskf.x[19:21],
                        pos_std_m=pos_std,
                        deterministic=False,
                    )
                    if len(dyna_seeds) < 16 and step % 40 == 0:
                        dyna_seeds.append(
                            (
                                env.eskf.x[0:3].copy(),
                                env.eskf.x[3:6].copy(),
                                env.eskf.x[6:10].copy(),
                                env.current_goal.copy(),
                                env.eskf.x[19:21].copy(),
                            )
                        )

                next_obs, rew, done, info = env.step(filter_action=f_act, guidance_cmd=cmd)
                ep_f_ret += rew["filter"]
                ep_g_ret += rew["guidance"]
                ep_pos_sq.append(info["pos_err"] ** 2)
                ep_dr_sq.append(info["dr_err"] ** 2)

                if step % decision_stride == 0:
                    filter_buf.add(obs["filter"], f_act, f_lp, rew["filter"], f_val, done)
                    guidance_buf.add(g_obs, g_act, g_lp, rew["guidance"], g_val, done)
                    diag = env.eskf.get_diagnostic_features()
                    nominal_health_feats.append(
                        ModelBasedHealthMonitor.build_features(
                            accel_var=env._last_accel_var,
                            vib_level=env.imu_fusion.vibration_level,
                            gyro_bias_norm=float(np.linalg.norm(env.eskf.x[13:16])),
                            mbl_residual_norm=env._last_mbl_res_norm,
                            pos_cov_trace=diag["pos_cov_trace"],
                            vel_cov_trace=diag["vel_cov_trace"],
                            baro_nis_ema=diag["baro_nis_ema"],
                            gps_nis_ema=diag["gps_nis_ema"],
                        )
                    )

                obs = next_obs
                step += 1

            # Train MBL neural networks + Dyna imagined rollouts + PPO updates
            mbl_stats = self.mbl_dynamics.train_step(batch_size=64, epochs=3)
            mbl_loss = mbl_stats["res_loss"] + mbl_stats["plant_loss"]

            self._dyna_model_rollout(dyna_seeds, guidance_buf, dt=0.05)
            self._ppo_update(self.filter_agent.net, self.filter_agent.optimizer, filter_buf)
            self._ppo_update(self.guidance_agent.net, self.guidance_agent.optimizer, guidance_buf)
            filter_buf.clear()
            guidance_buf.clear()

            filter_returns.append(ep_f_ret)
            guidance_returns.append(ep_g_ret)
            eskf_rmses.append(float(np.sqrt(np.mean(ep_pos_sq))))
            dr_rmses.append(float(np.sqrt(np.mean(ep_dr_sq))))

        if len(nominal_health_feats) >= 20:
            self.mbl_health.fit_nominal(np.stack(nominal_health_feats), epochs=25)

        ckpt_dir = Path(self.cfg.checkpoint_dir)
        if save_checkpoints:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            self.mbl_dynamics.save(ckpt_dir / "mbl_dynamics.pt")
            self.mbl_health.save(ckpt_dir / "mbl_health.pt")
            self.filter_agent.save(ckpt_dir / "rl_filter_tuner.pt")
            self.guidance_agent.save(ckpt_dir / "rl_guidance.pt")

        return TrainingSummary(
            episodes=episodes,
            mean_filter_return=float(np.mean(filter_returns)),
            mean_guidance_return=float(np.mean(guidance_returns)),
            mean_eskf_rmse_m=float(np.mean(eskf_rmses)),
            mean_dr_rmse_m=float(np.mean(dr_rmses)),
            final_mbl_loss=float(mbl_loss),
            checkpoint_dir=str(ckpt_dir),
        )
