"""Reinforcement Learning (PPO) policies for adaptive ESKF tuning and UAV guidance."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from navcore.config import VehicleProfile


def _init_orthogonal(layer: nn.Linear, gain: float = 1.0) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)


class PPOActorCritic(nn.Module):
    """Continuous-action Gaussian Actor-Critic network for PPO."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.6))

        for m in self.actor:
            if isinstance(m, nn.Linear):
                _init_orthogonal(m, gain=np.sqrt(2.0))
        _init_orthogonal(self.actor[-1], gain=0.01)  # type: ignore[arg-type]

        for m in self.critic:
            if isinstance(m, nn.Linear):
                _init_orthogonal(m, gain=np.sqrt(2.0))
        _init_orthogonal(self.critic[-1], gain=1.0)  # type: ignore[arg-type]

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = torch.tanh(self.actor(obs))
        std = torch.exp(torch.clamp(self.log_std, -3.5, 0.4))
        value = self.critic(obs).squeeze(-1)
        return mean, std, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, value = self.forward(obs)
        dist = Normal(mean, std)
        if action is None:
            raw_act = mean if deterministic else dist.rsample()
            action = torch.clamp(raw_act, -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, value


class RLFilterTunerAgent:
    """PPO policy that dynamically tunes ESKF Q and R matrices from filter diagnostics."""

    OBS_DIM = 10
    ACT_DIM = 5  # [q_vel, q_att, r_baro, r_mag, r_gps]

    def __init__(self, hidden_dim: int = 64, lr: float = 3e-4) -> None:
        self.device = torch.device("cpu")
        self.net = PPOActorCritic(self.OBS_DIM, self.ACT_DIM, hidden_dim=hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)

    @staticmethod
    def build_observation(
        diag: Dict[str, float],
        accel_var: float,
        gyro_bias_norm: float,
        mbl_residual_norm: float,
    ) -> np.ndarray:
        """Normalize estimator and MBL health signals into 10-D observation."""
        return np.clip(
            np.array(
                [
                    diag.get("vibration_scale", 1.0) / 5.0,
                    min(accel_var, 5.0) / 2.0,
                    min(gyro_bias_norm, 0.1) * 10.0,
                    np.log1p(max(diag.get("pos_cov_trace", 0.0), 0.0)) / 5.0,
                    np.log1p(max(diag.get("vel_cov_trace", 0.0), 0.0)) / 4.0,
                    np.log1p(max(diag.get("att_cov_trace", 0.0), 0.0)) * 2.0,
                    min(diag.get("baro_nis_ema", 1.0), 15.0) / 5.0,
                    min(diag.get("mag_nis_ema", 1.0), 15.0) / 5.0,
                    min(diag.get("gps_nis_ema", 1.0), 15.0) / 5.0,
                    min(mbl_residual_norm, 5.0) / 2.0,
                ],
                dtype=np.float32,
            ),
            -5.0,
            5.0,
        )

    @staticmethod
    def action_to_scales(raw_action: np.ndarray) -> Dict[str, float]:
        """Map [-1, 1] policy outputs to bounded Q and R multipliers centered near 1.0."""
        a = np.clip(np.asarray(raw_action, dtype=np.float64), -1.0, 1.0)
        q_scales = np.exp(a[0:2] * 1.15)  # [0.32, 3.16]
        r_scales = np.where(
            a[2:5] >= 0.0,
            np.exp(a[2:5] * 1.25),        # inflate up to 3.49x under noise/disturbance
            np.exp(a[2:5] * 0.28),        # tighten gently down to 0.75x minimum
        )
        return {
            "q_vel_scale": float(q_scales[0]),
            "q_att_scale": float(q_scales[1]),
            "r_baro_scale": float(r_scales[0]),
            "r_mag_scale": float(r_scales[1]),
            "r_gps_scale": float(r_scales[2]),
        }

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, float, float]:
        """Return (action, log_prob, value) for one observation."""
        obs_t = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            act, lp, _, val = self.net.get_action_and_value(obs_t, deterministic=deterministic)
        return (
            act.squeeze(0).cpu().numpy().astype(np.float64),
            float(lp.item()),
            float(val.item()),
        )

    def export_numpy_weights(self) -> Dict[str, np.ndarray]:
        """Export actor weights for lightweight pure-NumPy or MATLAB deployment."""
        weights: Dict[str, np.ndarray] = {}
        lin_idx = 0
        for layer in self.net.actor:
            if isinstance(layer, nn.Linear):
                weights[f"W{lin_idx}"] = layer.weight.detach().cpu().numpy().astype(np.float64)
                weights[f"b{lin_idx}"] = layer.bias.detach().cpu().numpy().astype(np.float64)
                lin_idx += 1
        return weights

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict()}, target)

    def load(self, path: Path | str) -> None:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        self.net.eval()


class RLGuidanceAgent:
    """PPO guidance policy combining stabilizing PD baseline with learned residual control."""

    OBS_DIM = 12
    ACT_DIM = 4  # [vx_res, vy_res, vz_res, yaw_rate_res]

    def __init__(
        self,
        vehicle: VehicleProfile | None = None,
        hidden_dim: int = 64,
        lr: float = 3e-4,
    ) -> None:
        self.vehicle = vehicle or VehicleProfile()
        self.device = torch.device("cpu")
        self.net = PPOActorCritic(self.OBS_DIM, self.ACT_DIM, hidden_dim=hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)

    @staticmethod
    def build_observation(
        pos_ned: np.ndarray,
        goal_ned: np.ndarray,
        vel_ned: np.ndarray,
        euler: np.ndarray,
        wind_ne: np.ndarray,
        pos_std_m: float,
    ) -> np.ndarray:
        """Build 12-D navigation guidance observation."""
        rel_goal = np.clip((goal_ned - pos_ned) / 25.0, -2.0, 2.0)
        vel_scaled = np.clip(vel_ned / 15.0, -2.0, 2.0)
        return np.array(
            [
                float(rel_goal[0]),
                float(rel_goal[1]),
                float(rel_goal[2]),
                float(vel_scaled[0]),
                float(vel_scaled[1]),
                float(vel_scaled[2]),
                float(euler[0]),
                float(euler[1]),
                float(np.sin(euler[2])),
                float(np.cos(euler[2])),
                float(np.clip(wind_ne[0] / 10.0, -1.5, 1.5)),
                float(np.clip(pos_std_m / 10.0, 0.0, 3.0)),
            ],
            dtype=np.float32,
        )

    def nominal_pd_command(
        self,
        pos_ned: np.ndarray,
        goal_ned: np.ndarray,
        vel_ned: np.ndarray,
        yaw_cur: float,
        goal_yaw: float = 0.0,
        pos_std_m: float = 1.0,
    ) -> np.ndarray:
        """Compute smooth uncertainty-aware baseline velocity guidance command."""
        err = goal_ned - pos_ned
        # Reduce aggressive speed when estimator position uncertainty grows.
        unc_scale = 1.0 / (1.0 + 0.08 * max(pos_std_m - 1.5, 0.0))
        vx = 0.9 * float(err[0]) - 0.15 * float(vel_ned[0])
        vy = 0.9 * float(err[1]) - 0.15 * float(vel_ned[1])
        vz = 1.0 * float(err[2]) - 0.15 * float(vel_ned[2])

        h_speed = float(np.hypot(vx, vy))
        max_h = self.vehicle.max_horiz_vel_mps * 0.6 * unc_scale
        if h_speed > max_h and h_speed > 1e-6:
            scale = max_h / h_speed
            vx *= scale
            vy *= scale
        max_v = self.vehicle.max_vert_vel_mps * 0.6
        vz = float(np.clip(vz, -max_v, max_v))

        yaw_err = float(np.arctan2(np.sin(goal_yaw - yaw_cur), np.cos(goal_yaw - yaw_cur)))
        yaw_rate = float(np.clip(1.2 * yaw_err, -self.vehicle.max_yaw_rate_radps, self.vehicle.max_yaw_rate_radps))
        return np.array([vx, vy, vz, yaw_rate], dtype=np.float64)

    def select_command(
        self,
        pos_ned: np.ndarray,
        goal_ned: np.ndarray,
        vel_ned: np.ndarray,
        euler: np.ndarray,
        wind_ne: np.ndarray,
        pos_std_m: float,
        goal_yaw: float = 0.0,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Compute hybrid PD + RL residual guidance command [vx, vy, vz, yaw_rate]."""
        obs = self.build_observation(pos_ned, goal_ned, vel_ned, euler, wind_ne, pos_std_m)
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            act, lp, _, val = self.net.get_action_and_value(obs_t, deterministic=deterministic)

        raw_act = act.squeeze(0).cpu().numpy().astype(np.float64)
        base_cmd = self.nominal_pd_command(
            pos_ned, goal_ned, vel_ned, float(euler[2]), goal_yaw=goal_yaw, pos_std_m=pos_std_m
        )
        res_scale = np.array(
            [
                self.vehicle.max_horiz_vel_mps * 0.25,
                self.vehicle.max_horiz_vel_mps * 0.25,
                self.vehicle.max_vert_vel_mps * 0.25,
                self.vehicle.max_yaw_rate_radps * 0.35,
            ],
            dtype=np.float64,
        )
        cmd = base_cmd + raw_act * res_scale
        h_speed = float(np.hypot(cmd[0], cmd[1]))
        if h_speed > self.vehicle.max_horiz_vel_mps:
            s = self.vehicle.max_horiz_vel_mps / h_speed
            cmd[0] *= s
            cmd[1] *= s
        cmd[2] = float(np.clip(cmd[2], -self.vehicle.max_vert_vel_mps, self.vehicle.max_vert_vel_mps))
        cmd[3] = float(np.clip(cmd[3], -self.vehicle.max_yaw_rate_radps, self.vehicle.max_yaw_rate_radps))
        return cmd, obs, raw_act, float(lp.item()), float(val.item())

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict(), "vehicle": self.vehicle.name}, target)

    def load(self, path: Path | str) -> None:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        self.net.eval()
