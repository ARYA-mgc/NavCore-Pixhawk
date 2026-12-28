"""Model-Based Learning (MBL) dynamics residual learner and plant forward predictor."""

from __future__ import annotations

from collections import deque
import logging
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from navcore.config import VehicleProfile
from navcore.math_utils import GRAVITY_NED, quat_to_dcm, quat_to_euler

log = logging.getLogger("navcore.learning.mbl_dynamics")


class ResidualDynamicsNet(nn.Module):
    """Physics-guided residual acceleration network f_theta(s, u) in NED."""

    INPUT_DIM = 16
    OUTPUT_DIM = 3

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        out_head = nn.Linear(hidden_dim, self.OUTPUT_DIM)
        nn.init.zeros_(out_head.weight)
        nn.init.zeros_(out_head.bias)
        self.net = nn.Sequential(
            nn.Linear(self.INPUT_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            out_head,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.net(x), -3.0, 3.0)


class ForwardPlantNet(nn.Module):
    """Learned closed-loop residual state delta network for Dyna-MBL rollouts."""

    INPUT_DIM = 14
    OUTPUT_DIM = 6  # [d_pos(3), d_vel(3)] correction over analytical kinematics

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        out_head = nn.Linear(hidden_dim, self.OUTPUT_DIM)
        nn.init.zeros_(out_head.weight)
        nn.init.zeros_(out_head.bias)
        self.net = nn.Sequential(
            nn.Linear(self.INPUT_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            out_head,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.net(x), -2.0, 2.0)


class OnlineAerodynamicRLS:
    """Fast online Recursive Least Squares residual compensator for any drone."""

    FEAT_DIM = 7

    def __init__(self, forgetting_factor: float = 0.995, max_accel_corr: float = 1.5) -> None:
        self.lam = float(forgetting_factor)
        self.max_accel_corr = float(max_accel_corr)
        self.weights = np.zeros((3, self.FEAT_DIM), dtype=np.float64)
        self.P = np.eye(self.FEAT_DIM, dtype=np.float64) * 5.0
        self.updates = 0
        self.last_residual_norm = 0.0

    @staticmethod
    def build_features(
        vel_ned: np.ndarray,
        accel_body: np.ndarray,
        gyro_body: np.ndarray,
    ) -> np.ndarray:
        """Build 7-D regressor invariant to yaw."""
        speed = float(np.linalg.norm(vel_ned))
        return np.array(
            [
                float(vel_ned[0]),
                float(vel_ned[1]),
                float(vel_ned[2]),
                float(accel_body[0]) * 0.1,
                float(accel_body[1]) * 0.1,
                float(np.linalg.norm(gyro_body)),
                min(speed, 30.0) * 0.1,
            ],
            dtype=np.float64,
        )

    def predict(
        self,
        vel_ned: np.ndarray,
        accel_body: np.ndarray,
        gyro_body: np.ndarray,
    ) -> np.ndarray:
        """Predict online residual acceleration correction in NED (m/s^2)."""
        phi = self.build_features(vel_ned, accel_body, gyro_body)
        corr = self.weights @ phi
        return np.asarray(np.clip(corr, -self.max_accel_corr, self.max_accel_corr), dtype=np.float64)

    def update(
        self,
        vel_ned: np.ndarray,
        accel_body: np.ndarray,
        gyro_body: np.ndarray,
        target_residual_ned: np.ndarray,
    ) -> float:
        """Update RLS weights from observed acceleration residual."""
        phi = self.build_features(vel_ned, accel_body, gyro_body)
        target = np.clip(np.asarray(target_residual_ned, dtype=np.float64), -5.0, 5.0)
        pred = self.weights @ phi
        err = target - pred

        p_phi = self.P @ phi
        denom = self.lam + float(phi @ p_phi)
        k_gain = p_phi / max(denom, 1e-8)

        self.weights += np.outer(err, k_gain)
        self.weights = np.clip(self.weights, -2.0, 2.0)
        self.P = (self.P - np.outer(k_gain, p_phi)) / self.lam
        # Trace cap prevents covariance windup during hover.
        p_trace = float(np.trace(self.P))
        if p_trace > 100.0:
            self.P *= 100.0 / p_trace

        self.updates += 1
        self.last_residual_norm = float(np.linalg.norm(err))
        return self.last_residual_norm


class MBLDynamicsLearner:
    """Combined physics + online RLS + PyTorch residual dynamics learner."""

    def __init__(
        self,
        vehicle: VehicleProfile | None = None,
        hidden_dim: int = 64,
        lr: float = 1e-3,
        rls_forgetting: float = 0.995,
        buffer_capacity: int = 4096,
    ) -> None:
        self.vehicle = vehicle or VehicleProfile()
        self.device = torch.device("cpu")
        self.residual_net = ResidualDynamicsNet(hidden_dim=hidden_dim).to(self.device)
        self.plant_net = ForwardPlantNet(hidden_dim=hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.residual_net.parameters()) + list(self.plant_net.parameters()),
            lr=lr,
            weight_decay=1e-5,
        )
        self.rls = OnlineAerodynamicRLS(forgetting_factor=rls_forgetting)
        self._res_buffer: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=buffer_capacity)
        self._plant_buffer: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=buffer_capacity)
        self.training_steps = 0
        self.last_loss = 0.0

    def build_residual_features(
        self,
        vel_ned: np.ndarray,
        quat: np.ndarray,
        accel_body: np.ndarray,
        gyro_body: np.ndarray,
        wind_ne: np.ndarray,
    ) -> np.ndarray:
        """Build 16-D normalized feature vector for ResidualDynamicsNet."""
        r_bn = quat_to_dcm(quat)
        speed = float(np.linalg.norm(vel_ned))
        mass_norm = self.vehicle.mass_kg / 5.0
        return np.array(
            [
                float(vel_ned[0]) * 0.1,
                float(vel_ned[1]) * 0.1,
                float(vel_ned[2]) * 0.1,
                float(r_bn[2, 0]),
                float(r_bn[2, 1]),
                float(r_bn[2, 2]),
                float(accel_body[0]) * 0.1,
                float(accel_body[1]) * 0.1,
                float((accel_body[2] + GRAVITY_NED[2]) * 0.1),
                float(gyro_body[0]),
                float(gyro_body[1]),
                float(gyro_body[2]),
                float(wind_ne[0]) * 0.1,
                float(wind_ne[1]) * 0.1,
                min(speed, 30.0) * 0.1,
                mass_norm,
            ],
            dtype=np.float32,
        )

    def build_plant_features(
        self,
        vel_ned: np.ndarray,
        euler: np.ndarray,
        cmd_vel: np.ndarray,
        wind_ne: np.ndarray,
    ) -> np.ndarray:
        """Build 14-D feature vector for closed-loop ForwardPlantNet."""
        drag = self.vehicle.drag_coeffs_xyz
        return np.array(
            [
                float(vel_ned[0]) * 0.1,
                float(vel_ned[1]) * 0.1,
                float(vel_ned[2]) * 0.1,
                float(euler[0]),
                float(euler[1]),
                float(np.sin(euler[2])),
                float(np.cos(euler[2])),
                float(cmd_vel[0]) * 0.1,
                float(cmd_vel[1]) * 0.1,
                float(cmd_vel[2]) * 0.1,
                float(wind_ne[0]) * 0.1,
                float(wind_ne[1]) * 0.1,
                float(drag[0]),
                float(self.vehicle.mass_kg) * 0.2,
            ],
            dtype=np.float32,
        )

    def predict_residual_accel_ned(
        self,
        vel_ned: np.ndarray,
        quat: np.ndarray,
        accel_body: np.ndarray,
        gyro_body: np.ndarray,
        wind_ne: np.ndarray,
        blend_nn: float = 0.5,
    ) -> np.ndarray:
        """Combine fast online RLS residual and neural residual correction."""
        rls_corr = self.rls.predict(vel_ned, accel_body, gyro_body)
        if blend_nn <= 0.0:
            return rls_corr

        feat = self.build_residual_features(vel_ned, quat, accel_body, gyro_body, wind_ne)
        with torch.no_grad():
            inp = torch.from_numpy(feat).unsqueeze(0).to(self.device)
            nn_corr = self.residual_net(inp).squeeze(0).cpu().numpy().astype(np.float64)
        combined = (1.0 - blend_nn) * rls_corr + blend_nn * nn_corr
        return np.asarray(np.clip(combined, -2.5, 2.5), dtype=np.float64)

    def predict_next_kinematics(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        quat: np.ndarray,
        cmd_vel: np.ndarray,
        wind_ne: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict next (pos, vel) using nominal closed-loop drag physics + MBL delta."""
        tau_v = max(self.vehicle.motor_tau_s * 5.0, 0.25)
        wind_3d = np.array([wind_ne[0], wind_ne[1], 0.0], dtype=np.float64)
        v_air = vel_ned - wind_3d
        drag = np.asarray(self.vehicle.drag_coeffs_xyz, dtype=np.float64)
        a_drag = -(drag / max(self.vehicle.mass_kg, 0.2)) * v_air * np.abs(v_air)
        a_track = (cmd_vel[0:3] - vel_ned) / tau_v
        a_nom = a_track + 0.1 * a_drag

        vel_nom = vel_ned + a_nom * dt
        pos_nom = pos_ned + vel_ned * dt + 0.5 * a_nom * (dt**2)

        euler = quat_to_euler(quat)
        feat = self.build_plant_features(vel_ned, euler, cmd_vel, wind_ne)
        with torch.no_grad():
            inp = torch.from_numpy(feat).unsqueeze(0).to(self.device)
            delta = self.plant_net(inp).squeeze(0).cpu().numpy().astype(np.float64)

        pos_next = pos_nom + delta[0:3] * dt
        vel_next = vel_nom + delta[3:6] * dt
        return pos_next, vel_next

    def rollout_horizon(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        quat: np.ndarray,
        cmd_sequence: np.ndarray,
        wind_ne: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Roll out H steps forward using the learned forward MBL model."""
        horizon = int(cmd_sequence.shape[0])
        pos_traj = np.zeros((horizon, 3), dtype=np.float64)
        vel_traj = np.zeros((horizon, 3), dtype=np.float64)
        p_cur = pos_ned.copy()
        v_cur = vel_ned.copy()
        for idx in range(horizon):
            p_cur, v_cur = self.predict_next_kinematics(
                p_cur, v_cur, quat, cmd_sequence[idx], wind_ne, dt
            )
            pos_traj[idx] = p_cur
            vel_traj[idx] = v_cur
        return pos_traj, vel_traj

    def record_transition(
        self,
        vel_ned: np.ndarray,
        quat: np.ndarray,
        accel_body: np.ndarray,
        gyro_body: np.ndarray,
        wind_ne: np.ndarray,
        target_residual_accel: np.ndarray,
        pos_curr: Optional[np.ndarray] = None,
        pos_next: Optional[np.ndarray] = None,
        vel_next: Optional[np.ndarray] = None,
        cmd_vel: Optional[np.ndarray] = None,
        dt: float = 0.01,
    ) -> None:
        """Record transition into RLS online adaptor and neural replay buffers."""
        self.rls.update(vel_ned, accel_body, gyro_body, target_residual_accel)
        res_feat = self.build_residual_features(vel_ned, quat, accel_body, gyro_body, wind_ne)
        res_tgt = np.clip(np.asarray(target_residual_accel, dtype=np.float32), -3.0, 3.0)
        self._res_buffer.append((res_feat, res_tgt))

        if pos_curr is not None and pos_next is not None and vel_next is not None and cmd_vel is not None:
            euler = quat_to_euler(quat)
            plant_feat = self.build_plant_features(vel_ned, euler, cmd_vel, wind_ne)
            tau_v = max(self.vehicle.motor_tau_s * 5.0, 0.25)
            wind_3d = np.array([wind_ne[0], wind_ne[1], 0.0], dtype=np.float64)
            v_air = vel_ned - wind_3d
            drag = np.asarray(self.vehicle.drag_coeffs_xyz, dtype=np.float64)
            a_drag = -(drag / max(self.vehicle.mass_kg, 0.2)) * v_air * np.abs(v_air)
            a_nom = (cmd_vel[0:3] - vel_ned) / tau_v + 0.1 * a_drag
            vel_nom = vel_ned + a_nom * dt
            pos_nom = pos_curr + vel_ned * dt + 0.5 * a_nom * (dt**2)
            inv_dt = 1.0 / max(dt, 1e-4)
            delta_tgt = np.concatenate([(pos_next - pos_nom) * inv_dt, (vel_next - vel_nom) * inv_dt])
            delta_tgt = np.clip(delta_tgt, -2.0, 2.0).astype(np.float32)
            self._plant_buffer.append((plant_feat, delta_tgt))

    def train_step(self, batch_size: int = 64, epochs: int = 2) -> Dict[str, float]:
        """Run supervised SGD updates on buffered physics-residual and rollout data."""
        if len(self._res_buffer) < max(16, batch_size // 2):
            return {"res_loss": 0.0, "plant_loss": 0.0}

        rng = np.random.default_rng(self.training_steps + 7)
        res_items = list(self._res_buffer)
        plant_items = list(self._plant_buffer)

        total_res_loss = 0.0
        total_plant_loss = 0.0
        n_batches = 0

        self.residual_net.train()
        self.plant_net.train()

        for _ in range(epochs):
            idx_r = rng.integers(0, len(res_items), size=min(batch_size, len(res_items)))
            x_r = torch.from_numpy(np.stack([res_items[i][0] for i in idx_r])).to(self.device)
            y_r = torch.from_numpy(np.stack([res_items[i][1] for i in idx_r])).to(self.device)
            pred_r = self.residual_net(x_r)
            loss_r = F.smooth_l1_loss(pred_r, y_r)

            loss_p = torch.tensor(0.0, device=self.device)
            if len(plant_items) >= 16:
                idx_p = rng.integers(0, len(plant_items), size=min(batch_size, len(plant_items)))
                x_p = torch.from_numpy(np.stack([plant_items[i][0] for i in idx_p])).to(self.device)
                y_p = torch.from_numpy(np.stack([plant_items[i][1] for i in idx_p])).to(self.device)
                pred_p = self.plant_net(x_p)
                loss_p = F.smooth_l1_loss(pred_p, y_p)

            loss = loss_r + 0.5 * loss_p
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.residual_net.parameters()) + list(self.plant_net.parameters()),
                1.0,
            )
            self.optimizer.step()

            total_res_loss += float(loss_r.item())
            total_plant_loss += float(loss_p.item())
            n_batches += 1
            self.training_steps += 1

        self.residual_net.eval()
        self.plant_net.eval()
        self.last_loss = (total_res_loss + total_plant_loss) / max(n_batches, 1)
        return {
            "res_loss": total_res_loss / max(n_batches, 1),
            "plant_loss": total_plant_loss / max(n_batches, 1),
        }

    def save(self, path: Path | str) -> None:
        """Persist MBL neural models and RLS parameters."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "residual_net": self.residual_net.state_dict(),
                "plant_net": self.plant_net.state_dict(),
                "rls_weights": self.rls.weights,
                "vehicle": self.vehicle.name,
            },
            target,
        )

    def load(self, path: Path | str) -> None:
        """Load saved MBL neural and RLS weights."""
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.residual_net.load_state_dict(ckpt["residual_net"])
        self.plant_net.load_state_dict(ckpt["plant_net"])
        if "rls_weights" in ckpt:
            self.rls.weights = np.asarray(ckpt["rls_weights"], dtype=np.float64)
        self.residual_net.eval()
        self.plant_net.eval()
