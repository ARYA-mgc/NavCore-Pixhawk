"""Model-Based Health Monitor: Physics-residual CUSUM + Autoencoder anomaly scoring."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger("navcore.learning.mbl_health")


class ResidualAutoencoder(nn.Module):
    """Lightweight autoencoder trained on normalized nominal physics/filter telemetry."""

    INPUT_DIM = 8

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(self.INPUT_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.INPUT_DIM),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        out: torch.Tensor = self.decoder(z)
        return out


class CUSUMDetector:
    """Two-sided Page-Hinkley / CUSUM change-point detector on standardized residuals."""

    def __init__(self, drift: float = 0.5, threshold: float = 6.0) -> None:
        self.drift = float(drift)
        self.threshold = float(threshold)
        self.s_pos = 0.0
        self.s_neg = 0.0

    def update(self, z_score: float) -> Tuple[bool, float]:
        """Update cumulative sums and return (triggered, max_stat)."""
        self.s_pos = max(0.0, self.s_pos + z_score - self.drift)
        self.s_neg = max(0.0, self.s_neg - z_score - self.drift)
        stat = max(self.s_pos, self.s_neg)
        return stat > self.threshold, stat

    def reset(self) -> None:
        self.s_pos = 0.0
        self.s_neg = 0.0


@dataclass
class HealthReport:
    """Structured health assessment output from MBL monitor."""

    anomaly_detected: bool
    anomaly_score: float
    cusum_stat: float
    ae_error: float
    recommended_q_scale: float
    trigger_source: str


class ModelBasedHealthMonitor:
    """Replaces ad-hoc IsolationForest with physics-residual CUSUM and Autoencoder."""

    def __init__(
        self,
        hidden_dim: int = 32,
        baseline_samples: int = 200,
        cusum_drift: float = 0.6,
        cusum_threshold: float = 8.0,
        ae_threshold: float = 2.5,
    ) -> None:
        self.device = torch.device("cpu")
        self.ae = ResidualAutoencoder(hidden_dim=hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.ae.parameters(), lr=2e-3)
        self.cusum = CUSUMDetector(drift=cusum_drift, threshold=cusum_threshold)

        self.baseline_samples = int(baseline_samples)
        self.ae_threshold = float(ae_threshold)
        self.is_trained = False
        self._baseline_buf: List[np.ndarray] = []
        self._feat_mean = np.zeros(ResidualAutoencoder.INPUT_DIM, dtype=np.float32)
        self._feat_std = np.ones(ResidualAutoencoder.INPUT_DIM, dtype=np.float32)
        self._ae_baseline_mean = 0.05
        self._ae_baseline_std = 0.05
        self._consecutive_anomalies = 0

    @staticmethod
    def build_features(
        accel_var: float,
        vib_level: float,
        gyro_bias_norm: float,
        mbl_residual_norm: float,
        pos_cov_trace: float,
        vel_cov_trace: float,
        baro_nis_ema: float,
        gps_nis_ema: float,
    ) -> np.ndarray:
        """Assemble 8-D physics + estimator diagnostic vector."""
        return np.array(
            [
                float(accel_var),
                float(vib_level),
                float(gyro_bias_norm),
                float(mbl_residual_norm),
                float(np.log1p(max(pos_cov_trace, 0.0))),
                float(np.log1p(max(vel_cov_trace, 0.0))),
                float(min(baro_nis_ema, 25.0)),
                float(min(gps_nis_ema, 25.0)),
            ],
            dtype=np.float32,
        )

    def fit_nominal(self, feature_matrix: np.ndarray, epochs: int = 25) -> float:
        """Train ResidualAutoencoder on nominal flight feature matrix."""
        if len(feature_matrix) < 20:
            return 0.0

        arr = np.asarray(feature_matrix, dtype=np.float32)
        self._feat_mean = np.mean(arr, axis=0)
        self._feat_std = np.maximum(np.std(arr, axis=0), 1e-2)
        normed = np.clip((arr - self._feat_mean) / self._feat_std, -6.0, 6.0)
        tensor_x = torch.from_numpy(normed).to(self.device)

        self.ae.train()
        last_loss = 0.0
        for _ in range(epochs):
            recon = self.ae(tensor_x)
            loss = F.mse_loss(recon, tensor_x)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            last_loss = float(loss.item())

        self.ae.eval()
        with torch.no_grad():
            recon = self.ae(tensor_x)
            errs = torch.mean((recon - tensor_x) ** 2, dim=1).cpu().numpy()
        self._ae_baseline_mean = float(np.mean(errs))
        self._ae_baseline_std = max(float(np.std(errs)), 0.05)
        self.is_trained = True
        self.cusum.reset()
        return last_loss

    def evaluate(
        self,
        accel_var: float,
        vib_level: float,
        gyro_bias_norm: float,
        mbl_residual_norm: float,
        pos_cov_trace: float,
        vel_cov_trace: float,
        baro_nis_ema: float = 1.0,
        gps_nis_ema: float = 1.0,
    ) -> HealthReport:
        """Evaluate current state and return anomaly decision + recommended Q scale."""
        feat = self.build_features(
            accel_var=accel_var,
            vib_level=vib_level,
            gyro_bias_norm=gyro_bias_norm,
            mbl_residual_norm=mbl_residual_norm,
            pos_cov_trace=pos_cov_trace,
            vel_cov_trace=vel_cov_trace,
            baro_nis_ema=baro_nis_ema,
            gps_nis_ema=gps_nis_ema,
        )

        if not self.is_trained:
            self._baseline_buf.append(feat)
            if len(self._baseline_buf) >= self.baseline_samples:
                self.fit_nominal(np.stack(self._baseline_buf), epochs=20)
            return HealthReport(
                anomaly_detected=False,
                anomaly_score=0.0,
                cusum_stat=0.0,
                ae_error=0.0,
                recommended_q_scale=1.0,
                trigger_source="",
            )

        normed = np.clip((feat - self._feat_mean) / self._feat_std, -10.0, 10.0)
        with torch.no_grad():
            x_t = torch.from_numpy(normed).unsqueeze(0).to(self.device)
            recon = self.ae(x_t)
            ae_err = float(torch.mean((recon - x_t) ** 2).item())

        z_ae = (ae_err - self._ae_baseline_mean) / self._ae_baseline_std
        z_res = float(mbl_residual_norm)
        composite_z = max(z_ae * 0.5, z_res - 1.5, 0.0)
        cusum_trig, cusum_stat = self.cusum.update(composite_z)

        # Require both statistical evidence and persistence to avoid single-sample false alarms.
        raw_anomaly = (z_ae > self.ae_threshold and cusum_trig) or (z_ae > self.ae_threshold * 3.0)
        if raw_anomaly:
            self._consecutive_anomalies += 1
        else:
            self._consecutive_anomalies = max(0, self._consecutive_anomalies - 1)

        anomaly = self._consecutive_anomalies >= 3
        trigger = ""
        if anomaly:
            if vib_level > 0.8 or accel_var > 1.0:
                trigger = "imu_vibration"
            elif gps_nis_ema > 5.0:
                trigger = "gnss_residual"
            elif baro_nis_ema > 5.0:
                trigger = "baro_residual"
            else:
                trigger = "mbl_dynamics_mismatch"

        q_scale = float(np.clip(1.0 + 0.4 * max(z_ae, 0.0) + 0.25 * max(z_res - 0.5, 0.0), 1.0, 8.0))
        return HealthReport(
            anomaly_detected=anomaly,
            anomaly_score=float(max(z_ae, 0.0)),
            cusum_stat=float(cusum_stat),
            ae_error=float(ae_err),
            recommended_q_scale=q_scale,
            trigger_source=trigger,
        )

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "ae": self.ae.state_dict(),
                "feat_mean": self._feat_mean,
                "feat_std": self._feat_std,
                "ae_base_mean": self._ae_baseline_mean,
                "ae_base_std": self._ae_baseline_std,
                "is_trained": self.is_trained,
            },
            target,
        )

    def load(self, path: Path | str) -> None:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.ae.load_state_dict(ckpt["ae"])
        self._feat_mean = np.asarray(ckpt["feat_mean"], dtype=np.float32)
        self._feat_std = np.asarray(ckpt["feat_std"], dtype=np.float32)
        self._ae_baseline_mean = float(ckpt["ae_base_mean"])
        self._ae_baseline_std = float(ckpt["ae_base_std"])
        self.is_trained = bool(ckpt.get("is_trained", True))
        self.ae.eval()
        self.cusum.reset()
