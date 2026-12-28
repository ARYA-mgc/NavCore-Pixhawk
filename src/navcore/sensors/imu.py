"""Inertial and magnetometer pre-processing: Multi-IMU fusion and RLS calibration."""

from __future__ import annotations

from collections import deque
import logging
from typing import Deque, Dict, Tuple

import numpy as np

log = logging.getLogger("navcore.sensors.imu")


class IMUChannel:
    """Health and rolling noise statistics for one physical IMU stream."""

    def __init__(self, channel_id: int, window_size: int = 50) -> None:
        self.channel_id = channel_id
        self.accel = np.zeros(3, dtype=np.float64)
        self.gyro = np.zeros(3, dtype=np.float64)
        self.t_last = 0.0
        self.alive = False
        self._accel_hist: Deque[np.ndarray] = deque(maxlen=window_size)
        self._gyro_hist: Deque[np.ndarray] = deque(maxlen=window_size)
        self.accel_var = 0.0
        self.gyro_var = 0.0
        self.fault_count = 0
        self.total_count = 0
        self._healthy = True

    def update(self, accel: np.ndarray, gyro: np.ndarray, t: float) -> None:
        """Record latest sample and update rolling noise variance."""
        self.accel = np.asarray(accel, dtype=np.float64).copy()
        self.gyro = np.asarray(gyro, dtype=np.float64).copy()
        self.t_last = float(t)
        self.alive = True
        self.total_count += 1
        self._accel_hist.append(self.accel)
        self._gyro_hist.append(self.gyro)

        if len(self._accel_hist) >= 10:
            a_norms = np.linalg.norm(np.asarray(self._accel_hist), axis=1)
            g_norms = np.linalg.norm(np.asarray(self._gyro_hist), axis=1)
            self.accel_var = float(np.var(a_norms))
            self.gyro_var = float(np.var(g_norms))

    @property
    def is_healthy(self) -> bool:
        return self._healthy and self.alive

    def mark_fault(self) -> None:
        self.fault_count += 1
        if self.fault_count > 20:
            self._healthy = False

    def mark_good(self) -> None:
        if self.fault_count > 0:
            self.fault_count -= 1
        if self.fault_count <= 0 and not self._healthy:
            self._healthy = True


class MultiIMUFusion:
    """Fuses 1..N IMU channels via median outlier rejection and inverse-variance weights."""

    MAX_AGE_S = 0.1
    OUTLIER_THRESHOLD = 2.0

    def __init__(self, n_channels: int = 3) -> None:
        self.channels = [IMUChannel(i) for i in range(max(1, n_channels))]
        self._fused_accel = np.zeros(3, dtype=np.float64)
        self._fused_gyro = np.zeros(3, dtype=np.float64)
        self._confidence = 0.0
        self._n_active = 0

    def update_imu(self, channel: int, accel: np.ndarray, gyro: np.ndarray, t: float) -> None:
        """Feed one IMU sample into channel slot."""
        if 0 <= channel < len(self.channels):
            self.channels[channel].update(accel, gyro, t)

    def get_fused(self, t_now: float) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return fused (accel, gyro, confidence) across active healthy IMUs."""
        active = [
            ch
            for ch in self.channels
            if ch.alive and ch.is_healthy and (t_now - ch.t_last) < self.MAX_AGE_S
        ]
        self._n_active = len(active)
        if not active:
            return self._fused_accel.copy(), self._fused_gyro.copy(), 0.0

        if len(active) == 1:
            self._fused_accel = active[0].accel.copy()
            self._fused_gyro = active[0].gyro.copy()
            self._confidence = 0.5
            return self._fused_accel.copy(), self._fused_gyro.copy(), self._confidence

        accels = np.asarray([ch.accel for ch in active], dtype=np.float64)
        gyros = np.asarray([ch.gyro for ch in active], dtype=np.float64)
        med_a = np.median(accels, axis=0)
        med_g = np.median(gyros, axis=0)

        weights = []
        for ch in active:
            a_dev = float(np.linalg.norm(ch.accel - med_a))
            g_dev = float(np.linalg.norm(ch.gyro - med_g))
            if a_dev > self.OUTLIER_THRESHOLD or g_dev > self.OUTLIER_THRESHOLD:
                ch.mark_fault()
                weights.append(0.0)
            else:
                ch.mark_good()
                weights.append(1.0 / max(ch.accel_var + ch.gyro_var, 1e-6))

        w_arr = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        if w_sum < 1e-12:
            self._fused_accel = med_a
            self._fused_gyro = med_g
            self._confidence = 0.2
        else:
            w_arr /= w_sum
            self._fused_accel = np.sum(w_arr[:, np.newaxis] * accels, axis=0)
            self._fused_gyro = np.sum(w_arr[:, np.newaxis] * gyros, axis=0)
            self._confidence = float(np.sum(w_arr > 0.0) / len(self.channels))

        return self._fused_accel.copy(), self._fused_gyro.copy(), self._confidence

    @property
    def n_active(self) -> int:
        return self._n_active

    @property
    def vibration_level(self) -> float:
        """Aggregate vibration metric (0.0 calm to 1.0+ high vibration)."""
        active = [ch for ch in self.channels if ch.alive and ch.is_healthy]
        if not active:
            return 0.0
        mean_var = float(np.mean([ch.accel_var for ch in active]))
        return mean_var * 5.0

    def get_health(self) -> Dict[str, Dict[str, float | bool | int]]:
        return {
            f"imu{ch.channel_id}": {
                "alive": ch.alive,
                "healthy": ch.is_healthy,
                "accel_var": ch.accel_var,
                "gyro_var": ch.gyro_var,
                "faults": ch.fault_count,
                "total": ch.total_count,
            }
            for ch in self.channels
        }


class MagCalibrator:
    """Online Recursive Least Squares (RLS) magnetometer ellipsoid calibrator."""

    def __init__(self, forgetting_factor: float = 0.999) -> None:
        self.theta = np.zeros(9, dtype=np.float64)
        self.theta[0:3] = 1.0
        self.P = np.eye(9, dtype=np.float64) * 1e4
        self.lam = float(forgetting_factor)
        self.bias = np.zeros(3, dtype=np.float64)
        self.W = np.eye(3, dtype=np.float64)
        self.calibrated = False
        self.samples = 0

    def update(self, mx: float, my: float, mz: float) -> None:
        """Update ellipsoid parameters with raw 3-axis magnetometer reading."""
        phi = np.array(
            [
                mx * mx,
                my * my,
                mz * mz,
                2.0 * mx * my,
                2.0 * mx * mz,
                2.0 * my * mz,
                2.0 * mx,
                2.0 * my,
                2.0 * mz,
            ],
            dtype=np.float64,
        )
        err = 1.0 - float(phi @ self.theta)
        p_phi = self.P @ phi
        denom = self.lam + float(phi @ p_phi)
        k_gain = p_phi / max(denom, 1e-12)
        self.theta += k_gain * err
        self.P = (self.P - np.outer(k_gain, p_phi)) / self.lam
        self.samples += 1

        if self.samples > 100 and self.samples % 20 == 0:
            self._extract_parameters()

    def _extract_parameters(self) -> None:
        try:
            a, b, c, d, e, f, g, h, i = self.theta
            a_mat = np.array([[a, d, e], [d, b, f], [e, f, c]], dtype=np.float64)
            v_vec = np.array([g, h, i], dtype=np.float64)
            bias = -np.linalg.solve(a_mat, v_vec)
            offset = float(v_vec @ bias) + 1.0
            if offset <= 0.0:
                return
            a_norm = a_mat / offset
            evals, evecs = np.linalg.eigh(a_norm)
            if np.any(evals <= 0.0):
                return
            self.bias = np.asarray(bias, dtype=np.float64)
            self.W = np.asarray(evecs @ np.diag(np.sqrt(evals)) @ evecs.T, dtype=np.float64)
            self.calibrated = True
        except np.linalg.LinAlgError:
            pass

    def apply(self, mx: float, my: float, mz: float) -> np.ndarray:
        """Apply learned hard/soft-iron correction while preserving raw magnitude."""
        raw = np.array([mx, my, mz], dtype=np.float64)
        if not self.calibrated:
            return raw
        corrected = self.W @ (raw - self.bias)
        c_norm = float(np.linalg.norm(corrected))
        r_norm = float(np.linalg.norm(raw))
        if c_norm > 1e-10:
            corrected = corrected * (r_norm / c_norm)
        return np.asarray(corrected, dtype=np.float64)
