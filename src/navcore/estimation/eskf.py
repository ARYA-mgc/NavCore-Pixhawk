"""21-state Square-Root Error-State Quaternion Kalman Filter (ESKF)."""

from __future__ import annotations

from collections import deque
from enum import IntEnum
import logging
import math
from typing import Any, Callable, Deque, Dict, Optional

import numpy as np
import scipy.linalg as la

from navcore.config import NoiseParams
from navcore.math_utils import (
    GRAVITY_NED,
    euler_to_quat,
    quat_mult,
    quat_normalize,
    quat_to_dcm,
    quat_to_euler,
    skew,
    wgs84_to_ned,
    wrap_angle,
)

log = logging.getLogger("navcore.eskf")

NOMINAL_DIM = 21
ERROR_DIM = 20

POS = slice(0, 3)
VEL = slice(3, 6)
QUAT = slice(6, 10)
ABIAS = slice(10, 13)
GBIAS = slice(13, 16)
BARO_BIAS_IDX = 16
CLK_BIAS_IDX = 17
CLK_DRIFT_IDX = 18
WIND = slice(19, 21)

E_POS = slice(0, 3)
E_VEL = slice(3, 6)
E_ATT = slice(6, 9)
E_ABIAS = slice(9, 12)
E_GBIAS = slice(12, 15)
E_BARO_BIAS = 15
E_CLK_BIAS = 16
E_CLK_DRIFT = 17
E_WIND = slice(18, 20)

CHI2_THRESHOLDS: Dict[int, float] = {
    1: 6.635,
    2: 9.210,
    3: 11.345,
    4: 13.277,
    5: 15.086,
    6: 16.812,
}


class EKFHealth(IntEnum):
    """Estimator convergence and numerical health states."""

    CONVERGING = 0
    HEALTHY = 1
    WARNING = 2
    FAULT = 3


class ESKF:
    """21-state Error-State Quaternion EKF with square-root covariance propagation.

    Nominal state (21):
        [pos(3), vel(3), quat(4), accel_bias(3), gyro_bias(3),
         baro_bias(1), clk_bias(1), clk_drift(1), wind_n(1), wind_e(1)]
    Error state (20):
        [dp(3), dv(3), dtheta(3), dba(3), dbg(3),
         d_baro_bias(1), d_clk_bias(1), d_clk_drift(1), d_wind(2)]
    """

    VEL_WARN = 35.0
    VEL_FAULT = 100.0
    TILT_WARN_DEG = 60.0
    TILT_FAULT_DEG = 85.0
    ACCEL_BIAS_LIMIT = 2.0
    GYRO_BIAS_LIMIT = 0.1
    BARO_BIAS_LIMIT = 15.0
    WIND_LIMIT = 25.0
    P_TRACE_LIMIT = 1e9
    P_COND_LIMIT = 1e15
    Z_COV_CONVERGED = 1.5
    MAG_NORM_TOLERANCE = 0.30
    MAG_REJECT_DURATION = 2.0

    def __init__(self, noise: NoiseParams | None = None) -> None:
        self.noise = noise or NoiseParams()
        self._step_count = 0
        self._initialized = False
        self._health = EKFHealth.CONVERGING
        self._mag_reject_until = 0.0
        self._calibrated_mag_norm = 0.5
        self._mag_consecutive_good = 0
        self._mag_required_good = 3
        self._gps_origin: Optional[Dict[str, float]] = None
        self._sensor_rejections: Dict[str, int] = {}
        self._last_gyro = np.zeros(3, dtype=np.float64)

        # Adaptive multipliers driven by vibration, MBL health, and RL tuner.
        self._vibration_scale = 1.0
        self._q_vel_scale = 1.0
        self._q_att_scale = 1.0
        self._r_baro_scale = 1.0
        self._r_mag_scale = 1.0
        self._r_gps_scale = 1.0

        self.x = np.zeros(NOMINAL_DIM, dtype=np.float64)
        self.x[6] = 1.0

        p_init = np.eye(ERROR_DIM, dtype=np.float64)
        p_init[E_POS, E_POS] *= 1.0
        p_init[E_VEL, E_VEL] *= 0.25
        p_init[E_ATT, E_ATT] *= 0.04
        p_init[E_ABIAS, E_ABIAS] *= 0.05
        p_init[E_GBIAS, E_GBIAS] *= 0.005
        p_init[E_BARO_BIAS, E_BARO_BIAS] = 4.0
        p_init[E_CLK_BIAS, E_CLK_BIAS] = 1e4
        p_init[E_CLK_DRIFT, E_CLK_DRIFT] = 100.0
        p_init[E_WIND, E_WIND] *= 10.0

        self.U = np.linalg.cholesky(p_init).T

        self.innovation_history: Deque[Any] = deque(maxlen=500)
        self.health_history: Deque[Any] = deque(maxlen=500)
        self._nis_ema: Dict[str, float] = {"baro": 1.0, "mag": 1.0, "gps": 1.0, "flow": 1.0}
        self.cond_num = 1.0
        self.min_diag_U = 1.0
        self.max_diag_U = 1.0
        self.cholesky_failures = 0
        self.innovation_spikes = 0
        self.covariance_repairs = 0

        self.Q_base = np.zeros((ERROR_DIM, ERROR_DIM), dtype=np.float64)
        sa = self.noise.accel_std**2
        sg = self.noise.gyro_std**2
        sab = max(
            2.0 * (self.noise.accel_bias_std**2) / max(self.noise.accel_bias_tau, 1.0),
            (self.noise.accel_bias_std**2) * 0.25,
        )
        sgb = max(
            2.0 * (self.noise.gyro_bias_std**2) / max(self.noise.gyro_bias_tau, 1.0),
            (self.noise.gyro_bias_std**2) * 0.25,
        )
        np.fill_diagonal(self.Q_base[E_POS, E_POS], 1e-4)
        np.fill_diagonal(self.Q_base[E_VEL, E_VEL], sa)
        np.fill_diagonal(self.Q_base[E_ATT, E_ATT], sg)
        np.fill_diagonal(self.Q_base[E_ABIAS, E_ABIAS], sab)
        np.fill_diagonal(self.Q_base[E_GBIAS, E_GBIAS], sgb)
        self.Q_base[E_BARO_BIAS, E_BARO_BIAS] = 0.05**2
        self.Q_base[E_CLK_BIAS, E_CLK_BIAS] = 0.1**2
        self.Q_base[E_CLK_DRIFT, E_CLK_DRIFT] = 0.3**2
        np.fill_diagonal(self.Q_base[E_WIND, E_WIND], 0.5**2)
        self.Q = self.Q_base.copy()

        self.R_baro = np.array([[self.noise.baro_std**2]], dtype=np.float64)
        self.R_mag = np.array([[self.noise.mag_std**2]], dtype=np.float64)
        self._R_mag_base = self.noise.mag_std**2

    @property
    def P(self) -> np.ndarray:
        """Reconstruct full symmetric error-state covariance P = U^T U."""
        return np.asarray(self.U.T @ self.U, dtype=np.float64)

    @P.setter
    def P(self, value: np.ndarray) -> None:
        """Set square-root Cholesky factor U from symmetric matrix P."""
        sym = 0.5 * (value + value.T)
        self.U = np.linalg.cholesky(sym + np.eye(ERROR_DIM) * 1e-12).T

    @property
    def state(self) -> Dict[str, Any]:
        """Return structured copy of current nominal state."""
        q = self.x[QUAT]
        euler = quat_to_euler(q)
        return {
            "pos": self.x[POS].copy(),
            "vel": self.x[VEL].copy(),
            "quat": q.copy(),
            "euler": euler,
            "accel_bias": self.x[ABIAS].copy(),
            "gyro_bias": self.x[GBIAS].copy(),
            "baro_bias": float(self.x[BARO_BIAS_IDX]),
            "clock_bias": float(self.x[CLK_BIAS_IDX]),
            "clock_drift": float(self.x[CLK_DRIFT_IDX]),
            "wind": self.x[WIND].copy(),
        }

    @property
    def health(self) -> EKFHealth:
        """Current filter health status."""
        return self._health

    @property
    def baro_bias(self) -> float:
        """Estimated barometric altitude bias (m)."""
        return float(self.x[BARO_BIAS_IDX])

    @property
    def wind_estimate(self) -> np.ndarray:
        """Estimated horizontal wind vector [north, east] (m/s)."""
        return np.asarray(self.x[WIND].copy(), dtype=np.float64)

    def set_adaptive_scales(
        self,
        q_vel_scale: float = 1.0,
        q_att_scale: float = 1.0,
        r_baro_scale: float = 1.0,
        r_mag_scale: float = 1.0,
        r_gps_scale: float = 1.0,
    ) -> None:
        """Apply bounded process and measurement covariance scales from MBL/RL."""
        self._q_vel_scale = float(np.clip(q_vel_scale, 0.25, 12.0))
        self._q_att_scale = float(np.clip(q_att_scale, 0.25, 12.0))
        self._r_baro_scale = float(np.clip(r_baro_scale, 0.25, 15.0))
        self._r_mag_scale = float(np.clip(r_mag_scale, 0.25, 15.0))
        self._r_gps_scale = float(np.clip(r_gps_scale, 0.25, 15.0))
        self._rebuild_q()

    def scale_process_noise(self, vibration_level: float) -> None:
        """Scale process noise from detected IMU vibration intensity."""
        self._vibration_scale = float(np.clip(1.0 + vibration_level * 5.0, 1.0, 10.0))
        self._rebuild_q()

    def _rebuild_q(self) -> None:
        self.Q = self.Q_base.copy()
        self.Q[E_VEL, E_VEL] *= self._vibration_scale * self._q_vel_scale
        self.Q[E_ATT, E_ATT] *= self._vibration_scale * self._q_att_scale
        self.Q[E_ABIAS, E_ABIAS] *= self._vibration_scale
        self.Q[E_GBIAS, E_GBIAS] *= self._vibration_scale

    def initialize_from_sensors(
        self,
        accel_samples: np.ndarray,
        mag_samples: np.ndarray,
    ) -> bool:
        """Initialize roll/pitch from gravity vector and yaw from tilt-compensated mag."""
        if len(accel_samples) < 10 or len(mag_samples) < 10:
            return False

        accel_mean = np.mean(accel_samples, axis=0)
        accel_var = float(np.var(np.linalg.norm(accel_samples, axis=1)))
        if accel_var > 0.5:
            log.warning("IMU variance too high (%.2f) for static alignment", accel_var)
            return False

        ax, ay, az = float(accel_mean[0]), float(accel_mean[1]), float(accel_mean[2])
        # Specific force in NED body frame at rest is f_b = R_bn^T * (0 - g_ned)
        # = [g*sin(theta), -g*sin(phi)*cos(theta), -g*cos(phi)*cos(theta)]
        roll = math.atan2(-ay, -az)
        pitch = math.atan2(ax, math.sqrt(ay * ay + az * az))

        mag_mean = np.mean(mag_samples, axis=0)
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        mx, my, mz = float(mag_mean[0]), float(mag_mean[1]), float(mag_mean[2])
        mag_x = mx * cp + my * sr * sp + mz * cr * sp
        mag_y = my * cr - mz * sr
        yaw = math.atan2(-mag_y, mag_x)

        mag_norm = float(np.linalg.norm(mag_mean))
        if mag_norm > 1e-3:
            self._calibrated_mag_norm = mag_norm

        self.x[QUAT] = euler_to_quat(roll, pitch, yaw)
        self.x[POS] = 0.0
        self.x[VEL] = 0.0
        self.x[ABIAS] = 0.0
        self.x[GBIAS] = 0.0
        self.x[BARO_BIAS_IDX] = 0.0
        self.x[CLK_BIAS_IDX] = 0.0
        self.x[CLK_DRIFT_IDX] = 0.0
        self.x[WIND] = 0.0

        self._initialized = True
        self._health = EKFHealth.CONVERGING
        return True

    def predict(
        self,
        accel_raw: np.ndarray,
        gyro_raw: np.ndarray,
        dt: float,
        residual_accel_ned: Optional[np.ndarray] = None,
    ) -> None:
        """Propagate nominal state via RK4 and square-root covariance via QR."""
        if dt <= 0.0:
            return

        accel = accel_raw - self.x[ABIAS]
        gyro = gyro_raw - self.x[GBIAS]
        self._last_gyro = gyro.copy()
        extra_accel = (
            np.asarray(residual_accel_ned, dtype=np.float64)
            if residual_accel_ned is not None
            else np.zeros(3, dtype=np.float64)
        )

        y = np.concatenate([self.x[POS], self.x[VEL], self.x[QUAT]])
        k1 = self._state_derivative(y, accel, gyro, extra_accel)
        k2 = self._state_derivative(y + 0.5 * dt * k1, accel, gyro, extra_accel)
        k3 = self._state_derivative(y + 0.5 * dt * k2, accel, gyro, extra_accel)
        k4 = self._state_derivative(y + dt * k3, accel, gyro, extra_accel)
        y_new = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        self.x[POS] = y_new[0:3]
        self.x[VEL] = y_new[3:6]
        self.x[QUAT] = quat_normalize(y_new[6:10])

        tau_a = max(self.noise.accel_bias_tau, 1.0)
        tau_g = max(self.noise.gyro_bias_tau, 1.0)
        self.x[ABIAS] = np.clip(
            self.x[ABIAS] * (1.0 - dt / tau_a),
            -self.ACCEL_BIAS_LIMIT,
            self.ACCEL_BIAS_LIMIT,
        )
        self.x[GBIAS] = np.clip(
            self.x[GBIAS] * (1.0 - dt / tau_g),
            -self.GYRO_BIAS_LIMIT,
            self.GYRO_BIAS_LIMIT,
        )
        self.x[BARO_BIAS_IDX] = float(
            np.clip(self.x[BARO_BIAS_IDX], -self.BARO_BIAS_LIMIT, self.BARO_BIAS_LIMIT)
        )
        self.x[CLK_BIAS_IDX] += self.x[CLK_DRIFT_IDX] * dt
        self.x[WIND] = np.clip(self.x[WIND], -self.WIND_LIMIT, self.WIND_LIMIT)

        r_dcm = quat_to_dcm(self.x[QUAT])
        f_mat = self._compute_F(accel, gyro, r_dcm, dt)
        q_diag_sqrt = np.sqrt(np.maximum(np.diag(self.Q) * dt, 0.0))
        m_stack = np.vstack([self.U @ f_mat.T, np.diag(q_diag_sqrt)])
        _, r_qr = la.qr(m_stack, mode="economic")
        signs = np.sign(np.diag(r_qr))
        signs[signs == 0.0] = 1.0
        self.U = r_qr * signs[:, np.newaxis]

        diags = np.abs(np.diag(self.U))
        self.min_diag_U = float(np.min(diags))
        self.max_diag_U = float(np.max(diags))
        self.cond_num = self.max_diag_U / max(self.min_diag_U, 1e-12)
        self.health_history.append((self._step_count * dt, self.cond_num, self.min_diag_U, self.max_diag_U))

        self._step_count += 1
        self._check_health()

    def _state_derivative(
        self,
        y: np.ndarray,
        accel: np.ndarray,
        gyro: np.ndarray,
        extra_accel_ned: np.ndarray,
    ) -> np.ndarray:
        dy = np.zeros(10, dtype=np.float64)
        q = quat_normalize(y[6:10])
        r_bn = quat_to_dcm(q)
        dy[0:3] = y[3:6]
        dy[3:6] = r_bn @ accel + GRAVITY_NED + extra_accel_ned
        omega = np.array([0.0, gyro[0], gyro[1], gyro[2]], dtype=np.float64)
        dy[6:10] = 0.5 * quat_mult(q, omega)
        return dy

    def _compute_F(
        self,
        accel: np.ndarray,
        gyro: np.ndarray,
        r_bn: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        f_mat = np.eye(ERROR_DIM, dtype=np.float64)
        f_mat[E_POS, E_VEL] = np.eye(3) * dt
        f_mat[E_VEL, E_ATT] = -r_bn @ skew(accel) * dt
        f_mat[E_VEL, E_ABIAS] = -r_bn * dt
        f_mat[E_ATT, E_ATT] = np.eye(3) - skew(gyro) * dt
        f_mat[E_ATT, E_GBIAS] = -np.eye(3) * dt
        tau_a = max(self.noise.accel_bias_tau, 1.0)
        tau_g = max(self.noise.gyro_bias_tau, 1.0)
        f_mat[E_ABIAS, E_ABIAS] = np.eye(3) * (1.0 - dt / tau_a)
        f_mat[E_GBIAS, E_GBIAS] = np.eye(3) * (1.0 - dt / tau_g)
        f_mat[E_CLK_BIAS, E_CLK_DRIFT] = dt
        return f_mat

    def update_baro(self, alt_measured: float) -> bool:
        """Barometric altitude measurement update with bias state estimation."""
        z_pred = np.array([self.x[2] + self.x[BARO_BIAS_IDX]], dtype=np.float64)
        z = np.array([alt_measured], dtype=np.float64)
        h_mat = np.zeros((1, ERROR_DIM), dtype=np.float64)
        h_mat[0, 2] = 1.0
        h_mat[0, E_BARO_BIAS] = 1.0

        r_mat = self.R_baro * self._r_baro_scale
        if abs(float(z[0] - z_pred[0])) > 2.0:
            r_mat = r_mat * 5.0
        return self.update_external(z, z_pred, h_mat, r_mat, source="baro")

    def update_mag(
        self,
        yaw_measured: float,
        mag_norm: float = -1.0,
        t_now: float = 0.0,
    ) -> bool:
        """Magnetometer yaw measurement update with 3-tier disturbance rejection."""
        if mag_norm > 0.0:
            norm_ratio = abs(mag_norm / max(self._calibrated_mag_norm, 1e-6) - 1.0)
            if norm_ratio > self.MAG_NORM_TOLERANCE:
                self._mag_reject_until = t_now + self.MAG_REJECT_DURATION
                self._mag_consecutive_good = 0
                return False

        if t_now > 0.0 and t_now < self._mag_reject_until:
            self._mag_consecutive_good = 0
            return False

        self._mag_consecutive_good += 1
        if self._mag_consecutive_good < self._mag_required_good:
            return False

        euler = quat_to_euler(self.x[QUAT])
        phi, theta, yaw_pred = float(euler[0]), float(euler[1]), float(euler[2])

        h_mag = np.zeros((1, ERROR_DIM), dtype=np.float64)
        cos_theta = math.cos(theta)
        if abs(cos_theta) > 1e-4:
            h_mag[0, 7] = math.sin(phi) / cos_theta
            h_mag[0, 8] = math.cos(phi) / cos_theta
        else:
            h_mag[0, 8] = 1.0

        r_mat = np.array([[self._R_mag_base * self._r_mag_scale]], dtype=np.float64)
        if mag_norm > 0.0:
            norm_ratio = abs(mag_norm / max(self._calibrated_mag_norm, 1e-6) - 1.0)
            if norm_ratio > 0.15:
                r_mat = r_mat * 10.0

        accepted = self.update_external(
            np.array([yaw_measured], dtype=np.float64),
            np.array([yaw_pred], dtype=np.float64),
            h_mag,
            r_mat,
            source="mag",
        )
        if accepted and mag_norm > 0.0:
            alpha = 0.002
            self._calibrated_mag_norm = (1.0 - alpha) * self._calibrated_mag_norm + alpha * mag_norm
        return accepted

    def update_optical_flow(
        self,
        flow_vx: float,
        flow_vy: float,
        distance: float,
        quality: int,
        enable_rot_comp: bool = True,
        r_mount: np.ndarray | None = None,
    ) -> bool:
        """Body-plane velocity aiding from optical flow and rangefinder."""
        if distance <= 0.05 or quality < 10:
            return False

        r_bn = quat_to_dcm(self.x[QUAT])
        v_body_pred = r_bn.T @ self.x[VEL]

        h_flow = np.zeros((2, ERROR_DIM), dtype=np.float64)
        h_flow[:, 3:6] = r_bn.T[0:2, :]
        h_flow[:, 6:9] = skew(v_body_pred)[0:2, :]

        r_base = self.noise.flow_std**2
        r_flow = np.eye(2, dtype=np.float64) * (r_base * 100.0 / max(quality, 1))

        mount = r_mount if r_mount is not None else np.zeros(3, dtype=np.float64)
        if enable_rot_comp:
            v_rot_pred = np.cross(self._last_gyro, mount)
            z_pred = v_body_pred[0:2] + v_rot_pred[0:2]
        else:
            z_pred = v_body_pred[0:2]

        z = np.array([flow_vx, flow_vy], dtype=np.float64)
        return self.update_external(z, z_pred, h_flow, r_flow, source="flow")

    def update_radar_velocity(
        self,
        vx: float,
        vy: float,
        vz: float,
        weight: float = 1.0,
    ) -> bool:
        """3D body-frame Doppler velocity update."""
        r_bn = quat_to_dcm(self.x[QUAT])
        v_body_pred = r_bn.T @ self.x[VEL]
        h_radar = np.zeros((3, ERROR_DIM), dtype=np.float64)
        h_radar[:, 3:6] = r_bn.T
        h_radar[:, 6:9] = skew(v_body_pred)
        r_radar = np.eye(3, dtype=np.float64) * ((0.1**2) / max(weight, 1e-3))
        return self.update_external(
            np.array([vx, vy, vz], dtype=np.float64),
            v_body_pred,
            h_radar,
            r_radar,
            source="radar",
        )

    def update_lidar_range(self, distance: float, weight: float = 1.0) -> bool:
        """Downward rangefinder altitude update with tilt projection."""
        if distance < 0.1:
            return False
        r_bn = quat_to_dcm(self.x[QUAT])
        cos_tilt = float(r_bn[2, 2])
        if cos_tilt < 0.1:
            return False

        h_lidar = np.zeros((1, ERROR_DIM), dtype=np.float64)
        pos_z = float(self.x[2])
        h_lidar[0, 2] = -1.0 / cos_tilt
        h_lidar[0, 6] = -(pos_z / (cos_tilt**2)) * r_bn[2, 1]
        h_lidar[0, 7] = (pos_z / (cos_tilt**2)) * r_bn[2, 0]

        r_lidar = np.array([[(0.05**2) / max(weight, 1e-3)]], dtype=np.float64)
        z = np.array([distance], dtype=np.float64)
        z_pred = np.array([-pos_z / cos_tilt], dtype=np.float64)
        return self.update_external(z, z_pred, h_lidar, r_lidar, source="lidar")

    def update_zupt(self) -> bool:
        """Zero-velocity update when stationary."""
        if not self._initialized:
            return False
        h_zupt = np.zeros((3, ERROR_DIM), dtype=np.float64)
        h_zupt[0, 3] = 1.0
        h_zupt[1, 4] = 1.0
        h_zupt[2, 5] = 1.0
        r_zupt = np.eye(3, dtype=np.float64) * (0.01**2)
        return self.update_external(np.zeros(3), self.x[VEL], h_zupt, r_zupt, source="zupt")

    def update_gps(
        self,
        lat: float,
        lon: float,
        alt: float,
        hdop: float = 1.0,
        origin_lat: Optional[float] = None,
        origin_lon: Optional[float] = None,
        origin_alt: Optional[float] = None,
        force_accept: bool = False,
    ) -> bool:
        """WGS-84 GNSS position update converted to local NED."""
        if not self._initialized:
            return False
        if hdop > 5.0 and not force_accept:
            return False

        if self._gps_origin is None:
            self._gps_origin = {
                "lat": origin_lat if origin_lat is not None else lat,
                "lon": origin_lon if origin_lon is not None else lon,
                "alt": origin_alt if origin_alt is not None else alt,
            }

        z = wgs84_to_ned(
            lat,
            lon,
            alt,
            self._gps_origin["lat"],
            self._gps_origin["lon"],
            self._gps_origin["alt"],
        )
        z_pred = self.x[POS]
        h_gps = np.zeros((3, ERROR_DIM), dtype=np.float64)
        h_gps[0, 0] = 1.0
        h_gps[1, 1] = 1.0
        h_gps[2, 2] = 1.0

        gps_std = self.noise.gps_pos_std * max(hdop, 0.5)
        r_gps = np.eye(3, dtype=np.float64) * (gps_std**2) * self._r_gps_scale
        r_gps[2, 2] *= 4.0

        return self.update_external(
            z,
            z_pred,
            h_gps,
            r_gps,
            source="gps",
            force_accept=force_accept,
        )

    def update_external(
        self,
        z: np.ndarray,
        z_pred: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        source: str = "external",
        force_accept: bool = False,
        _reacquire: bool = False,
    ) -> bool:
        """Generic linear Joseph-form Kalman measurement update with NIS gating."""
        if not self._initialized:
            return False

        m = int(z.shape[0])
        y = np.asarray(z, dtype=np.float64) - np.asarray(z_pred, dtype=np.float64)

        if m == 1 and H.shape[1] == ERROR_DIM and abs(float(H[0, 8])) > 0.0 and source == "mag":
            y[0] = wrap_angle(float(y[0]))

        p_mat = self.P
        s_mat = H @ p_mat @ H.T + R
        try:
            c_fac = la.cho_factor(s_mat)
        except la.LinAlgError:
            log.warning("%s: non-PD innovation covariance", source)
            return False

        nis = float(y @ la.cho_solve(c_fac, y))
        src = source.lower()
        chi2_thresh = CHI2_THRESHOLDS.get(m, 3.0 * m)
        if src in self._nis_ema:
            self._nis_ema[src] = 0.9 * self._nis_ema[src] + 0.1 * (nis / max(m, 1))

        if not force_accept and nis > chi2_thresh:
            if _reacquire:
                return False
            count = self._sensor_rejections.get(src, 0) + 1
            self._sensor_rejections[src] = count
            if count == 5 or count % 50 == 0:
                log.warning("RAIM FAULT: %s rejected %d consecutive times", src, count)
            if src == "gps":
                if count >= 5:
                    return self.update_external(
                        z, z_pred, H, R, source=source, force_accept=True, _reacquire=True
                    )
                if count >= 3:
                    scale = min(nis / chi2_thresh, 100.0)
                    return self.update_external(
                        z, z_pred, H, R * scale, source=source, force_accept=force_accept, _reacquire=True
                    )
            return False

        self._sensor_rejections[src] = 0
        k_gain = p_mat @ H.T @ la.cho_solve(c_fac, np.eye(len(s_mat)))
        dx = (k_gain @ y).reshape(-1)
        self._inject_error(dx)

        i_kh = np.eye(ERROR_DIM, dtype=np.float64) - k_gain @ H
        p_new = i_kh @ p_mat @ i_kh.T + k_gain @ R @ k_gain.T
        p_new = 0.5 * (p_new + p_new.T)
        try:
            self.U = np.linalg.cholesky(p_new + np.eye(ERROR_DIM) * 1e-12).T
        except np.linalg.LinAlgError:
            self.cholesky_failures += 1
            self.covariance_repairs += 1
            self.U = self.U * 1.05

        self.innovation_history.append((self._step_count, src, y.copy(), s_mat.copy(), nis))
        if nis > 20.0:
            self.innovation_spikes += 1
        return True

    def update_external_iterated(
        self,
        z: np.ndarray,
        h_func: Callable[[np.ndarray], np.ndarray],
        H_func: Callable[[np.ndarray], np.ndarray],
        R: np.ndarray,
        source: str = "IEKF",
        max_iter: int = 5,
        tol: float = 1e-4,
    ) -> bool:
        """Iterated Gauss-Newton EKF measurement update for nonlinear sensors."""
        if not self._initialized:
            return False

        m = int(z.shape[0])
        chi2_thresh = CHI2_THRESHOLDS.get(m, 3.0 * m)
        x_orig = self.x.copy()
        u_orig = self.U.copy()

        accepted = False
        for iteration in range(max_iter):
            z_pred = h_func(self.x)
            h_mat = H_func(self.x)
            y = z - z_pred
            p_mat = self.P
            s_mat = h_mat @ p_mat @ h_mat.T + R
            try:
                c_fac = la.cho_factor(s_mat)
            except la.LinAlgError:
                break

            if iteration == 0:
                nis = float(y @ la.cho_solve(c_fac, y))
                if nis > chi2_thresh:
                    break

            k_gain = p_mat @ h_mat.T @ la.cho_solve(c_fac, np.eye(len(s_mat)))
            dx = (k_gain @ y).reshape(-1)
            self._inject_error(dx)

            if np.linalg.norm(dx) < tol or iteration == max_iter - 1:
                i_kh = np.eye(ERROR_DIM, dtype=np.float64) - k_gain @ h_mat
                p_new = i_kh @ p_mat @ i_kh.T + k_gain @ R @ k_gain.T
                p_new = 0.5 * (p_new + p_new.T)
                self.U = np.linalg.cholesky(p_new + np.eye(ERROR_DIM) * 1e-12).T
                accepted = True
                break

        if not accepted:
            self.x = x_orig
            self.U = u_orig
        return accepted

    def _inject_error(self, dx: np.ndarray) -> None:
        self.x[POS] += dx[E_POS]
        self.x[VEL] += dx[E_VEL]

        dtheta = dx[E_ATT]
        dq = quat_normalize(
            np.array([1.0, 0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2]], dtype=np.float64)
        )
        self.x[QUAT] = quat_normalize(quat_mult(self.x[QUAT], dq))

        self.x[ABIAS] = np.clip(
            self.x[ABIAS] + dx[E_ABIAS], -self.ACCEL_BIAS_LIMIT, self.ACCEL_BIAS_LIMIT
        )
        self.x[GBIAS] = np.clip(
            self.x[GBIAS] + dx[E_GBIAS], -self.GYRO_BIAS_LIMIT, self.GYRO_BIAS_LIMIT
        )
        self.x[BARO_BIAS_IDX] = float(
            np.clip(
                self.x[BARO_BIAS_IDX] + dx[E_BARO_BIAS],
                -self.BARO_BIAS_LIMIT,
                self.BARO_BIAS_LIMIT,
            )
        )
        self.x[CLK_BIAS_IDX] += float(dx[E_CLK_BIAS])
        self.x[CLK_DRIFT_IDX] += float(dx[E_CLK_DRIFT])
        self.x[WIND] = np.clip(self.x[WIND] + dx[E_WIND], -self.WIND_LIMIT, self.WIND_LIMIT)

    def _check_health(self) -> None:
        if np.any(np.isnan(self.x)) or np.any(np.isinf(self.x)):
            self._health = EKFHealth.FAULT
            return
        if np.any(np.isnan(self.U)) or np.any(np.isinf(self.U)):
            self._health = EKFHealth.FAULT
            return

        vel_norm = float(np.linalg.norm(self.x[VEL]))
        euler = quat_to_euler(self.x[QUAT])
        tilt_deg = math.degrees(math.hypot(float(euler[0]), float(euler[1])))
        ba_norm = float(np.linalg.norm(self.x[ABIAS]))
        bg_norm = float(np.linalg.norm(self.x[GBIAS]))

        p_mat = self.P
        p_trace = float(np.trace(p_mat))
        if (
            vel_norm > self.VEL_FAULT
            or tilt_deg > self.TILT_FAULT_DEG
            or ba_norm > self.ACCEL_BIAS_LIMIT
            or bg_norm > self.GYRO_BIAS_LIMIT
            or p_trace > self.P_TRACE_LIMIT
        ):
            self._health = EKFHealth.FAULT
            return

        if vel_norm > self.VEL_WARN or tilt_deg > self.TILT_WARN_DEG:
            self._health = EKFHealth.WARNING
            return

        if p_mat[2, 2] < self.Z_COV_CONVERGED and self._step_count > 200:
            self._health = EKFHealth.HEALTHY
        else:
            self._health = EKFHealth.CONVERGING

    def get_diagnostic_features(self) -> Dict[str, float]:
        """Return compact filter diagnostics for MBL and RL policies."""
        p_mat = self.P
        return {
            "pos_cov_trace": float(np.trace(p_mat[0:3, 0:3])),
            "vel_cov_trace": float(np.trace(p_mat[3:6, 3:6])),
            "att_cov_trace": float(np.trace(p_mat[6:9, 6:9])),
            "p_trace": float(np.trace(p_mat)),
            "cond_num": float(self.cond_num),
            "baro_nis_ema": float(self._nis_ema["baro"]),
            "mag_nis_ema": float(self._nis_ema["mag"]),
            "gps_nis_ema": float(self._nis_ema["gps"]),
            "flow_nis_ema": float(self._nis_ema["flow"]),
            "vibration_scale": float(self._vibration_scale),
        }

    def reset(self) -> None:
        """Reset filter to initial state with preserved noise configuration."""
        self.__init__(self.noise)  # type: ignore[misc]
