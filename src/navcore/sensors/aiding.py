"""Simple universal aiding sensor modules: Baro, Mag, GNSS, and Flow/Range."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple

import numpy as np

from navcore.sensors.imu import MagCalibrator


@dataclass
class SensorPacket:
    """Unified sensor frame for SITL and hardware pipelines."""

    t_s: float
    accel_channels: Optional[np.ndarray] = None  # shape (n_imu, 3) or (3,)
    gyro_channels: Optional[np.ndarray] = None   # shape (n_imu, 3) or (3,)
    baro_alt_m: Optional[float] = None
    mag_raw: Optional[np.ndarray] = None         # shape (3,) body Gauss
    gps_lat_deg: Optional[float] = None
    gps_lon_deg: Optional[float] = None
    gps_alt_m: Optional[float] = None
    gps_hdop: float = 1.0
    gps_sats: int = 10
    gps_fix: int = 3
    flow_vx: Optional[float] = None
    flow_vy: Optional[float] = None
    range_m: Optional[float] = None
    flow_quality: int = 0


class BarometerSensor:
    """Validates barometric altitude measurements and rejects spikes."""

    def __init__(self, max_step_m: float = 15.0) -> None:
        self.max_step_m = max_step_m
        self._last_alt: Optional[float] = None

    def process(self, alt_m: float) -> Optional[float]:
        """Return validated NED down altitude (-alt_m) or None if implausible."""
        if not math.isfinite(alt_m):
            return None
        if self._last_alt is not None and abs(alt_m - self._last_alt) > self.max_step_m:
            return None
        self._last_alt = alt_m
        return -alt_m

    def reset(self) -> None:
        self._last_alt = None


class MagnetometerSensor:
    """Applies online ellipsoid calibration and tilt-compensated yaw extraction."""

    def __init__(self, use_calibrator: bool = True) -> None:
        self.use_calibrator = use_calibrator
        self.calibrator = MagCalibrator()

    def process(
        self,
        mag_body: np.ndarray,
        roll_rad: float = 0.0,
        pitch_rad: float = 0.0,
    ) -> Optional[Tuple[float, float, np.ndarray]]:
        """Return (yaw_rad, norm, calibrated_vec) or None if field norm invalid."""
        mx, my, mz = float(mag_body[0]), float(mag_body[1]), float(mag_body[2])
        if self.use_calibrator:
            self.calibrator.update(mx, my, mz)
            cal = self.calibrator.apply(mx, my, mz)
        else:
            cal = np.array([mx, my, mz], dtype=np.float64)

        norm = float(np.linalg.norm(cal))
        if norm < 0.05 or not math.isfinite(norm):
            return None

        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        mag_x = float(cal[0]) * cp + float(cal[1]) * sr * sp + float(cal[2]) * cr * sp
        mag_y = float(cal[1]) * cr - float(cal[2]) * sr
        yaw_rad = math.atan2(-mag_y, mag_x)
        return yaw_rad, norm, cal


class GNSSSensor:
    """Validates GNSS fixes for loosely-coupled NED fusion."""

    def __init__(self, min_sats: int = 5, max_hdop: float = 5.0) -> None:
        self.min_sats = min_sats
        self.max_hdop = max_hdop

    def validate_fix(
        self,
        fix_type: int,
        n_sats: int,
        hdop: float,
    ) -> bool:
        """Check whether GNSS fix meets quality gates."""
        return fix_type >= 3 and n_sats >= self.min_sats and 0.0 < hdop <= self.max_hdop


class FlowRangeSensor:
    """Optional downward optical flow and rangefinder preprocessor."""

    def __init__(
        self,
        median_window: int = 5,
        min_range_m: float = 0.08,
        min_quality: int = 20,
    ) -> None:
        self.min_range_m = min_range_m
        self.min_quality = min_quality
        self._buf_x: Deque[float] = deque(maxlen=median_window)
        self._buf_y: Deque[float] = deque(maxlen=median_window)
        self.terrain_dist_m = 0.0
        self._terrain_var = 1.0
        self._terrain_init = False

    def update_terrain(self, range_m: float, vz_ned: float, dt: float) -> float:
        """1D Kalman filter tracking vertical height above ground."""
        if not self._terrain_init:
            self.terrain_dist_m = range_m
            self._terrain_var = 1.0
            self._terrain_init = True
            return self.terrain_dist_m

        pred = max(0.05, self.terrain_dist_m - vz_ned * dt)
        p_pred = self._terrain_var + 0.5 * max(dt, 0.0)
        k_gain = p_pred / (p_pred + 0.5)
        self.terrain_dist_m = pred + k_gain * (range_m - pred)
        self._terrain_var = (1.0 - k_gain) * p_pred
        return self.terrain_dist_m

    def process_velocity(
        self,
        vx_raw: float,
        vy_raw: float,
        range_m: float,
        quality: int,
    ) -> Optional[Tuple[float, float, float]]:
        """Filter flow velocity and validate quality and ground range."""
        if quality < self.min_quality or range_m < self.min_range_m:
            return None
        self._buf_x.append(float(vx_raw))
        self._buf_y.append(float(vy_raw))
        vx_med = float(np.median(np.asarray(self._buf_x, dtype=np.float64)))
        vy_med = float(np.median(np.asarray(self._buf_y, dtype=np.float64)))
        return vx_med, vy_med, float(range_m)

    def reset(self) -> None:
        self._buf_x.clear()
        self._buf_y.clear()
        self._terrain_init = False
        self.terrain_dist_m = 0.0
