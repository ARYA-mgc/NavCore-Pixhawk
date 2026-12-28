"""Multi-Hypothesis Tracking (MHT) and Out-of-Sequence Measurement (OOSM) replay."""

from __future__ import annotations

from collections import deque
import copy
import logging
from typing import Deque, Optional, Tuple

import numpy as np

from navcore.estimation.eskf import ESKF

log = logging.getLogger("navcore.mht")


class OOSMBuffer:
    """Bounded timestamp-ordered history enabling rewind/replay for delayed measurements."""

    def __init__(self, maxlen: int = 200) -> None:
        self._buf: Deque[
            Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]
        ] = deque(maxlen=max(10, maxlen))

    def __len__(self) -> int:
        return len(self._buf)

    def append(
        self,
        t_now: float,
        x_prev: np.ndarray,
        u_prev: np.ndarray,
        accel: np.ndarray,
        gyro: np.ndarray,
        dt: float,
    ) -> None:
        """Store pre-predict state and IMU inputs for timestamp t_now."""
        self._buf.append((t_now, x_prev.copy(), u_prev.copy(), accel.copy(), gyro.copy(), dt))

    def rewind_index(self, t_meas: float) -> int:
        """Return latest buffer index with timestamp <= t_meas, or -1 if unavailable."""
        for idx in range(len(self._buf) - 1, -1, -1):
            if self._buf[idx][0] <= t_meas:
                return idx
        return -1

    def apply_delayed_update(
        self,
        mht: "MHTManager",
        t_meas: float,
        apply_fn,
    ) -> bool:
        """Rewind filter to t_meas, apply measurement update, and fast-forward."""
        idx = self.rewind_index(t_meas)
        if idx < 0:
            return bool(apply_fn())

        _, x_rewind, u_rewind, _, _, _ = self._buf[idx]
        mht.primary.x = x_rewind.copy()
        mht.primary.U = u_rewind.copy()

        accepted = bool(apply_fn())

        for i in range(idx, len(self._buf)):
            t_hist, _, _, a_hist, g_hist, dt_hist = self._buf[i]
            self._buf[i] = (
                t_hist,
                mht.primary.x.copy(),
                mht.primary.U.copy(),
                a_hist,
                g_hist,
                dt_hist,
            )
            mht.primary.predict(a_hist, g_hist, dt_hist)
        return accepted


class MHTManager:
    """Deferred-decision Multi-Hypothesis Tracking around primary and shadow ESKF."""

    MHT_EVALUATION_WINDOW = 3.0
    MAX_SHADOW_LIFETIME = 6.0

    def __init__(self, primary_eskf: ESKF) -> None:
        self.primary = primary_eskf
        self.shadow: Optional[ESKF] = None
        self.shadow_spawn_time = 0.0
        self.shadow_last_update = 0.0

    def predict(
        self,
        accel: np.ndarray,
        gyro: np.ndarray,
        dt: float,
        residual_accel_ned: Optional[np.ndarray] = None,
    ) -> None:
        """Propagate primary and optional shadow filters."""
        self.primary.predict(accel, gyro, dt, residual_accel_ned=residual_accel_ned)
        if self.shadow is not None:
            self.shadow.predict(accel, gyro, dt, residual_accel_ned=residual_accel_ned)

    def _evaluate_and_merge(self, t_now: float) -> None:
        if self.shadow is None:
            return
        prim_health = self.primary.health.value
        shad_health = self.shadow.health.value

        swap = False
        if shad_health < prim_health:
            swap = True
        elif shad_health == prim_health and shad_health <= 1:
            prim_rej = self.primary._sensor_rejections.get("gps", 0)
            shad_rej = self.shadow._sensor_rejections.get("gps", 0)
            if shad_rej == 0 and prim_rej > 0:
                swap = True

        if swap:
            log.warning("MHT: swapping primary ESKF to stabilized shadow hypothesis")
            self.primary = self.shadow
            self.shadow = None
        elif (t_now - self.shadow_spawn_time) > self.MAX_SHADOW_LIFETIME:
            log.info("MHT: discarding unconfirmed shadow filter")
            self.shadow = None

    def update_gps(
        self,
        lat: float,
        lon: float,
        alt: float,
        hdop: float = 1.0,
        t_now: float = 0.0,
    ) -> bool:
        """Update GNSS position with automatic shadow spawning on repeated rejections."""
        accepted = self.primary.update_gps(lat, lon, alt, hdop=hdop)
        rejections = self.primary._sensor_rejections.get("gps", 0)

        if not accepted and rejections >= 3 and self.shadow is None:
            log.warning("MHT: spawning shadow ESKF after 3 GPS rejections")
            self.shadow = copy.deepcopy(self.primary)
            self.shadow_spawn_time = t_now
            p_new = self.shadow.P.copy()
            p_new[0:3, 0:3] += np.eye(3) * (100.0**2)
            p_new[3:6, 3:6] += np.eye(3) * (10.0**2)
            self.shadow.P = p_new
            self.shadow.update_gps(lat, lon, alt, hdop=hdop, force_accept=True)
            self.shadow_last_update = t_now
        elif self.shadow is not None:
            self.shadow.update_gps(lat, lon, alt, hdop=hdop, force_accept=True)
            self.shadow_last_update = t_now
            if (t_now - self.shadow_spawn_time) > self.MHT_EVALUATION_WINDOW:
                self._evaluate_and_merge(t_now)

        return accepted

    def update_baro(self, baro_alt: float) -> bool:
        """Propagate barometer measurement to active hypotheses."""
        ok = self.primary.update_baro(baro_alt)
        if self.shadow is not None:
            self.shadow.update_baro(baro_alt)
        return ok

    def update_mag(self, mag_yaw: float, mag_norm: float, t_now: float) -> bool:
        """Propagate magnetometer measurement to active hypotheses."""
        ok = self.primary.update_mag(mag_yaw, mag_norm=mag_norm, t_now=t_now)
        if self.shadow is not None:
            self.shadow.update_mag(mag_yaw, mag_norm=mag_norm, t_now=t_now)
        return ok

    def update_optical_flow(
        self,
        flow_vx: float,
        flow_vy: float,
        distance: float,
        quality: int,
        enable_rot_comp: bool = True,
    ) -> bool:
        """Propagate optical flow update to active hypotheses."""
        ok = self.primary.update_optical_flow(
            flow_vx, flow_vy, distance, quality, enable_rot_comp=enable_rot_comp
        )
        if self.shadow is not None:
            self.shadow.update_optical_flow(
                flow_vx, flow_vy, distance, quality, enable_rot_comp=enable_rot_comp
            )
        return ok

    def update_zupt(self) -> bool:
        """Propagate zero-velocity update to active hypotheses."""
        ok = self.primary.update_zupt()
        if self.shadow is not None:
            self.shadow.update_zupt()
        return ok

    def scale_process_noise(self, vib_level: float) -> None:
        """Apply vibration-based process noise scaling."""
        self.primary.scale_process_noise(vib_level)
        if self.shadow is not None:
            self.shadow.scale_process_noise(vib_level)

    def set_adaptive_scales(
        self,
        q_vel_scale: float = 1.0,
        q_att_scale: float = 1.0,
        r_baro_scale: float = 1.0,
        r_mag_scale: float = 1.0,
        r_gps_scale: float = 1.0,
    ) -> None:
        """Apply MBL/RL adaptive Q and R scales to active hypotheses."""
        self.primary.set_adaptive_scales(
            q_vel_scale=q_vel_scale,
            q_att_scale=q_att_scale,
            r_baro_scale=r_baro_scale,
            r_mag_scale=r_mag_scale,
            r_gps_scale=r_gps_scale,
        )
        if self.shadow is not None:
            self.shadow.set_adaptive_scales(
                q_vel_scale=q_vel_scale,
                q_att_scale=q_att_scale,
                r_baro_scale=r_baro_scale,
                r_mag_scale=r_mag_scale,
                r_gps_scale=r_gps_scale,
            )

    def initialize_from_sensors(
        self,
        accel_arr: np.ndarray,
        mag_arr: np.ndarray,
    ) -> bool:
        """Initialize primary filter from static IMU and magnetometer buffers."""
        return self.primary.initialize_from_sensors(accel_arr, mag_arr)
