"""Deterministic FMEA Fault Manager with MBL vs RAIM disagreement policy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import logging
from typing import Dict

log = logging.getLogger("navcore.safety.fault")


class FlightMode(IntEnum):
    """Ordered operational modes from nominal to emergency."""

    NOMINAL = 0
    PREDICTIVE_FAIL = 1
    DEGRADED = 2
    FAILSAFE = 3
    EMERGENCY = 4


class SensorStatus(IntEnum):
    """Health state of an individual sensor channel."""

    ACTIVE = 0
    STALE = 1
    REJECTED = 2
    OFFLINE = 3


@dataclass
class SensorHealth:
    """Tracks sample freshness, dropouts, and rejection rate for one sensor."""

    name: str
    status: SensorStatus = SensorStatus.OFFLINE
    last_update_t: float = 0.0
    timeout_s: float = 2.0
    dropout_count: int = 0
    total_samples: int = 0
    rejected_samples: int = 0

    def mark_active(self, t: float) -> None:
        self.status = SensorStatus.ACTIVE
        self.last_update_t = float(t)
        self.total_samples += 1

    def mark_rejected(self, t: float) -> None:
        self.rejected_samples += 1
        self.last_update_t = float(t)
        self.status = SensorStatus.REJECTED

    def check_staleness(self, t_now: float) -> None:
        if self.status == SensorStatus.OFFLINE:
            return
        if (t_now - self.last_update_t) > self.timeout_s:
            if self.status == SensorStatus.ACTIVE:
                self.dropout_count += 1
            self.status = SensorStatus.STALE

    @property
    def rejection_rate(self) -> float:
        if self.total_samples == 0:
            return 0.0
        return self.rejected_samples / self.total_samples


class FaultManager:
    """Coordinates sensor health state machine and FMEA mode transitions."""

    RECOVERY_THRESHOLD = 50
    MAX_DROPOUT_BEFORE_OFFLINE = 5

    def __init__(self) -> None:
        self._mode = FlightMode.NOMINAL
        self._prev_mode = FlightMode.NOMINAL
        self._mode_entry_t = 0.0
        self._recovery_counter = 0
        self._ekf_reset_count = 0
        self._last_mbl_trigger = ""

        self.sensors: Dict[str, SensorHealth] = {
            "imu": SensorHealth("imu", timeout_s=0.15),
            "baro": SensorHealth("baro", timeout_s=1.0),
            "mag": SensorHealth("mag", timeout_s=2.0),
            "gps": SensorHealth("gps", timeout_s=5.0),
            "flow": SensorHealth("flow", timeout_s=1.5),
        }

    @property
    def mode(self) -> FlightMode:
        return self._mode

    @property
    def mode_name(self) -> str:
        return self._mode.name

    def report_sensor_update(self, sensor_name: str, t: float, rejected: bool = False) -> None:
        sh = self.sensors.get(sensor_name)
        if sh is None:
            return
        if rejected:
            sh.mark_rejected(t)
        else:
            sh.mark_active(t)

    def update(
        self,
        t_now: float,
        ekf_healthy: bool,
        safety_ok: bool,
        mbl_fault_source: str = "",
    ) -> FlightMode:
        """Evaluate system state and transition flight mode with recovery hysteresis."""
        self._last_mbl_trigger = mbl_fault_source
        for sh in self.sensors.values():
            sh.check_staleness(t_now)
            if sh.dropout_count > self.MAX_DROPOUT_BEFORE_OFFLINE:
                sh.status = SensorStatus.OFFLINE

        imu_ok = self.sensors["imu"].status == SensorStatus.ACTIVE
        baro_ok = self.sensors["baro"].status in (SensorStatus.ACTIVE, SensorStatus.STALE)
        mag_ok = self.sensors["mag"].status in (SensorStatus.ACTIVE, SensorStatus.STALE)

        target = self._evaluate_mode(imu_ok, baro_ok, mag_ok, ekf_healthy, safety_ok, mbl_fault_source)
        if target.value > self._mode.value:
            self._transition(target, t_now)
            self._recovery_counter = 0
        elif target.value < self._mode.value:
            self._recovery_counter += 1
            if self._recovery_counter >= self.RECOVERY_THRESHOLD:
                self._transition(target, t_now)
                self._recovery_counter = 0
        else:
            self._recovery_counter = 0
        return self._mode

    @staticmethod
    def _evaluate_mode(
        imu_ok: bool,
        baro_ok: bool,
        mag_ok: bool,
        ekf_healthy: bool,
        safety_ok: bool,
        mbl_fault_source: str,
    ) -> FlightMode:
        if not imu_ok:
            return FlightMode.EMERGENCY
        if not ekf_healthy and not safety_ok:
            return FlightMode.EMERGENCY
        if not baro_ok and not mag_ok:
            return FlightMode.FAILSAFE
        if not baro_ok or not mag_ok or not ekf_healthy:
            return FlightMode.DEGRADED
        if mbl_fault_source:
            # MBL anomaly warns operator without overriding deterministic RAIM-healthy sensors.
            return FlightMode.PREDICTIVE_FAIL
        return FlightMode.NOMINAL

    def _transition(self, new_mode: FlightMode, t: float) -> None:
        if new_mode == self._mode:
            return
        self._prev_mode = self._mode
        self._mode = new_mode
        self._mode_entry_t = t
        suffix = f" [MBL trigger: {self._last_mbl_trigger}]" if (new_mode == FlightMode.PREDICTIVE_FAIL and self._last_mbl_trigger) else ""
        log.warning("FAULT MANAGER: %s -> %s at t=%.2fs%s", self._prev_mode.name, new_mode.name, t, suffix)

    def should_reset_ekf(self) -> bool:
        if self._mode == FlightMode.EMERGENCY:
            if self._ekf_reset_count == 0 or self._prev_mode != FlightMode.EMERGENCY:
                self._ekf_reset_count += 1
                return True
        return False

    def get_status_summary(self) -> dict:
        return {
            "mode": self._mode.name,
            "ekf_resets": self._ekf_reset_count,
            "sensors": {
                name: {
                    "status": sh.status.name,
                    "dropouts": sh.dropout_count,
                    "rejection_rate": f"{sh.rejection_rate:.1%}",
                }
                for name, sh in self.sensors.items()
            },
        }
