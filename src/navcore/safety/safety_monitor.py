"""Kinematic envelope, geofence, and failsafe guardrails."""

from __future__ import annotations

from enum import IntEnum
import logging
import math
from typing import Dict, List, Optional

import numpy as np

from navcore.config import SafetyConfig

log = logging.getLogger("navcore.safety.monitor")


class SafetyAction(IntEnum):
    """Ordered safety escalation actions."""

    NOMINAL = 0
    WARN = 1
    LIMIT = 2
    DISABLE_INJECTION = 3
    FORCE_DISARM = 4


class SafetyMonitor:
    """Enforces physical flight envelope and geofence invariants."""

    def __init__(self, cfg: SafetyConfig | None = None) -> None:
        self.cfg = cfg or SafetyConfig()
        self._vel_fault = 100.0
        self._tilt_fault = 85.0
        self._jump_fault = 20.0
        self._last_pos: Optional[np.ndarray] = None
        self._consecutive_violations = 0
        self._max_consecutive_for_disable = 10
        self._last_action = SafetyAction.NOMINAL
        self.stats: Dict[str, int] = {
            "total_checks": 0,
            "warnings": 0,
            "limits": 0,
            "disables": 0,
            "disarms": 0,
        }

    def check(self, pos: np.ndarray, vel: np.ndarray, euler_rad: np.ndarray) -> SafetyAction:
        """Validate estimated state against physical and geofence limits."""
        self.stats["total_checks"] += 1
        violations: List[tuple[str, SafetyAction]] = []

        if (
            np.any(np.isnan(pos))
            or np.any(np.isnan(vel))
            or np.any(np.isnan(euler_rad))
            or np.any(np.isinf(pos))
            or np.any(np.isinf(vel))
        ):
            self._last_action = SafetyAction.DISABLE_INJECTION
            self.stats["disables"] += 1
            return SafetyAction.DISABLE_INJECTION

        horiz_vel = math.hypot(float(vel[0]), float(vel[1]))
        vert_vel = abs(float(vel[2]))
        if horiz_vel > self._vel_fault or vert_vel > self._vel_fault:
            violations.append(("FAULT_VEL", SafetyAction.FORCE_DISARM))
        elif horiz_vel > self.cfg.max_horizontal_vel or vert_vel > self.cfg.max_vertical_vel:
            violations.append(("LIMIT_VEL", SafetyAction.LIMIT))

        tilt_deg = math.hypot(math.degrees(float(euler_rad[0])), math.degrees(float(euler_rad[1])))
        if tilt_deg > self._tilt_fault:
            violations.append(("FAULT_TILT", SafetyAction.FORCE_DISARM))
        elif tilt_deg > self.cfg.max_tilt_deg:
            violations.append(("LIMIT_TILT", SafetyAction.LIMIT))

        if self._last_pos is not None:
            jump = float(np.linalg.norm(pos - self._last_pos))
            if jump > self._jump_fault:
                violations.append(("FAULT_JUMP", SafetyAction.DISABLE_INJECTION))
            elif jump > self.cfg.max_position_jump:
                violations.append(("POS_JUMP", SafetyAction.WARN))
        self._last_pos = pos.copy()

        horiz_dist = math.hypot(float(pos[0]), float(pos[1]))
        if horiz_dist > self.cfg.geofence_radius or abs(float(pos[2])) > self.cfg.geofence_height:
            violations.append(("GEOFENCE", SafetyAction.LIMIT))

        if not violations:
            self._consecutive_violations = 0
            self._last_action = SafetyAction.NOMINAL
            return SafetyAction.NOMINAL

        action = max(violations, key=lambda v: v[1].value)[1]
        self._consecutive_violations += 1
        if (
            self._consecutive_violations >= self._max_consecutive_for_disable
            and action.value < SafetyAction.DISABLE_INJECTION.value
        ):
            action = SafetyAction.DISABLE_INJECTION

        if action == SafetyAction.FORCE_DISARM:
            self.stats["disarms"] += 1
        elif action == SafetyAction.DISABLE_INJECTION:
            self.stats["disables"] += 1
        elif action == SafetyAction.LIMIT:
            self.stats["limits"] += 1
        else:
            self.stats["warnings"] += 1

        self._last_action = action
        return action

    @property
    def last_action(self) -> SafetyAction:
        return self._last_action

    @property
    def is_injection_safe(self) -> bool:
        return self._last_action.value < SafetyAction.DISABLE_INJECTION.value

    def reset(self) -> None:
        self._last_pos = None
        self._consecutive_violations = 0
        self._last_action = SafetyAction.NOMINAL
