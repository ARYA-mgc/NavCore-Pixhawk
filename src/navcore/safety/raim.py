"""Receiver Autonomous Integrity Monitoring (RAIM) and Protection Levels."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
import logging
import math
from typing import Deque, Dict, Optional, Tuple

import numpy as np

log = logging.getLogger("navcore.safety.raim")


class IntegrityStatus(IntEnum):
    """Navigation integrity status."""

    AVAILABLE = 0
    CAUTION = 1
    NOT_AVAILABLE = 2
    FAULT_DETECTED = 3


class MissionPhase(IntEnum):
    """Mission phases with corresponding alert limits."""

    TAKEOFF = 0
    CRUISE = 1
    APPROACH = 2
    LANDING = 3
    HOVER = 4


ALERT_LIMITS: Dict[MissionPhase, Dict[str, float]] = {
    MissionPhase.TAKEOFF: {"horizontal": 5.0, "vertical": 3.0},
    MissionPhase.CRUISE: {"horizontal": 15.0, "vertical": 10.0},
    MissionPhase.APPROACH: {"horizontal": 3.0, "vertical": 2.0},
    MissionPhase.LANDING: {"horizontal": 1.5, "vertical": 1.0},
    MissionPhase.HOVER: {"horizontal": 2.0, "vertical": 1.5},
}


@dataclass
class ProtectionLevel:
    """Computed Horizontal and Vertical Protection Levels (m)."""

    hpl: float = float("inf")
    vpl: float = float("inf")
    hal: float = float("inf")
    val: float = float("inf")
    hpl_ratio: float = float("inf")
    vpl_ratio: float = float("inf")
    integrity: IntegrityStatus = IntegrityStatus.NOT_AVAILABLE
    n_sources: int = 0
    fault_detected: bool = False
    fault_source: str = ""
    test_statistic: float = 0.0

    @property
    def is_available(self) -> bool:
        return self.integrity in (IntegrityStatus.AVAILABLE, IntegrityStatus.CAUTION)


class RAIMMonitor:
    """Computes Protection Levels from ESKF covariance and multi-sensor FDE."""

    K_MD = 4.265  # Gaussian quantile for P_md ~ 1e-5
    CAUTION_RATIO = 0.80
    MIN_SOURCES_FOR_FDE = 2
    CHI2_DOF_SCALE = 3.0

    def __init__(self) -> None:
        self._mission_phase = MissionPhase.HOVER
        self._last_pl = ProtectionLevel()
        self._innovation_history: Dict[str, Deque[float]] = {}
        self._fault_count = 0
        self._total_checks = 0

    @property
    def protection_level(self) -> ProtectionLevel:
        return self._last_pl

    @property
    def mission_phase(self) -> MissionPhase:
        return self._mission_phase

    def set_mission_phase(self, phase: MissionPhase) -> None:
        self._mission_phase = phase

    def auto_detect_phase(self, alt_agl: float, vel_horiz: float, vel_vert: float) -> None:
        """Select mission phase from current kinematic state."""
        if alt_agl < 0.5 and vel_horiz < 0.3:
            self._mission_phase = MissionPhase.HOVER
        elif vel_vert > 1.0 and alt_agl < 10.0:
            self._mission_phase = MissionPhase.TAKEOFF
        elif vel_vert < -0.5 and alt_agl < 5.0:
            self._mission_phase = MissionPhase.LANDING
        elif vel_horiz < 0.5 and alt_agl > 2.0:
            self._mission_phase = MissionPhase.HOVER
        elif alt_agl < 10.0 and vel_horiz > 0.5:
            self._mission_phase = MissionPhase.APPROACH
        else:
            self._mission_phase = MissionPhase.CRUISE

    def compute_protection_level(
        self,
        P: np.ndarray,
        innovation_sources: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    ) -> ProtectionLevel:
        """Compute HPL/VPL from ESKF covariance and optionally run FDE."""
        self._total_checks += 1
        pl = ProtectionLevel()
        limits = ALERT_LIMITS[self._mission_phase]
        pl.hal = limits["horizontal"]
        pl.val = limits["vertical"]

        try:
            eigvals_h = np.linalg.eigvalsh(P[0:2, 0:2])
            pl.hpl = self.K_MD * math.sqrt(max(float(np.max(eigvals_h)), 0.0))
        except np.linalg.LinAlgError:
            pl.hpl = float("inf")

        pl.vpl = self.K_MD * math.sqrt(max(float(P[2, 2]), 0.0))
        pl.hpl_ratio = pl.hpl / pl.hal if pl.hal > 0.0 else float("inf")
        pl.vpl_ratio = pl.vpl / pl.val if pl.val > 0.0 else float("inf")

        if innovation_sources and len(innovation_sources) >= self.MIN_SOURCES_FOR_FDE:
            pl.n_sources = len(innovation_sources)
            detected, src_name, test_stat = self._fault_detection(innovation_sources)
            pl.fault_detected = detected
            pl.fault_source = src_name
            pl.test_statistic = test_stat

        if pl.fault_detected:
            pl.integrity = IntegrityStatus.FAULT_DETECTED
            self._fault_count += 1
        elif pl.hpl_ratio > 1.0 or pl.vpl_ratio > 1.0:
            pl.integrity = IntegrityStatus.NOT_AVAILABLE
        elif pl.hpl_ratio > self.CAUTION_RATIO or pl.vpl_ratio > self.CAUTION_RATIO:
            pl.integrity = IntegrityStatus.CAUTION
        else:
            pl.integrity = IntegrityStatus.AVAILABLE

        self._last_pl = pl
        return pl

    def _fault_detection(
        self, sources: Dict[str, Dict[str, np.ndarray]]
    ) -> Tuple[bool, str, float]:
        total_nis = 0.0
        total_dof = 0
        per_source: Dict[str, float] = {}

        for name, data in sources.items():
            y = data.get("innovation")
            s_mat = data.get("S")
            if y is None or s_mat is None:
                continue
            try:
                nis = float(y @ np.linalg.solve(s_mat, y))
            except np.linalg.LinAlgError:
                continue
            m = int(y.shape[0])
            total_nis += nis
            total_dof += m
            per_source[name] = nis / max(m, 1)
            hist = self._innovation_history.setdefault(name, deque(maxlen=50))
            hist.append(per_source[name])

        if total_dof == 0:
            return False, "", 0.0

        threshold = total_dof * self.CHI2_DOF_SCALE
        detected = total_nis > threshold
        worst = max(per_source, key=lambda k: per_source[k]) if (detected and per_source) else ""
        return detected, worst, float(total_nis)
