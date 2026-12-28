"""Tests for RAIM protection levels, FaultManager FMEA, and SafetyMonitor."""

import numpy as np

from navcore.safety.fault_manager import FaultManager, FlightMode
from navcore.safety.raim import IntegrityStatus, MissionPhase, RAIMMonitor
from navcore.safety.safety_monitor import SafetyAction, SafetyMonitor


def test_raim_protection_levels_and_fde():
    raim = RAIMMonitor()
    raim.set_mission_phase(MissionPhase.APPROACH)

    P = np.eye(20) * 0.04  # std = 0.2m -> HPL ~ 0.85m < HAL=3.0m
    pl = raim.compute_protection_level(P)
    assert pl.integrity == IntegrityStatus.AVAILABLE
    assert pl.is_available

    sources = {
        "gps": {"innovation": np.array([0.1, -0.1, 0.2]), "S": np.eye(3)},
        "baro": {"innovation": np.array([10.0]), "S": np.array([[0.25]])},
    }
    pl_fault = raim.compute_protection_level(P, innovation_sources=sources)
    assert pl_fault.integrity == IntegrityStatus.FAULT_DETECTED
    assert pl_fault.fault_source == "baro"


def test_fault_manager_mbl_vs_raim_policy():
    fm = FaultManager()
    t = 1.0
    fm.report_sensor_update("imu", t)
    fm.report_sensor_update("baro", t)
    fm.report_sensor_update("mag", t)

    assert fm.update(t, ekf_healthy=True, safety_ok=True) == FlightMode.NOMINAL
    mode = fm.update(t, ekf_healthy=True, safety_ok=True, mbl_fault_source="imu_vibration")
    assert mode == FlightMode.PREDICTIVE_FAIL

    for k in range(FaultManager.RECOVERY_THRESHOLD + 2):
        t += 0.01
        fm.report_sensor_update("imu", t)
        fm.report_sensor_update("baro", t)
        fm.report_sensor_update("mag", t)
        mode = fm.update(t, ekf_healthy=True, safety_ok=True, mbl_fault_source="")
    assert mode == FlightMode.NOMINAL

    # IMU failure triggers immediate EMERGENCY
    assert fm.update(t + 1.0, ekf_healthy=True, safety_ok=True) == FlightMode.EMERGENCY
    assert fm.should_reset_ekf()


def test_safety_monitor_envelope_and_nan():
    sm = SafetyMonitor()
    assert sm.check(np.zeros(3), np.zeros(3), np.zeros(3)) == SafetyAction.NOMINAL
    assert sm.check(np.zeros(3), np.array([150.0, 0.0, 0.0]), np.zeros(3)) == SafetyAction.FORCE_DISARM
    assert sm.check(np.array([float("nan"), 0.0, 0.0]), np.zeros(3), np.zeros(3)) == SafetyAction.DISABLE_INJECTION
    assert not sm.is_injection_safe
