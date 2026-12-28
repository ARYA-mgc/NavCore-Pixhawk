"""Tests for Model-Based Learning (MBL) dynamics learner and health monitor."""

import numpy as np

from navcore.config import VehicleProfile
from navcore.learning.mbl_dynamics import MBLDynamicsLearner, OnlineAerodynamicRLS
from navcore.learning.mbl_health import CUSUMDetector, ModelBasedHealthMonitor
from navcore.math_utils import euler_to_quat


def test_online_rls_learns_linear_drag_residual():
    rls = OnlineAerodynamicRLS(forgetting_factor=0.99)
    rng = np.random.default_rng(10)
    for _ in range(150):
        vel = rng.uniform(-5.0, 5.0, 3)
        acc = np.array([0.0, 0.0, -9.81])
        gyr = np.zeros(3)
        target = -0.25 * vel
        rls.update(vel, acc, gyr, target)
    pred = rls.predict(np.array([4.0, -2.0, 0.0]), np.array([0.0, 0.0, -9.81]), np.zeros(3))
    assert np.linalg.norm(pred - np.array([-1.0, 0.5, 0.0])) < 0.2


def test_mbl_dynamics_neural_training_and_rollout():
    vp = VehicleProfile.from_name("quadcopter")
    learner = MBLDynamicsLearner(vehicle=vp, hidden_dim=32, lr=5e-3)
    q = euler_to_quat(0.0, 0.0, 0.0)
    rng = np.random.default_rng(5)

    for _ in range(120):
        vel = rng.uniform(-4.0, 4.0, 3)
        acc = np.array([0.2, -0.1, -9.81])
        gyr = np.zeros(3)
        wind = np.array([1.0, -0.5])
        target = -0.15 * vel
        cmd = np.array([2.0, 0.0, 0.0, 0.0])
        pos_c = np.zeros(3)
        pos_n = pos_c + vel * 0.02
        learner.record_transition(
            vel_ned=vel,
            quat=q,
            accel_body=acc,
            gyro_body=gyr,
            wind_ne=wind,
            target_residual_accel=target,
            pos_curr=pos_c,
            pos_next=pos_n,
            vel_next=vel + target * 0.02,
            cmd_vel=cmd,
            dt=0.02,
        )

    stats = learner.train_step(batch_size=32, epochs=8)
    assert stats["res_loss"] >= 0.0
    p_traj, v_traj = learner.rollout_horizon(
        np.zeros(3),
        np.array([1.0, 0.0, 0.0]),
        q,
        np.tile([3.0, 0.0, -0.5, 0.0], (5, 1)),
        np.array([0.5, 0.0]),
        dt=0.05,
    )
    assert p_traj.shape == (5, 3)
    assert v_traj.shape == (5, 3)
    assert np.all(np.isfinite(p_traj))


def test_mbl_health_monitor_detects_faults():
    cusum = CUSUMDetector(drift=0.5, threshold=5.0)
    for _ in range(10):
        trig, _ = cusum.update(0.1)
        assert not trig
    triggered = False
    for _ in range(10):
        trig, _ = cusum.update(2.5)
        triggered = triggered or trig
    assert triggered

    monitor = ModelBasedHealthMonitor(hidden_dim=16, baseline_samples=40, ae_threshold=2.0)
    rng = np.random.default_rng(7)
    for _ in range(50):
        rep = monitor.evaluate(
            accel_var=float(abs(rng.normal(0.05, 0.01))),
            vib_level=float(abs(rng.normal(0.2, 0.03))),
            gyro_bias_norm=0.002,
            mbl_residual_norm=float(abs(rng.normal(0.1, 0.02))),
            pos_cov_trace=0.5,
            vel_cov_trace=0.1,
            baro_nis_ema=1.0,
            gps_nis_ema=1.0,
        )
    assert monitor.is_trained
    assert not rep.anomaly_detected

    fault_rep = None
    for _ in range(8):
        fault_rep = monitor.evaluate(
            accel_var=8.5,
            vib_level=4.5,
            gyro_bias_norm=0.05,
            mbl_residual_norm=6.0,
            pos_cov_trace=80.0,
            vel_cov_trace=20.0,
            baro_nis_ema=12.0,
            gps_nis_ema=18.0,
        )
    assert fault_rep is not None
    assert fault_rep.anomaly_detected
    assert fault_rep.recommended_q_scale > 1.0
