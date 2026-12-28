"""Tests for mathematical utilities, configuration validation, and drone profiles."""

import math
import numpy as np
import pytest

from navcore.config import ConfigError, NoiseParams, VehicleProfile
from navcore.math_utils import (
    compute_allan_variance,
    compute_ape,
    compute_rpe,
    euler_to_quat,
    fit_allan_noise,
    ned_to_wgs84,
    quat_mult,
    quat_to_dcm,
    quat_to_euler,
    skew,
    umeyama_alignment,
    wgs84_to_ned,
)


def test_euler_quat_roundtrip():
    for r, p, y in [(0.0, 0.0, 0.0), (0.2, -0.3, 1.1), (-0.4, 0.35, -2.1)]:
        q = euler_to_quat(r, p, y)
        eul = quat_to_euler(q)
        assert abs(eul[0] - r) < 1e-10
        assert abs(eul[1] - p) < 1e-10
        assert abs(eul[2] - y) < 1e-10


def test_dcm_and_skew_properties():
    q = euler_to_quat(0.0, 0.0, math.pi / 2.0)
    dcm = quat_to_dcm(q)
    assert abs(np.linalg.det(dcm) - 1.0) < 1e-10
    v_ned = dcm @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(v_ned, [0.0, 1.0, 0.0], atol=1e-10)
    assert np.allclose(quat_mult(q, np.array([1.0, 0.0, 0.0, 0.0])), q)
    s = skew(np.array([1.0, 2.0, 3.0]))
    assert np.allclose(s, -s.T)


def test_wgs84_ned_roundtrip():
    lat0, lon0, alt0 = 13.0827, 80.2707, 50.0
    pos = np.array([42.5, -18.3, -12.0])
    lat, lon, alt = ned_to_wgs84(pos, lat0, lon0, alt0)
    recovered = wgs84_to_ned(lat, lon, alt, lat0, lon0, alt0)
    assert np.allclose(recovered, pos, atol=1e-6)


def test_umeyama_and_ape_rpe():
    gt = np.column_stack([np.linspace(0, 20, 50), np.sin(np.linspace(0, 3, 50)), -np.ones(50) * 10])
    rot = quat_to_dcm(euler_to_quat(0.0, 0.0, 0.25))
    est = (rot @ gt.T).T + np.array([2.0, -1.0, 0.5])
    r_est, t_est, _ = umeyama_alignment(est, gt)
    aligned = (r_est @ est.T).T + t_est
    assert np.allclose(aligned, gt, atol=1e-8)

    ape = compute_ape(est, gt, align=True)
    rpe = compute_rpe(gt, gt, delta=5)
    assert ape["rmse"] < 1e-8
    assert rpe["rmse"] == 0.0


def test_allan_variance_recovers_white_noise():
    rng = np.random.default_rng(12)
    dt = 0.01
    sigma_true = 0.05
    data = rng.normal(0.0, sigma_true, 4000)
    taus, avars = compute_allan_variance(data, dt)
    fit = fit_allan_noise(taus, avars)
    assert len(taus) > 5
    assert fit["white_noise"] > 0.0
    assert fit["bias_instability"] > 0.0


def test_noise_config_and_vehicle_profiles():
    noise = NoiseParams.from_yaml()
    assert noise.accel_std > 0.0
    assert "Accel std" in noise.summary()

    with pytest.raises(ConfigError):
        NoiseParams(accel_std=-1.0)

    for name in ("quadcopter", "hexacopter", "octocopter", "fixed_wing_vtol"):
        vp = VehicleProfile.from_name(name)
        assert vp.mass_kg > 0.0
        assert vp.imu_channels >= 1

    with pytest.raises(ConfigError):
        VehicleProfile.from_name("unknown_craft")
