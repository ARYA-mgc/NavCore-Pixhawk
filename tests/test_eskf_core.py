"""Tests for 21-state SR-ESKF, Jacobians, frame projections, and NEES/NIS consistency."""

import math
import numpy as np
import scipy.stats as stats

from navcore.config import NoiseParams
from navcore.estimation.dead_reckon import DeadReckon
from navcore.estimation.eskf import EKFHealth, ERROR_DIM, ESKF
from navcore.math_utils import GRAVITY_NED, compute_nees, euler_to_quat, quat_mult, quat_to_dcm, skew


def make_eskf() -> ESKF:
    eskf = ESKF(NoiseParams())
    eskf.x[6:10] = euler_to_quat(0.0, 0.0, 0.0)
    eskf._initialized = True
    return eskf


def test_initialize_from_sensors_ned_gravity():
    eskf = ESKF(NoiseParams())
    accel = np.tile(np.array([0.0, 0.0, -GRAVITY_NED[2]]), (30, 1))
    mag = np.tile(np.array([0.4, 0.0, 0.3]), (30, 1))
    assert eskf.initialize_from_sensors(accel, mag)
    eul = eskf.state["euler"]
    assert abs(eul[0]) < 1e-6
    assert abs(eul[1]) < 1e-6
    assert abs(eul[2]) < 1e-6


def test_predict_and_covariance_pd():
    eskf = make_eskf()
    trace0 = float(np.trace(eskf.P))
    for _ in range(100):
        eskf.predict(np.array([0.0, 0.0, -GRAVITY_NED[2]]), np.zeros(3), 0.01)
    assert np.trace(eskf.P) > trace0
    assert np.linalg.norm(eskf.state["pos"]) < 0.1
    eigvals = np.linalg.eigvalsh(eskf.P)
    assert np.all(eigvals > 0.0)
    assert np.allclose(eskf.P, eskf.P.T, atol=1e-10)


def test_baro_mag_zupt_and_gps_updates():
    eskf = make_eskf()
    rng = np.random.default_rng(1)
    for i in range(300):
        eskf.predict(np.array([0.0, 0.0, -GRAVITY_NED[2]]), np.zeros(3), 0.01)
        if i % 10 == 0:
            eskf.update_baro(-0.5 + float(rng.normal(0.0, 0.05)))
        if i % 2 == 0:
            eskf.update_mag(math.radians(15.0), mag_norm=0.5, t_now=i * 0.01)
    assert eskf.health == EKFHealth.HEALTHY
    assert abs(eskf.state["pos"][2] - (-0.5)) < 1.0
    assert abs(eskf.state["euler"][2] - math.radians(15.0)) < math.radians(10.0)

    eskf.x[3:6] = np.array([2.0, -1.0, 0.5])
    assert eskf.update_zupt()
    assert np.linalg.norm(eskf.x[3:6]) < 1.5

    assert eskf.update_gps(13.0, 80.0, 50.0, hdop=1.0)


def test_optical_flow_and_lidar_frames():
    eskf = make_eskf()
    eskf.x[2] = -10.0
    eskf.x[6:10] = euler_to_quat(math.radians(45.0), 0.0, 0.0)
    captured = {}

    def mock_ext(z, z_pred, H, R, source="external", force_accept=False, _reacquire=False):
        captured["z_pred"] = z_pred.copy()
        captured["H"] = H.copy()
        return True

    eskf.update_external = mock_ext  # type: ignore[method-assign]
    eskf.update_lidar_range(14.14)
    assert abs(captured["z_pred"][0] - 10.0 / math.cos(math.radians(45.0))) < 0.1
    assert abs(captured["H"][0, 2] - (-1.0 / math.cos(math.radians(45.0)))) < 0.01

    eskf.x[3] = 10.0
    eskf.update_optical_flow(0.0, 0.0, 14.14, 255)
    assert abs(captured["z_pred"][0] - 10.0) < 0.1


def test_jacobian_consistency():
    eskf = make_eskf()
    eskf.x[6:10] = euler_to_quat(0.4, -0.3, 0.8)
    eskf.x[3:6] = np.array([8.0, -4.0, 1.5])
    eskf.x[0:3] = np.array([50.0, 20.0, -15.0])

    r_bn = quat_to_dcm(eskf.x[6:10])
    v_body = r_bn.T @ eskf.x[3:6]
    h_ana = np.zeros((3, ERROR_DIM))
    h_ana[:, 3:6] = r_bn.T
    h_ana[:, 6:9] = skew(v_body)

    eps = 1e-6
    h_num = np.zeros((3, ERROR_DIM))
    for i in range(9):
        for sgn, mul in ((1.0, 1.0), (-1.0, -1.0)):
            dx = np.zeros(ERROR_DIM)
            dx[i] = sgn * eps
            v_p = eskf.x[3:6] + dx[3:6]
            dq = np.array([1.0, 0.5 * dx[6], 0.5 * dx[7], 0.5 * dx[8]])
            dq /= np.linalg.norm(dq)
            q_p = quat_mult(eskf.x[6:10], dq)
            val = quat_to_dcm(q_p).T @ v_p
            h_num[:, i] += mul * val
        h_num[:, i] /= 2.0 * eps

    np.testing.assert_allclose(h_num[:, 3:9], h_ana[:, 3:9], atol=1e-4)


def test_iekf_nonlinear_range_update():
    eskf = make_eskf()
    eskf.x[0:3] = np.array([9.0, 0.0, -10.0])
    anchor = np.array([0.0, 0.0, 0.0])

    def h_fn(x_nom):
        return np.array([np.linalg.norm(x_nom[0:3] - anchor)])

    def H_fn(x_nom):
        diff = x_nom[0:3] - anchor
        dist = max(float(np.linalg.norm(diff)), 1e-6)
        h_mat = np.zeros((1, ERROR_DIM))
        h_mat[0, 0:3] = diff / dist
        return h_mat

    z = np.array([math.hypot(10.0, 10.0)])
    assert eskf.update_external_iterated(z, h_fn, H_fn, np.array([[0.05**2]]), source="uwb")


def test_nees_and_nis_consistency():
    noise = NoiseParams()
    eskf = make_eskf()
    eskf._gps_origin = {"lat": 0.0, "lon": 0.0, "alt": 0.0}
    rng = np.random.default_rng(42)

    nees_hist = []
    nis_hist = []
    for i in range(2500):
        a = np.array([0.0, 0.0, -GRAVITY_NED[2]]) + rng.normal(0.0, noise.accel_std, 3)
        g = rng.normal(0.0, noise.gyro_std, 3)
        eskf.predict(a, g, 0.01)

        if i % 100 == 0:
            lat = float(rng.normal(0.0, noise.gps_pos_std / 111320.0))
            lon = float(rng.normal(0.0, noise.gps_pos_std / 111320.0))
            alt = float(rng.normal(0.0, noise.gps_pos_std * 2.0))
            eskf.update_gps(lat, lon, alt, hdop=1.0)
            if eskf.innovation_history and eskf.innovation_history[-1][1] == "gps":
                nis_hist.append(eskf.innovation_history[-1][4])
        if i % 10 == 0:
            eskf.update_mag(float(rng.normal(0.0, noise.mag_std)), mag_norm=0.5, t_now=i * 0.01)
        if i % 5 == 0:
            eskf.update_baro(float(rng.normal(0.0, noise.baro_std)))

        dx = np.zeros(9)
        dx[0:3] = -eskf.x[0:3]
        dx[3:6] = -eskf.x[3:6]
        q = eskf.x[6:10]
        dq = quat_mult(np.array([q[0], -q[1], -q[2], -q[3]]), np.array([1.0, 0.0, 0.0, 0.0]))
        dx[6:9] = 2.0 * dq[1:4]
        nees_hist.append(compute_nees(dx, eskf.P[0:9, 0:9]))

    steady_nees = float(np.mean(nees_hist[500:]))
    mean_nis = float(np.mean(nis_hist))
    ci_nees_hi = stats.chi2.ppf(0.975, len(nees_hist) * 9) / len(nees_hist)
    assert 0.5 < steady_nees < ci_nees_hi * 4.0
    assert 0.5 < mean_nis < 8.0


def test_dead_reckon_forward():
    dr = DeadReckon(NoiseParams())
    for _ in range(100):
        dr.update(np.array([0.5, 0.0, -GRAVITY_NED[2]]), np.zeros(3), 0.01)
    assert dr.pos[0] > 0.1
    dr.reset()
    assert np.allclose(dr.pos, 0.0)
