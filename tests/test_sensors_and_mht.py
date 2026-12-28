"""Tests for multi-IMU fusion, RLS mag calibration, aiding sensors, MHT, and OOSM."""

import numpy as np

from navcore.config import NoiseParams
from navcore.estimation.eskf import ESKF
from navcore.estimation.mht import MHTManager, OOSMBuffer
from navcore.math_utils import GRAVITY_NED, euler_to_quat
from navcore.sensors.aiding import BarometerSensor, FlowRangeSensor, GNSSSensor, MagnetometerSensor
from navcore.sensors.imu import MagCalibrator, MultiIMUFusion


def test_multi_imu_outlier_rejection():
    fusion = MultiIMUFusion(n_channels=3)
    t = 0.0
    for _ in range(30):
        fusion.update_imu(0, np.array([0.0, 0.0, -9.81]), np.zeros(3), t)
        fusion.update_imu(1, np.array([0.0, 0.0, -9.80]), np.zeros(3), t)
        fusion.update_imu(2, np.array([8.0, 0.0, -9.81]), np.zeros(3), t)  # outlier
        a_fused, _, conf = fusion.get_fused(t)
        t += 0.01
    assert abs(a_fused[0]) < 0.5
    assert conf > 0.5
    assert not fusion.channels[2].is_healthy


def test_mag_calibrator_ellipsoid():
    cal = MagCalibrator(forgetting_factor=1.0)
    rng = np.random.default_rng(42)
    true_bias = np.array([0.4, -0.2, 0.1])
    true_scale = np.array([1.2, 0.85, 1.0])
    for _ in range(400):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        m = (v / true_scale) + true_bias
        cal.update(float(m[0]), float(m[1]), float(m[2]))
    cal._extract_parameters()
    assert cal.calibrated
    assert np.linalg.norm(cal.bias - true_bias) < 0.15


def test_aiding_sensors_validation():
    baro = BarometerSensor(max_step_m=10.0)
    assert baro.process(100.0) == -100.0
    assert baro.process(200.0) is None  # rejected jump

    mag = MagnetometerSensor(use_calibrator=False)
    res = mag.process(np.array([0.4, 0.0, 0.3]), 0.0, 0.0)
    assert res is not None and abs(res[0]) < 1e-6

    gnss = GNSSSensor()
    assert gnss.validate_fix(3, 10, 1.2)
    assert not gnss.validate_fix(1, 10, 1.2)

    flow = FlowRangeSensor()
    d = flow.update_terrain(5.0, 0.0, 0.05)
    assert d > 0.0
    assert flow.process_velocity(1.0, 0.0, 5.0, 200) is not None
    assert flow.process_velocity(1.0, 0.0, 5.0, 5) is None


def test_mht_shadow_and_oosm_replay():
    eskf = ESKF(NoiseParams())
    eskf._initialized = True
    eskf.x[6:10] = euler_to_quat(0.0, 0.0, 0.0)
    eskf._gps_origin = {"lat": 0.0, "lon": 0.0, "alt": 0.0}
    mht = MHTManager(eskf)
    oosm = OOSMBuffer(maxlen=100)

    t = 0.0
    for _ in range(30):
        x_p, u_p = mht.primary.x.copy(), mht.primary.U.copy()
        a = np.array([0.0, 0.0, -GRAVITY_NED[2]])
        mht.predict(a, np.zeros(3), 0.1)
        oosm.append(t, x_p, u_p, a, np.zeros(3), 0.1)
        mht.update_gps(0.0, 0.0, 0.0, hdop=1.0, t_now=t)
        t += 0.1

    # Delayed GPS update via OOSM rewind
    cov_before = float(np.trace(mht.primary.P[0:3, 0:3]))
    oosm.apply_delayed_update(
        mht,
        t - 0.3,
        lambda: mht.update_gps(1e-5, 0.0, 0.0, hdop=1.0, t_now=t - 0.3),
    )
    assert np.trace(mht.primary.P[0:3, 0:3]) <= cov_before + 1.0

    # Permanent 50m jump triggers shadow and swaps
    lat_jump = 50.0 / 111320.0
    for _ in range(3):
        mht.update_gps(lat_jump, 0.0, 0.0, hdop=1.0, t_now=t)
        t += 0.1
    assert mht.shadow is not None
    for _ in range(35):
        mht.predict(np.array([0.0, 0.0, -GRAVITY_NED[2]]), np.zeros(3), 0.1)
        mht.update_gps(lat_jump, 0.0, 0.0, hdop=1.0, t_now=t)
        t += 0.1
    assert mht.shadow is None
    assert abs(mht.primary.x[0] - 50.0) < 35.0
