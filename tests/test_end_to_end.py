"""End-to-end tests for NavCoreSystem packet pipeline, MAVLink OOSM, and full SITL."""

from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np

from navcore.config import LearningConfig, NoiseParams, VehicleProfile
from navcore.math_utils import GRAVITY_NED, euler_to_quat, ned_to_wgs84, quat_to_dcm
from navcore.sensors.aiding import SensorPacket
from navcore.system import NavCoreSystem


class MockMsg:
    def __init__(self, mtype: str, **kwargs) -> None:
        self._type = mtype
        self.__dict__.update(kwargs)

    def get_type(self) -> str:
        return self._type


def test_system_packet_pipeline_end_to_end(tmp_path: Path):
    vp = VehicleProfile.from_name("hexacopter")
    sys_nav = NavCoreSystem(
        vehicle=vp,
        noise=NoiseParams(),
        learning_cfg=LearningConfig(checkpoint_dir=str(tmp_path / "models")),
        log_dir=tmp_path / "logs",
    )
    rng = np.random.default_rng(11)
    r_id = quat_to_dcm(euler_to_quat(0.0, 0.0, 0.0))

    last_out = {}
    for k in range(300):
        t_k = k * 0.01
        acc_ch = np.tile([0.0, 0.0, -GRAVITY_NED[2]], (vp.imu_channels, 1)) + rng.normal(
            0.0, 0.03, (vp.imu_channels, 3)
        )
        gyr_ch = rng.normal(0.0, 0.002, (vp.imu_channels, 3))
        mag = r_id.T @ np.array([0.4, 0.0, 0.3]) + rng.normal(0.0, 0.005, 3)
        lat, lon, alt = ned_to_wgs84(np.zeros(3), 13.0827, 80.2707, 50.0)
        pkt = SensorPacket(
            t_s=t_k,
            accel_channels=acc_ch,
            gyro_channels=gyr_ch,
            baro_alt_m=float(rng.normal(0.0, 0.1)) if k % 4 == 0 else None,
            mag_raw=mag if k % 5 == 0 else None,
            gps_lat_deg=lat if k % 20 == 0 else None,
            gps_lon_deg=lon if k % 20 == 0 else None,
            gps_alt_m=alt if k % 20 == 0 else None,
        )
        last_out = sys_nav.process_sensor_packet(pkt, goal_ned=np.array([2.0, 0.0, -5.0]))
    sys_nav.close()

    assert last_out["initialized"]
    assert np.all(np.isfinite(last_out["pos"]))
    assert sys_nav.counts["imu"] > 200
    assert (tmp_path / "logs" / "navcore_state.csv").is_file()


def test_mavlink_oosm_gps_shrinks_covariance(tmp_path: Path):
    sys.modules.setdefault("pymavlink", MagicMock())
    sys.modules.setdefault("pymavlink.mavutil", MagicMock())

    nav = NavCoreSystem(
        vehicle=VehicleProfile.from_name("quadcopter"),
        noise=NoiseParams(),
        log_dir=tmp_path / "mav_logs",
    )
    nav.bridge._conn = MagicMock()
    dt = 0.01
    t_now = 1000.0

    for _ in range(80):
        nav.dispatch_mavlink_message(
            "RAW_IMU",
            MockMsg("RAW_IMU", time_usec=int(t_now * 1e6), xacc=0, yacc=0, zacc=-2048, xgyro=0, ygyro=0, zgyro=0),
            t_now,
        )
        nav.dispatch_mavlink_message(
            "SCALED_IMU3",
            MockMsg("SCALED_IMU3", time_usec=int(t_now * 1e6), xmag=300, ymag=0, zmag=400),
            t_now,
        )
        t_now += dt

    assert nav.primary_eskf._initialized

    for i in range(100):
        nav.dispatch_mavlink_message(
            "RAW_IMU",
            MockMsg("RAW_IMU", time_usec=int(t_now * 1e6), xacc=209, yacc=0, zacc=-2048, xgyro=0, ygyro=0, zgyro=0),
            t_now,
        )
        if i % 4 == 0:
            nav.mht.update_baro(0.0)
        t_now += dt

    assert 0.7 < nav.primary_eskf.x[3] < 1.3
    nav.primary_eskf._gps_origin = {"lat": 13.0, "lon": 80.0, "alt": 50.0}
    cov_before = float(np.trace(nav.primary_eskf.P[0:3, 0:3]))

    t_gps = t_now - 0.2
    nav.dispatch_mavlink_message(
        "GPS_RAW_INT",
        MockMsg(
            "GPS_RAW_INT",
            time_usec=int(t_gps * 1e6),
            fix_type=3,
            lat=int((13.0 + 1e-5) * 1e7),
            lon=int(80.0 * 1e7),
            alt=int(50.0 * 1000),
            eph=100,
        ),
        t_now,
    )
    nav.close()
    cov_after = float(np.trace(nav.primary_eskf.P[0:3, 0:3]))
    assert cov_after < cov_before
