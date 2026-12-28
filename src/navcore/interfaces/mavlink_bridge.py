"""MAVLink 2.0 communication layer for Pixhawk Cube Orange and ArduPilot SITL."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Optional, Tuple

import numpy as np

log = logging.getLogger("navcore.interfaces.mavlink")

ACCEL_SCALE = 9.80665 / 2048.0
GYRO_SCALE = (math.pi / 180.0) / 16.384
MAG_SCALE = 1e-3
SEA_LEVEL_PA = 101325.0
BARO_EXPONENT = 1.0 / 5.257


class MAVLinkBridge:
    """MAVLink 2.0 transport and sensor message decoder."""

    def __init__(self, connection_string: str = "/dev/ttyAMA0", baud: int = 921600) -> None:
        self.connection_string = connection_string
        self.baud = int(baud)
        self._conn: Any = None
        self.last_attitude: Any = None
        self.last_gps: Any = None
        self.last_heartbeat_t = 0.0

    @staticmethod
    def _import_mavutil():
        from pymavlink import mavutil

        return mavutil

    def connect(self) -> None:
        mavutil = self._import_mavutil()
        log.info("Opening MAVLink connection: %s", self.connection_string)
        self._conn = mavutil.mavlink_connection(
            self.connection_string,
            baud=self.baud,
            source_system=1,
            source_component=mavutil.mavlink.MAV_COMP_ID_ONBOARD_COMPUTER,
            autoreconnect=True,
            dialect="ardupilotmega",
        )

    def wait_heartbeat(self, timeout: float = 30.0) -> None:
        if self._conn is None:
            return
        self._conn.wait_heartbeat(timeout=timeout)
        self.last_heartbeat_t = time.monotonic()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def request_data_streams(self, hz: int = 100) -> None:
        if self._conn is None:
            return
        mavutil = self._import_mavutil()
        sysid = self._conn.target_system
        compid = self._conn.target_component
        streams = [
            mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS,
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA2,
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA3,
        ]
        for stream in streams:
            self._conn.mav.request_data_stream_send(sysid, compid, stream, hz, 1)

        interval_us = int(1_000_000 / max(hz, 1))
        for mid in (27, 29, 116, 129, 30, 24, 106):
            self._conn.mav.command_long_send(
                sysid,
                compid,
                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                0,
                float(mid),
                float(interval_us),
                0,
                0,
                0,
                0,
                0,
            )

    def recv_match(self, blocking: bool = True, timeout: float = 0.05) -> Any:
        if self._conn is None:
            return None
        return self._conn.recv_match(blocking=blocking, timeout=timeout)

    @staticmethod
    def parse_raw_imu(msg: Any) -> Tuple[np.ndarray, np.ndarray]:
        accel = np.array(
            [msg.xacc * ACCEL_SCALE, msg.yacc * ACCEL_SCALE, msg.zacc * ACCEL_SCALE],
            dtype=np.float64,
        )
        gyro = np.array(
            [msg.xgyro * GYRO_SCALE, msg.ygyro * GYRO_SCALE, msg.zgyro * GYRO_SCALE],
            dtype=np.float64,
        )
        return accel, gyro

    @staticmethod
    def parse_scaled_imu(msg: Any) -> Tuple[np.ndarray, np.ndarray]:
        accel = np.array(
            [msg.xacc * 1e-3 * 9.80665, msg.yacc * 1e-3 * 9.80665, msg.zacc * 1e-3 * 9.80665],
            dtype=np.float64,
        )
        gyro = np.array(
            [msg.xgyro * 1e-3, msg.ygyro * 1e-3, msg.zgyro * 1e-3],
            dtype=np.float64,
        )
        return accel, gyro

    @staticmethod
    def parse_baro(msg: Any) -> float:
        p_pa = float(msg.press_abs) * 100.0
        return float(44330.0 * (1.0 - (p_pa / SEA_LEVEL_PA) ** BARO_EXPONENT))

    @staticmethod
    def parse_mag_raw(msg: Any) -> np.ndarray:
        return np.array([msg.xmag * MAG_SCALE, msg.ymag * MAG_SCALE, msg.zmag * MAG_SCALE], dtype=np.float64)

    def send_statustext(self, text: str, severity: int = 6) -> None:
        if self._conn is None:
            return
        encoded = text[:50].encode("utf-8").ljust(50, b"\x00")
        try:
            self._conn.mav.statustext_send(severity, encoded)
        except Exception:
            pass

    def set_mode(self, mode_name: str) -> None:
        if self._conn is None or not hasattr(self._conn, "mode_mapping"):
            return
        mavutil = self._import_mavutil()
        mode_id = self._conn.mode_mapping().get(mode_name.upper())
        if mode_id is None:
            return
        self._conn.mav.set_mode_send(
            self._conn.target_system,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            mode_id,
        )

    def send_vision_position(self, pos: np.ndarray, q: np.ndarray, t_us: int = 0) -> None:
        if self._conn is None:
            return
        if t_us == 0:
            t_us = int(time.monotonic() * 1e6)
        qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        try:
            self._conn.mav.vision_position_estimate_send(
                t_us, float(pos[0]), float(pos[1]), float(pos[2]), roll, pitch, yaw
            )
        except Exception:
            pass

    def send_velocity_target(self, vx: float, vy: float, vz: float, yaw_rate: Optional[float] = None) -> None:
        if self._conn is None:
            return
        mavutil = self._import_mavutil()
        type_mask = 0b0000110111000111 if yaw_rate is None else 0b0000010111000111
        yr = float(yaw_rate) if yaw_rate is not None else 0.0
        try:
            self._conn.mav.set_position_target_local_ned_send(
                0,
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                type_mask,
                0.0,
                0.0,
                0.0,
                float(vx),
                float(vy),
                float(vz),
                0.0,
                0.0,
                0.0,
                0.0,
                yr,
            )
        except Exception:
            pass
