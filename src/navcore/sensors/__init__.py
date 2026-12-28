"""Simple universal sensor abstraction modules for multi-drone navigation."""

from navcore.sensors.aiding import (
    BarometerSensor,
    FlowRangeSensor,
    GNSSSensor,
    MagnetometerSensor,
    SensorPacket,
)
from navcore.sensors.imu import IMUChannel, MagCalibrator, MultiIMUFusion

__all__ = [
    "BarometerSensor",
    "FlowRangeSensor",
    "GNSSSensor",
    "IMUChannel",
    "MagCalibrator",
    "MagnetometerSensor",
    "MultiIMUFusion",
    "SensorPacket",
]
