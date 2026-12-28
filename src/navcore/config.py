"""Strict configuration loading, validation, and universal drone profiles."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import yaml

log = logging.getLogger("navcore.config")

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_NOISE_PATH = _PROJECT_ROOT / "config" / "noise_params.yaml"
_DEFAULT_VEHICLE_PATH = _PROJECT_ROOT / "config" / "vehicle_profiles.yaml"


class ConfigError(ValueError):
    """Raised when YAML configuration fails schema or physical bound checks."""


@dataclass
class NoiseParams:
    """Sensor white noise and Gauss-Markov bias instability parameters."""

    accel_std: float = 0.05
    accel_bias_std: float = 0.02
    accel_bias_tau: float = 300.0
    accel_bias_limit: float = 2.0

    gyro_std: float = 0.005
    gyro_bias_std: float = 0.001
    gyro_bias_tau: float = 300.0
    gyro_bias_limit: float = 0.1

    baro_std: float = 0.30
    mag_std: float = 0.02
    gps_pos_std: float = 1.50
    gps_vel_std: float = 0.10
    flow_std: float = 0.25

    _BOUNDS: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "accel_std": (0.001, 2.0),
            "accel_bias_std": (0.0001, 1.0),
            "accel_bias_tau": (1.0, 10000.0),
            "accel_bias_limit": (0.1, 10.0),
            "gyro_std": (0.0001, 0.5),
            "gyro_bias_std": (0.00001, 0.1),
            "gyro_bias_tau": (1.0, 10000.0),
            "gyro_bias_limit": (0.01, 1.0),
            "baro_std": (0.01, 5.0),
            "mag_std": (0.001, 0.5),
            "gps_pos_std": (0.05, 50.0),
            "gps_vel_std": (0.01, 10.0),
            "flow_std": (0.01, 5.0),
        },
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Verify all parameters are finite, strictly positive, and plausible."""
        errors = []
        for field_name, (lo, hi) in self._BOUNDS.items():
            val = float(getattr(self, field_name))
            if val <= 0.0:
                errors.append(f"{field_name}={val} must be > 0")
            elif val < lo or val > hi:
                errors.append(f"{field_name}={val} outside valid bounds [{lo}, {hi}]")
        if errors:
            raise ConfigError("Invalid noise parameters: " + "; ".join(errors))

    @classmethod
    def from_yaml(cls, path: Path | str | None = None, strict: bool = False) -> "NoiseParams":
        """Load sensor noise configuration from YAML."""
        cfg_path = Path(path) if path is not None else _DEFAULT_NOISE_PATH
        if not cfg_path.is_file():
            if strict:
                raise ConfigError(f"Noise config file not found: {cfg_path}")
            log.debug("Noise config %s not found; using defaults", cfg_path)
            return cls()

        try:
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"YAML parse error in {cfg_path}: {exc}") from exc

        if not isinstance(raw, dict):
            raise ConfigError(f"Noise config {cfg_path} must be a YAML mapping")

        known_sections = {"imu", "baro", "mag", "gps", "flow"}
        unknown = set(raw.keys()) - known_sections
        if unknown and strict:
            raise ConfigError(f"Unknown noise config sections: {sorted(unknown)}")

        imu = raw.get("imu") or {}
        baro = raw.get("baro") or {}
        mag = raw.get("mag") or {}
        gps = raw.get("gps") or {}
        flow = raw.get("flow") or {}

        defaults = cls()
        return cls(
            accel_std=float(imu.get("accel_std", defaults.accel_std)),
            accel_bias_std=float(imu.get("accel_bias_std", defaults.accel_bias_std)),
            accel_bias_tau=float(imu.get("accel_bias_tau", defaults.accel_bias_tau)),
            accel_bias_limit=float(imu.get("accel_bias_limit", defaults.accel_bias_limit)),
            gyro_std=float(imu.get("gyro_std", defaults.gyro_std)),
            gyro_bias_std=float(imu.get("gyro_bias_std", defaults.gyro_bias_std)),
            gyro_bias_tau=float(imu.get("gyro_bias_tau", defaults.gyro_bias_tau)),
            gyro_bias_limit=float(imu.get("gyro_bias_limit", defaults.gyro_bias_limit)),
            baro_std=float(baro.get("std", defaults.baro_std)),
            mag_std=float(mag.get("std", defaults.mag_std)),
            gps_pos_std=float(gps.get("pos_std", defaults.gps_pos_std)),
            gps_vel_std=float(gps.get("vel_std", defaults.gps_vel_std)),
            flow_std=float(flow.get("std", defaults.flow_std)),
        )

    def summary(self) -> str:
        """Return a readable summary of noise parameters."""
        return (
            "IMU & Sensor Noise Params\n"
            f"  Accel std      : {self.accel_std:.4f} m/s^2\n"
            f"  Accel bias std : {self.accel_bias_std:.4f} m/s^2 (tau={self.accel_bias_tau:.0f}s)\n"
            f"  Gyro std       : {self.gyro_std:.5f} rad/s\n"
            f"  Gyro bias std  : {self.gyro_bias_std:.5f} rad/s (tau={self.gyro_bias_tau:.0f}s)\n"
            f"  Baro std       : {self.baro_std:.3f} m\n"
            f"  Mag std        : {self.mag_std:.4f} rad\n"
            f"  GPS pos std    : {self.gps_pos_std:.3f} m\n"
            f"  Flow vel std   : {self.flow_std:.3f} m/s\n"
        )


@dataclass
class VehicleProfile:
    """Drone-agnostic physical and sensor profile for universal deployment."""

    name: str = "hexacopter"
    airframe_type: str = "multirotor"
    mass_kg: float = 3.2
    drag_coeffs_xyz: Tuple[float, float, float] = (0.35, 0.35, 0.55)
    max_horiz_vel_mps: float = 15.0
    max_vert_vel_mps: float = 6.0
    max_tilt_deg: float = 32.0
    max_yaw_rate_radps: float = 1.5
    motor_tau_s: float = 0.06
    vib_baseline: float = 0.10
    imu_channels: int = 3
    has_baro: bool = True
    has_mag: bool = True
    has_gps: bool = True
    has_flow_range: bool = True

    def __post_init__(self) -> None:
        if self.mass_kg <= 0.0:
            raise ConfigError(f"mass_kg must be > 0, got {self.mass_kg}")
        if len(self.drag_coeffs_xyz) != 3 or any(c < 0.0 for c in self.drag_coeffs_xyz):
            raise ConfigError(f"Invalid drag_coeffs_xyz: {self.drag_coeffs_xyz}")
        if self.imu_channels < 1:
            raise ConfigError(f"imu_channels must be >= 1, got {self.imu_channels}")
        if self.motor_tau_s <= 0.0:
            raise ConfigError(f"motor_tau_s must be > 0, got {self.motor_tau_s}")

    @classmethod
    def from_name(
        cls,
        name: str = "hexacopter",
        path: Path | str | None = None,
    ) -> "VehicleProfile":
        """Load a named drone profile from vehicle_profiles.yaml."""
        cfg_path = Path(path) if path is not None else _DEFAULT_VEHICLE_PATH
        if not cfg_path.is_file():
            presets = {
                "quadcopter": cls(
                    name="quadcopter",
                    mass_kg=1.5,
                    drag_coeffs_xyz=(0.22, 0.22, 0.38),
                    max_horiz_vel_mps=12.0,
                    max_vert_vel_mps=5.0,
                    max_tilt_deg=35.0,
                    max_yaw_rate_radps=2.0,
                    motor_tau_s=0.04,
                    vib_baseline=0.08,
                    imu_channels=2,
                ),
                "hexacopter": cls(name="hexacopter"),
                "octocopter": cls(
                    name="octocopter",
                    mass_kg=6.5,
                    drag_coeffs_xyz=(0.55, 0.55, 0.85),
                    max_horiz_vel_mps=14.0,
                    max_vert_vel_mps=4.5,
                    max_tilt_deg=28.0,
                    max_yaw_rate_radps=1.2,
                    motor_tau_s=0.08,
                    vib_baseline=0.14,
                    imu_channels=3,
                    has_flow_range=False,
                ),
                "fixed_wing_vtol": cls(
                    name="fixed_wing_vtol",
                    airframe_type="vtol",
                    mass_kg=4.0,
                    drag_coeffs_xyz=(0.18, 0.45, 0.60),
                    max_horiz_vel_mps=24.0,
                    max_vert_vel_mps=7.0,
                    max_tilt_deg=45.0,
                    max_yaw_rate_radps=1.0,
                    motor_tau_s=0.07,
                    vib_baseline=0.12,
                    imu_channels=3,
                    has_flow_range=False,
                ),
            }
            if name not in presets:
                raise ConfigError(f"Unknown vehicle profile: {name}")
            return presets[name]

        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        vehicles = raw.get("vehicles", {})
        if name not in vehicles:
            raise ConfigError(
                f"Vehicle '{name}' not found in {cfg_path}. Available: {sorted(vehicles.keys())}"
            )
        spec = vehicles[name]
        drag = tuple(float(v) for v in spec.get("drag_coeffs_xyz", [0.35, 0.35, 0.55]))
        return cls(
            name=name,
            airframe_type=str(spec.get("airframe_type", "multirotor")),
            mass_kg=float(spec.get("mass_kg", 3.2)),
            drag_coeffs_xyz=(drag[0], drag[1], drag[2]),
            max_horiz_vel_mps=float(spec.get("max_horiz_vel_mps", 15.0)),
            max_vert_vel_mps=float(spec.get("max_vert_vel_mps", 6.0)),
            max_tilt_deg=float(spec.get("max_tilt_deg", 32.0)),
            max_yaw_rate_radps=float(spec.get("max_yaw_rate_radps", 1.5)),
            motor_tau_s=float(spec.get("motor_tau_s", 0.06)),
            vib_baseline=float(spec.get("vib_baseline", 0.10)),
            imu_channels=int(spec.get("imu_channels", 3)),
            has_baro=bool(spec.get("has_baro", True)),
            has_mag=bool(spec.get("has_mag", True)),
            has_gps=bool(spec.get("has_gps", True)),
            has_flow_range=bool(spec.get("has_flow_range", True)),
        )


@dataclass
class LearningConfig:
    """Hyperparameters for Model-Based Learning (MBL) and RL (PPO + Dyna)."""

    dynamics_hidden_dim: int = 64
    health_hidden_dim: int = 32
    rl_hidden_dim: int = 64
    rls_forgetting_factor: float = 0.995
    mbl_lr: float = 1e-3
    ppo_lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    dyna_rollout_horizon: int = 8
    cusum_drift: float = 0.5
    cusum_threshold: float = 6.0
    anomaly_quantile: float = 0.99
    checkpoint_dir: str = "models"


@dataclass
class SafetyConfig:
    """Kinematic envelope and geofence safety limits."""

    max_horizontal_vel: float = 20.0
    max_vertical_vel: float = 10.0
    max_tilt_deg: float = 45.0
    max_position_jump: float = 5.0
    geofence_radius: float = 500.0
    geofence_height: float = 120.0
    rth_min_alt_agl: float = 5.0
    obstacle_stop_m: float = 1.0
