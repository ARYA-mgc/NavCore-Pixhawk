"""Universal 6-DOF Software-in-the-Loop (SITL) Drone Navigation Environment."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from navcore.config import NoiseParams, VehicleProfile
from navcore.estimation.dead_reckon import DeadReckon
from navcore.estimation.eskf import ESKF
from navcore.estimation.mht import MHTManager
from navcore.learning.mbl_dynamics import MBLDynamicsLearner
from navcore.learning.mbl_health import ModelBasedHealthMonitor
from navcore.learning.rl_agents import RLFilterTunerAgent, RLGuidanceAgent
from navcore.math_utils import (
    GRAVITY_NED,
    compute_nees,
    euler_to_quat,
    make_waypoints_mission,
    ned_to_wgs84,
    quat_to_dcm,
    quat_to_euler,
    wrap_angle,
)
from navcore.sensors.aiding import BarometerSensor, FlowRangeSensor, GNSSSensor, MagnetometerSensor
from navcore.sensors.imu import MultiIMUFusion


@dataclass
class ScenarioConfig:
    """Configurable SITL flight mission and fault injection parameters."""

    mission: str = "figure8"
    duration_s: float = 30.0
    dt: float = 0.01
    gps_outage_start_s: float = 12.0
    gps_outage_end_s: float = 20.0
    mag_disturbance_start_s: float = -1.0
    mag_disturbance_end_s: float = -1.0
    vib_spike_start_s: float = -1.0
    vib_spike_end_s: float = -1.0
    wind_mean_ne: Tuple[float, float] = (1.5, -0.8)
    wind_gust_amp: float = 0.8
    origin_lat: float = 13.0827
    origin_lon: float = 80.2707
    origin_alt: float = 50.0
    seed: int = 42


class DroneNavSITLEnv:
    """Closed-loop 6-DOF UAV SITL environment integrating ESKF, MBL, and RL."""

    def __init__(
        self,
        vehicle: VehicleProfile | None = None,
        noise: NoiseParams | None = None,
        scenario: ScenarioConfig | None = None,
        mbl_dynamics: MBLDynamicsLearner | None = None,
        mbl_health: ModelBasedHealthMonitor | None = None,
    ) -> None:
        self.vehicle = vehicle or VehicleProfile()
        self.noise = noise or NoiseParams()
        self.scenario = scenario or ScenarioConfig()
        self.rng = np.random.default_rng(self.scenario.seed)

        self.eskf = ESKF(self.noise)
        self.mht = MHTManager(self.eskf)
        self.dr = DeadReckon(self.noise)
        self.imu_fusion = MultiIMUFusion(n_channels=self.vehicle.imu_channels)
        self.baro_sensor = BarometerSensor()
        self.mag_sensor = MagnetometerSensor(use_calibrator=False)
        self.gnss_sensor = GNSSSensor()
        self.flow_sensor = FlowRangeSensor()

        self.mbl_dynamics = mbl_dynamics or MBLDynamicsLearner(self.vehicle)
        self.mbl_health = mbl_health or ModelBasedHealthMonitor(baseline_samples=80)

        self.waypoints: List[np.ndarray] = make_waypoints_mission(self.scenario.mission)
        self.wp_idx = 0
        self.step_idx = 0
        self.t_s = 0.0

        # True 6-DOF plant state
        self.true_pos = np.zeros(3, dtype=np.float64)
        self.true_vel = np.zeros(3, dtype=np.float64)
        self.true_euler = np.zeros(3, dtype=np.float64)
        self.true_accel_ned = np.zeros(3, dtype=np.float64)
        self.true_wind_ne = np.zeros(2, dtype=np.float64)
        self.true_accel_bias = np.zeros(3, dtype=np.float64)
        self.true_gyro_bias = np.zeros(3, dtype=np.float64)
        self.true_baro_bias = 0.0
        self.accel_scale = np.ones(3, dtype=np.float64)
        self.gyro_scale = np.ones(3, dtype=np.float64)

        self._prev_eskf_vel = np.zeros(3, dtype=np.float64)
        self._last_cmd = np.zeros(4, dtype=np.float64)
        self._last_mbl_res_norm = 0.0
        self._last_accel_var = 0.0

    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Reset 6-DOF vehicle plant, sensors, ESKF, and MBL online states."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_idx = 0
        self.t_s = 0.0
        self.wp_idx = 0
        self.waypoints = make_waypoints_mission(self.scenario.mission)

        self.true_pos = np.array([0.0, 0.0, -2.0], dtype=np.float64)
        self.true_vel = np.zeros(3, dtype=np.float64)
        self.true_euler = np.zeros(3, dtype=np.float64)
        self.true_accel_ned = np.zeros(3, dtype=np.float64)
        self.true_wind_ne = np.asarray(self.scenario.wind_mean_ne, dtype=np.float64).copy()

        self.true_accel_bias = self.rng.normal(0.0, self.noise.accel_bias_std, 3)
        self.true_gyro_bias = self.rng.normal(0.0, self.noise.gyro_bias_std, 3)
        self.true_baro_bias = float(self.rng.normal(0.0, 0.4))
        self.accel_scale = 1.0 + self.rng.uniform(-0.003, 0.003, 3)
        self.gyro_scale = 1.0 + self.rng.uniform(-0.003, 0.003, 3)

        self.eskf.reset()
        self.eskf.x[0:3] = self.true_pos.copy()
        self.eskf.x[6:10] = euler_to_quat(0.0, 0.0, 0.0)
        self.eskf._gps_origin = {
            "lat": self.scenario.origin_lat,
            "lon": self.scenario.origin_lon,
            "alt": self.scenario.origin_alt,
        }
        self.eskf._initialized = True
        self.mht = MHTManager(self.eskf)

        self.dr.reset()
        self.dr.pos = self.true_pos.copy()

        self.imu_fusion = MultiIMUFusion(n_channels=self.vehicle.imu_channels)
        self.baro_sensor.reset()
        self.flow_sensor.reset()
        self.mbl_dynamics.rls = type(self.mbl_dynamics.rls)(
            forgetting_factor=self.mbl_dynamics.rls.lam
        )
        self.mbl_health.cusum.reset()

        self._prev_eskf_vel = np.zeros(3, dtype=np.float64)
        self._last_cmd = np.zeros(4, dtype=np.float64)
        self._last_mbl_res_norm = 0.0
        self._last_accel_var = 0.0

        return self.get_observations()

    @property
    def current_goal(self) -> np.ndarray:
        return self.waypoints[self.wp_idx]

    def _step_plant_physics(self, cmd_vel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Advance true 6-DOF UAV kinematics under wind and aerodynamic drag."""
        dt = self.scenario.dt
        vx_cmd, vy_cmd, vz_cmd, yaw_rate_cmd = (
            float(cmd_vel[0]),
            float(cmd_vel[1]),
            float(cmd_vel[2]),
            float(cmd_vel[3]),
        )

        # Wind field evolution
        gust = self.scenario.wind_gust_amp * np.array(
            [math.sin(0.4 * self.t_s), math.cos(0.35 * self.t_s)], dtype=np.float64
        )
        wind_cur = np.asarray(self.scenario.wind_mean_ne, dtype=np.float64) + gust
        self.true_wind_ne = wind_cur

        # Outer-loop acceleration command + quadratic aerodynamic drag mismatch
        tau_v = max(self.vehicle.motor_tau_s * 5.0, 0.25)
        v_cmd_3 = np.array([vx_cmd, vy_cmd, vz_cmd], dtype=np.float64)
        v_air = self.true_vel - np.array([wind_cur[0], wind_cur[1], 0.0], dtype=np.float64)
        drag = np.asarray(self.vehicle.drag_coeffs_xyz, dtype=np.float64)
        a_drag = -(drag / max(self.vehicle.mass_kg, 0.2)) * v_air * np.abs(v_air) * 0.1
        a_ned = (v_cmd_3 - self.true_vel) / tau_v + a_drag
        self.true_accel_ned = a_ned

        # Desired roll/pitch to realize horizontal thrust vector
        yaw = float(self.true_euler[2])
        cy, sy = math.cos(yaw), math.sin(yaw)
        a_fwd = a_ned[0] * cy + a_ned[1] * sy
        a_right = -a_ned[0] * sy + a_ned[1] * cy
        max_tilt_rad = math.radians(self.vehicle.max_tilt_deg)
        pitch_des = float(np.clip(-math.atan2(a_fwd, GRAVITY_NED[2]), -max_tilt_rad, max_tilt_rad))
        roll_des = float(np.clip(math.atan2(a_right, GRAVITY_NED[2]), -max_tilt_rad, max_tilt_rad))

        tau_att = max(self.vehicle.motor_tau_s * 2.0, 0.06)
        roll_rate = (roll_des - float(self.true_euler[0])) / tau_att
        pitch_rate = (pitch_des - float(self.true_euler[1])) / tau_att
        eta_dot = np.array([roll_rate, pitch_rate, yaw_rate_cmd], dtype=np.float64)

        self.true_pos = self.true_pos + self.true_vel * dt + 0.5 * a_ned * (dt**2)
        self.true_vel = self.true_vel + a_ned * dt
        self.true_euler = np.array(
            [
                wrap_angle(float(self.true_euler[0] + eta_dot[0] * dt)),
                wrap_angle(float(self.true_euler[1] + eta_dot[1] * dt)),
                wrap_angle(float(self.true_euler[2] + eta_dot[2] * dt)),
            ],
            dtype=np.float64,
        )

        # Prevent underground collision in simulation
        if self.true_pos[2] > 0.0:
            self.true_pos[2] = 0.0
            if self.true_vel[2] > 0.0:
                self.true_vel[2] = 0.0

        # True body specific force and angular rates
        phi, theta, psi = float(self.true_euler[0]), float(self.true_euler[1]), float(self.true_euler[2])
        q_true = euler_to_quat(phi, theta, psi)
        r_bn = quat_to_dcm(q_true)
        f_body_true = r_bn.T @ (a_ned - GRAVITY_NED)

        cp, sp = math.cos(phi), math.sin(phi)
        ct, st = math.cos(theta), math.sin(theta)
        t_euler_to_body = np.array(
            [
                [1.0, 0.0, -st],
                [0.0, cp, sp * ct],
                [0.0, -sp, cp * ct],
            ],
            dtype=np.float64,
        )
        gyro_body_true = t_euler_to_body @ eta_dot
        return f_body_true, gyro_body_true

    def _simulate_sensors(
        self,
        f_body_true: np.ndarray,
        gyro_body_true: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate noisy multi-IMU readings and feed aiding sensors to ESKF."""
        dt = self.scenario.dt
        # Random-walk sensor biases
        self.true_accel_bias += self.rng.normal(
            0.0, self.noise.accel_bias_std * math.sqrt(dt / max(self.noise.accel_bias_tau, 1.0)), 3
        )
        self.true_gyro_bias += self.rng.normal(
            0.0, self.noise.gyro_bias_std * math.sqrt(dt / max(self.noise.gyro_bias_tau, 1.0)), 3
        )
        self.true_baro_bias += float(self.rng.normal(0.0, 0.005 * math.sqrt(dt)))

        vib_mult = 1.0
        if (
            self.scenario.vib_spike_start_s >= 0.0
            and self.scenario.vib_spike_start_s <= self.t_s <= self.scenario.vib_spike_end_s
        ):
            vib_mult = 6.0

        accel_ch0 = np.zeros(3, dtype=np.float64)
        gyro_ch0 = np.zeros(3, dtype=np.float64)
        for ch in range(self.vehicle.imu_channels):
            vib_vec = self.rng.normal(0.0, self.vehicle.vib_baseline * vib_mult, 3)
            a_meas = (
                f_body_true * self.accel_scale
                + self.true_accel_bias
                + vib_vec
                + self.rng.normal(0.0, self.noise.accel_std, 3)
            )
            g_meas = (
                gyro_body_true * self.gyro_scale
                + self.true_gyro_bias
                + self.rng.normal(0.0, self.noise.gyro_std * vib_mult, 3)
            )
            self.imu_fusion.update_imu(ch, a_meas, g_meas, self.t_s)
            if ch == 0:
                accel_ch0 = a_meas
                gyro_ch0 = g_meas

        fused_a, fused_g, _ = self.imu_fusion.get_fused(self.t_s)
        self._last_accel_var = float(np.mean([c.accel_var for c in self.imu_fusion.channels if c.alive]))
        return (fused_a if np.any(fused_a) else accel_ch0), (fused_g if np.any(fused_g) else gyro_ch0)

    def step(
        self,
        filter_action: Optional[np.ndarray] = None,
        guidance_cmd: Optional[np.ndarray] = None,
        use_mbl_residual: bool = True,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, Dict[str, float]]:
        """Advance SITL simulation by one dt step."""
        dt = self.scenario.dt

        if guidance_cmd is None:
            guidance_cmd = RLGuidanceAgent(self.vehicle).nominal_pd_command(
                self.eskf.x[0:3],
                self.current_goal,
                self.eskf.x[3:6],
                float(self.eskf.state["euler"][2]),
                pos_std_m=float(np.sqrt(np.trace(self.eskf.P[0:3, 0:3]))),
            )
        cmd = np.asarray(guidance_cmd, dtype=np.float64)

        # Advance waypoint if reached
        if np.linalg.norm(self.true_pos - self.current_goal) < 2.0 and len(self.waypoints) > 1:
            self.wp_idx = (self.wp_idx + 1) % len(self.waypoints)

        # Apply RL filter covariance scales if provided
        if filter_action is not None:
            scales = RLFilterTunerAgent.action_to_scales(filter_action)
            self.mht.set_adaptive_scales(**scales)

        f_body_true, gyro_body_true = self._step_plant_physics(cmd)
        fused_a, fused_g = self._simulate_sensors(f_body_true, gyro_body_true)

        # MBL residual prediction before ESKF predict
        res_accel = np.zeros(3, dtype=np.float64)
        if use_mbl_residual:
            res_accel = self.mbl_dynamics.predict_residual_accel_ned(
                self.eskf.x[3:6],
                self.eskf.x[6:10],
                fused_a - self.eskf.x[10:13],
                fused_g - self.eskf.x[13:16],
                self.eskf.x[19:21],
                blend_nn=0.4,
            )

        self.mht.scale_process_noise(self.imu_fusion.vibration_level)
        pos_before = self.eskf.x[0:3].copy()
        vel_before = self.eskf.x[3:6].copy()
        quat_before = self.eskf.x[6:10].copy()

        self.mht.predict(fused_a, fused_g, dt, residual_accel_ned=res_accel)
        self.dr.update(fused_a, fused_g, dt)

        # Aiding sensor schedules
        baro_period = max(1, int(round(0.04 / dt)))  # 25 Hz
        mag_period = max(1, int(round(0.05 / dt)))   # 20 Hz
        gps_period = max(1, int(round(0.20 / dt)))   # 5 Hz
        flow_period = max(1, int(round(0.05 / dt)))  # 20 Hz

        if self.vehicle.has_baro and (self.step_idx % baro_period == 0):
            baro_z = float(self.true_pos[2]) + self.true_baro_bias + float(self.rng.normal(0.0, self.noise.baro_std))
            self.mht.update_baro(baro_z)

        if self.vehicle.has_mag and (self.step_idx % mag_period == 0):
            mag_norm = 0.5
            yaw_noise = self.noise.mag_std
            if (
                self.scenario.mag_disturbance_start_s >= 0.0
                and self.scenario.mag_disturbance_start_s <= self.t_s <= self.scenario.mag_disturbance_end_s
            ):
                mag_norm = 1.2
                yaw_noise = 0.5
            yaw_meas = float(self.true_euler[2]) + float(self.rng.normal(0.0, yaw_noise))
            self.mht.update_mag(yaw_meas, mag_norm=mag_norm, t_now=self.t_s)

        gps_active = self.vehicle.has_gps and not (
            self.scenario.gps_outage_start_s <= self.t_s <= self.scenario.gps_outage_end_s
        )
        if gps_active and (self.step_idx % gps_period == 0):
            noisy_ned = self.true_pos + np.array(
                [
                    self.rng.normal(0.0, self.noise.gps_pos_std),
                    self.rng.normal(0.0, self.noise.gps_pos_std),
                    self.rng.normal(0.0, self.noise.gps_pos_std * 2.0),
                ]
            )
            lat, lon, alt = ned_to_wgs84(
                noisy_ned,
                self.scenario.origin_lat,
                self.scenario.origin_lon,
                self.scenario.origin_alt,
            )
            self.mht.update_gps(lat, lon, alt, hdop=1.0, t_now=self.t_s)

        if self.vehicle.has_flow_range and (self.step_idx % flow_period == 0):
            alt_agl = max(-float(self.true_pos[2]), 0.1)
            if alt_agl < 25.0:
                r_true = quat_to_dcm(euler_to_quat(*self.true_euler))
                v_body_true = r_true.T @ self.true_vel
                vx_m = float(v_body_true[0] + self.rng.normal(0.0, self.noise.flow_std * 0.4))
                vy_m = float(v_body_true[1] + self.rng.normal(0.0, self.noise.flow_std * 0.4))
                self.mht.update_optical_flow(vx_m, vy_m, alt_agl, 200, enable_rot_comp=False)

        # Record MBL residual from ESKF corrected velocity increment vs predicted
        vel_after = self.eskf.x[3:6].copy()
        r_est = quat_to_dcm(quat_before)
        nom_dv = (r_est @ (fused_a - self.eskf.x[10:13]) + GRAVITY_NED) * dt
        obs_res_accel = ((vel_after - vel_before) - nom_dv) / max(dt, 1e-4)
        self.mbl_dynamics.record_transition(
            vel_ned=vel_before,
            quat=quat_before,
            accel_body=fused_a - self.eskf.x[10:13],
            gyro_body=fused_g - self.eskf.x[13:16],
            wind_ne=self.eskf.x[19:21],
            target_residual_accel=obs_res_accel,
            pos_curr=pos_before,
            pos_next=self.eskf.x[0:3].copy(),
            vel_next=vel_after,
            cmd_vel=cmd,
            dt=dt,
        )

        # MBL Health evaluation (prediction mismatch vs ESKF)
        p_mbl, _ = self.mbl_dynamics.predict_next_kinematics(
            pos_before, vel_before, quat_before, cmd, self.eskf.x[19:21], dt
        )
        mbl_err = float(np.linalg.norm(p_mbl - self.eskf.x[0:3])) / max(dt, 1e-3)
        self._last_mbl_res_norm = mbl_err
        diag = self.eskf.get_diagnostic_features()
        health_rep = self.mbl_health.evaluate(
            accel_var=self._last_accel_var,
            vib_level=self.imu_fusion.vibration_level,
            gyro_bias_norm=float(np.linalg.norm(self.eskf.x[13:16])),
            mbl_residual_norm=mbl_err,
            pos_cov_trace=diag["pos_cov_trace"],
            vel_cov_trace=diag["vel_cov_trace"],
            baro_nis_ema=diag["baro_nis_ema"],
            gps_nis_ema=diag["gps_nis_ema"],
        )

        # Compute evaluation metrics and RL rewards
        pos_err = float(np.linalg.norm(self.eskf.x[0:3] - self.true_pos))
        vel_err = float(np.linalg.norm(self.eskf.x[3:6] - self.true_vel))
        goal_err = float(np.linalg.norm(self.true_pos - self.current_goal))
        dx_9 = np.concatenate([self.true_pos - self.eskf.x[0:3], self.true_vel - self.eskf.x[3:6], np.zeros(3)])
        nees = compute_nees(dx_9, self.eskf.P[0:9, 0:9])
        nees_pen = abs(math.log(max(nees, 1e-3) / 6.0)) if math.isfinite(nees) else 5.0

        filter_reward = -0.4 * pos_err - 0.2 * vel_err - 0.15 * nees_pen
        guidance_reward = -0.15 * goal_err - 0.02 * float(np.linalg.norm(cmd[0:3]))
        if filter_action is not None:
            filter_reward -= 0.02 * float(np.sum(filter_action**2))

        self.step_idx += 1
        self.t_s += dt
        self._last_cmd = cmd.copy()
        done = self.t_s >= self.scenario.duration_s

        info = {
            "t_s": self.t_s,
            "pos_err": pos_err,
            "vel_err": vel_err,
            "dr_err": float(np.linalg.norm(self.dr.pos - self.true_pos)),
            "goal_err": goal_err,
            "nees": float(nees) if math.isfinite(nees) else 0.0,
            "gps_active": float(gps_active),
            "mbl_anomaly": float(health_rep.anomaly_detected),
            "mbl_score": float(health_rep.anomaly_score),
        }
        rewards = {
            "filter": float(filter_reward),
            "guidance": float(guidance_reward),
        }
        return self.get_observations(), rewards, done, info

    def get_observations(self) -> Dict[str, np.ndarray]:
        """Return current observations for RLFilterTuner and RLGuidance policies."""
        diag = self.eskf.get_diagnostic_features()
        filter_obs = RLFilterTunerAgent.build_observation(
            diag=diag,
            accel_var=self._last_accel_var,
            gyro_bias_norm=float(np.linalg.norm(self.eskf.x[13:16])),
            mbl_residual_norm=self._last_mbl_res_norm,
        )
        euler = quat_to_euler(self.eskf.x[6:10])
        pos_std = math.sqrt(max(diag["pos_cov_trace"], 0.0))
        guidance_obs = RLGuidanceAgent.build_observation(
            pos_ned=self.eskf.x[0:3],
            goal_ned=self.current_goal,
            vel_ned=self.eskf.x[3:6],
            euler=euler,
            wind_ne=self.eskf.x[19:21],
            pos_std_m=pos_std,
        )
        return {"filter": filter_obs, "guidance": guidance_obs}
