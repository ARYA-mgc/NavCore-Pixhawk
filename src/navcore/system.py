"""Unified NavCore navigation, learning, and safety coordinator."""

from __future__ import annotations

from collections import deque
import logging
import math
from pathlib import Path
import time
from typing import Any, Deque, Dict, Optional

import numpy as np

from navcore.config import LearningConfig, NoiseParams, SafetyConfig, VehicleProfile
from navcore.estimation.dead_reckon import DeadReckon
from navcore.estimation.eskf import EKFHealth, ESKF
from navcore.estimation.mht import MHTManager, OOSMBuffer
from navcore.interfaces.mavlink_bridge import MAVLinkBridge
from navcore.interfaces.telemetry import LoopMonitor, TelemetryRecorder, TimeSynchronizer
from navcore.learning.mbl_dynamics import MBLDynamicsLearner
from navcore.learning.mbl_health import HealthReport, ModelBasedHealthMonitor
from navcore.learning.rl_agents import RLFilterTunerAgent, RLGuidanceAgent
from navcore.math_utils import GRAVITY_NED, quat_to_dcm
from navcore.safety.fault_manager import FaultManager, FlightMode
from navcore.safety.raim import ProtectionLevel, RAIMMonitor
from navcore.safety.safety_monitor import SafetyMonitor
from navcore.sensors.aiding import (
    BarometerSensor,
    FlowRangeSensor,
    GNSSSensor,
    MagnetometerSensor,
    SensorPacket,
)
from navcore.sensors.imu import MultiIMUFusion

log = logging.getLogger("navcore.system")


class NavCoreSystem:
    """Top-level coordinator integrating ESKF, MBL, RL, RAIM, and MAVLink."""

    INIT_SAMPLES = 50

    def __init__(
        self,
        vehicle: VehicleProfile | None = None,
        noise: NoiseParams | None = None,
        safety_cfg: SafetyConfig | None = None,
        learning_cfg: LearningConfig | None = None,
        connection_string: str = "udp:127.0.0.1:14550",
        baud: int = 921600,
        update_hz: int = 100,
        log_dir: Path | str = "logs",
        enable_learning: bool = True,
    ) -> None:
        self.vehicle = vehicle or VehicleProfile()
        self.noise = noise or NoiseParams()
        self.safety_cfg = safety_cfg or SafetyConfig()
        self.learning_cfg = learning_cfg or LearningConfig()
        self.update_hz = int(update_hz)
        self.dt = 1.0 / max(self.update_hz, 1)
        self.enable_learning = enable_learning

        self.eskf = ESKF(self.noise)
        self.mht = MHTManager(self.eskf)
        self.oosm = OOSMBuffer(maxlen=max(50, int(2.0 * self.update_hz)))
        self.dr = DeadReckon(self.noise)

        self.imu_fusion = MultiIMUFusion(n_channels=self.vehicle.imu_channels)
        self.baro_sensor = BarometerSensor()
        self.mag_sensor = MagnetometerSensor(use_calibrator=True)
        self.gnss_sensor = GNSSSensor()
        self.flow_sensor = FlowRangeSensor()

        self.mbl_dynamics = MBLDynamicsLearner(
            vehicle=self.vehicle,
            hidden_dim=self.learning_cfg.dynamics_hidden_dim,
            lr=self.learning_cfg.mbl_lr,
            rls_forgetting=self.learning_cfg.rls_forgetting_factor,
        )
        self.mbl_health = ModelBasedHealthMonitor(
            hidden_dim=self.learning_cfg.health_hidden_dim,
            cusum_drift=self.learning_cfg.cusum_drift,
            cusum_threshold=self.learning_cfg.cusum_threshold,
        )
        self.rl_filter_tuner = RLFilterTunerAgent(
            hidden_dim=self.learning_cfg.rl_hidden_dim,
            lr=self.learning_cfg.ppo_lr,
        )
        self.rl_guidance = RLGuidanceAgent(
            vehicle=self.vehicle,
            hidden_dim=self.learning_cfg.rl_hidden_dim,
            lr=self.learning_cfg.ppo_lr,
        )

        self.raim = RAIMMonitor()
        self.fault_mgr = FaultManager()
        self.safety = SafetyMonitor(self.safety_cfg)

        self.bridge = MAVLinkBridge(connection_string, baud)
        self.time_sync = TimeSynchronizer(default_dt=self.dt)
        self.loop_monitor = LoopMonitor(target_dt=self.dt)
        self.recorder = TelemetryRecorder(output_dir=log_dir)

        self._init_accel_buf: Deque[np.ndarray] = deque(maxlen=self.INIT_SAMPLES)
        self._init_mag_buf: Deque[np.ndarray] = deque(maxlen=self.INIT_SAMPLES)
        self._zupt_count = 0
        self._vision_enabled = False
        self._rth_active = False
        self._last_health_report = HealthReport(False, 0.0, 0.0, 0.0, 1.0, "")
        self._last_pl = ProtectionLevel()
        self._last_cmd = np.zeros(4, dtype=np.float64)
        self._prev_vel = np.zeros(3, dtype=np.float64)
        self._last_t: Optional[float] = None
        self._step_count = 0

        self.counts: Dict[str, int] = {"imu": 0, "baro": 0, "mag": 0, "gps": 0, "flow": 0}

    @property
    def primary_eskf(self) -> ESKF:
        return self.mht.primary

    def load_checkpoints(self, ckpt_dir: Path | str | None = None) -> bool:
        """Load trained MBL and RL model checkpoints if available."""
        root = Path(ckpt_dir or self.learning_cfg.checkpoint_dir)
        loaded = False
        if (root / "mbl_dynamics.pt").is_file():
            self.mbl_dynamics.load(root / "mbl_dynamics.pt")
            loaded = True
        if (root / "mbl_health.pt").is_file():
            self.mbl_health.load(root / "mbl_health.pt")
            loaded = True
        if (root / "rl_filter_tuner.pt").is_file():
            self.rl_filter_tuner.load(root / "rl_filter_tuner.pt")
            loaded = True
        if (root / "rl_guidance.pt").is_file():
            self.rl_guidance.load(root / "rl_guidance.pt")
            loaded = True
        return loaded

    def _try_initialize(self) -> bool:
        if len(self._init_accel_buf) < self.INIT_SAMPLES or len(self._init_mag_buf) < 10:
            return False
        ok = self.mht.initialize_from_sensors(
            np.asarray(self._init_accel_buf, dtype=np.float64),
            np.asarray(self._init_mag_buf, dtype=np.float64),
        )
        return ok

    def process_sensor_packet(
        self,
        pkt: SensorPacket,
        goal_ned: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Process one unified multi-sensor packet top-to-bottom."""
        t_now = float(pkt.t_s)
        dt = self.dt if self._last_t is None else max(0.001, min(0.5, t_now - self._last_t))
        self._last_t = t_now

        if pkt.accel_channels is not None and pkt.gyro_channels is not None:
            a_arr = np.asarray(pkt.accel_channels, dtype=np.float64)
            g_arr = np.asarray(pkt.gyro_channels, dtype=np.float64)
            if a_arr.ndim == 1:
                a_arr = a_arr[np.newaxis, :]
                g_arr = g_arr[np.newaxis, :]
            for ch_idx in range(min(a_arr.shape[0], self.vehicle.imu_channels)):
                self.imu_fusion.update_imu(ch_idx, a_arr[ch_idx], g_arr[ch_idx], t_now)
            self.fault_mgr.report_sensor_update("imu", t_now, rejected=False)

            if not self.primary_eskf._initialized:
                self._init_accel_buf.append(a_arr[0].copy())
                if pkt.mag_raw is not None:
                    self._init_mag_buf.append(np.asarray(pkt.mag_raw, dtype=np.float64).copy())
                self._try_initialize()
                return {"initialized": False, "t_s": t_now}

            fused_a, fused_g, _ = self.imu_fusion.get_fused(t_now)

            # Adaptive Q/R from RL Filter Tuner + MBL residual dynamics
            if self.enable_learning and self._step_count % 5 == 0:
                diag = self.primary_eskf.get_diagnostic_features()
                obs_f = RLFilterTunerAgent.build_observation(
                    diag=diag,
                    accel_var=self.imu_fusion.channels[0].accel_var,
                    gyro_bias_norm=float(np.linalg.norm(self.primary_eskf.x[13:16])),
                    mbl_residual_norm=self.mbl_dynamics.rls.last_residual_norm,
                )
                act_f, _, _ = self.rl_filter_tuner.select_action(obs_f, deterministic=True)
                scales = RLFilterTunerAgent.action_to_scales(act_f)
                self.mht.set_adaptive_scales(**scales)

            self.mht.scale_process_noise(self.imu_fusion.vibration_level)
            res_accel = np.zeros(3, dtype=np.float64)
            if self.enable_learning:
                res_accel = self.mbl_dynamics.predict_residual_accel_ned(
                    self.primary_eskf.x[3:6],
                    self.primary_eskf.x[6:10],
                    fused_a - self.primary_eskf.x[10:13],
                    fused_g - self.primary_eskf.x[13:16],
                    self.primary_eskf.x[19:21],
                    blend_nn=0.4,
                )

            x_prev = self.primary_eskf.x.copy()
            u_prev = self.primary_eskf.U.copy()
            vel_before = self.primary_eskf.x[3:6].copy()
            quat_before = self.primary_eskf.x[6:10].copy()

            self.mht.predict(fused_a, fused_g, dt, residual_accel_ned=res_accel)
            self.dr.update(fused_a, fused_g, dt)
            self.oosm.append(t_now, x_prev, u_prev, fused_a, fused_g, dt)
            self.counts["imu"] += 1

            # Zero-Velocity Update detection (stationary gravity check + low lateral/angular motion)
            acc_mag = float(np.linalg.norm(fused_a))
            horiz_acc = float(np.linalg.norm(fused_a[0:2]))
            gyr_mag = float(np.linalg.norm(fused_g))
            is_stationary = (
                abs(acc_mag - GRAVITY_NED[2]) < 0.25
                and horiz_acc < 0.30
                and gyr_mag < 0.02
            )
            if is_stationary:
                self._zupt_count += 1
                if self._zupt_count > 20:
                    self.mht.update_zupt()
            else:
                self._zupt_count = 0

            # Online MBL adaptation update
            if self.enable_learning:
                vel_after = self.primary_eskf.x[3:6].copy()
                r_est = quat_to_dcm(quat_before)
                nom_dv = (r_est @ (fused_a - self.primary_eskf.x[10:13]) + GRAVITY_NED) * dt
                obs_res = ((vel_after - vel_before) - nom_dv) / max(dt, 1e-4)
                self.mbl_dynamics.record_transition(
                    vel_ned=vel_before,
                    quat=quat_before,
                    accel_body=fused_a - self.primary_eskf.x[10:13],
                    gyro_body=fused_g - self.primary_eskf.x[13:16],
                    wind_ne=self.primary_eskf.x[19:21],
                    target_residual_accel=obs_res,
                    pos_curr=x_prev[0:3],
                    pos_next=self.primary_eskf.x[0:3].copy(),
                    vel_next=vel_after,
                    cmd_vel=self._last_cmd,
                    dt=dt,
                )

        if not self.primary_eskf._initialized:
            return {"initialized": False, "t_s": t_now}

        # Aiding updates
        if pkt.baro_alt_m is not None:
            baro_ned = self.baro_sensor.process(pkt.baro_alt_m)
            if baro_ned is not None:
                ok = self.mht.update_baro(baro_ned)
                self.fault_mgr.report_sensor_update("baro", t_now, rejected=not ok)
                self.counts["baro"] += 1

        if pkt.mag_raw is not None:
            att = self.primary_eskf.state["euler"]
            mag_res = self.mag_sensor.process(pkt.mag_raw, float(att[0]), float(att[1]))
            if mag_res is not None:
                yaw_rad, mag_norm, _ = mag_res
                ok = self.mht.update_mag(yaw_rad, mag_norm=mag_norm, t_now=t_now)
                self.fault_mgr.report_sensor_update("mag", t_now, rejected=not ok)
                self.counts["mag"] += 1

        if pkt.gps_lat_deg is not None and pkt.gps_lon_deg is not None and pkt.gps_alt_m is not None:
            if self.gnss_sensor.validate_fix(pkt.gps_fix, pkt.gps_sats, pkt.gps_hdop):
                ok = self.mht.update_gps(
                    pkt.gps_lat_deg,
                    pkt.gps_lon_deg,
                    pkt.gps_alt_m,
                    hdop=pkt.gps_hdop,
                    t_now=t_now,
                )
                self.fault_mgr.report_sensor_update("gps", t_now, rejected=not ok)
                self.counts["gps"] += 1

        if pkt.flow_vx is not None and pkt.flow_vy is not None and pkt.range_m is not None:
            flow_out = self.flow_sensor.process_velocity(
                pkt.flow_vx, pkt.flow_vy, pkt.range_m, pkt.flow_quality
            )
            if flow_out is not None:
                vx_f, vy_f, rng_f = flow_out
                ok = self.mht.update_optical_flow(vx_f, vy_f, rng_f, pkt.flow_quality)
                self.fault_mgr.report_sensor_update("flow", t_now, rejected=not ok)
                self.counts["flow"] += 1

        # MBL Health + RAIM + Safety + RL Guidance
        state = self.primary_eskf.state
        pos = state["pos"]
        vel = state["vel"]
        euler = state["euler"]

        if self.enable_learning:
            diag = self.primary_eskf.get_diagnostic_features()
            self._last_health_report = self.mbl_health.evaluate(
                accel_var=self.imu_fusion.channels[0].accel_var,
                vib_level=self.imu_fusion.vibration_level,
                gyro_bias_norm=float(np.linalg.norm(state["gyro_bias"])),
                mbl_residual_norm=self.mbl_dynamics.rls.last_residual_norm,
                pos_cov_trace=diag["pos_cov_trace"],
                vel_cov_trace=diag["vel_cov_trace"],
                baro_nis_ema=diag["baro_nis_ema"],
                gps_nis_ema=diag["gps_nis_ema"],
            )

        self.raim.auto_detect_phase(
            alt_agl=max(-float(pos[2]), 0.0),
            vel_horiz=math.hypot(float(vel[0]), float(vel[1])),
            vel_vert=-float(vel[2]),
        )
        self._last_pl = self.raim.compute_protection_level(self.primary_eskf.P)
        safety_action = self.safety.check(pos, vel, euler)

        ekf_ok = self.primary_eskf.health != EKFHealth.FAULT
        mbl_trig = self._last_health_report.trigger_source if self._last_health_report.anomaly_detected else ""
        mode = self.fault_mgr.update(
            t_now=t_now,
            ekf_healthy=ekf_ok,
            safety_ok=self.safety.is_injection_safe,
            mbl_fault_source=mbl_trig,
        )

        if mode == FlightMode.PREDICTIVE_FAIL:
            self._rth_active = True

        target = goal_ned if goal_ned is not None else np.array([0.0, 0.0, min(float(pos[2]), -self.safety_cfg.rth_min_alt_agl)])
        if self._rth_active:
            target = np.array([0.0, 0.0, min(float(pos[2]), -self.safety_cfg.rth_min_alt_agl)], dtype=np.float64)

        pos_std = math.sqrt(max(float(np.trace(self.primary_eskf.P[0:3, 0:3])), 0.0))
        cmd, _, _, _, _ = self.rl_guidance.select_command(
            pos_ned=pos,
            goal_ned=target,
            vel_ned=vel,
            euler=euler,
            wind_ne=state["wind"],
            pos_std_m=pos_std,
            deterministic=True,
        )
        self._last_cmd = cmd.copy()
        self._vision_enabled = (
            self.primary_eskf.health == EKFHealth.HEALTHY and self.safety.is_injection_safe
        )

        p_trace = float(np.trace(self.primary_eskf.P))
        self.recorder.write(
            t_s=t_now,
            state=state,
            p_trace=p_trace,
            health_name=self.primary_eskf.health.name,
            flight_mode=mode.name,
            mbl_score=self._last_health_report.anomaly_score,
        )
        self._step_count += 1
        return {
            "initialized": True,
            "t_s": t_now,
            "pos": pos,
            "vel": vel,
            "euler": euler,
            "cmd": cmd,
            "health": self.primary_eskf.health,
            "flight_mode": mode,
            "safety_action": safety_action,
            "protection_level": self._last_pl,
            "mbl_report": self._last_health_report,
            "vision_enabled": self._vision_enabled,
        }

    def dispatch_mavlink_message(self, mtype: str, msg: Any, t_now: float) -> Optional[Dict[str, Any]]:
        """Decode one live/mock MAVLink message and route it into the navigation pipeline."""
        if mtype == "RAW_IMU":
            accel, gyro = self.bridge.parse_raw_imu(msg)
            self.dt = self.time_sync.compute_dt(msg)
            return self.process_sensor_packet(
                SensorPacket(t_s=t_now, accel_channels=accel, gyro_channels=gyro)
            )
        if mtype == "SCALED_IMU2":
            accel2, gyro2 = self.bridge.parse_scaled_imu(msg)
            self.imu_fusion.update_imu(1, accel2, gyro2, t_now)
            return None
        if mtype in ("SCALED_PRESSURE", "SCALED_PRESSURE2"):
            alt_m = self.bridge.parse_baro(msg)
            return self.process_sensor_packet(SensorPacket(t_s=t_now, baro_alt_m=alt_m))
        if mtype == "SCALED_IMU3" and hasattr(msg, "xmag"):
            mag_raw = self.bridge.parse_mag_raw(msg)
            if not self.primary_eskf._initialized:
                self._init_mag_buf.append(mag_raw.copy())
                return None
            return self.process_sensor_packet(SensorPacket(t_s=t_now, mag_raw=mag_raw))
        if mtype == "GPS_RAW_INT" and getattr(msg, "fix_type", 0) >= 3 and self.primary_eskf._initialized:
            lat = msg.lat / 1e7
            lon = msg.lon / 1e7
            alt = msg.alt / 1000.0
            hdop = getattr(msg, "eph", 100) / 100.0
            sats = getattr(msg, "satellites_visible", 10)
            msg_us = getattr(msg, "time_usec", 0)
            latency_s = 0.15 if msg_us == 0 else max(0.0, min(0.5, t_now - (msg_us / 1e6)))
            t_meas = t_now - latency_s
            self.oosm.apply_delayed_update(
                self.mht,
                t_meas,
                lambda: self.mht.update_gps(lat, lon, alt, hdop=hdop, t_now=t_meas),
            )
            self.fault_mgr.report_sensor_update("gps", t_now, rejected=False)
            self.counts["gps"] += 1
            return {"gps_sats": sats}
        if mtype == "OPTICAL_FLOW_RAD" and self.primary_eskf._initialized:
            dt_flow = getattr(msg, "integration_time_us", 0) / 1e6
            dist = getattr(msg, "distance", 0.0)
            if dt_flow > 0.0 and dist > 0.05:
                vx = (msg.integrated_x / dt_flow) * dist
                vy = (msg.integrated_y / dt_flow) * dist
                return self.process_sensor_packet(
                    SensorPacket(
                        t_s=t_now,
                        flow_vx=vx,
                        flow_vy=vy,
                        range_m=dist,
                        flow_quality=int(getattr(msg, "quality", 0)),
                    )
                )
        return None

    def close(self) -> None:
        """Flush telemetry and close MAVLink transport."""
        self.recorder.close()
        self.bridge.close()

    def run_live(self, max_seconds: Optional[float] = None) -> None:
        """Connect over MAVLink and run live real-time estimation loop."""
        self.bridge.connect()
        self.bridge.wait_heartbeat()
        self.bridge.request_data_streams(self.update_hz)
        t_start = time.monotonic()
        try:
            while True:
                t_loop0 = time.monotonic()
                if max_seconds is not None and (t_loop0 - t_start) >= max_seconds:
                    break
                msg = self.bridge.recv_match(blocking=True, timeout=0.05)
                if msg is None:
                    continue
                self.dispatch_mavlink_message(msg.get_type(), msg, time.monotonic())
                if self._vision_enabled:
                    self.bridge.send_vision_position(
                        self.primary_eskf.x[0:3], self.primary_eskf.x[6:10]
                    )
                self.loop_monitor.record((time.monotonic() - t_loop0) * 1000.0)
        finally:
            self.close()
