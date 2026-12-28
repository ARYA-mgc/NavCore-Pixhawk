# NavCore-Pixhawk: Universal UAV Navigation with 21-State ESKF, MBL, and RL

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/ML-PyTorch%20MBL%20%2B%20PPO-red)](https://pytorch.org)
[![MAVLink](https://img.shields.io/badge/Protocol-MAVLink%202.0-green)](https://mavlink.io)
[![MATLAB](https://img.shields.io/badge/MATLAB-UAV%20%2B%20RL%20%2B%20Opt-orange)](https://www.mathworks.com)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Universal, drone-agnostic Inertial Navigation System combining a **21-state Square-Root Error-State Quaternion Kalman Filter (ESKF)** with **Model-Based Learning (MBL)**, **Reinforcement Learning (PPO + Dyna-MBL)**, **simple universal sensor abstractions**, **deterministic RAIM/FMEA safety**, full **top-to-bottom Python SITL**, and a comprehensive **MATLAB multi-toolbox testing and tuning suite**.

---

## Architecture Overview

NavCore-Pixhawk separates mathematical state estimation, model-based physics learning, reinforcement-learned adaptation/guidance, and deterministic aviation-style safety:

1. **Estimation Core (`src/navcore/estimation/`)**
   - **21-state Square-Root Quaternion ESKF (`eskf.py`)**: `[pos(3), vel(3), quat(4), accel_bias(3), gyro_bias(3), baro_bias(1), clk_bias(1), clk_drift(1), wind_ne(2)]` with 20-DOF error state, RK4 inertial propagation, QR-factored Cholesky covariance `U`, Joseph-form updates, and Iterated EKF (`update_external_iterated`) for nonlinear observations.
   - **MHT + OOSM (`mht.py`)**: Deferred-decision Multi-Hypothesis Tracker (primary + shadow ESKF) and timestamp-indexed Out-of-Sequence Measurement rewind/replay buffer.
   - **Dead Reckoning (`dead_reckon.py`)**: Pure inertial fallback baseline.

2. **Simple Universal Sensors (`src/navcore/sensors/`)**
   - **Multi-IMU + Mag Calibration (`imu.py`)**: Supports 1 to N IMUs via median outlier voting, inverse-variance weighting, normalized vibration level, and online RLS ellipsoid magnetometer calibration.
   - **Unified Aiding (`aiding.py`)**: Clean, airframe-agnostic `BarometerSensor`, `MagnetometerSensor`, `GNSSSensor`, and optional `FlowRangeSensor` driven by `VehicleProfile` presets (`quadcopter`, `hexacopter`, `octocopter`, `fixed_wing_vtol`).

3. **Model-Based Learning & Reinforcement Learning (`src/navcore/learning/`)**
   - **MBL Dynamics Learner (`mbl_dynamics.py`)**: Combines nominal 6-DOF kinematics and drag physics with an online Recursive Least Squares (`OnlineAerodynamicRLS`) residual compensator and PyTorch `ResidualDynamicsNet` / `ForwardPlantNet` for multi-step Dyna rollouts.
   - **MBL Health Monitor (`mbl_health.py`)**: Replaces legacy `IsolationForest` with physics-residual **CUSUM** sequential change-point detection and a PyTorch `ResidualAutoencoder` scoring estimator health and suggesting process-noise scaling.
   - **RL Policies (`rl_agents.py`)**:
     - `RLFilterTunerAgent` (PPO Actor-Critic): Adapts ESKF `Q` and `R` covariance multipliers online from filter diagnostics, vibration, and MBL residuals.
     - `RLGuidanceAgent` (PPO Actor-Critic + stabilizing PD baseline): Outputs bounded `[vx, vy, vz, yaw_rate]` velocity commands respecting drone airframe limits and estimator uncertainty.
   - **Universal 6-DOF SITL & Trainer (`sitl_env.py`, `trainer.py`)**: Closed-loop 6-DOF simulation with wind gusts, sensor biases, GPS outages, magnetic interference, vibration bursts, and Dyna-MBL + PPO training.

4. **Safety & Interfaces (`src/navcore/safety/`, `src/navcore/interfaces/`)**
   - **RAIM (`raim.py`)**: Computes Horizontal/Vertical Protection Levels (`HPL`, `VPL`) against phase-aware Alert Limits and multi-sensor FDE.
   - **Fault Manager & Safety Monitor (`fault_manager.py`, `safety_monitor.py`)**: FMEA state machine (`NOMINAL`, `PREDICTIVE_FAIL`, `DEGRADED`, `FAILSAFE`, `EMERGENCY`) enforcing the MBL-vs-RAIM policy, kinematic envelope checks, and geofencing.
   - **MAVLink & Telemetry (`mavlink_bridge.py`, `telemetry.py`)**: MAVLink 2.0 Pixhawk/ArduPilot bridge, CSV/JSONL logging, loop jitter monitor, and APE/RPE/NEES evaluator.

---

## Verified Outputs & Benchmark Results

### 1. Top-to-Bottom Python SITL (`scripts/run_sitl.py`)

Executed end-to-end on the `hexacopter` profile (`figure8` 25s mission with GPS blackout `8.75s-16.25s`, magnetometer interference `5.0s-7.0s`, and vibration burst `18.0s-20.5s`, from `results/sitl_summary.json`):

| Metric | Value |
|---|---|
| Training Episodes (Dyna-MBL + PPO) | `6` |
| Training Mean ESKF RMSE | `0.633 m` (vs Dead Reckon `8.725 m`) |
| SITL Evaluation ESKF + MBL + RL RMSE | `0.599 m` |
| SITL Evaluation Dead-Reckoning RMSE | `13.173 m` |
| Drift Reduction Over Dead Reckoning | `95.45%` |
| Max 3D Error (with GPS outage + faults) | `1.175 m` |
| Relative Pose Error (RPE RMSE) | `0.109 m` |
| `NavCoreSystem` Packet Pipeline | Initialized (`300` IMU packets verified) |

![Python Closed-Loop SITL Report](results/sitl_navigation_report.png)

### 2. Multi-Drone & Multi-Rate SITL Benchmark (`scripts/benchmark_sitl.py`)

20s closed-loop benchmark across airframes at 50 Hz and 100 Hz with a 6s GPS blackout:

| Vehicle Profile | Rate (Hz) | ESKF + MBL + RL RMSE (m) | Dead Reckon RMSE (m) | Improvement | Effective Speed (Hz) |
|---|---:|---:|---:|---:|---:|
| `quadcopter` | 50 | `0.449` | `8.866` | `94.94%` | `110.6` |
| `quadcopter` | 100 | `0.482` | `8.055` | `94.02%` | `132.8` |
| `hexacopter` | 50 | `0.626` | `9.599` | `93.48%` | `118.5` |
| `hexacopter` | 100 | `0.863` | `9.971` | `91.34%` | `126.3` |
| `fixed_wing_vtol` | 50 | `13.937` | `16.407` | `15.05%` | `119.4` |
| `fixed_wing_vtol` | 100 | `4.794` | `12.312` | `61.06%` | `120.2` |

### 3. MATLAB R2026a Multi-Toolbox Testing, Tuning, and Prebuilt `UAV Scenario Designer` App Outputs

Executed via `matlab/runAllVerification.m` and `matlab/src/runUavScenarioDesignerApp.m` across **UAV Toolbox (`UAV Scenario Designer`)**, **Navigation & Sensor Fusion Toolboxes**, **Optimization Toolbox**, **System Identification Toolbox**, **Control System Toolbox**, **Reinforcement Learning Toolbox**, and **Simulink SDI**:

| Check / Toolbox Pipeline | Observed Output |
|---|---|
| `TestNavCoreSuite.m` (`matlab.unittest`) | `8 / 8` tests passed (`0` failed, includes `testUavScenarioDesignerAppSessionAndSim`) |
| `allanvar` + `fmincon` Tuning (`tuneNavCoreParameters.m`) | Base RMSE `5.529 m` -> Tuned RMSE `5.147 m` (exported to `config/noise_params_tuned.yaml`) |
| System Identification (`iddata` + `ssest`) | Plant fit `98.6%` (`98.56%`) |
| Control System (`pidtune` + `stepinfo`) | Settling Time `0.73 s`, Overshoot `7.9%` |
| MATLAB RL PPO (`rlFunctionEnv` + `rlPPOAgent`) | Trained `6` episodes (`DR` `10.914 m`, `insfilterErrorState` `19.227 m`, Base `ESKF21` `4.682 m`, `MBL+RL` `5.270 m`) |
| **UAV Scenario Designer App (`runUavScenarioDesignerApp.m`)** | `1001` records over `20.00 s` at `50 Hz`, `1` platform (`NavCoreUAV`), `2` sensors (`GPS`, `INS`), `5` scene objects (`1` launchpad polygon + `4` obstacles), `75` GPS fixes (`8-13s` outage), `1001` INS updates; **`ESKF21 + MBL + RL` RMSE `1.900 m`** vs Base `ESKF21` `2.699 m` vs Dead Reckon `10.092 m` (**`81.18%` drift reduction**) |
| Code Analyzer (`checkcode`) | `0` issues across all MATLAB source, tuning, app-launcher, and test files |

![UAV Scenario Designer App Simulation Output](results/uav_scenario_designer_output.png)

![UAV Scenario Designer 3D Model](results/uav_scenario_3d.png)

![MATLAB fmincon Optimization Tuning Report](results/matlab_tuning_report.png)

![MATLAB RL PPO vs Baseline ESKF vs insfilterErrorState](results/matlab_rl_sitl_comparison.png)

---

## Repository Structure

```text
NavCore-Pixhawk-main/
├── config/
│   ├── noise_params.yaml           # Sensor white noise & bias instability specs
│   ├── noise_params_tuned.yaml     # Auto-tuned parameters exported by MATLAB fmincon
│   └── vehicle_profiles.yaml       # Universal presets: quadcopter, hexacopter, octocopter, fixed_wing_vtol
├── src/navcore/
│   ├── config.py                   # Strict YAML validation & profile loaders
│   ├── math_utils.py               # Quaternions, WGS-84/NED, Umeyama, APE/RPE, NEES, Allan variance
│   ├── sensors/                    # Simple multi-drone IMU + aiding sensor modules
│   ├── estimation/                 # 21-state SR-ESKF, MHT+OOSM, DeadReckon
│   ├── learning/                   # MBL dynamics, MBL health, PPO RL agents, 6-DOF SITL, Dyna-PPO trainer
│   ├── safety/                     # RAIM protection levels, FaultManager, SafetyMonitor
│   ├── interfaces/                 # MAVLink 2.0 bridge, telemetry recorder, trajectory evaluator
│   ├── system.py                   # Unified top-to-bottom coordinator
│   └── main.py                     # CLI entry point (sitl | train | mavlink)
├── scripts/
│   ├── run_sitl.py                 # End-to-end top-to-bottom SITL + training + report + plots
│   ├── train_mbl_rl.py             # Train MBL + RL checkpoints for any drone profile
│   └── benchmark_sitl.py           # Multi-rate (50 Hz / 100 Hz) & multi-drone benchmark
├── matlab/
│   ├── src/                        # MATLAB 21-state ESKF, MBL RLS, RL tuner, UAV Scenario Designer app runner
│   ├── tuning/                     # Optimization Toolbox (fmincon + allanvar) & RL Toolbox + SysID tuning
│   ├── tests/TestNavCoreSuite.m    # Official matlab.unittest.TestCase suite
│   ├── openUavScenarioDesigner.m   # Auto-loads navcore_uav_session.mat into UAV Scenario Designer and simulates
│   ├── navcore_uav_session.mat     # Pre-built UAV Scenario Designer session (NavCoreUAV, GPS, INS, arena)
│   ├── openRLDesigner.m            # Loads navcoreEnv & navcoreAgent and opens RL Designer
│   ├── launchPrebuiltApps.m        # Prebuilt app launcher (rl | uav | pid | signal | sdi)
│   └── runAllVerification.m        # Runs all MATLAB tests, optimization tuning, and RL verification
├── cpp_port/                       # C++17 + Eigen3 ESKF port
├── models/                         # Saved PyTorch MBL and PPO RL checkpoints
├── results/                        # Generated verification plots and JSON summary
└── tests/                          # Pytest suite (29 tests: unit, Jacobian, NEES/NIS, MBL, RL, SITL, MAVLink E2E)
```

---

## Quick Start (Python)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Top-to-Bottom Software-in-the-Loop (SITL)

```bash
python scripts/run_sitl.py --vehicle hexacopter --mission figure8 --duration 25 --episodes 6
```

### 3. Train or Benchmark Across Drone Profiles

```bash
python scripts/train_mbl_rl.py --vehicle quadcopter --episodes 10
python scripts/benchmark_sitl.py --duration 20
```

### 4. Run Live via MAVLink (Pixhawk Cube Orange or ArduPilot SITL)

```bash
python -m navcore.main --mode mavlink --vehicle hexacopter --connection /dev/ttyAMA0 --baud 921600 --hz 100
```

### 5. Run Verification Checks

```bash
pytest -v tests
ruff check src tests scripts
mypy src
```

---

## MATLAB Multi-Toolbox Testing, Tuning, and Prebuilt Apps

Run all MATLAB unit tests, `fmincon` parameter tuning, and RL PPO verification:

```matlab
run("matlab/runAllVerification.m")
```

Open **UAV Scenario Designer** pre-loaded and simulating `navcore_uav_session.mat` directly in the app (or click **Open Session -> `matlab/navcore_uav_session.mat`** inside an open UAV Scenario Designer window):

```matlab
run("matlab/openUavScenarioDesigner.m")
```

Open **Reinforcement Learning Designer** pre-loaded with `navcoreEnv` (`rlFunctionEnv`) and `navcoreAgent` (`rlPPOAgent`) in your workspace (then click **Import -> Import Environment / Import Agent**):

```matlab
run("matlab/openRLDesigner.m")
```

Or open any specific prebuilt MATLAB app (`"rl"`, `"uav"`, `"pid"`, `"signal"`, `"sdi"`):

```matlab
launchPrebuiltApps(App="pid", OpenApps=true)
```

---

## Hardware Flight Documentation

- **Flight Test Video**: [`doc/flight.mp4`](doc/flight.mp4)
- **Mission Planner Flight Plan**: [`doc/mission-planner.png`](doc/mission-planner.png)
- **Onboard Magnetometer Calibration**: [`doc/compass_calib.png`](doc/compass_calib.png)

---

## Author

**ARYA MGC**  
License: Apache-2.0 ([LICENSE](LICENSE))
