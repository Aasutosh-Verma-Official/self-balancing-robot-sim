# Self-Balancing Inverted Pendulum Robot: LQR vs. MPC & Kalman IMU Fusion

A deterministic 240 Hz PyBullet robotics control and state-estimation benchmark built in Python from scratch. This repository models a two-wheeled self-balancing robot with realistic motor torque saturation ($\pm 2.40\text{ N}\cdot\text{m}$) and a noisy, biased MPU6050-style IMU, then benchmarks **Constrained QP Model Predictive Control (MPC)**, **Infinite-Horizon Discrete LQR**, and **Cascaded PID** across initial tilt recovery, smooth waypoint tracking, and calibrated external push impulses.

---

## Why This Project Exists

A two-wheeled inverted pendulum is one of the clearest real-world tests of **underactuated nonlinear control** and **embedded sensor fusion**. Two engineering problems make it much harder than a simple simulation with clean ground-truth feedback:

1. **IMU noise and bias corruption:** A raw gyroscope drifts rapidly because of constant and random-walk bias, while a raw accelerometer suffers severe tilt spikes whenever the robot accelerates or absorbs an external push.
2. **Coupled non-minimum-phase dynamics under actuator limits:** Because one net wheel torque controls both forward position and chassis pitch, motor saturation during a hard disturbance can tip the robot over if the controller does not coordinate pitch and position simultaneously.

This suite derives the exact Euler-Lagrange dynamics, verifies controllability and observability analytically, fuses noisy IMU data with a 2-state Kalman Filter, and benchmarks all three controllers head-to-head on the exact same 240 Hz PyBullet physics scenario (`seed=42`).

---

## Key Features

- **Procedural 3D Two-Wheeled Robot URDF:** Physically matched chassis mass ($3.20\text{ kg}$), elevated center of mass ($l = 0.22\text{ m}$), dual spoked wheels ($r = 0.085\text{ m}$) with visible rotation markers, battery deck, top IMU housing, and a gridded 3D studio floor arena.
- **Explicit Analytical Dynamics & Linear Systems Check:** Nonlinear 2-DOF Euler-Lagrange equations, exact continuous $(A, B, C, D)$ linearization around the upright equilibrium, zero-order-hold matrix-exponential discretization, open-loop unstable pole ($+7.706\text{ rad/s}$), **4/4 controllability**, and **4/4 observability** (both full-state and minimal $[p, \theta]$ sensing).
- **4-Way MPU6050 IMU Sensor Fusion Benchmark:** Compares a **2-State Kalman Filter** ($[\theta, b_g]$ with Joseph-form covariance updates and gravity-norm acceleration gating), **Complementary Filter**, **Raw Gyro Integration**, and **Raw Accelerometer Tilt** on the identical sensor stream.
- **3-Way Control Benchmark Under Motor Saturation ($\pm 2.40\text{ N}\cdot\text{m}$):**
  - **Constrained QP MPC + Kalman IMU** (120 Hz, $N = 32$ horizon, DARE terminal cost, reference preview, explicit torque box constraints solved via warm-started Cholesky ADMM)
  - **Discrete LQR (DARE) + Kalman IMU** (240 Hz infinite-horizon optimal state feedback in microseconds)
  - **Cascaded PID + Complementary Filter** (240 Hz classic outer-position / inner-pitch embedded baseline)
- **Synchronized 720p Demo Video & 300 DPI Analysis Plots:** Side-by-side 3-panel PyBullet visualization with live pitch, position, torque saturation, and push-impulse HUD gauges.

---

## Verified Benchmark Results (240 Hz PyBullet, `seed=42`)

### 1. Linearized 4-State System Properties ($x = [p, \dot{p}, \theta, \dot{\theta}]^T$)

| Property | Verified Value | Engineering Meaning |
| --- | --- | --- |
| Open-Loop Poles | $-10.764,\; -0.943,\; 0.000,\; +7.706\text{ rad/s}$ | Real right-half-plane pole confirms open-loop instability |
| Controllability Rank | **4/4** | Single net wheel torque controls both pitch and position |
| Observability Rank | **4/4** (Full) & **4/4** ($[p, \theta]$) | Full state is observable from wheel encoder + IMU pitch |
| LQR Closed-Loop Max $|\lambda_i|$ | **0.995027** ($< 1.0$) | Discrete-time closed-loop system is asymptotically stable |

### 2. MPU6050 IMU Sensor Fusion Benchmark (15.0 s, True Initial Gyro Bias $+2.58^\circ/\text{s}$)

| Estimator | Pitch RMSE | Max Pitch Error | Final Pitch Error | Gyro Bias Convergence |
| --- | ---: | ---: | ---: | --- |
| **2-State Kalman Filter** | **1.48°** | **3.14°** | **0.36°** | **0.185°/s** final 3 s RMSE (**0.089°/s** final error) |
| Complementary Filter ($\alpha = 0.992$) | 2.75° | 9.33° | 1.49° | Does not estimate gyro bias |
| Raw Accelerometer Tilt | 14.14° | 84.26° | 2.36° | Corrupted by linear & push acceleration |
| Raw Gyro Integration | 21.66° | 37.68° | 37.68° | Unbounded linear bias drift |

- The **2-State Kalman Filter** cuts pitch RMSE by **46.2%** vs. the Complementary Filter, **89.5%** vs. Raw Accelerometer, and **93.2%** vs. Raw Gyro Integration while identifying the unknown $+2.58^\circ/\text{s}$ gyro bias online from a $0.00^\circ/\text{s}$ initial guess.

![IMU Sensor Fusion Comparison](outputs/imu_sensor_fusion_comparison.png)

### 3. Multi-Phase Control & Push-Recovery Benchmark ($\tau_{\max} = 2.40\text{ N}\cdot\text{m}$)

Scenario phases: (1) $11^\circ$ initial tilt recovery at $x = 0\text{ m}$; (2) smooth minimum-jerk waypoint ramp to $x = 1.50\text{ m}$; (3) **Push 1** ($+16\text{ N}$ for $0.14\text{ s}$, $2.24\text{ N}\cdot\text{s}$) and **Push 2** ($-32\text{ N}$ for $0.15\text{ s}$, $-4.80\text{ N}\cdot\text{s}$); (4) precision station-keeping hold.

| Controller | Survived (Falls) | Pitch RMSE | Position RMSE | Phase 4 Hold Pos RMSE | Push 1 Peak / Settle | Push 2 Peak / Settle | RMS Torque | Mean / p95 Solve Time |
| --- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| **Constrained QP MPC + Kalman** | **Yes (0)** | **5.62°** | **22.38 cm** | **4.98 cm** | 6.09° / 1.62 s | 17.01° / **1.75 s** | **0.418 N·m** | 0.976 / 1.031 ms |
| **Discrete LQR (DARE) + Kalman** | **Yes (0)** | 5.71° | 25.68 cm | 6.72 cm | **5.06° / 1.56 s** | **16.32°** / 1.80 s | 0.438 N·m | **0.0051 / 0.0058 ms** |
| Cascaded PID + Comp. Filter | No (1 @ 10.72 s) | 45.84° | 34.72 cm | 55.10 cm | 10.77° / 1.81 s | Fell ($>45^\circ$) | 0.527 N·m | 0.0128 / 0.0138 ms |

**Key Engineering Takeaway:**
- **QP MPC + Kalman** achieved the lowest full-run position RMSE (**12.9%** tighter than LQR and **35.5%** tighter than PID), the tightest final station-keeping hold (**4.98 cm** vs. **6.72 cm** for LQR), the fastest Push 2 settling time (**1.75 s**), and the lowest RMS motor torque (**0.418 N·m**), solving inside $1.03\text{ ms}$ (p95) well below the $8.33\text{ ms}$ 120 Hz real-time budget.
- **Discrete LQR + Kalman** survived every disturbance with **0 falls** and ran in **$5.1\,\mu\text{s}$** (~190× faster than MPC), demonstrating why LQR remains the workhorse on low-cost microcontrollers when reference preview and explicit constraint shaping are not required.
- **Cascaded PID + Complementary Filter** balanced the $11^\circ$ initial tilt, tracked the $1.50\text{ m}$ ramp, and recovered from Push 1 ($+16\text{ N}$), but tipped over at $t = 10.725\text{ s}$ on Push 2 ($-32\text{ N}$) once actuator saturation and uncompensated gyro bias overwhelmed its decoupled inner/outer loops.

![Controller Push-Recovery Comparison](outputs/controller_push_recovery_comparison.png)

![Control Benchmark Summary](outputs/control_benchmark_summary.png)

---

## Demo Video

The synchronized 1280×720 3-panel demo video is saved at [`outputs/self_balancing_robot_demo.mp4`](outputs/self_balancing_robot_demo.mp4) (15.0 s, 24 fps, H.264 Main Level 3.1, ~1.22 MB):
- **Left (Emerald):** Constrained QP MPC + 2-State Kalman IMU
- **Center (Blue):** Infinite-Horizon Discrete LQR + 2-State Kalman IMU
- **Right (Amber):** Cascaded PID + Complementary Filter

Each panel displays live pitch angle, wheel position vs. reference, motor torque saturation bars, and 3D red push-impulse markers synchronized with the physics engine.

---

## Quick Start

### 1. Create Environment & Install Dependencies

**Linux / macOS (bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Run the Deterministic Benchmark, Plots, Demo Video & Tests

```bash
python scripts/run_benchmark.py
python scripts/generate_plots.py
python scripts/render_demo_video.py
pytest -v
```

---

## Project Structure

```text
self-balancing-robot-suite/
├── LICENSE
├── README.md
├── pyproject.toml
├── docs/
│   └── control_architecture.md
├── outputs/
│   ├── benchmark_metrics.json
│   ├── imu_sensor_fusion_comparison.png
│   ├── controller_push_recovery_comparison.png
│   ├── control_benchmark_summary.png
│   └── self_balancing_robot_demo.mp4
├── scripts/
│   ├── run_benchmark.py
│   ├── generate_plots.py
│   └── render_demo_video.py
├── src/
│   └── self_balancing_robot/
│       ├── __init__.py
│       ├── config.py
│       ├── dynamics.py
│       ├── imu_fusion.py
│       ├── controllers.py
│       ├── urdf_builder.py
│       └── simulator.py
└── tests/
    └── test_self_balancing_suite.py
```

---

## License

MIT License — Copyright (c) 2026 Aasutosh Verma. See [`LICENSE`](LICENSE) for full details.
