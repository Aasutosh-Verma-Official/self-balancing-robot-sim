"""Comprehensive pytest suite for the self-balancing robot control & IMU fusion benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from self_balancing_robot.config import DEFAULT_IMU, DEFAULT_ROBOT, DEFAULT_SCENARIO
from self_balancing_robot.controllers import (
    CascadedPIDController,
    ConstrainedQPMPC,
    DiscreteLQRController,
)
from self_balancing_robot.dynamics import (
    analyze_linear_system,
    continuous_linear_model,
    discrete_linear_model,
    nonlinear_accelerations,
)
from self_balancing_robot.imu_fusion import (
    KalmanPitchFilter,
    MPU6050SensorModel,
    benchmark_imu_estimators,
)
from self_balancing_robot.simulator import run_controller_simulation
from self_balancing_robot.urdf_builder import build_robot_urdf

ROOT = Path(__file__).resolve().parents[1]


def test_linearization_matches_nonlinear_euler_lagrange_for_small_perturbations() -> None:
    A, B, C, D = continuous_linear_model(DEFAULT_ROBOT)
    assert A.shape == (4, 4)
    assert B.shape == (4, 1)
    assert C.shape == (4, 4)
    assert D.shape == (4, 1)

    x_small = np.array([0.0, 0.02, 0.005, -0.01], dtype=float)
    tau = 0.08
    p_ddot_nl, th_ddot_nl = nonlinear_accelerations(x_small, tau, DEFAULT_ROBOT)
    x_dot_lin = A @ x_small + B[:, 0] * tau

    assert np.isclose(p_ddot_nl, x_dot_lin[1], atol=1e-3)
    assert np.isclose(th_ddot_nl, x_dot_lin[3], atol=1e-3)


def test_linear_system_poles_controllability_and_observability() -> None:
    analysis = analyze_linear_system(DEFAULT_ROBOT)
    assert analysis.unstable_pole > 5.0, "Inverted pendulum must have a real RHP unstable pole."
    assert analysis.controllability_rank == 4
    assert analysis.observability_rank_full == 4
    assert analysis.observability_rank_minimal == 4


def test_discrete_linear_model_and_lqr_riccati_stability() -> None:
    dt = DEFAULT_SCENARIO.dt
    A_d, B_d = discrete_linear_model(dt=dt, params=DEFAULT_ROBOT)
    assert A_d.shape == (4, 4)
    assert B_d.shape == (4, 1)

    lqr = DiscreteLQRController(dt=dt, params=DEFAULT_ROBOT)
    eig_mags = np.abs(lqr.closed_loop_eigs)
    assert np.all(eig_mags < 1.0), f"LQR closed-loop poles must lie strictly inside unit circle: {eig_mags}"
    assert np.allclose(lqr.P, lqr.P.T, atol=1e-8)


def test_qp_mpc_enforces_strict_motor_torque_bounds_across_horizon() -> None:
    mpc = ConstrainedQPMPC(dt_mpc=1.0 / 120.0, horizon=32, params=DEFAULT_ROBOT)
    extreme_state = np.array([-2.0, -3.0, 0.45, 2.5], dtype=float)
    ref_horizon = np.zeros((mpc.N, 4), dtype=float)
    u0 = mpc.compute(extreme_state, ref_horizon)

    assert abs(u0) <= DEFAULT_ROBOT.max_total_torque + 1e-6
    assert np.all(np.abs(mpc.last_horizon_u) <= DEFAULT_ROBOT.max_total_torque + 1e-6)


def test_cascaded_pid_enforces_torque_bounds() -> None:
    pid = CascadedPIDController(dt=DEFAULT_SCENARIO.dt, params=DEFAULT_ROBOT)
    extreme_state = np.array([-3.0, -2.0, 0.40, 3.0], dtype=float)
    u = pid.compute(extreme_state, np.zeros(4, dtype=float))
    assert abs(u) <= DEFAULT_ROBOT.max_total_torque + 1e-9


def test_kalman_filter_converges_on_gyro_bias_and_keeps_spd_covariance() -> None:
    dt = DEFAULT_SCENARIO.dt
    imu = MPU6050SensorModel(seed=42, imu_cfg=DEFAULT_IMU, robot_params=DEFAULT_ROBOT)
    kf = KalmanPitchFilter(dt=dt, gravity=DEFAULT_ROBOT.gravity)
    kf.reset(initial_pitch=0.0, initial_bias=0.0)

    n = int(10.0 / dt)
    for _ in range(n):
        s = imu.sample(p=0.0, p_dot=0.0, p_ddot=0.0, theta=0.0, theta_dot=0.0, theta_ddot=0.0, dt=dt)
        _, _, bias_hat = kf.update(s.gyro_pitch_rate, s.accel_pitch_angle, s.accel_norm)

    assert np.allclose(kf.P, kf.P.T, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(kf.P) > 0.0)
    bias_err_deg_s = abs(np.rad2deg(bias_hat - imu.gyro_bias))
    assert bias_err_deg_s < 0.25, f"Kalman bias failed to converge: err={bias_err_deg_s:.3f} deg/s"


def test_procedural_urdf_contains_expected_links_and_joints() -> None:
    xml = build_robot_urdf(DEFAULT_ROBOT)
    assert '<robot name="self_balancing_robot">' in xml
    assert '<link name="base_link">' in xml
    assert '<joint name="left_wheel_joint" type="continuous">' in xml
    assert '<joint name="right_wheel_joint" type="continuous">' in xml


def test_pybullet_simulation_is_strictly_deterministic() -> None:
    short_sc = DEFAULT_SCENARIO.__class__(duration=2.0)
    r1 = run_controller_simulation("lqr", scenario=short_sc)
    r2 = run_controller_simulation("lqr", scenario=short_sc)

    assert np.allclose(r1.pos_x, r2.pos_x, atol=1e-12)
    assert np.allclose(r1.pitch_rad, r2.pitch_rad, atol=1e-12)
    assert np.allclose(r1.torque_cmd, r2.torque_cmd, atol=1e-12)


def test_mpc_and_lqr_survive_full_push_recovery_and_mpc_tracks_tighter() -> None:
    res_mpc = run_controller_simulation("mpc")
    res_lqr = run_controller_simulation("lqr")

    assert res_mpc.survived and res_mpc.metrics["falls"] == 0
    assert res_lqr.survived and res_lqr.metrics["falls"] == 0
    assert res_mpc.metrics["position_rmse_cm"] < res_lqr.metrics["position_rmse_cm"]
    assert res_lqr.metrics["mean_solve_ms"] < res_mpc.metrics["mean_solve_ms"]


def test_kalman_imu_beats_complementary_and_raw_sensors_on_full_run() -> None:
    res_mpc = run_controller_simulation("mpc")
    bench = benchmark_imu_estimators(
        times=res_mpc.times,
        true_theta=res_mpc.pitch_rad,
        true_bias=res_mpc.true_gyro_bias,
        gyro_meas=res_mpc.gyro_meas,
        accel_pitch=res_mpc.accel_pitch,
        accel_norm=res_mpc.accel_norm,
        dt=DEFAULT_SCENARIO.dt,
    )
    m = bench["metrics"]
    assert m["kalman_filter"]["pitch_rmse_deg"] < m["complementary_filter"]["pitch_rmse_deg"]
    assert m["kalman_filter"]["pitch_rmse_deg"] < m["raw_accelerometer"]["pitch_rmse_deg"]
    assert m["kalman_filter"]["pitch_rmse_deg"] < m["raw_gyro_integration"]["pitch_rmse_deg"]


def test_benchmark_outputs_exist_and_match_schema() -> None:
    out = ROOT / "outputs"
    metrics_path = out / "benchmark_metrics.json"
    assert metrics_path.exists()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))

    for section in ("scenario", "linear_system", "imu_sensor_fusion", "controllers"):
        assert section in data
    assert data["linear_system"]["controllability_rank"] == "4/4"
    assert data["controllers"]["mpc"]["survived"] is True
    assert data["controllers"]["lqr"]["survived"] is True

    for artifact in (
        "imu_sensor_fusion_comparison.png",
        "controller_push_recovery_comparison.png",
        "control_benchmark_summary.png",
        "self_balancing_robot_demo.mp4",
    ):
        p = out / artifact
        assert p.exists() and p.stat().st_size > 50_000
