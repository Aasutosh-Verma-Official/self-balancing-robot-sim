"""240 Hz PyBullet simulation engine and deterministic control + IMU sensor fusion benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import math
import tempfile
from pathlib import Path
import numpy as np
import pybullet as p

from .config import (
    DEFAULT_IMU,
    DEFAULT_ROBOT,
    DEFAULT_SCENARIO,
    IMUConfig,
    RobotParams,
    ScenarioConfig,
)
from .controllers import CascadedPIDController, ConstrainedQPMPC, DiscreteLQRController
from .dynamics import analyze_linear_system
from .imu_fusion import (
    ComplementaryPitchFilter,
    KalmanPitchFilter,
    MPU6050SensorModel,
    benchmark_imu_estimators,
)
from .urdf_builder import write_robot_urdf


CONTROLLER_COLORS = {
    "mpc": (0.10, 0.80, 0.52, 1.0),   # Emerald green
    "lqr": (0.20, 0.60, 0.96, 1.0),   # Electric blue
    "pid": (0.96, 0.62, 0.14, 1.0),   # Warm amber
}

CONTROLLER_LABELS = {
    "mpc": "Constrained QP MPC + Kalman IMU",
    "lqr": "Discrete LQR (DARE) + Kalman IMU",
    "pid": "Cascaded PID + Complementary Filter",
}


@dataclass
class SimulationResult:
    """Complete deterministic telemetry and quantitative scorecard for one controller run."""

    controller_key: str
    controller_name: str
    survived: bool
    fall_time: float | None
    metrics: dict
    times: np.ndarray
    pos_x: np.ndarray
    vel_x: np.ndarray
    pitch_rad: np.ndarray
    pitch_rate: np.ndarray
    ref_x: np.ndarray
    ref_v: np.ndarray
    torque_cmd: np.ndarray
    ext_force_x: np.ndarray
    est_pitch_rad: np.ndarray
    true_gyro_bias: np.ndarray
    gyro_meas: np.ndarray
    accel_pitch: np.ndarray
    accel_norm: np.ndarray
    frames: list[np.ndarray] | None = None


def _build_arena(client_id: int, target_x: float = 1.50) -> int:
    """Create a clean studio floor arena with distance grid markers and waypoint pad."""
    floor_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[8.0, 4.0, 0.1], physicsClientId=client_id)
    floor_vis = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[8.0, 4.0, 0.1],
        rgbaColor=[0.90, 0.92, 0.95, 1.0],
        physicsClientId=client_id,
    )
    floor_id = p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=floor_col,
        baseVisualShapeIndex=floor_vis,
        basePosition=[0.8, 0.0, -0.1],
        physicsClientId=client_id,
    )
    p.changeDynamics(
        floor_id,
        -1,
        lateralFriction=1.45,
        rollingFriction=0.0005,
        spinningFriction=0.0005,
        restitution=0.0,
        physicsClientId=client_id,
    )

    # Distance grid strips every 0.5 m from -1.0 m to +2.5 m
    for x_mark in np.arange(-1.0, 2.51, 0.5):
        is_start = abs(x_mark) < 1e-6
        is_target = abs(x_mark - target_x) < 1e-6
        if is_target:
            rgba = [0.12, 0.78, 0.50, 0.92]
            half_x = 0.06
        elif is_start:
            rgba = [0.16, 0.52, 0.92, 0.90]
            half_x = 0.045
        else:
            rgba = [0.72, 0.76, 0.82, 0.85]
            half_x = 0.014

        strip_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[half_x, 0.85, 0.0012],
            rgbaColor=rgba,
            physicsClientId=client_id,
        )
        p.createMultiBody(
            baseMass=0.0,
            baseVisualShapeIndex=strip_vis,
            basePosition=[float(x_mark), 0.0, 0.0012],
            physicsClientId=client_id,
        )

    for y_side in (-0.85, 0.85):
        rail_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[2.4, 0.018, 0.002],
            rgbaColor=[0.55, 0.60, 0.68, 0.85],
            physicsClientId=client_id,
        )
        p.createMultiBody(
            baseMass=0.0,
            baseVisualShapeIndex=rail_vis,
            basePosition=[0.75, y_side, 0.002],
            physicsClientId=client_id,
        )

    center_vis = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[2.4, 0.008, 0.0010],
        rgbaColor=[0.78, 0.82, 0.88, 0.75],
        physicsClientId=client_id,
    )
    p.createMultiBody(
        baseMass=0.0,
        baseVisualShapeIndex=center_vis,
        basePosition=[0.75, 0.0, 0.0010],
        physicsClientId=client_id,
    )

    return floor_id


def _create_push_arrow(client_id: int) -> int:
    """Create a bright red 3D visual indicator shown beside the chassis during push impulses."""
    vis = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[0.11, 0.025, 0.025],
        rgbaColor=[0.95, 0.22, 0.24, 0.95],
        physicsClientId=client_id,
    )
    return p.createMultiBody(
        baseMass=0.0,
        baseVisualShapeIndex=vis,
        basePosition=[0.0, 0.0, -5.0],
        physicsClientId=client_id,
    )


def _compute_settling_time(
    times: np.ndarray,
    pitch_deg: np.ndarray,
    start_t: float,
    end_t: float,
    band_deg: float = 1.5,
    hold_s: float = 0.25,
) -> float | None:
    """Return time after start_t until |pitch_deg| stays within band_deg for hold_s."""
    mask = (times >= start_t) & (times <= end_t)
    t_seg = times[mask]
    p_seg = np.abs(pitch_deg[mask])
    if len(t_seg) == 0:
        return None
    dt = float(times[1] - times[0]) if len(times) > 1 else 1.0 / 240.0
    hold_steps = max(1, int(round(hold_s / dt)))
    for i in range(len(t_seg) - hold_steps):
        if np.all(p_seg[i : i + hold_steps] <= band_deg):
            return round(float(t_seg[i] - start_t), 3)
    return None


def run_controller_simulation(
    controller_key: str,
    robot: RobotParams = DEFAULT_ROBOT,
    imu_cfg: IMUConfig = DEFAULT_IMU,
    scenario: ScenarioConfig = DEFAULT_SCENARIO,
    capture_frames: bool = False,
    frame_width: int = 426,
    frame_height: int = 480,
    video_fps: int = 24,
) -> SimulationResult:
    """Execute one deterministic 240 Hz PyBullet run for 'mpc', 'lqr', or 'pid'."""
    if controller_key not in ("mpc", "lqr", "pid"):
        raise ValueError(f"Unknown controller_key: {controller_key!r}")

    client_id = p.connect(p.DIRECT)
    p.setGravity(0.0, 0.0, -robot.gravity, physicsClientId=client_id)
    p.setTimeStep(scenario.dt, physicsClientId=client_id)
    p.setPhysicsEngineParameter(
        numSolverIterations=80,
        fixedTimeStep=scenario.dt,
        physicsClientId=client_id,
    )

    _build_arena(client_id, target_x=scenario.waypoint_target_x)
    push_arrow_id = _create_push_arrow(client_id)

    with tempfile.TemporaryDirectory() as tmpdir:
        urdf_path = write_robot_urdf(
            Path(tmpdir) / f"robot_{controller_key}.urdf",
            params=robot,
            accent_rgba=CONTROLLER_COLORS[controller_key],
        )
        init_pitch = math.radians(scenario.initial_pitch_deg)
        init_quat = p.getQuaternionFromEuler([0.0, init_pitch, 0.0])
        robot_id = p.loadURDF(
            str(urdf_path),
            basePosition=[0.0, 0.0, robot.wheel_radius],
            baseOrientation=init_quat,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=client_id,
        )

    joint_map = {}
    for j in range(p.getNumJoints(robot_id, physicsClientId=client_id)):
        info = p.getJointInfo(robot_id, j, physicsClientId=client_id)
        jname = info[1].decode("utf-8")
        joint_map[jname] = j
        p.setJointMotorControl2(
            robot_id,
            j,
            controlMode=p.VELOCITY_CONTROL,
            force=0.0,
            physicsClientId=client_id,
        )
        p.changeDynamics(
            robot_id,
            j,
            lateralFriction=1.45,
            rollingFriction=0.0005,
            spinningFriction=0.0005,
            jointDamping=robot.wheel_damping,
            linearDamping=0.0,
            angularDamping=0.0,
            physicsClientId=client_id,
        )
    p.changeDynamics(
        robot_id,
        -1,
        linearDamping=0.0,
        angularDamping=0.0,
        physicsClientId=client_id,
    )

    left_j = joint_map["left_wheel_joint"]
    right_j = joint_map["right_wheel_joint"]

    imu = MPU6050SensorModel(seed=scenario.seed, imu_cfg=imu_cfg, robot_params=robot)
    kf = KalmanPitchFilter(dt=scenario.dt, gravity=robot.gravity)
    cf = ComplementaryPitchFilter(dt=scenario.dt, alpha=0.992)
    kf.reset(initial_pitch=init_pitch, initial_bias=0.0)
    cf.reset(initial_pitch=init_pitch)

    mpc_stride = 2  # 120 Hz QP MPC on 240 Hz physics
    if controller_key == "mpc":
        ctrl = ConstrainedQPMPC(dt_mpc=scenario.dt * mpc_stride, horizon=32, params=robot)
    elif controller_key == "lqr":
        ctrl = DiscreteLQRController(dt=scenario.dt, params=robot)
    else:
        ctrl = CascadedPIDController(dt=scenario.dt, params=robot)

    n_steps = scenario.num_steps
    times = np.zeros(n_steps, dtype=float)
    pos_x = np.zeros(n_steps, dtype=float)
    vel_x = np.zeros(n_steps, dtype=float)
    pitch_rad = np.zeros(n_steps, dtype=float)
    pitch_rate = np.zeros(n_steps, dtype=float)
    ref_x = np.zeros(n_steps, dtype=float)
    ref_v = np.zeros(n_steps, dtype=float)
    torque_cmd = np.zeros(n_steps, dtype=float)
    ext_force_arr = np.zeros(n_steps, dtype=float)
    est_pitch_rad = np.zeros(n_steps, dtype=float)
    true_gyro_bias = np.zeros(n_steps, dtype=float)
    gyro_meas = np.zeros(n_steps, dtype=float)
    accel_pitch = np.zeros(n_steps, dtype=float)
    accel_norm = np.zeros(n_steps, dtype=float)

    frames: list[np.ndarray] | None = [] if capture_frames else None
    frame_stride = max(1, int(round(scenario.sim_hz / video_fps)))

    prev_vx = 0.0
    prev_wy = 0.0
    u_total = 0.0
    survived = True
    fall_time: float | None = None
    fall_rad = math.radians(robot.fall_angle_deg)

    for step in range(n_steps):
        t = step * scenario.dt
        times[step] = t

        base_pos, base_orn = p.getBasePositionAndOrientation(robot_id, physicsClientId=client_id)
        lin_vel, ang_vel = p.getBaseVelocity(robot_id, physicsClientId=client_id)
        _, pitch, yaw = p.getEulerFromQuaternion(base_orn)

        px = float(base_pos[0])
        vx = float(lin_vel[0])
        wy = float(ang_vel[1])
        wz = float(ang_vel[2])

        ax = (vx - prev_vx) / scenario.dt if step > 0 else 0.0
        alpha_y = (wy - prev_wy) / scenario.dt if step > 0 else 0.0
        prev_vx = vx
        prev_wy = wy

        pos_x[step] = px
        vel_x[step] = vx
        pitch_rad[step] = float(pitch)
        pitch_rate[step] = wy

        if survived and abs(pitch) >= fall_rad:
            survived = False
            fall_time = round(float(t), 3)

        sample = imu.sample(
            p=px,
            p_dot=vx,
            p_ddot=ax,
            theta=float(pitch),
            theta_dot=wy,
            theta_ddot=alpha_y,
            dt=scenario.dt,
        )
        true_gyro_bias[step] = sample.true_gyro_bias
        gyro_meas[step] = sample.gyro_pitch_rate
        accel_pitch[step] = sample.accel_pitch_angle
        accel_norm[step] = sample.accel_norm

        th_kf, th_dot_kf, _ = kf.update(
            sample.gyro_pitch_rate, sample.accel_pitch_angle, sample.accel_norm
        )
        th_cf, th_dot_cf = cf.update(sample.gyro_pitch_rate, sample.accel_pitch_angle)

        x_ref = scenario.reference_state(t)
        ref_x[step] = x_ref[0]
        ref_v[step] = x_ref[1]

        if controller_key in ("mpc", "lqr"):
            est_pitch_rad[step] = th_kf
            x_hat = np.array([sample.encoder_pos, sample.encoder_vel, th_kf, th_dot_kf], dtype=float)
        else:
            est_pitch_rad[step] = th_cf
            x_hat = np.array([sample.encoder_pos, sample.encoder_vel, th_cf, th_dot_cf], dtype=float)

        if not survived:
            u_total = 0.0
        elif controller_key == "mpc":
            if step % mpc_stride == 0:
                ref_h = np.array(
                    [scenario.reference_state(t + (k + 1) * ctrl.dt_mpc) for k in range(ctrl.N)],
                    dtype=float,
                )
                u_total = ctrl.compute(x_hat, ref_h)
        else:
            u_total = ctrl.compute(x_hat, x_ref)

        torque_cmd[step] = u_total

        tau_yaw = float(np.clip(-0.35 * yaw - 0.08 * wz, -0.25, 0.25)) if survived else 0.0
        max_w = robot.max_wheel_torque
        tau_left = float(np.clip(0.5 * u_total - tau_yaw, -max_w, max_w))
        tau_right = float(np.clip(0.5 * u_total + tau_yaw, -max_w, max_w))

        p.setJointMotorControl2(
            robot_id, left_j, controlMode=p.TORQUE_CONTROL, force=tau_left, physicsClientId=client_id
        )
        p.setJointMotorControl2(
            robot_id, right_j, controlMode=p.TORQUE_CONTROL, force=tau_right, physicsClientId=client_id
        )

        f_ext = scenario.external_force_x(t)
        ext_force_arr[step] = f_ext
        if abs(f_ext) > 1e-9:
            com_x = px + robot.com_height * math.sin(pitch)
            com_z = robot.wheel_radius + robot.com_height * math.cos(pitch)
            p.applyExternalForce(
                robot_id,
                -1,
                forceObj=[f_ext, 0.0, 0.0],
                posObj=[com_x, 0.0, com_z],
                flags=p.WORLD_FRAME,
                physicsClientId=client_id,
            )

        if capture_frames and (step % frame_stride == 0):
            if abs(f_ext) > 1e-9:
                side_sign = -1.0 if f_ext > 0 else 1.0
                arrow_x = px + side_sign * 0.22
                arrow_z = robot.wheel_radius + robot.com_height
                p.resetBasePositionAndOrientation(
                    push_arrow_id, [arrow_x, 0.0, arrow_z], [0, 0, 0, 1], physicsClientId=client_id
                )
            else:
                p.resetBasePositionAndOrientation(
                    push_arrow_id, [0.0, 0.0, -5.0], [0, 0, 0, 1], physicsClientId=client_id
                )

            cam_target = [float(np.clip(px, -0.2, 2.0)), 0.0, 0.23]
            view_mat = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=cam_target,
                distance=1.35,
                yaw=18.0,
                pitch=-14.0,
                roll=0.0,
                upAxisIndex=2,
            )
            proj_mat = p.computeProjectionMatrixFOV(
                fov=46.0,
                aspect=float(frame_width) / float(frame_height),
                nearVal=0.05,
                farVal=20.0,
            )
            _, _, rgba, _, _ = p.getCameraImage(
                width=frame_width,
                height=frame_height,
                viewMatrix=view_mat,
                projectionMatrix=proj_mat,
                renderer=p.ER_TINY_RENDERER,
                lightDirection=[1.5, -2.2, 3.0],
                lightColor=[1.0, 1.0, 1.0],
                lightAmbientCoeff=0.55,
                lightDiffuseCoeff=0.65,
                lightSpecularCoeff=0.25,
                physicsClientId=client_id,
            )
            rgb = np.reshape(np.asarray(rgba, dtype=np.uint8), (frame_height, frame_width, 4))[:, :, :3].copy()
            frames.append(rgb)

        p.stepSimulation(physicsClientId=client_id)

    p.disconnect(physicsClientId=client_id)

    pitch_deg = np.rad2deg(pitch_rad)
    pos_err_m = pos_x - ref_x
    abs_torque = np.abs(torque_cmd)
    sat_ratio_pct = 100.0 * float(np.mean(abs_torque >= 0.99 * robot.max_total_torque))

    p1_mask = (times >= scenario.push_1.start_time) & (times < scenario.push_2.start_time)
    p2_mask = (times >= scenario.push_2.start_time) & (times <= scenario.duration)
    hold_mask = times >= scenario.hold_phase_start

    push1_peak_deg = float(np.max(np.abs(pitch_deg[p1_mask]))) if np.any(p1_mask) else 0.0
    push2_peak_deg = float(np.max(np.abs(pitch_deg[p2_mask]))) if np.any(p2_mask) else 0.0
    push1_settle_s = _compute_settling_time(
        times, pitch_deg, scenario.push_1.start_time, scenario.push_2.start_time, band_deg=1.5
    )
    push2_settle_s = _compute_settling_time(
        times, pitch_deg, scenario.push_2.start_time, scenario.duration, band_deg=1.5
    )

    solve_arr = np.asarray(ctrl.solve_times_ms, dtype=float)
    metrics = {
        "controller": CONTROLLER_LABELS[controller_key],
        "survived": bool(survived),
        "falls": 0 if survived else 1,
        "fall_time_s": fall_time,
        "pitch_rmse_deg": round(float(np.sqrt(np.mean(pitch_deg ** 2))), 3),
        "max_pitch_deg": round(float(np.max(np.abs(pitch_deg))), 3),
        "position_rmse_cm": round(float(100.0 * np.sqrt(np.mean(pos_err_m ** 2))), 2),
        "max_position_error_cm": round(float(100.0 * np.max(np.abs(pos_err_m))), 2),
        "hold_pitch_rmse_deg": round(float(np.sqrt(np.mean(pitch_deg[hold_mask] ** 2))), 3) if np.any(hold_mask) else 0.0,
        "hold_position_rmse_cm": round(float(100.0 * np.sqrt(np.mean(pos_err_m[hold_mask] ** 2))), 2) if np.any(hold_mask) else 0.0,
        "push1_peak_pitch_deg": round(push1_peak_deg, 3),
        "push1_settling_time_s": push1_settle_s,
        "push2_peak_pitch_deg": round(push2_peak_deg, 3),
        "push2_settling_time_s": push2_settle_s,
        "rms_torque_nm": round(float(np.sqrt(np.mean(torque_cmd ** 2))), 3),
        "peak_torque_nm": round(float(np.max(abs_torque)), 3),
        "torque_saturation_pct": round(sat_ratio_pct, 2),
        "mean_solve_ms": round(float(np.mean(solve_arr)), 4),
        "p95_solve_ms": round(float(np.percentile(solve_arr, 95)), 4),
    }

    return SimulationResult(
        controller_key=controller_key,
        controller_name=CONTROLLER_LABELS[controller_key],
        survived=survived,
        fall_time=fall_time,
        metrics=metrics,
        times=times,
        pos_x=pos_x,
        vel_x=vel_x,
        pitch_rad=pitch_rad,
        pitch_rate=pitch_rate,
        ref_x=ref_x,
        ref_v=ref_v,
        torque_cmd=torque_cmd,
        ext_force_x=ext_force_arr,
        est_pitch_rad=est_pitch_rad,
        true_gyro_bias=true_gyro_bias,
        gyro_meas=gyro_meas,
        accel_pitch=accel_pitch,
        accel_norm=accel_norm,
        frames=frames,
    )


def run_full_benchmark(
    robot: RobotParams = DEFAULT_ROBOT,
    imu_cfg: IMUConfig = DEFAULT_IMU,
    scenario: ScenarioConfig = DEFAULT_SCENARIO,
) -> tuple[dict, dict[str, SimulationResult], dict]:
    """Run linear analysis, 3-controller PyBullet benchmark, and 4-way IMU fusion benchmark."""
    lin = analyze_linear_system(robot)
    results = {
        key: run_controller_simulation(key, robot=robot, imu_cfg=imu_cfg, scenario=scenario)
        for key in ("mpc", "lqr", "pid")
    }

    mpc_res = results["mpc"]
    imu_bench = benchmark_imu_estimators(
        times=mpc_res.times,
        true_theta=mpc_res.pitch_rad,
        true_bias=mpc_res.true_gyro_bias,
        gyro_meas=mpc_res.gyro_meas,
        accel_pitch=mpc_res.accel_pitch,
        accel_norm=mpc_res.accel_norm,
        dt=scenario.dt,
    )

    lqr_probe = DiscreteLQRController(dt=scenario.dt, params=robot)

    payload = {
        "scenario": {
            "seed": scenario.seed,
            "sim_hz": scenario.sim_hz,
            "duration_s": scenario.duration,
            "initial_pitch_deg": scenario.initial_pitch_deg,
            "waypoint_target_x_m": scenario.waypoint_target_x,
            "max_total_torque_nm": robot.max_total_torque,
            "push_1": {
                "start_s": scenario.push_1.start_time,
                "duration_s": scenario.push_1.duration,
                "force_n": scenario.push_1.force_x,
                "impulse_ns": round(scenario.push_1.impulse, 3),
            },
            "push_2": {
                "start_s": scenario.push_2.start_time,
                "duration_s": scenario.push_2.duration,
                "force_n": scenario.push_2.force_x,
                "impulse_ns": round(scenario.push_2.impulse, 3),
            },
        },
        "linear_system": {
            **lin.to_dict(),
            "lqr_discrete_max_eig_magnitude": round(float(np.max(np.abs(lqr_probe.closed_loop_eigs))), 6),
        },
        "imu_sensor_fusion": imu_bench["metrics"],
        "controllers": {key: res.metrics for key, res in results.items()},
    }
    return payload, results, imu_bench
