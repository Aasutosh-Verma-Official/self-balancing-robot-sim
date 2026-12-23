"""Physical parameters, MPU6050 IMU sensor model settings, and benchmark scenario definition."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RobotParams:
    """Physical geometry, inertia, and actuator limits of the two-wheeled balancing robot."""

    wheel_radius: float = 0.085        # r [m]
    wheel_width: float = 0.036         # wheel tire width [m]
    track_width: float = 0.30          # wheel-to-wheel center distance [m]
    wheel_mass: float = 0.35           # m_w per wheel [kg]
    chassis_mass: float = 3.20         # M_b total chassis + battery + controller [kg]
    com_height: float = 0.22           # l distance from wheel axle to chassis CoM [m]
    chassis_inertia_y: float = 0.048   # I_b pitch moment of inertia about chassis CoM [kg*m^2]
    chassis_inertia_x: float = 0.052   # roll inertia about CoM [kg*m^2]
    chassis_inertia_z: float = 0.032   # yaw inertia about CoM [kg*m^2]
    wheel_damping: float = 0.015       # viscous damping per wheel axle [N*m*s/rad]
    max_total_torque: float = 2.40     # |tau_left + tau_right| <= tau_max [N*m] (1.20 N*m/wheel)
    gravity: float = 9.81              # g [m/s^2]
    imu_height: float = 0.34           # height of MPU6050 IMU above wheel axle [m]
    fall_angle_deg: float = 45.0       # pitch angle threshold declaring a fall [deg]

    @property
    def wheel_inertia(self) -> float:
        """Rotational inertia of one solid cylindrical wheel about its spin axis."""
        return 0.5 * self.wheel_mass * (self.wheel_radius ** 2)

    @property
    def max_wheel_torque(self) -> float:
        """Maximum torque per individual wheel motor [N*m]."""
        return 0.5 * self.max_total_torque


@dataclass(frozen=True)
class IMUConfig:
    """MPU6050-style 6-axis MEMS IMU noise and bias characteristics."""

    gyro_initial_bias: float = 0.045       # constant initial bias [rad/s] (~2.58 deg/s)
    gyro_bias_walk_std: float = 0.0018     # bias random-walk density [rad/s / sqrt(s)]
    gyro_noise_std: float = 0.014          # white rate noise std [rad/s] (~0.80 deg/s)
    accel_noise_std: float = 0.22          # accelerometer specific-force noise [m/s^2]
    encoder_pos_noise_std: float = 0.0005  # wheel encoder position quantization/noise [m]
    encoder_vel_noise_std: float = 0.006   # wheel encoder velocity noise [m/s]


@dataclass(frozen=True)
class PushDisturbance:
    """External horizontal push impulse applied directly to the robot chassis CoM."""

    name: str
    start_time: float   # [s]
    duration: float     # [s]
    force_x: float      # [N] (+x forward, -x backward)

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration

    @property
    def impulse(self) -> float:
        return self.force_x * self.duration


@dataclass(frozen=True)
class ScenarioConfig:
    """Deterministic multi-phase 240 Hz benchmark scenario."""

    seed: int = 42
    sim_hz: int = 240
    duration: float = 15.0
    initial_pitch_deg: float = 11.0
    waypoint_start_time: float = 3.0
    waypoint_end_time: float = 6.0
    waypoint_target_x: float = 1.50
    push_1: PushDisturbance = PushDisturbance(
        name="Moderate Push (+16 N)",
        start_time=8.0,
        duration=0.14,
        force_x=16.0,
    )
    push_2: PushDisturbance = PushDisturbance(
        name="Strong Push (-32 N)",
        start_time=10.2,
        duration=0.15,
        force_x=-32.0,
    )
    hold_phase_start: float = 12.5

    @property
    def dt(self) -> float:
        return 1.0 / float(self.sim_hz)

    @property
    def num_steps(self) -> int:
        return int(round(self.duration * self.sim_hz))

    def reference_state(self, t: float) -> np.ndarray:
        """Return smooth 4-state reference [p_ref, p_dot_ref, theta_ref, theta_dot_ref] at time t."""
        if t <= self.waypoint_start_time:
            return np.array([0.0, 0.0, 0.0, 0.0], dtype=float)
        if t >= self.waypoint_end_time:
            return np.array([self.waypoint_target_x, 0.0, 0.0, 0.0], dtype=float)

        T = self.waypoint_end_time - self.waypoint_start_time
        s = (t - self.waypoint_start_time) / T
        pos_scale = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        vel_scale = (30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4) / T
        p_ref = self.waypoint_target_x * pos_scale
        v_ref = self.waypoint_target_x * vel_scale
        return np.array([p_ref, v_ref, 0.0, 0.0], dtype=float)

    def external_force_x(self, t: float) -> float:
        """Return external lateral push force [N] applied to chassis CoM at time t."""
        f = 0.0
        for push in (self.push_1, self.push_2):
            if push.start_time <= t < push.end_time:
                f += push.force_x
        return f

    def phase_label(self, t: float) -> str:
        """Human-readable phase banner for plots and HUD overlays."""
        if t < self.waypoint_start_time:
            return "Phase 1: 11° Tilt Recovery & Hold"
        if t < 7.5:
            return "Phase 2: Smooth Waypoint Tracking (0 -> 1.50 m)"
        if t < self.hold_phase_start:
            if self.push_1.start_time <= t < self.push_1.end_time + 0.35:
                return "Phase 3: Push Impulse #1 (+16 N, 2.24 N·s)"
            if self.push_2.start_time <= t < self.push_2.end_time + 0.35:
                return "Phase 3: Push Impulse #2 (-32 N, -4.80 N·s)"
            return "Phase 3: Disturbance Rejection & Recovery"
        return "Phase 4: Precision Station-Keeping Hold"


DEFAULT_ROBOT = RobotParams()
DEFAULT_IMU = IMUConfig()
DEFAULT_SCENARIO = ScenarioConfig()
