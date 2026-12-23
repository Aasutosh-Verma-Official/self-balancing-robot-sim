"""MPU6050-style IMU sensor model and 4-way pitch estimation benchmark (Kalman, Complementary, Raw Gyro, Raw Accel)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import DEFAULT_IMU, DEFAULT_ROBOT, IMUConfig, RobotParams


@dataclass(frozen=True)
class IMUSample:
    """Single timestamped measurement from wheel encoders and MPU6050 IMU."""

    gyro_pitch_rate: float      # noisy biased pitch rate [rad/s]
    accel_x: float              # body-frame forward specific force [m/s^2]
    accel_z: float              # body-frame vertical specific force [m/s^2]
    accel_pitch_angle: float    # raw atan2(-accel_x, accel_z) tilt [rad]
    accel_norm: float           # ||[accel_x, accel_z]|| [m/s^2]
    true_gyro_bias: float       # ground-truth latent gyro bias [rad/s]
    encoder_pos: float          # wheel-encoder forward position [m]
    encoder_vel: float          # wheel-encoder forward velocity [m/s]


class MPU6050SensorModel:
    """Simulates an MPU6050 MEMS IMU mounted on the robot chassis plus wheel encoders.

    Includes:
    - Gyroscope constant initial bias, slow bias random walk, and white rate noise.
    - Accelerometer gravity projection corrupted by chassis linear acceleration,
      IMU lever-arm tangential/centripetal accelerations, and white sensor noise.
    """

    def __init__(
        self,
        seed: int = 42,
        imu_cfg: IMUConfig = DEFAULT_IMU,
        robot_params: RobotParams = DEFAULT_ROBOT,
    ) -> None:
        self.cfg = imu_cfg
        self.robot = robot_params
        self.rng = np.random.default_rng(seed)
        self.gyro_bias = float(imu_cfg.gyro_initial_bias)

    def reset(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.gyro_bias = float(self.cfg.gyro_initial_bias)

    def sample(
        self,
        p: float,
        p_dot: float,
        p_ddot: float,
        theta: float,
        theta_dot: float,
        theta_ddot: float,
        dt: float,
    ) -> IMUSample:
        # Advance gyro bias random walk
        self.gyro_bias += float(self.rng.normal(0.0, self.cfg.gyro_bias_walk_std * np.sqrt(dt)))
        gyro_meas = float(theta_dot + self.gyro_bias + self.rng.normal(0.0, self.cfg.gyro_noise_std))

        # World-frame linear acceleration of the IMU mounted at height z_imu above wheel axle
        z_imu = self.robot.imu_height
        c_th = float(np.cos(theta))
        s_th = float(np.sin(theta))
        a_wx = p_ddot + z_imu * (theta_ddot * c_th - (theta_dot ** 2) * s_th)
        a_wz = z_imu * (-theta_ddot * s_th - (theta_dot ** 2) * c_th)

        # Specific force in world frame (accelerometer measures a_world - g_world = [a_wx, a_wz + g])
        f_wx = a_wx
        f_wz = a_wz + self.robot.gravity

        # Rotate specific force into body frame pitched by +theta around +Y
        f_bx = f_wx * c_th - f_wz * s_th + float(self.rng.normal(0.0, self.cfg.accel_noise_std))
        f_bz = f_wx * s_th + f_wz * c_th + float(self.rng.normal(0.0, self.cfg.accel_noise_std))

        accel_pitch = float(np.arctan2(-f_bx, f_bz))
        accel_norm = float(np.hypot(f_bx, f_bz))

        enc_pos = float(p + self.rng.normal(0.0, self.cfg.encoder_pos_noise_std))
        enc_vel = float(p_dot + self.rng.normal(0.0, self.cfg.encoder_vel_noise_std))

        return IMUSample(
            gyro_pitch_rate=gyro_meas,
            accel_x=float(f_bx),
            accel_z=float(f_bz),
            accel_pitch_angle=accel_pitch,
            accel_norm=accel_norm,
            true_gyro_bias=float(self.gyro_bias),
            encoder_pos=enc_pos,
            encoder_vel=enc_vel,
        )


class KalmanPitchFilter:
    """2-State Linear Kalman Filter estimating chassis pitch angle and gyroscope bias.

    State vector:
        x_kf = [theta, b_g]^T

    Uses Joseph-form covariance updates and adaptive gravity-norm measurement variance
    so sudden linear-acceleration spikes (e.g., external pushes) automatically de-weight
    the corrupted accelerometer while allowing rapid online gyro-bias convergence.
    """

    def __init__(
        self,
        dt: float,
        q_angle: float = 1.5e-5,
        q_bias: float = 4.0e-5,
        r_measure: float = 0.55,
        gravity: float = 9.81,
    ) -> None:
        self.dt = float(dt)
        self.q_angle = float(q_angle)
        self.q_bias = float(q_bias)
        self.r_measure = float(r_measure)
        self.gravity = float(gravity)

        self.x = np.zeros(2, dtype=float)
        self.P = np.diag([0.008, 0.005]).astype(float)
        self.initialized = False

    def reset(self, initial_pitch: float = 0.0, initial_bias: float = 0.0) -> None:
        self.x = np.array([float(initial_pitch), float(initial_bias)], dtype=float)
        self.P = np.diag([0.008, 0.005]).astype(float)
        self.initialized = True

    def update(
        self,
        gyro_rate: float,
        accel_pitch: float,
        accel_norm: float | None = None,
    ) -> tuple[float, float, float]:
        """Run one predict + update cycle. Returns (theta_hat, theta_dot_hat, bias_hat)."""
        if not self.initialized:
            self.reset(initial_pitch=float(np.clip(accel_pitch, -0.5, 0.5)), initial_bias=0.0)

        dt = self.dt
        F = np.array([[1.0, -dt], [0.0, 1.0]], dtype=float)
        Q = np.array([[self.q_angle * dt, 0.0], [0.0, self.q_bias * dt]], dtype=float)

        # Predict
        theta_pred = self.x[0] + (gyro_rate - self.x[1]) * dt
        bias_pred = self.x[1]
        x_pred = np.array([theta_pred, bias_pred], dtype=float)
        P_pred = F @ self.P @ F.T + Q

        # Gravity-norm adaptive measurement variance for linear-acceleration rejection
        r_eff = self.r_measure
        if accel_norm is not None:
            norm_dev = abs(float(accel_norm) - self.gravity) / self.gravity
            r_eff = self.r_measure * (1.0 + 35.0 * (norm_dev ** 2))

        H = np.array([[1.0, 0.0]], dtype=float)
        innovation = float(accel_pitch - x_pred[0])
        S = float((H @ P_pred @ H.T)[0, 0] + r_eff)
        K = (P_pred @ H.T)[:, 0] / S

        self.x = x_pred + K * innovation
        I_KH = np.eye(2, dtype=float) - np.outer(K, H[0])
        self.P = I_KH @ P_pred @ I_KH.T + np.outer(K, K) * r_eff

        theta_hat = float(self.x[0])
        bias_hat = float(self.x[1])
        theta_dot_hat = float(gyro_rate - bias_hat)
        return theta_hat, theta_dot_hat, bias_hat


class ComplementaryPitchFilter:
    """Classic first-order complementary filter blending high-pass gyro and low-pass accelerometer."""

    def __init__(self, dt: float, alpha: float = 0.992) -> None:
        self.dt = float(dt)
        self.alpha = float(alpha)
        self.theta = 0.0
        self.initialized = False

    def reset(self, initial_pitch: float = 0.0) -> None:
        self.theta = float(initial_pitch)
        self.initialized = True

    def update(self, gyro_rate: float, accel_pitch: float) -> tuple[float, float]:
        if not self.initialized:
            self.reset(float(np.clip(accel_pitch, -0.5, 0.5)))
        self.theta = self.alpha * (self.theta + gyro_rate * self.dt) + (1.0 - self.alpha) * accel_pitch
        return float(self.theta), float(gyro_rate)


class RawGyroIntegrator:
    """Dead-reckoned gyroscope pitch integrator (accumulates bias drift)."""

    def __init__(self, dt: float) -> None:
        self.dt = float(dt)
        self.theta = 0.0
        self.initialized = False

    def reset(self, initial_pitch: float = 0.0) -> None:
        self.theta = float(initial_pitch)
        self.initialized = True

    def update(self, gyro_rate: float, accel_pitch: float) -> float:
        if not self.initialized:
            self.reset(float(np.clip(accel_pitch, -0.5, 0.5)))
        self.theta += gyro_rate * self.dt
        return float(self.theta)


def benchmark_imu_estimators(
    times: np.ndarray,
    true_theta: np.ndarray,
    true_bias: np.ndarray,
    gyro_meas: np.ndarray,
    accel_pitch: np.ndarray,
    accel_norm: np.ndarray,
    dt: float,
) -> dict:
    """Run all 4 IMU pitch estimators on an identical recorded sensor stream."""
    n = len(times)
    kf = KalmanPitchFilter(dt=dt)
    cf = ComplementaryPitchFilter(dt=dt)
    gi = RawGyroIntegrator(dt=dt)

    init_th = float(true_theta[0])
    kf.reset(initial_pitch=init_th, initial_bias=0.0)
    cf.reset(initial_pitch=init_th)
    gi.reset(initial_pitch=init_th)

    kf_theta = np.zeros(n, dtype=float)
    kf_bias = np.zeros(n, dtype=float)
    cf_theta = np.zeros(n, dtype=float)
    gyro_theta = np.zeros(n, dtype=float)
    accel_theta = accel_pitch.copy()

    for i in range(n):
        th_k, _, b_k = kf.update(float(gyro_meas[i]), float(accel_pitch[i]), float(accel_norm[i]))
        th_c, _ = cf.update(float(gyro_meas[i]), float(accel_pitch[i]))
        th_g = gi.update(float(gyro_meas[i]), float(accel_pitch[i]))
        kf_theta[i] = th_k
        kf_bias[i] = b_k
        cf_theta[i] = th_c
        gyro_theta[i] = th_g

    def _stats(est: np.ndarray) -> dict:
        err_deg = np.rad2deg(est - true_theta)
        return {
            "pitch_rmse_deg": round(float(np.sqrt(np.mean(err_deg ** 2))), 3),
            "pitch_max_error_deg": round(float(np.max(np.abs(err_deg))), 3),
            "pitch_final_error_deg": round(float(np.abs(err_deg[-1])), 3),
        }

    bias_err_deg_s = np.rad2deg(kf_bias - true_bias)
    tail_idx = max(0, n - int(round(3.0 / dt)))
    kf_metrics = _stats(kf_theta)
    kf_metrics["gyro_bias_rmse_full_deg_s"] = round(float(np.sqrt(np.mean(bias_err_deg_s ** 2))), 3)
    kf_metrics["gyro_bias_rmse_final_3s_deg_s"] = round(float(np.sqrt(np.mean(bias_err_deg_s[tail_idx:] ** 2))), 3)
    kf_metrics["gyro_bias_final_error_deg_s"] = round(float(np.abs(bias_err_deg_s[-1])), 3)

    return {
        "metrics": {
            "kalman_filter": kf_metrics,
            "complementary_filter": _stats(cf_theta),
            "raw_gyro_integration": _stats(gyro_theta),
            "raw_accelerometer": _stats(accel_theta),
        },
        "traces": {
            "times": times,
            "true_theta_deg": np.rad2deg(true_theta),
            "true_bias_deg_s": np.rad2deg(true_bias),
            "kalman_theta_deg": np.rad2deg(kf_theta),
            "kalman_bias_deg_s": np.rad2deg(kf_bias),
            "complementary_theta_deg": np.rad2deg(cf_theta),
            "raw_gyro_theta_deg": np.rad2deg(gyro_theta),
            "raw_accel_theta_deg": np.rad2deg(accel_theta),
        },
    }
