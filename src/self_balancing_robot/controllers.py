"""Constrained QP MPC (ADMM), Infinite-Horizon Discrete LQR (DARE), and Cascaded PID controllers."""

from __future__ import annotations

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_discrete_are

from .config import DEFAULT_ROBOT, RobotParams
from .dynamics import discrete_linear_model


class DiscreteLQRController:
    """Infinite-horizon discrete-time Linear Quadratic Regulator via Riccati equation (DARE)."""

    def __init__(
        self,
        dt: float,
        params: RobotParams = DEFAULT_ROBOT,
        Q: np.ndarray | None = None,
        R: np.ndarray | None = None,
    ) -> None:
        self.dt = float(dt)
        self.params = params
        self.A_d, self.B_d = discrete_linear_model(dt=self.dt, params=params)

        if Q is None:
            # State weights: [p, p_dot, theta, theta_dot]
            Q = np.diag([24.0, 4.5, 180.0, 14.0])
        if R is None:
            R = np.array([[0.30]], dtype=float)

        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.P = solve_discrete_are(self.A_d, self.B_d, self.Q, self.R)
        self.K = np.linalg.solve(self.R + self.B_d.T @ self.P @ self.B_d, self.B_d.T @ self.P @ self.A_d)
        self.closed_loop_eigs = np.linalg.eigvals(self.A_d - self.B_d @ self.K)
        self.solve_times_ms: list[float] = []

    def reset(self) -> None:
        self.solve_times_ms = []

    def compute(self, x_hat: np.ndarray, x_ref: np.ndarray) -> float:
        t0 = time.perf_counter()
        err = x_hat - x_ref
        u_raw = float(-(self.K @ err)[0])
        u = float(np.clip(u_raw, -self.params.max_total_torque, self.params.max_total_torque))
        self.solve_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return u


class ConstrainedQPMPC:
    """Receding-horizon Linearized QP Model Predictive Controller with explicit torque constraints.

    Formulates the condensed finite-horizon quadratic program:
        min_U  0.5 * U^T H U + g(x_0, X_ref, u_prev)^T U
        s.t.   -tau_max <= U_k <= +tau_max,  k = 0..N-1

    Uses the infinite-horizon DARE matrix P as the terminal state cost for recursive stability,
    reference-trajectory preview across the N-step horizon, light slew-rate regularization, and
    a pre-factorized Cholesky ADMM solver with warm-starting for sub-millisecond solves.
    """

    def __init__(
        self,
        dt_mpc: float = 1.0 / 120.0,
        horizon: int = 32,
        params: RobotParams = DEFAULT_ROBOT,
        Q: np.ndarray | None = None,
        R: float = 0.22,
        R_du: float = 0.015,
        rho: float = 10.0,
        max_admm_iters: int = 50,
        tol: float = 1e-6,
    ) -> None:
        self.dt_mpc = float(dt_mpc)
        self.N = int(horizon)
        self.params = params
        self.u_max = float(params.max_total_torque)
        self.rho = float(rho)
        self.max_admm_iters = int(max_admm_iters)
        self.tol = float(tol)

        self.A_d, self.B_d = discrete_linear_model(dt=self.dt_mpc, params=params)
        if Q is None:
            Q = np.diag([42.0, 6.5, 280.0, 18.0])
        self.Q = np.asarray(Q, dtype=float)
        self.R_val = float(R)
        self.R_du = float(R_du)

        # Terminal cost from discrete algebraic Riccati equation
        self.P_term = solve_discrete_are(
            self.A_d, self.B_d, self.Q, np.array([[self.R_val]], dtype=float)
        )

        # Condensed prediction matrices: X = S_x * x0 + S_u * U  (dim: 4N)
        n = 4
        N = self.N
        self.S_x = np.zeros((n * N, n), dtype=float)
        self.S_u = np.zeros((n * N, N), dtype=float)

        A_pow = np.eye(n, dtype=float)
        for k in range(N):
            A_pow = A_pow @ self.A_d
            self.S_x[k * n : (k + 1) * n, :] = A_pow
            for j in range(k + 1):
                A_kj = np.linalg.matrix_power(self.A_d, k - j)
                self.S_u[k * n : (k + 1) * n, j] = (A_kj @ self.B_d)[:, 0]

        Q_blocks = [self.Q for _ in range(N - 1)] + [self.P_term]
        self.Q_bar = np.zeros((n * N, n * N), dtype=float)
        for k, Qk in enumerate(Q_blocks):
            self.Q_bar[k * n : (k + 1) * n, k * n : (k + 1) * n] = Qk

        D_u = np.eye(N, dtype=float)
        for k in range(1, N):
            D_u[k, k - 1] = -1.0
        self.e0 = np.zeros(N, dtype=float)
        self.e0[0] = 1.0

        H = (
            self.S_u.T @ self.Q_bar @ self.S_u
            + self.R_val * np.eye(N, dtype=float)
            + self.R_du * (D_u.T @ D_u)
        )
        self.H = 0.5 * (H + H.T)
        self.S_u_T_Q_bar = self.S_u.T @ self.Q_bar
        self._cho = cho_factor(self.H + self.rho * np.eye(N, dtype=float))

        self._z_warm = np.zeros(N, dtype=float)
        self._y_warm = np.zeros(N, dtype=float)
        self._u_prev = 0.0
        self.solve_times_ms: list[float] = []
        self.last_horizon_u = np.zeros(N, dtype=float)

    def reset(self) -> None:
        self._z_warm = np.zeros(self.N, dtype=float)
        self._y_warm = np.zeros(self.N, dtype=float)
        self._u_prev = 0.0
        self.solve_times_ms = []
        self.last_horizon_u = np.zeros(self.N, dtype=float)

    def solve_qp(self, x0: np.ndarray, X_ref_flat: np.ndarray) -> np.ndarray:
        """Solve box-constrained QP via warm-started ADMM and return optimal U (length N)."""
        free_err = self.S_x @ x0 - X_ref_flat
        g = self.S_u_T_Q_bar @ free_err - self.R_du * self._u_prev * self.e0

        z = self._z_warm.copy()
        y = self._y_warm.copy()
        u_max = self.u_max
        rho = self.rho

        for _ in range(self.max_admm_iters):
            u = cho_solve(self._cho, rho * (z - y) - g)
            z_new = np.clip(u + y, -u_max, u_max)
            r_prim = u - z_new
            r_dual = rho * (z_new - z)
            y += r_prim
            z = z_new
            if np.linalg.norm(r_prim) < self.tol and np.linalg.norm(r_dual) < self.tol:
                break

        self._z_warm = np.concatenate([z[1:], z[-1:]])
        self._y_warm = np.concatenate([y[1:], y[-1:]])
        self.last_horizon_u = z.copy()
        return z

    def compute(self, x_hat: np.ndarray, ref_horizon: np.ndarray) -> float:
        """Compute optimal torque command given current estimated state and (N, 4) reference preview."""
        t0 = time.perf_counter()
        X_ref_flat = np.asarray(ref_horizon, dtype=float).reshape(-1)
        U_opt = self.solve_qp(x_hat, X_ref_flat)
        u0 = float(np.clip(U_opt[0], -self.u_max, self.u_max))
        self._u_prev = u0
        self.solve_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return u0


class CascadedPIDController:
    """Well-tuned classic embedded Cascaded PID baseline.

    Outer loop: position + velocity PID -> desired chassis pitch reference (clamped to +/-12 deg).
    Inner loop: pitch angle + pitch rate PD -> total motor torque (clamped to +/-tau_max).
    """

    def __init__(
        self,
        dt: float,
        params: RobotParams = DEFAULT_ROBOT,
        kp_pos: float = 0.28,
        ki_pos: float = 0.04,
        kd_pos: float = 0.24,
        kp_pitch: float = 36.0,
        ki_pitch: float = 0.0,
        kd_pitch: float = 5.2,
        max_pitch_ref_deg: float = 12.0,
    ) -> None:
        self.dt = float(dt)
        self.params = params
        self.kp_pos = float(kp_pos)
        self.ki_pos = float(ki_pos)
        self.kd_pos = float(kd_pos)
        self.kp_pitch = float(kp_pitch)
        self.ki_pitch = float(ki_pitch)
        self.kd_pitch = float(kd_pitch)
        self.max_pitch_ref = float(np.deg2rad(max_pitch_ref_deg))

        self.int_pos = 0.0
        self.int_pitch = 0.0
        self.solve_times_ms: list[float] = []

    def reset(self) -> None:
        self.int_pos = 0.0
        self.int_pitch = 0.0
        self.solve_times_ms = []

    def compute(self, x_hat: np.ndarray, x_ref: np.ndarray) -> float:
        t0 = time.perf_counter()
        p, p_dot, theta, theta_dot = [float(v) for v in x_hat]
        p_ref, v_ref = float(x_ref[0]), float(x_ref[1])

        # Outer loop: positive position error -> lean forward (+theta_ref)
        e_pos = p_ref - p
        e_vel = v_ref - p_dot
        self.int_pos = float(np.clip(self.int_pos + e_pos * self.dt, -1.2, 1.2))
        theta_ref = self.kp_pos * e_pos + self.ki_pos * self.int_pos + self.kd_pos * e_vel
        theta_ref = float(np.clip(theta_ref, -self.max_pitch_ref, self.max_pitch_ref))

        # Inner loop: positive (theta - theta_ref) -> drive wheels forward (+tau)
        e_pitch = theta - theta_ref
        self.int_pitch = float(np.clip(self.int_pitch + e_pitch * self.dt, -0.2, 0.2))
        u_raw = self.kp_pitch * e_pitch + self.ki_pitch * self.int_pitch + self.kd_pitch * theta_dot
        u = float(np.clip(u_raw, -self.params.max_total_torque, self.params.max_total_torque))

        self.solve_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return u
