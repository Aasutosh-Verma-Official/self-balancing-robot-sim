"""Explicit nonlinear Euler-Lagrange dynamics and exact linearized state-space analysis."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm

from .config import DEFAULT_ROBOT, RobotParams


@dataclass(frozen=True)
class LinearSystemAnalysis:
    """Analytical properties of the linearized inverted pendulum on wheels."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    open_loop_poles: np.ndarray
    unstable_pole: float
    controllability_rank: int
    observability_rank_full: int
    observability_rank_minimal: int
    state_dim: int = 4

    def to_dict(self) -> dict:
        return {
            "state_order": ["p [m]", "p_dot [m/s]", "theta [rad]", "theta_dot [rad/s]"],
            "input_order": ["tau_total [N*m]"],
            "A_continuous": [[round(float(v), 6) for v in row] for row in self.A],
            "B_continuous": [[round(float(v), 6) for v in row] for row in self.B],
            "open_loop_poles": [round(float(np.real(p)), 6) for p in sorted(self.open_loop_poles, key=lambda z: float(np.real(z)))],
            "unstable_pole_rad_s": round(float(self.unstable_pole), 6),
            "controllability_rank": f"{self.controllability_rank}/{self.state_dim}",
            "observability_rank_full": f"{self.observability_rank_full}/{self.state_dim}",
            "observability_rank_minimal_p_theta": f"{self.observability_rank_minimal}/{self.state_dim}",
        }


def nonlinear_accelerations(
    state: np.ndarray,
    tau_total: float,
    params: RobotParams = DEFAULT_ROBOT,
    ext_force_x: float = 0.0,
) -> tuple[float, float]:
    """Compute exact (p_ddot, theta_ddot) from the 2-DOF Euler-Lagrange equations.

    Generalized coordinates:
        q = [p, theta]
        p     : forward horizontal wheel-axle position [m]
        theta : chassis pitch angle from vertical (+ leaning forward in +x) [rad]

    Generalized forces for total motor torque tau_total applied by chassis onto wheels:
        Q_p     = tau_total / r - (2*b_w / r^2) * p_dot + (2*b_w / r) * theta_dot + F_ext
        Q_theta = -tau_total + (2*b_w / r) * p_dot - 2*b_w * theta_dot + F_ext * l * cos(theta)
    """
    _, p_dot, theta, theta_dot = [float(v) for v in state]
    r = params.wheel_radius
    l = params.com_height
    m_b = params.chassis_mass
    m_w = params.wheel_mass
    i_w = params.wheel_inertia
    i_b = params.chassis_inertia_y
    b_w = params.wheel_damping
    g = params.gravity

    c_th = float(np.cos(theta))
    s_th = float(np.sin(theta))

    m11 = m_b + 2.0 * m_w + 2.0 * i_w / (r * r)
    m12 = m_b * l * c_th
    m22 = i_b + m_b * l * l

    q_p = (
        tau_total / r
        - (2.0 * b_w / (r * r)) * p_dot
        + (2.0 * b_w / r) * theta_dot
        + ext_force_x
    )
    q_th = (
        -tau_total
        + (2.0 * b_w / r) * p_dot
        - (2.0 * b_w) * theta_dot
        + ext_force_x * l * c_th
    )

    rhs1 = q_p + m_b * l * s_th * (theta_dot * theta_dot)
    rhs2 = q_th + m_b * g * l * s_th

    det = m11 * m22 - m12 * m12
    p_ddot = (m22 * rhs1 - m12 * rhs2) / det
    theta_ddot = (-m12 * rhs1 + m11 * rhs2) / det
    return float(p_ddot), float(theta_ddot)


def continuous_linear_model(
    params: RobotParams = DEFAULT_ROBOT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return exact continuous-time state-space matrices (A, B, C, D) around theta = 0."""
    r = params.wheel_radius
    l = params.com_height
    m_b = params.chassis_mass
    m_w = params.wheel_mass
    i_w = params.wheel_inertia
    i_b = params.chassis_inertia_y
    b_w = params.wheel_damping
    g = params.gravity

    m11 = m_b + 2.0 * m_w + 2.0 * i_w / (r * r)
    m12 = m_b * l
    m22 = i_b + m_b * l * l

    M0 = np.array([[m11, m12], [m12, m22]], dtype=float)
    M0_inv = np.linalg.inv(M0)

    # M0 * [p_ddot, theta_ddot]^T = K_pos * [p, theta]^T + D_vel * [p_dot, theta_dot]^T + G_u * tau
    K_pos = np.array([[0.0, 0.0], [0.0, m_b * g * l]], dtype=float)
    D_vel = np.array(
        [
            [-2.0 * b_w / (r * r), 2.0 * b_w / r],
            [2.0 * b_w / r, -2.0 * b_w],
        ],
        dtype=float,
    )
    G_u = np.array([[1.0 / r], [-1.0]], dtype=float)

    acc_pos = M0_inv @ K_pos
    acc_vel = M0_inv @ D_vel
    acc_u = M0_inv @ G_u

    # State x = [p, p_dot, theta, theta_dot]^T
    A = np.zeros((4, 4), dtype=float)
    A[0, 1] = 1.0
    A[1, 0] = acc_pos[0, 0]
    A[1, 1] = acc_vel[0, 0]
    A[1, 2] = acc_pos[0, 1]
    A[1, 3] = acc_vel[0, 1]
    A[2, 3] = 1.0
    A[3, 0] = acc_pos[1, 0]
    A[3, 1] = acc_vel[1, 0]
    A[3, 2] = acc_pos[1, 1]
    A[3, 3] = acc_vel[1, 1]

    B = np.array([[0.0], [acc_u[0, 0]], [0.0], [acc_u[1, 0]]], dtype=float)
    C = np.eye(4, dtype=float)
    D = np.zeros((4, 1), dtype=float)
    return A, B, C, D


def discrete_linear_model(
    dt: float,
    params: RobotParams = DEFAULT_ROBOT,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold discretization (A_d, B_d) via block matrix exponential."""
    A, B, _, _ = continuous_linear_model(params)
    n = A.shape[0]
    m = B.shape[1]
    M = np.zeros((n + m, n + m), dtype=float)
    M[:n, :n] = A * dt
    M[:n, n:] = B * dt
    E = expm(M)
    return E[:n, :n].copy(), E[:n, n:].copy()


def controllability_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Build Kalman controllability matrix [B, AB, ..., A^(n-1)B]."""
    n = A.shape[0]
    blocks = [B]
    cur = B
    for _ in range(1, n):
        cur = A @ cur
        blocks.append(cur)
    return np.hstack(blocks)


def observability_matrix(A: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Build Kalman observability matrix [C; CA; ...; CA^(n-1)]."""
    n = A.shape[0]
    blocks = [C]
    cur = C
    for _ in range(1, n):
        cur = cur @ A
        blocks.append(cur)
    return np.vstack(blocks)


def analyze_linear_system(params: RobotParams = DEFAULT_ROBOT) -> LinearSystemAnalysis:
    """Compute open-loop poles, controllability rank, and observability ranks."""
    A, B, C, D = continuous_linear_model(params)
    poles = np.linalg.eigvals(A)
    unstable_pole = float(np.max(np.real(poles)))

    ctrl_mat = controllability_matrix(A, B)
    ctrl_rank = int(np.linalg.matrix_rank(ctrl_mat))

    obs_full_rank = int(np.linalg.matrix_rank(observability_matrix(A, C)))
    C_min = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=float)
    obs_min_rank = int(np.linalg.matrix_rank(observability_matrix(A, C_min)))

    return LinearSystemAnalysis(
        A=A,
        B=B,
        C=C,
        D=D,
        open_loop_poles=poles,
        unstable_pole=unstable_pole,
        controllability_rank=ctrl_rank,
        observability_rank_full=obs_full_rank,
        observability_rank_minimal=obs_min_rank,
    )
