# Control & State-Estimation Architecture

This document explains the mathematical model, sensor fusion equations, and controller designs used in `self-balancing-robot-sim`.

---

## 1. Nonlinear Euler-Lagrange Dynamics

The robot is an **underactuated** two-degree-of-freedom mechanical system: two generalized coordinates are controlled by a single net drive input (total wheel motor torque $\tau$).

- **Generalized coordinates:** $q = [p, \theta]^T$, where $p$ is the forward wheel-axle position (m) and $\theta$ is the chassis pitch angle from vertical (rad, positive leaning forward in $+x$).
- **Kinetic energy ($T$):** Combines wheel translation and spin ($M_{w,\text{eff}} = 2m_w + 2I_w/r^2$) with chassis translation and rotation about its center of mass located at height $l = 0.22\text{ m}$ above the wheel axle:
  $$T = \frac{1}{2}(M_b + M_{w,\text{eff}})\dot{p}^2 + M_b l \cos(\theta)\dot{p}\dot{\theta} + \frac{1}{2}(I_b + M_b l^2)\dot{\theta}^2$$
- **Potential energy ($V$):** $V = M_b g l \cos(\theta)$.
- **Generalized forces:** Total motor torque $\tau$ acts between the chassis and the wheels across relative angle $(p/r - \theta)$, so virtual work gives $Q_p = \tau/r - (2b_w/r^2)\dot{p} + (2b_w/r)\dot{\theta} + F_{\text{ext}}$ and $Q_\theta = -\tau + (2b_w/r)\dot{p} - 2b_w\dot{\theta} + F_{\text{ext}} l \cos(\theta)$.

Notice the physical **non-minimum-phase** coupling: applying $+\tau$ drives the wheels forward ($\ddot{p} > 0$) while the reaction torque pitches the chassis backward ($\ddot{\theta} < 0$). To move forward from rest, the controller must first nudge the wheels briefly backward so the body leans forward, then accelerate underneath the falling mass.

---

## 2. Linearized 4-State Model & Structural Analysis

Linearizing around the upright equilibrium $x = [p, \dot{p}, \theta, \dot{\theta}]^T = 0$, $\tau = 0$ yields $\dot{x} = A x + B \tau$, $y = C x + D \tau$.

- **Open-loop poles:** $\{-10.764,\; -0.943,\; 0.000,\; +7.706\}\text{ rad/s}$. The real right-half-plane pole at $+7.706\text{ rad/s}$ confirms the open-loop plant is exponentially unstable (a small tilt grows by $e^1$ roughly every $0.13\text{ s}$ without active feedback).
- **Controllability:** The Kalman controllability matrix $[B,\; AB,\; A^2B,\; A^3B]$ has full rank **4/4**, proving a single wheel-torque input can stabilize both chassis pitch and horizontal position.
- **Observability:** The observability matrix has full rank **4/4** both for full-state measurement ($C = I_4$) and for minimal position + pitch sensing ($C = [e_1^T; e_3^T]$).

---

## 3. MPU6050 IMU Model & 2-State Kalman Filter

A real MEMS IMU (such as an MPU6050) has two complementary failure modes:
1. **Gyroscope bias drift:** Integrating a biased angular-rate reading ($b_g \approx 2.58\text{ deg/s}$ plus random walk) drifts linearly over time ($37.68^\circ$ over 15 s).
2. **Accelerometer dynamic corruption:** An accelerometer measures specific force ($a_{\text{world}} - g_{\text{world}}$), not pure gravity. During waypoint ramps or lateral pushes, horizontal chassis acceleration and lever-arm angular acceleration create large false tilt spikes (up to $84.26^\circ$).

The **2-State Linear Kalman Filter** tracks $x_{\text{kf}} = [\theta, b_g]^T$:
- **Predict:** $\hat{\theta}_k^- = \hat{\theta}_{k-1} + (y_{\text{gyro}} - \hat{b}_{g,k-1})\Delta t$, $\hat{b}_{g,k}^- = \hat{b}_{g,k-1}$.
- **Adaptive measurement update:** Measures $\theta_{\text{accel}} = \text{atan2}(-f_{bx}, f_{bz})$ with gravity-norm adaptive measurement variance $R_{\text{eff}} = R_0 \left(1 + 35\left(\frac{\|f_b\| - g}{g}\right)^2\right)$, automatically trusting the gyroscope during high-acceleration pushes while locking onto gravity during steady motion. Covariance is updated in **Joseph form** to guarantee symmetry and positive definiteness.

---

## 4. Controllers Compared

1. **Constrained QP MPC (120 Hz, $N = 32$, ADMM):**
   Minimizes finite-horizon tracking cost with the infinite-horizon DARE matrix $P$ as terminal cost, explicit reference-trajectory preview across the next $0.267\text{ s}$, slew-rate smoothing, and hard motor torque box constraints $-2.40 \le u_k \le +2.40\text{ N}\cdot\text{m}$. Pre-factorized Cholesky ADMM with warm-starting solves each QP in under $1.0\text{ ms}$.
2. **Infinite-Horizon Discrete LQR (240 Hz, DARE):**
   Solves the discrete algebraic Riccati equation offline for constant gain $K$. Every control step is a single 4-element dot product ($\sim 5.1\,\mu\text{s}$), making it ideal for constrained microcontrollers, with torque clipped post-hoc to $\pm 2.40\text{ N}\cdot\text{m}$.
3. **Cascaded PID + Complementary Filter (240 Hz):**
   Classic embedded baseline pairing a first-order complementary filter ($\alpha = 0.992$) with an outer position-to-pitch loop (clamped to $\pm 12^\circ$) and an inner pitch PD loop.
