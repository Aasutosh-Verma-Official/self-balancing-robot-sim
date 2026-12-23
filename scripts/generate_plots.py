#!/usr/bin/env python3
"""Generate 3 publication-quality 300 DPI PNG analysis plots and synced benchmark_metrics.json."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from self_balancing_robot.config import DEFAULT_SCENARIO
from self_balancing_robot.simulator import run_full_benchmark


PALETTE = {
    "mpc": "#0F9D68",
    "lqr": "#2563EB",
    "pid": "#E67E22",
    "true": "#1E293B",
    "gyro": "#DC2626",
    "accel": "#94A3B8",
    "push": "#EF4444",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
        }
    )


def plot_imu_sensor_fusion(imu_bench: dict, out_path: Path) -> None:
    tr = imu_bench["traces"]
    met = imu_bench["metrics"]
    t = tr["times"]

    fig = plt.figure(figsize=(13.0, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.38, wspace=0.26)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, tr["raw_accel_theta_deg"], color=PALETTE["accel"], lw=0.75, alpha=0.55, label="Raw Accelerometer")
    ax1.plot(t, tr["raw_gyro_theta_deg"], color=PALETTE["gyro"], lw=1.35, ls="--", label="Raw Gyro Integration")
    ax1.plot(t, tr["complementary_theta_deg"], color=PALETTE["pid"], lw=1.35, label="Complementary Filter")
    ax1.plot(t, tr["kalman_theta_deg"], color=PALETTE["mpc"], lw=1.8, label="2-State Kalman Filter")
    ax1.plot(t, tr["true_theta_deg"], color=PALETTE["true"], lw=1.2, ls=":", label="Ground Truth Pitch")
    ax1.set_ylim(-28, 42)
    ax1.set_xlim(0, 15.0)
    ax1.set_title("A. Pitch Angle Estimation Under Dynamic Acceleration & Pushes")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Pitch Angle [deg]")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=8.0, ncol=2)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, tr["true_bias_deg_s"], color=PALETTE["true"], lw=2.0, ls="--", label="True MPU6050 Gyro Bias")
    ax2.plot(t, tr["kalman_bias_deg_s"], color=PALETTE["mpc"], lw=2.0, label="Kalman Estimated Bias")
    ax2.fill_between(
        t,
        tr["true_bias_deg_s"] - 0.25,
        tr["true_bias_deg_s"] + 0.25,
        color=PALETTE["mpc"],
        alpha=0.12,
        label="±0.25 deg/s Convergence Band",
    )
    ax2.set_xlim(0, 15.0)
    ax2.set_ylim(-0.3, 3.3)
    ax2.set_title("B. Online Gyroscope Bias Identification (Kalman State 2)")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Gyro Bias [deg/s]")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=8.3)
    kf_m = met["kalman_filter"]
    ax2.text(
        0.52,
        0.42,
        f"Initial guess: 0.00 deg/s\nFinal 3 s RMSE: {kf_m['gyro_bias_rmse_final_3s_deg_s']:.3f} deg/s\nFinal error: {kf_m['gyro_bias_final_error_deg_s']:.3f} deg/s",
        transform=ax2.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFFFF", edgecolor="#0F9D68", lw=1.0),
    )

    ax3 = fig.add_subplot(gs[1, :])
    labels = ["2-State Kalman\nFilter", "Complementary\nFilter", "Raw\nAccelerometer", "Raw Gyro\nIntegration"]
    keys = ["kalman_filter", "complementary_filter", "raw_accelerometer", "raw_gyro_integration"]
    rmses = [met[k]["pitch_rmse_deg"] for k in keys]
    maxes = [met[k]["pitch_max_error_deg"] for k in keys]

    x = np.arange(len(labels))
    w = 0.34
    bars1 = ax3.bar(
        x - w / 2,
        rmses,
        width=w,
        color=[PALETTE["mpc"], PALETTE["pid"], PALETTE["accel"], PALETTE["gyro"]],
        edgecolor="#1E293B",
        lw=0.7,
        label="Pitch RMSE [deg]",
    )
    bars2 = ax3.bar(
        x + w / 2,
        maxes,
        width=w,
        color=["#6EE7B7", "#FCD34D", "#CBD5E1", "#FCA5A5"],
        edgecolor="#1E293B",
        lw=0.7,
        hatch="//",
        label="Max Pitch Error [deg]",
    )

    for b in bars1:
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.2f}°", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    for b in bars2:
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.2f}°", ha="center", va="bottom", fontsize=8.5)

    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=9.5)
    ax3.set_ylabel("Error [deg]")
    ax3.set_ylim(0, max(maxes) * 1.18)
    ax3.set_title("C. MPU6050 Pitch Fusion Accuracy Comparison (240 Hz, 15.0 s, seed=42)")
    ax3.grid(True, axis="y")
    ax3.legend(loc="upper left", fontsize=9.0)

    fig.suptitle(
        "IMU Sensor Fusion Benchmark: 2-State Kalman Filter vs. Complementary & Raw Sensors",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.90, bottom=0.08, left=0.07, right=0.97)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_controller_trajectories(results: dict, out_path: Path) -> None:
    sc = DEFAULT_SCENARIO
    fig, axes = plt.subplots(3, 1, figsize=(13.0, 9.6), dpi=300, sharex=True)

    def _shade_phases(ax) -> None:
        ax.axvspan(sc.push_1.start_time, sc.push_1.end_time, color=PALETTE["push"], alpha=0.22, zorder=0)
        ax.axvspan(sc.push_2.start_time, sc.push_2.end_time, color=PALETTE["push"], alpha=0.28, zorder=0)
        ax.axvline(sc.waypoint_start_time, color="#64748B", ls=":", lw=0.9)
        ax.axvline(sc.waypoint_end_time, color="#64748B", ls=":", lw=0.9)
        ax.axvline(sc.hold_phase_start, color="#64748B", ls=":", lw=0.9)

    ax = axes[0]
    _shade_phases(ax)
    for key, label in [
        ("mpc", "Constrained QP MPC + Kalman"),
        ("lqr", "Discrete LQR (DARE) + Kalman"),
        ("pid", "Cascaded PID + Complementary"),
    ]:
        r = results[key]
        pitch_deg = np.rad2deg(r.pitch_rad)
        if not r.survived and r.fall_time is not None:
            mask = r.times <= r.fall_time
            ax.plot(r.times[mask], pitch_deg[mask], color=PALETTE[key], lw=1.7, label=f"{label} (Fell @ {r.fall_time:.2f} s)")
            idx = int(np.argmin(np.abs(r.times - r.fall_time)))
            ax.scatter([r.times[idx]], [pitch_deg[idx]], color=PALETTE["gyro"], s=65, zorder=6, marker="X")
            ax.annotate(
                f"PID Fall (45° @ {r.fall_time:.2f} s)",
                xy=(r.times[idx], pitch_deg[idx]),
                xytext=(r.times[idx] + 0.55, 42.0),
                fontsize=8.2,
                fontweight="bold",
                color="#B91C1C",
                arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
            )
        else:
            ax.plot(r.times, pitch_deg, color=PALETTE[key], lw=1.9 if key == "mpc" else 1.5, label=label)
    ax.axhline(0.0, color="#334155", lw=0.8, ls="--", alpha=0.6)
    ax.axhline(45.0, color="#DC2626", lw=0.85, ls=":", alpha=0.7)
    ax.set_ylim(-24, 54)
    ax.set_ylabel("Pitch Angle [deg]")
    ax.set_title("A. Chassis Pitch Stability & Push-Recovery Response (Initial 11° Tilt + Dual Pushes)")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8.6, ncol=3)
    ax.text(1.5, 46.8, "Phase 1: Tilt Recovery", ha="center", fontsize=8.3, color="#475569", fontweight="bold")
    ax.text(4.5, 46.8, "Phase 2: Waypoint Ramp", ha="center", fontsize=8.3, color="#475569", fontweight="bold")
    ax.text(8.1, 37.5, "Push 1\n(+16 N)", ha="center", fontsize=8.0, color="#B91C1C", fontweight="bold")
    ax.text(9.65, 37.5, "Push 2\n(-32 N)", ha="center", fontsize=8.0, color="#B91C1C", fontweight="bold")
    ax.text(13.75, 46.8, "Phase 4: Hold", ha="center", fontsize=8.3, color="#475569", fontweight="bold")

    ax = axes[1]
    _shade_phases(ax)
    ref_t = results["mpc"].times
    ax.plot(ref_t, results["mpc"].ref_x, color=PALETTE["true"], lw=1.6, ls="--", label="Reference x_ref(t)")
    for key, label in [("mpc", "QP MPC"), ("lqr", "Discrete LQR"), ("pid", "Cascaded PID")]:
        r = results[key]
        if not r.survived and r.fall_time is not None:
            mask = r.times <= r.fall_time
            ax.plot(r.times[mask], r.pos_x[mask], color=PALETTE[key], lw=1.6, label=label)
        else:
            ax.plot(r.times, r.pos_x, color=PALETTE[key], lw=1.9 if key == "mpc" else 1.5, label=label)
    ax.set_ylim(-0.35, 2.25)
    ax.set_ylabel("Wheel Position [m]")
    ax.set_title("B. Smooth Waypoint Tracking (0.00 m -> 1.50 m) & Post-Push Station-Keeping")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.8, ncol=4)

    ax = axes[2]
    _shade_phases(ax)
    for key, label in [("mpc", "QP MPC"), ("lqr", "Discrete LQR"), ("pid", "Cascaded PID")]:
        r = results[key]
        if not r.survived and r.fall_time is not None:
            mask = r.times <= r.fall_time
            ax.plot(r.times[mask], r.torque_cmd[mask], color=PALETTE[key], lw=1.3, alpha=0.85, label=label)
        else:
            ax.plot(r.times, r.torque_cmd, color=PALETTE[key], lw=1.5 if key == "mpc" else 1.25, alpha=0.9, label=label)
    ax.axhline(2.40, color=PALETTE["gyro"], lw=1.2, ls="--", label="Actuator Limit (±2.40 N·m)")
    ax.axhline(-2.40, color=PALETTE["gyro"], lw=1.2, ls="--")
    ax.set_ylim(-2.85, 2.85)
    ax.set_xlim(0.0, 15.0)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Total Motor Torque [N·m]")
    ax.set_title("C. Total Wheel Motor Torque & Explicit Actuator Saturation Bounds (±2.40 N·m)")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8.8, ncol=4)

    fig.suptitle(
        "Self-Balancing Robot Control Benchmark: QP MPC vs. Discrete LQR vs. Cascaded PID (240 Hz PyBullet)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.925, bottom=0.06, left=0.07, right=0.98, hspace=0.28)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_benchmark_summary(payload: dict, out_path: Path) -> None:
    ctrl = payload["controllers"]
    ls = payload["linear_system"]
    keys = ["mpc", "lqr", "pid"]
    names = ["QP MPC\n+ Kalman", "Discrete LQR\n+ Kalman", "Cascaded PID\n+ Comp. Filter"]
    colors = [PALETTE["mpc"], PALETTE["lqr"], PALETTE["pid"]]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=300)

    ax = axes[0, 0]
    x = np.arange(3)
    w = 0.34
    pitch_rmse = [ctrl[k]["pitch_rmse_deg"] for k in keys]
    push1_peak = [ctrl[k]["push1_peak_pitch_deg"] for k in keys]
    b1 = ax.bar(x - w / 2, pitch_rmse, width=w, color=colors, edgecolor="#1E293B", lw=0.7, label="Full-Run Pitch RMSE [deg]")
    b2 = ax.bar(x + w / 2, push1_peak, width=w, color=colors, alpha=0.45, edgecolor="#1E293B", lw=0.7, hatch="//", label="Push 1 (+16 N) Peak Tilt [deg]")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.9, f"{h:.2f}°", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Angle [deg]")
    ax.set_ylim(0, max(pitch_rmse + push1_peak) * 1.18)
    ax.set_title("A. Pitch Stability & Moderate Push Rejection")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.4)

    ax = axes[0, 1]
    pos_rmse = [ctrl[k]["position_rmse_cm"] for k in keys]
    hold_pos = [ctrl[k]["hold_position_rmse_cm"] for k in keys]
    b1 = ax.bar(x - w / 2, pos_rmse, width=w, color=colors, edgecolor="#1E293B", lw=0.7, label="Full-Run Position RMSE [cm]")
    b2 = ax.bar(x + w / 2, hold_pos, width=w, color=colors, alpha=0.45, edgecolor="#1E293B", lw=0.7, hatch="//", label="Phase 4 Hold Pos RMSE [cm]")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Position Error [cm]")
    ax.set_ylim(0, max(pos_rmse + hold_pos) * 1.18)
    ax.set_title("B. Waypoint Tracking & Station-Keeping Accuracy")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.4)

    ax = axes[1, 0]
    mean_ms = [ctrl[k]["mean_solve_ms"] for k in keys]
    p95_ms = [ctrl[k]["p95_solve_ms"] for k in keys]
    b1 = ax.bar(x - w / 2, mean_ms, width=w, color=colors, edgecolor="#1E293B", lw=0.7, label="Mean Solve Time [ms]")
    b2 = ax.bar(x + w / 2, p95_ms, width=w, color=colors, alpha=0.45, edgecolor="#1E293B", lw=0.7, hatch="//", label="p95 Solve Time [ms]")
    ax.axhline(8.33, color=PALETTE["gyro"], ls="--", lw=1.2, label="120 Hz Real-Time Budget (8.33 ms)")
    ax.set_yscale("log")
    ax.set_ylim(0.001, 35.0)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h * 1.28, f"{h:.3f}" if h >= 0.05 else f"{h:.4f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Compute Time per Step [ms] (log)")
    ax.set_title("C. Embedded Compute vs. Optimization Latency Trade-Off")
    ax.grid(True, axis="y", which="both", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.0)

    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("D. Verified Scorecard & Linear System Properties", pad=10)
    rows = [
        ["Metric", "QP MPC", "Discrete LQR", "Cascaded PID"],
        ["Survived / Falls", "Yes (0)", "Yes (0)", f"No (1 @ {ctrl['pid']['fall_time_s']:.2f}s)"],
        ["Push 2 Peak Tilt", f"{ctrl['mpc']['push2_peak_pitch_deg']:.2f}°", f"{ctrl['lqr']['push2_peak_pitch_deg']:.2f}°", "Fell (>45°)"],
        ["Push 2 Settle Time", f"{ctrl['mpc']['push2_settling_time_s']:.2f} s", f"{ctrl['lqr']['push2_settling_time_s']:.2f} s", "N/A"],
        ["RMS Motor Torque", f"{ctrl['mpc']['rms_torque_nm']:.3f} N·m", f"{ctrl['lqr']['rms_torque_nm']:.3f} N·m", f"{ctrl['pid']['rms_torque_nm']:.3f} N·m"],
        ["Mean Solve Time", f"{ctrl['mpc']['mean_solve_ms']:.3f} ms", f"{ctrl['lqr']['mean_solve_ms']:.4f} ms", f"{ctrl['pid']['mean_solve_ms']:.4f} ms"],
    ]
    tbl = ax.table(
        cellText=rows[1:],
        colLabels=rows[0],
        colWidths=[0.30, 0.21, 0.23, 0.26],
        loc="upper center",
        cellLoc="center",
        bbox=[0.0, 0.28, 1.0, 0.68],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        elif c == 0:
            cell.set_facecolor("#F1F5F9")
            cell.set_text_props(fontweight="bold")
        else:
            cell.set_facecolor("#FFFFFF")

    ax.text(
        0.5,
        0.10,
        f"Linearized 4-State Plant (A, B, C, D):  Unstable Open-Loop Pole = +{ls['unstable_pole_rad_s']:.3f} rad/s\n"
        f"Controllability Rank = {ls['controllability_rank']}   |   Observability Rank = {ls['observability_rank_full']} (Full) & {ls['observability_rank_minimal_p_theta']} ([p, θ])",
        ha="center",
        va="center",
        fontsize=8.4,
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9),
    )

    fig.suptitle(
        "Quantitative Control Benchmark Summary (240 Hz PyBullet, seed=42, τ_max = 2.40 N·m)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.90, bottom=0.08, left=0.07, right=0.97, hspace=0.36, wspace=0.24)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    _configure_style()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload, results, imu_bench = run_full_benchmark()

    # Write benchmark_metrics.json from the exact same run as the plots
    metrics_path = out_dir / "benchmark_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    p1 = out_dir / "imu_sensor_fusion_comparison.png"
    p2 = out_dir / "controller_push_recovery_comparison.png"
    p3 = out_dir / "control_benchmark_summary.png"

    plot_imu_sensor_fusion(imu_bench, p1)
    plot_controller_trajectories(results, p2)
    plot_benchmark_summary(payload, p3)
    print(f"Synced metrics & 3 plots:\n  {metrics_path}\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
