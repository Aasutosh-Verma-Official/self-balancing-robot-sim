#!/usr/bin/env python3
"""Run the deterministic 240 Hz self-balancing robot benchmark and write outputs/benchmark_metrics.json."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from self_balancing_robot.simulator import run_full_benchmark


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload, _, _ = run_full_benchmark()
    out_path = out_dir / "benchmark_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Saved verified metrics -> {out_path}")
    print("\n--- Linear System Analysis ---")
    ls = payload["linear_system"]
    print(f"Open-loop poles: {ls['open_loop_poles']} (unstable: +{ls['unstable_pole_rad_s']} rad/s)")
    print(
        f"Controllability: {ls['controllability_rank']} | "
        f"Observability (full): {ls['observability_rank_full']} | "
        f"Observability ([p, theta]): {ls['observability_rank_minimal_p_theta']}"
    )

    print("\n--- IMU Sensor Fusion (15.0 s, 240 Hz) ---")
    for name, m in payload["imu_sensor_fusion"].items():
        extra = f" | Bias final err: {m['gyro_bias_final_error_deg_s']} deg/s" if "gyro_bias_final_error_deg_s" in m else ""
        print(f"{name:22s}: RMSE={m['pitch_rmse_deg']:6.3f} deg | Max={m['pitch_max_error_deg']:6.3f} deg{extra}")

    print("\n--- Controller Benchmark (seed=42, tau_max=2.40 N*m) ---")
    for key, m in payload["controllers"].items():
        print(
            f"{key.upper():4s} | Survived={str(m['survived']):5s} | "
            f"Pitch RMSE={m['pitch_rmse_deg']:6.3f} deg | Pos RMSE={m['position_rmse_cm']:5.2f} cm | "
            f"Push2 Peak={m['push2_peak_pitch_deg']:6.2f} deg | Solve={m['mean_solve_ms']:.4f} ms"
        )


if __name__ == "__main__":
    main()
