#!/usr/bin/env python3
"""Render synchronized 1280x720 3-panel PyBullet demo video with live HUD telemetry."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from self_balancing_robot.config import DEFAULT_ROBOT, DEFAULT_SCENARIO
from self_balancing_robot.simulator import run_controller_simulation


WIDTH = 1280
HEIGHT = 720
HEADER_H = 74
VIEW_H = 472
HUD_Y = HEADER_H + VIEW_H
HUD_H = HEIGHT - HUD_Y
PANEL_W = 426
FPS = 24


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _draw_centered_bar(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    frac: float,
    fill_rgb: tuple[int, int, int],
) -> None:
    """Draw a centered signed bar gauge for frac in [-1, 1]."""
    draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=4, fill=(30, 41, 59), outline=(71, 85, 105), width=1)
    mid = x0 + w // 2
    clamped = max(-1.0, min(1.0, frac))
    span = int(round(clamped * (w // 2 - 2)))
    if span > 0:
        draw.rectangle([mid, y0 + 2, mid + span, y0 + h - 2], fill=fill_rgb)
    elif span < 0:
        draw.rectangle([mid + span, y0 + 2, mid, y0 + h - 2], fill=fill_rgb)
    draw.line([(mid, y0), (mid, y0 + h)], fill=(226, 232, 240), width=2)


def _draw_progress_bar(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    val_frac: float,
    ref_frac: float,
    fill_rgb: tuple[int, int, int],
) -> None:
    draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=4, fill=(30, 41, 59), outline=(71, 85, 105), width=1)
    clamped = max(0.0, min(1.0, val_frac))
    fill_w = int(round(clamped * (w - 4)))
    if fill_w > 0:
        draw.rectangle([x0 + 2, y0 + 2, x0 + 2 + fill_w, y0 + h - 2], fill=fill_rgb)
    rx = x0 + 2 + int(round(max(0.0, min(1.0, ref_frac)) * (w - 4)))
    draw.line([(rx, y0 - 2), (rx, y0 + h + 2)], fill=(248, 250, 252), width=2)


def main() -> None:
    sc = DEFAULT_SCENARIO
    robot = DEFAULT_ROBOT
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / "self_balancing_robot_demo.mp4"

    print("Running 3 synchronized 240 Hz PyBullet simulations with 3D camera capture...")
    runs = {}
    for key in ("mpc", "lqr", "pid"):
        runs[key] = run_controller_simulation(
            key,
            robot=robot,
            scenario=sc,
            capture_frames=True,
            frame_width=PANEL_W,
            frame_height=VIEW_H,
            video_fps=FPS,
        )

    n_frames = min(len(runs["mpc"].frames), len(runs["lqr"].frames), len(runs["pid"].frames))
    frame_stride = max(1, int(round(sc.sim_hz / FPS)))

    font_title = _load_font(20, bold=True)
    font_sub = _load_font(14, bold=False)
    font_badge = _load_font(15, bold=True)
    font_pill = _load_font(13, bold=True)
    font_hud = _load_font(13, bold=False)
    font_hud_b = _load_font(14, bold=True)

    panel_meta = [
        ("mpc", "QP MPC + KALMAN IMU", (16, 185, 129), "120 Hz QP (~1.0 ms)"),
        ("lqr", "DISCRETE LQR + KALMAN", (59, 130, 246), "240 Hz DARE (~0.005 ms)"),
        ("pid", "CASCADED PID + COMP.", (245, 158, 11), "240 Hz Classic (~0.013 ms)"),
    ]
    panel_x = [0, 427, 854]

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-profile:v",
        "main",
        "-level",
        "3.1",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "27",
        "-preset",
        "slow",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    for fi in range(n_frames):
        sim_idx = min(fi * frame_stride, sc.num_steps - 1)
        t = float(runs["mpc"].times[sim_idx])
        f_ext = float(sc.external_force_x(t))
        phase_text = sc.phase_label(t)

        canvas = Image.new("RGB", (WIDTH, HEIGHT), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)

        # Top header bar
        draw.rectangle([0, 0, WIDTH, HEADER_H], fill=(15, 23, 42))
        draw.text((18, 12), "Self-Balancing Robot: QP MPC vs. Discrete LQR vs. Cascaded PID", fill=(248, 250, 252), font=font_title)
        draw.text((18, 42), "240 Hz PyBullet  |  MPU6050 Noisy IMU + Bias  |  Motor Limit ±2.40 N·m  |  seed=42", fill=(148, 163, 184), font=font_sub)

        # Phase pill + timer on right
        is_push = abs(f_ext) > 1e-6
        pill_bg = (220, 38, 38) if is_push else (30, 41, 59)
        pill_outline = (248, 113, 113) if is_push else (71, 85, 105)
        draw.rounded_rectangle([770, 14, 1142, 58], radius=8, fill=pill_bg, outline=pill_outline, width=2)
        draw.text((784, 28), phase_text, fill=(255, 255, 255), font=font_pill)
        draw.rounded_rectangle([1152, 14, 1264, 58], radius=8, fill=(30, 41, 59), outline=(71, 85, 105), width=1)
        draw.text((1166, 28), f"t = {t:5.2f} s", fill=(226, 232, 240), font=font_badge)

        # Paste 3D panels and draw HUD cards
        for idx, (key, title, accent, rate_txt) in enumerate(panel_meta):
            x0 = panel_x[idx]
            run = runs[key]
            frame_img = Image.fromarray(run.frames[fi])
            canvas.paste(frame_img, (x0, HEADER_H))

            # Top colored accent bar on viewport
            draw.rectangle([x0, HEADER_H, x0 + PANEL_W, HEADER_H + 5], fill=accent)

            # Viewport title badge
            draw.rounded_rectangle([x0 + 10, HEADER_H + 12, x0 + 258, HEADER_H + 42], radius=6, fill=(15, 23, 42))
            draw.text((x0 + 18, HEADER_H + 19), title, fill=accent, font=font_badge)

            # Status pill (BALANCED vs FELL)
            fell_now = (not run.survived) and (run.fall_time is not None) and (t >= run.fall_time)
            if fell_now:
                st_bg = (220, 38, 38)
                st_txt = f"FELL @ {run.fall_time:.2f}s"
            else:
                st_bg = (21, 128, 61)
                st_txt = "BALANCED"
            draw.rounded_rectangle([x0 + PANEL_W - 128, HEADER_H + 12, x0 + PANEL_W - 10, HEADER_H + 42], radius=6, fill=st_bg)
            draw.text((x0 + PANEL_W - 118, HEADER_H + 19), st_txt, fill=(255, 255, 255), font=font_pill)

            # Push impulse overlay banner inside viewport
            if is_push:
                arrow_str = f"PUSH +{abs(f_ext):.0f} N  >>>" if f_ext > 0 else f"<<<  PUSH -{abs(f_ext):.0f} N"
                draw.rounded_rectangle([x0 + 96, HEADER_H + 52, x0 + PANEL_W - 96, HEADER_H + 80], radius=6, fill=(220, 38, 38))
                draw.text((x0 + 132, HEADER_H + 59), arrow_str, fill=(255, 255, 255), font=font_badge)

            # Bottom HUD panel
            draw.rectangle([x0, HUD_Y, x0 + PANEL_W, HEIGHT], fill=(17, 24, 39))
            draw.line([(x0, HUD_Y), (x0 + PANEL_W, HUD_Y)], fill=accent, width=3)

            pitch_deg = math.degrees(float(run.pitch_rad[sim_idx]))
            pos_m = float(run.pos_x[sim_idx])
            ref_m = float(run.ref_x[sim_idx])
            tau_nm = float(run.torque_cmd[sim_idx])
            sat_pct = abs(tau_nm) / robot.max_total_torque

            # Row 1: Pitch angle + centered gauge
            pitch_color = (248, 113, 113) if abs(pitch_deg) > 18.0 else accent
            draw.text((x0 + 14, HUD_Y + 14), f"Pitch θ: {pitch_deg:+6.2f}°", fill=(241, 245, 249), font=font_hud_b)
            _draw_centered_bar(draw, x0 + 168, HUD_Y + 14, 242, 18, pitch_deg / 25.0, pitch_color)

            # Row 2: Position tracking + progress bar (-0.2 m to 2.0 m mapped to 0..1)
            draw.text((x0 + 14, HUD_Y + 46), f"Pos x: {pos_m:+5.2f} m (ref {ref_m:.2f})", fill=(226, 232, 240), font=font_hud)
            _draw_progress_bar(draw, x0 + 196, HUD_Y + 46, 214, 16, (pos_m + 0.2) / 2.2, (ref_m + 0.2) / 2.2, accent)

            # Row 3: Motor torque + saturation gauge
            tau_col = (239, 68, 68) if sat_pct >= 0.90 else ((245, 158, 11) if sat_pct >= 0.65 else accent)
            sat_tag = " [SAT]" if sat_pct >= 0.98 else ""
            draw.text((x0 + 14, HUD_Y + 78), f"Torque: {tau_nm:+5.2f} / 2.40 N·m{sat_tag}", fill=(226, 232, 240), font=font_hud)
            _draw_centered_bar(draw, x0 + 216, HUD_Y + 78, 194, 16, tau_nm / robot.max_total_torque, tau_col)

            # Row 4: Footer specs
            draw.line([(x0 + 14, HUD_Y + 110), (x0 + PANEL_W - 14, HUD_Y + 110)], fill=(51, 65, 85), width=1)
            m = run.metrics
            draw.text((x0 + 14, HUD_Y + 118), f"Rate & Latency: {rate_txt}", fill=(148, 163, 184), font=font_hud)
            draw.text(
                (x0 + 14, HUD_Y + 142),
                f"Run RMSE: θ={m['pitch_rmse_deg']:.2f}°  |  x={m['position_rmse_cm']:.1f} cm  |  Falls={m['falls']}",
                fill=(203, 213, 225),
                font=font_hud,
            )

        # Crisp vertical dividers
        draw.line([(426, HEADER_H), (426, HEIGHT)], fill=(51, 65, 85), width=2)
        draw.line([(853, HEADER_H), (853, HEIGHT)], fill=(51, 65, 85), width=2)

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret}:\n{stderr_out}")

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"Rendered {out_mp4} ({n_frames} frames @ {FPS} fps, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
