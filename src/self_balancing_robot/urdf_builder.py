"""Procedural URDF generator for the 3D two-wheeled self-balancing inverted pendulum robot."""

from __future__ import annotations

from pathlib import Path
from .config import DEFAULT_ROBOT, RobotParams


def build_robot_urdf(
    params: RobotParams = DEFAULT_ROBOT,
    accent_rgba: tuple[float, float, float, float] = (0.10, 0.78, 0.52, 1.0),
) -> str:
    """Return a physically exact URDF XML string matching RobotParams."""
    r = params.wheel_radius
    w_w = params.wheel_width
    half_track = 0.5 * params.track_width
    m_w = params.wheel_mass
    i_w = params.wheel_inertia
    i_w_rad = 0.25 * m_w * r * r + (1.0 / 12.0) * m_w * w_w * w_w

    m_b = params.chassis_mass
    l = params.com_height
    ix = params.chassis_inertia_x
    iy = params.chassis_inertia_y
    iz = params.chassis_inertia_z
    b_w = params.wheel_damping

    ar, ag, ab, aa = accent_rgba
    accent_str = f"{ar:.3f} {ag:.3f} {ab:.3f} {aa:.3f}"

    def _wheel_xml(side: str, y_offset: float) -> str:
        spoke_y = 0.5 * w_w + 0.002 if y_offset > 0 else -(0.5 * w_w + 0.002)
        spoke_y_in = -(0.5 * w_w + 0.002) if y_offset > 0 else (0.5 * w_w + 0.002)
        spoke_len = 1.62 * r
        return f"""
  <link name="{side}_wheel">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{m_w:.6f}"/>
      <inertia ixx="{i_w_rad:.6f}" ixy="0" ixz="0" iyy="{i_w:.6f}" iyz="0" izz="{i_w_rad:.6f}"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0" rpy="1.57079632679 0 0"/>
      <geometry>
        <cylinder radius="{r:.6f}" length="{w_w:.6f}"/>
      </geometry>
    </collision>
    <visual>
      <origin xyz="0 0 0" rpy="1.57079632679 0 0"/>
      <geometry>
        <cylinder radius="{r:.6f}" length="{w_w:.6f}"/>
      </geometry>
      <material name="tire_rubber">
        <color rgba="0.14 0.15 0.18 1.0"/>
      </material>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="1.57079632679 0 0"/>
      <geometry>
        <cylinder radius="{0.58 * r:.6f}" length="{w_w + 0.003:.6f}"/>
      </geometry>
      <material name="wheel_hub">
        <color rgba="0.78 0.82 0.87 1.0"/>
      </material>
    </visual>
    <visual>
      <origin xyz="0 {spoke_y:.6f} 0" rpy="0 0 0"/>
      <geometry>
        <box size="{spoke_len:.6f} 0.004 0.015"/>
      </geometry>
      <material name="spoke_accent">
        <color rgba="{accent_str}"/>
      </material>
    </visual>
    <visual>
      <origin xyz="0 {spoke_y:.6f} 0" rpy="0 0 0"/>
      <geometry>
        <box size="0.015 0.004 {spoke_len:.6f}"/>
      </geometry>
      <material name="spoke_white">
        <color rgba="0.95 0.97 1.0 1.0"/>
      </material>
    </visual>
    <visual>
      <origin xyz="0 {spoke_y_in:.6f} 0" rpy="0 0 0"/>
      <geometry>
        <box size="{spoke_len:.6f} 0.004 0.014"/>
      </geometry>
      <material name="spoke_accent_in">
        <color rgba="{accent_str}"/>
      </material>
    </visual>
  </link>

  <joint name="{side}_wheel_joint" type="continuous">
    <parent link="base_link"/>
    <child link="{side}_wheel"/>
    <origin xyz="0 {y_offset:.6f} 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <dynamics damping="{b_w:.6f}" friction="0.0"/>
  </joint>
"""

    urdf = f"""<?xml version="1.0"?>
<robot name="self_balancing_robot">
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 {l:.6f}" rpy="0 0 0"/>
      <mass value="{m_b:.6f}"/>
      <inertia ixx="{ix:.6f}" ixy="0" ixz="0" iyy="{iy:.6f}" iyz="0" izz="{iz:.6f}"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0.22" rpy="0 0 0"/>
      <geometry>
        <box size="0.11 0.21 0.34"/>
      </geometry>
    </collision>
    <!-- Motor axle tube -->
    <visual>
      <origin xyz="0 0 0" rpy="1.57079632679 0 0"/>
      <geometry>
        <cylinder radius="0.026" length="{params.track_width - w_w:.6f}"/>
      </geometry>
      <material name="axle_metal">
        <color rgba="0.32 0.36 0.42 1.0"/>
      </material>
    </visual>
    <!-- Lower motor & battery deck -->
    <visual>
      <origin xyz="0 0 0.09" rpy="0 0 0"/>
      <geometry>
        <box size="0.115 0.215 0.095"/>
      </geometry>
      <material name="battery_dark">
        <color rgba="0.16 0.20 0.27 1.0"/>
      </material>
    </visual>
    <!-- Main vertical chassis frame -->
    <visual>
      <origin xyz="0 0 0.23" rpy="0 0 0"/>
      <geometry>
        <box size="0.095 0.20 0.20"/>
      </geometry>
      <material name="chassis_slate">
        <color rgba="0.24 0.29 0.36 1.0"/>
      </material>
    </visual>
    <!-- Side accent stripes -->
    <visual>
      <origin xyz="0 0.103 0.23" rpy="0 0 0"/>
      <geometry>
        <box size="0.068 0.008 0.18"/>
      </geometry>
      <material name="panel_accent_l">
        <color rgba="{accent_str}"/>
      </material>
    </visual>
    <visual>
      <origin xyz="0 -0.103 0.23" rpy="0 0 0"/>
      <geometry>
        <box size="0.068 0.008 0.18"/>
      </geometry>
      <material name="panel_accent_r">
        <color rgba="{accent_str}"/>
      </material>
    </visual>
    <!-- Forward direction bumper / nose indicator (+x) -->
    <visual>
      <origin xyz="0.056 0 0.26" rpy="0 0 0"/>
      <geometry>
        <box size="0.018 0.12 0.036"/>
      </geometry>
      <material name="nose_white">
        <color rgba="0.93 0.96 0.99 1.0"/>
      </material>
    </visual>
    <!-- Top IMU & Controller housing -->
    <visual>
      <origin xyz="0 0 0.355" rpy="0 0 0"/>
      <geometry>
        <box size="0.125 0.22 0.052"/>
      </geometry>
      <material name="imu_housing">
        <color rgba="0.10 0.13 0.18 1.0"/>
      </material>
    </visual>
    <!-- Glowing controller status beacon on top -->
    <visual>
      <origin xyz="0 0 0.388" rpy="0 0 0"/>
      <geometry>
        <box size="0.085 0.16 0.016"/>
      </geometry>
      <material name="status_beacon">
        <color rgba="{accent_str}"/>
      </material>
    </visual>
  </link>
{_wheel_xml("left", half_track)}
{_wheel_xml("right", -half_track)}
</robot>
"""
    return urdf


def write_robot_urdf(
    path: str | Path,
    params: RobotParams = DEFAULT_ROBOT,
    accent_rgba: tuple[float, float, float, float] = (0.10, 0.78, 0.52, 1.0),
) -> Path:
    """Write the procedural robot URDF to disk and return its Path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_robot_urdf(params=params, accent_rgba=accent_rgba), encoding="utf-8")
    return out
