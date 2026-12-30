"""Real-robot calibration benchmark suite and YAML profile fitter for MuJoCo SPIKE Prime."""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from fll_sim.engine.scene import (
    FLLScene,
    MAT_X_MIN_M,
    TABLE_LENGTH_M,
    RobotProfile,
    build_scene,
)
from fll_sim.spike_hal.hal import SpikeHAL

# Safe physical bounds for fitted robot wheel geometry (meters)
_MIN_WHEEL_DIAMETER_M = 0.020
_MAX_WHEEL_DIAMETER_M = 0.180
_MIN_TRACK_WIDTH_M = 0.060
_MAX_TRACK_WIDTH_M = 0.350


@dataclass
class CalibrationMeasurement:
    """Measurements collected from the real physical SPIKE Prime robot."""

    straight_target_cm: float = 100.0
    straight_actual_cm: float = 100.0
    straight_lateral_drift_cm: float = 0.0
    turn_90_actual_deg: float | None = 90.0
    turn_360_actual_deg: float | None = 360.0
    arm_lift_deg: float = 90.0
    arm_lift_time_s: float | None = None
    mat_white_reflection: int | None = None
    mat_black_reflection: int | None = None
    notes: str = ""

    def effective_turn_360_deg(self) -> float:
        """Returns 360-deg pivot angle, falling back to 4x the 90-deg measurement if needed."""
        if self.turn_360_actual_deg is not None:
            return float(self.turn_360_actual_deg)
        if self.turn_90_actual_deg is not None:
            return float(self.turn_90_actual_deg) * 4.0
        return 360.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibrationMeasurement":
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    def save_yaml(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        return out

    @classmethod
    def load_yaml(cls, path: Path | str) -> "CalibrationMeasurement":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(data)


@dataclass
class CalibrationReport:
    """Structured results from the headless MuJoCo calibration benchmark suite."""

    profile_name: str
    wheel_diameter_m: float
    track_width_m: float
    nominal_wheel_diameter_m: float
    nominal_track_width_m: float

    # Straight 100 cm drive
    straight_target_cm: float
    straight_actual_cm: float
    straight_error_cm: float
    straight_lateral_drift_cm: float
    straight_heading_drift_deg: float
    straight_time_s: float

    # 90 deg CW pivot
    turn_90_target_deg: float
    turn_90_actual_deg: float
    turn_90_error_deg: float
    turn_90_time_s: float

    # 360 deg CW pivot
    turn_360_target_deg: float
    turn_360_actual_deg: float
    turn_360_error_deg: float
    turn_360_time_s: float

    # Wall stall push (East wall)
    wall_stall_detected: bool
    wall_stall_final_x_m: float
    wall_stall_linear_speed_mps: float
    wall_stall_wheel_slip_dps: float
    wall_stall_distance_mm: float
    wall_stall_heading_deg: float

    # Mat reflectance (white vs black)
    mat_white_reflection: int
    mat_white_color: str
    mat_black_reflection: int
    mat_black_color: str
    mat_contrast: int

    # Distance sensor vs East wall
    distance_east_expected_mm: float
    distance_east_measured_mm: float
    distance_east_error_mm: float

    # Attachment arm lift benchmark
    arm_lift_target_deg: float
    arm_lift_actual_deg: float
    arm_lift_time_s: float

    # Recorded trajectory from the straight 100 cm benchmark
    straight_trajectory: list[tuple[float, float, float, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["straight_trajectory"] = [list(pt) for pt in self.straight_trajectory]
        return d

    def compare_with(self, real: CalibrationMeasurement) -> dict[str, float]:
        """Returns signed (sim - real) deltas for all overlapping metrics."""
        diffs: dict[str, float] = {
            "straight_cm_diff": self.straight_actual_cm - real.straight_actual_cm,
            "lateral_drift_cm_diff": self.straight_lateral_drift_cm - real.straight_lateral_drift_cm,
        }
        if real.turn_90_actual_deg is not None:
            diffs["turn_90_deg_diff"] = self.turn_90_actual_deg - real.turn_90_actual_deg
        if real.turn_360_actual_deg is not None:
            diffs["turn_360_deg_diff"] = self.turn_360_actual_deg - real.turn_360_actual_deg
        if real.arm_lift_time_s is not None:
            diffs["arm_lift_time_s_diff"] = self.arm_lift_time_s - real.arm_lift_time_s
        if real.mat_white_reflection is not None:
            diffs["mat_white_reflection_diff"] = float(self.mat_white_reflection - real.mat_white_reflection)
        if real.mat_black_reflection is not None:
            diffs["mat_black_reflection_diff"] = float(self.mat_black_reflection - real.mat_black_reflection)
        return diffs

    def format_table(self) -> str:
        lines = [
            f"Calibration Benchmark Report: {self.profile_name}",
            f"  Geometry       : wheel_diameter={self.wheel_diameter_m*1000:.2f} mm, "
            f"track_width={self.track_width_m*1000:.2f} mm "
            f"(nominal {self.nominal_wheel_diameter_m*1000:.2f} / {self.nominal_track_width_m*1000:.2f} mm)",
            f"  Straight {self.straight_target_cm:5.1f}cm: actual={self.straight_actual_cm:6.2f} cm "
            f"(err={self.straight_error_cm:+.2f} cm, drift={self.straight_lateral_drift_cm:+.2f} cm, "
            f"dh={self.straight_heading_drift_deg:+.2f} deg, t={self.straight_time_s:.2f}s)",
            f"  Turn  90 deg CW: actual={self.turn_90_actual_deg:6.2f} deg "
            f"(err={self.turn_90_error_deg:+.2f} deg, t={self.turn_90_time_s:.2f}s)",
            f"  Turn 360 deg CW: actual={self.turn_360_actual_deg:6.2f} deg "
            f"(err={self.turn_360_error_deg:+.2f} deg, t={self.turn_360_time_s:.2f}s)",
            f"  Wall Stall Push: stalled={self.wall_stall_detected} "
            f"(x={self.wall_stall_final_x_m:.3f} m, v={self.wall_stall_linear_speed_mps:.4f} m/s, "
            f"wheel_slip={self.wall_stall_wheel_slip_dps:.1f} dps, dist={self.wall_stall_distance_mm:.1f} mm)",
            f"  Mat Reflectance: white={self.mat_white_reflection:3d} ({self.mat_white_color}), "
            f"black={self.mat_black_reflection:3d} ({self.mat_black_color}), contrast={self.mat_contrast}",
            f"  Dist East Wall : measured={self.distance_east_measured_mm:6.1f} mm "
            f"(expected={self.distance_east_expected_mm:6.1f} mm, err={self.distance_east_error_mm:+.1f} mm)",
            f"  Arm Lift 90 deg: actual={self.arm_lift_actual_deg:6.2f} deg (t={self.arm_lift_time_s:.3f}s)",
        ]
        return "\n".join(lines)


@dataclass
class CalibrationFitResult:
    """Result returned by `fit_robot_profile` after writing the calibrated YAML."""

    profile: RobotProfile
    yaml_path: Path
    version: int
    base_wheel_diameter_m: float
    base_track_width_m: float
    analytical_wheel_diameter_m: float
    analytical_track_width_m: float
    calibrated_wheel_diameter_m: float
    calibrated_track_width_m: float
    iterations: int
    sim_straight_cm: float
    sim_turn_360_deg: float
    straight_residual_cm: float
    turn_360_residual_deg: float

    def format_summary(self) -> str:
        return (
            f"Calibrated profile '{self.profile.name}' (v{self.version}) -> {self.yaml_path}\n"
            f"  wheel_diameter_m: {self.base_wheel_diameter_m:.6f} -> {self.calibrated_wheel_diameter_m:.6f} m "
            f"(analytical {self.analytical_wheel_diameter_m:.6f} m)\n"
            f"  track_width_m   : {self.base_track_width_m:.6f} -> {self.calibrated_track_width_m:.6f} m "
            f"(analytical {self.analytical_track_width_m:.6f} m)\n"
            f"  Sim verification ({self.iterations} iters): straight={self.sim_straight_cm:.2f} cm "
            f"(residual {self.straight_residual_cm:+.2f} cm), "
            f"turn_360={self.sim_turn_360_deg:.2f} deg (residual {self.turn_360_residual_deg:+.2f} deg)"
        )


def _resolve_profile(profile: RobotProfile | Path | str | None) -> RobotProfile:
    if profile is None:
        return RobotProfile.load()
    if isinstance(profile, RobotProfile):
        return profile
    return RobotProfile.load(Path(profile))


def _resolve_nominal_geometry(
    profile: RobotProfile,
    nominal_wheel_diameter_m: float | None = None,
    nominal_track_width_m: float | None = None,
) -> tuple[float, float]:
    cal_meta = profile.raw.get("calibration", {}) if isinstance(profile.raw, dict) else {}
    d_nom = (
        float(nominal_wheel_diameter_m)
        if nominal_wheel_diameter_m is not None
        else float(cal_meta.get("nominal_wheel_diameter_m", profile.wheel_diameter_m))
    )
    w_nom = (
        float(nominal_track_width_m)
        if nominal_track_width_m is not None
        else float(cal_meta.get("nominal_track_width_m", profile.track_width_m))
    )
    return d_nom, w_nom


def _wrapped_angle_diff_deg(end_deg: float, start_deg: float) -> float:
    return float(((end_deg - start_deg + 180.0) % 360.0) - 180.0)


def _step_physics(scene: FLLScene, hal: SpikeHAL, steps: int) -> None:
    for _ in range(steps):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)


def _run_straight_benchmark(
    scene: FLLScene,
    nominal_wheel_diameter_m: float,
    target_cm: float = 100.0,
    speed_pct: float = 50.0,
    record_trajectory: bool = True,
) -> tuple[float, float, float, float, list[tuple[float, float, float, float]]]:
    """Runs a straight drive benchmark and returns (dist_cm, lateral_drift_cm, heading_drift_deg, time_s, traj)."""
    scene.reset(0.35, 0.57, 0.0)
    hal = SpikeHAL(scene)
    _step_physics(scene, hal, 150)

    x0, y0, h0 = scene.robot_pose()
    if record_trajectory:
        scene.record_pose()

    hal.set_movement_cm_per_rot(float(np.pi * nominal_wheel_diameter_m * 100.0))
    hal.set_movement_speed(speed_pct)
    ports = hal.move_for_amount("forward", target_cm, "cm")

    t_start = scene.sim_time
    max_s = max(12.0, target_cm * 0.12)
    step_count = 0
    while hal.motor_is_busy(ports) and (scene.sim_time - t_start) < max_s:
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
        step_count += 1
        if record_trajectory and step_count % 20 == 0:
            scene.record_pose()
    elapsed_s = scene.sim_time - t_start

    for idx in range(300):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
        if record_trajectory and (idx + 1) % 50 == 0:
            scene.record_pose()

    x1, y1, h1 = scene.robot_pose()
    if record_trajectory:
        scene.record_pose()

    dist_cm = (x1 - x0) * 100.0
    lateral_drift_cm = (y1 - y0) * 100.0
    heading_drift_deg = _wrapped_angle_diff_deg(h1, h0)
    return dist_cm, lateral_drift_cm, heading_drift_deg, elapsed_s, list(scene.trajectory)


def _run_pivot_benchmark(
    scene: FLLScene,
    nominal_wheel_diameter_m: float,
    nominal_track_width_m: float,
    target_deg: float,
    speed_pct: float = 35.0,
) -> tuple[float, float]:
    """Runs an open-loop CW pivot benchmark and returns (actual_turn_deg, time_s)."""
    scene.reset(1.18, 0.57, 0.0)
    hal = SpikeHAL(scene)
    _step_physics(scene, hal, 150)

    _, _, prev_h = scene.robot_pose()
    cumulative_cw_deg = 0.0

    wheel_deg = (nominal_track_width_m / nominal_wheel_diameter_m) * abs(target_deg)
    direction = "right" if target_deg >= 0 else "left"
    hal.set_movement_speed(speed_pct)
    ports = hal.move_for_amount(direction, wheel_deg, "degrees")

    t_start = scene.sim_time
    max_s = max(8.0, abs(target_deg) * 0.04)
    while hal.motor_is_busy(ports) and (scene.sim_time - t_start) < max_s:
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
        _, _, h = scene.robot_pose()
        cumulative_cw_deg += _wrapped_angle_diff_deg(h, prev_h)
        prev_h = h
    elapsed_s = scene.sim_time - t_start

    for _ in range(300):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
        _, _, h = scene.robot_pose()
        cumulative_cw_deg += _wrapped_angle_diff_deg(h, prev_h)
        prev_h = h

    return cumulative_cw_deg, elapsed_s


def _run_wall_stall_benchmark(
    scene: FLLScene,
    dist_port: str,
) -> tuple[bool, float, float, float, float, float]:
    """Drives forward into the East wall and measures stall velocity, wheel slip, and wall distance."""
    scene.reset(2.02, 0.57, 0.0)
    hal = SpikeHAL(scene)
    _step_physics(scene, hal, 150)

    lp, rp = hal.movement_pair
    hal.start_dual_speed(40.0, 40.0)
    _step_physics(scene, hal, 1200)

    x_a, _, _ = scene.robot_pose()
    sample_steps = 300
    wheel_speeds: list[float] = []
    for _ in range(sample_steps):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
        l_dps = abs(hal._joint_dps(hal.motors[lp]))
        r_dps = abs(hal._joint_dps(hal.motors[rp]))
        wheel_speeds.append(0.5 * (l_dps + r_dps))

    x_b, _, h_b = scene.robot_pose()
    linear_speed_mps = (x_b - x_a) / (sample_steps * scene.dt)
    mean_wheel_slip_dps = float(np.mean(wheel_speeds)) if wheel_speeds else 0.0
    dist_mm = hal.distance_mm(dist_port)
    hal.stop_move()

    stalled = abs(linear_speed_mps) < 0.02 and x_b < TABLE_LENGTH_M
    return stalled, x_b, linear_speed_mps, mean_wheel_slip_dps, dist_mm, h_b


def _run_reflectance_benchmark(
    scene: FLLScene,
    color_port: str,
) -> tuple[int, str, int, str]:
    """Positions the robot's color sensor over white mat and black Home strip and reads reflectance."""
    cl_pos = scene.profile.sensors.get("color_left", {}).get("pos_m", [0.082, 0.032, 0.014])
    ox, oy = float(cl_pos[0]), float(cl_pos[1])

    # Clear white region in Left Launch Area at (0.24, 0.36)
    scene.reset(0.24 - ox, 0.36 - oy, 0.0)
    hal = SpikeHAL(scene)
    _step_physics(scene, hal, 100)
    white_ref = hal.color_reflection(color_port)
    white_color = hal.color_name(color_port)

    # Black Home strip West of the mat (x < MAT_X_MIN_M = 0.181); face West so sensor sits at x ~ 0.07 m
    scene.reset(MAT_X_MIN_M - 0.03, 0.50, 180.0)
    hal = SpikeHAL(scene)
    _step_physics(scene, hal, 100)
    black_ref = hal.color_reflection(color_port)
    black_color = hal.color_name(color_port)

    return white_ref, white_color, black_ref, black_color


def _run_distance_east_wall_benchmark(
    scene: FLLScene,
    dist_port: str,
) -> tuple[float, float]:
    """Places the robot at table center facing East and compares ultrasonic reading to East wall."""
    scene.reset(1.181, 0.5715, 0.0)
    hal = SpikeHAL(scene)
    _step_physics(scene, hal, 100)

    sid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_SITE, "distance_site")
    site_x = float(scene.data.site_xpos[sid][0])
    expected_mm = (TABLE_LENGTH_M - site_x) * 1000.0
    measured_mm = hal.distance_mm(dist_port)
    return expected_mm, measured_mm


def _run_arm_lift_benchmark(
    scene: FLLScene,
    target_deg: float = 90.0,
) -> tuple[float, float]:
    """Times a 90-degree lift of the primary front attachment arm."""
    arm_port = "C"
    for port, cfg in scene.profile.ports.items():
        if cfg.get("role") == "arm_left":
            arm_port = port.upper()
            break

    scene.reset(1.18, 0.57, 0.0)
    hal = SpikeHAL(scene)
    _step_physics(scene, hal, 100)
    hal.motor_set_degree_counted(arm_port, 0.0)

    ports = hal.motor_turn_for_degrees(arm_port, "counterclockwise", abs(target_deg), speed_pct=50.0)
    t_start = scene.sim_time
    while hal.motor_is_busy(ports) and (scene.sim_time - t_start) < 4.0:
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
    elapsed_s = scene.sim_time - t_start
    actual_deg = abs(hal.motor_degree_counted(arm_port))
    return actual_deg, elapsed_s


def run_sim_calibration_suite(
    profile: RobotProfile | Path | str | None = None,
    *,
    nominal_wheel_diameter_m: float | None = None,
    nominal_track_width_m: float | None = None,
    straight_target_cm: float = 100.0,
) -> CalibrationReport:
    """Runs the headless MuJoCo calibration suite using SpikeHAL and returns a CalibrationReport.

    Benchmarks executed:
      1. Straight 100 cm drive (distance, lateral drift, heading drift, time, trajectory)
      2. 90 deg CW pivot (open-loop odometry turn accuracy)
      3. 360 deg CW pivot (open-loop odometry turn accuracy)
      4. Wall stall push against East wall (stall detection, wheel slip, distance sensor)
      5. White and black mat reflectance via color sensor
      6. Distance sensor raycast vs East wall at table center
      7. Attachment arm 90 deg lift timing
    """
    prof = _resolve_profile(profile)
    d_nom, w_nom = _resolve_nominal_geometry(prof, nominal_wheel_diameter_m, nominal_track_width_m)

    scene = build_scene(profile=prof, spawn_x_m=0.35, spawn_y_m=0.57, spawn_heading_deg=0.0, missions=None)

    color_port = str(prof.sensors.get("color_left", {}).get("port", "B")).upper()
    dist_port = str(prof.sensors.get("distance", {}).get("port", "F")).upper()

    dist_cm, lat_cm, h_drift_deg, straight_t, straight_traj = _run_straight_benchmark(
        scene,
        nominal_wheel_diameter_m=d_nom,
        target_cm=straight_target_cm,
        record_trajectory=True,
    )
    turn_90_deg, turn_90_t = _run_pivot_benchmark(scene, d_nom, w_nom, target_deg=90.0)
    turn_360_deg, turn_360_t = _run_pivot_benchmark(scene, d_nom, w_nom, target_deg=360.0)
    stalled, stall_x, stall_v, stall_slip, stall_dist, stall_h = _run_wall_stall_benchmark(scene, dist_port)
    white_ref, white_col, black_ref, black_col = _run_reflectance_benchmark(scene, color_port)
    dist_exp_mm, dist_meas_mm = _run_distance_east_wall_benchmark(scene, dist_port)
    arm_deg, arm_t = _run_arm_lift_benchmark(scene, target_deg=90.0)

    return CalibrationReport(
        profile_name=prof.name,
        wheel_diameter_m=prof.wheel_diameter_m,
        track_width_m=prof.track_width_m,
        nominal_wheel_diameter_m=d_nom,
        nominal_track_width_m=w_nom,
        straight_target_cm=straight_target_cm,
        straight_actual_cm=dist_cm,
        straight_error_cm=dist_cm - straight_target_cm,
        straight_lateral_drift_cm=lat_cm,
        straight_heading_drift_deg=h_drift_deg,
        straight_time_s=straight_t,
        turn_90_target_deg=90.0,
        turn_90_actual_deg=turn_90_deg,
        turn_90_error_deg=turn_90_deg - 90.0,
        turn_90_time_s=turn_90_t,
        turn_360_target_deg=360.0,
        turn_360_actual_deg=turn_360_deg,
        turn_360_error_deg=turn_360_deg - 360.0,
        turn_360_time_s=turn_360_t,
        wall_stall_detected=stalled,
        wall_stall_final_x_m=stall_x,
        wall_stall_linear_speed_mps=stall_v,
        wall_stall_wheel_slip_dps=stall_slip,
        wall_stall_distance_mm=stall_dist,
        wall_stall_heading_deg=stall_h,
        mat_white_reflection=white_ref,
        mat_white_color=white_col,
        mat_black_reflection=black_ref,
        mat_black_color=black_col,
        mat_contrast=white_ref - black_ref,
        distance_east_expected_mm=dist_exp_mm,
        distance_east_measured_mm=dist_meas_mm,
        distance_east_error_mm=dist_meas_mm - dist_exp_mm,
        arm_lift_target_deg=90.0,
        arm_lift_actual_deg=arm_deg,
        arm_lift_time_s=arm_t,
        straight_trajectory=straight_traj,
    )


def _next_calibrated_name(base_name: str, version: int) -> str:
    stripped = re.sub(r"_cal_v\d+$", "", base_name)
    return f"{stripped}_cal_v{version}"


def fit_robot_profile(
    base_profile: RobotProfile | Path | str | None,
    real_measurements: CalibrationMeasurement,
    out_yaml_path: Path | str,
    *,
    iterative: bool = True,
    max_iters: int = 5,
    name: str | None = None,
) -> CalibrationFitResult:
    """Computes calibrated wheel_diameter_m and track_width_m and writes a versioned YAML profile.

    Analytically computes the initial geometry from the straight-drive and 360-deg pivot ratios:
      - wheel_diameter_m = D_nom * (straight_actual_cm / straight_target_cm)
      - track_width_m    = W_nom * (D_cal / D_nom) * (360.0 / turn_360_actual_deg)
    When `iterative=True` (default), refines both parameters directly inside MuJoCo to account
    for tire contact compliance and caster scrub until straight error < 0.15 cm and 360-deg
    turn error < 0.5 deg.
    """
    prof = _resolve_profile(base_profile)
    target_cm = float(real_measurements.straight_target_cm)
    real_straight_cm = float(real_measurements.straight_actual_cm)
    real_turn_360_deg = real_measurements.effective_turn_360_deg()

    if target_cm <= 0.0 or real_straight_cm <= 0.0:
        raise ValueError("straight_target_cm and straight_actual_cm must be strictly positive.")
    if real_turn_360_deg <= 0.0:
        raise ValueError("turn_360_actual_deg (or turn_90_actual_deg) must be strictly positive.")

    d_nom, w_nom = _resolve_nominal_geometry(prof)

    # Analytical initial estimate from kinematic ratios
    d_analytical = float(
        np.clip(d_nom * (real_straight_cm / target_cm), _MIN_WHEEL_DIAMETER_M, _MAX_WHEEL_DIAMETER_M)
    )
    w_analytical = float(
        np.clip(
            w_nom * (d_analytical / d_nom) * (360.0 / real_turn_360_deg),
            _MIN_TRACK_WIDTH_M,
            _MAX_TRACK_WIDTH_M,
        )
    )

    d_cur = d_analytical
    w_cur = w_analytical
    iterations = 0
    sim_straight = real_straight_cm
    sim_turn_360 = real_turn_360_deg

    def _eval_candidate(d_try: float, w_try: float) -> tuple[float, float]:
        cand = copy.deepcopy(prof)
        cand.wheel_diameter_m = d_try
        cand.track_width_m = w_try
        scene = build_scene(profile=cand, spawn_x_m=0.35, spawn_y_m=0.57, spawn_heading_deg=0.0, missions=None)
        dist_cm, _, _, _, _ = _run_straight_benchmark(
            scene,
            nominal_wheel_diameter_m=d_nom,
            target_cm=target_cm,
            record_trajectory=False,
        )
        turn_deg, _ = _run_pivot_benchmark(scene, d_nom, w_nom, target_deg=360.0)
        return dist_cm, turn_deg

    if iterative:
        for _ in range(max(1, max_iters)):
            iterations += 1
            sim_straight, sim_turn_360 = _eval_candidate(d_cur, w_cur)
            err_cm = sim_straight - real_straight_cm
            err_deg = sim_turn_360 - real_turn_360_deg
            if abs(err_cm) < 0.15 and abs(err_deg) < 0.5:
                break
            d_next = float(
                np.clip(
                    d_cur * (real_straight_cm / max(sim_straight, 1e-3)),
                    _MIN_WHEEL_DIAMETER_M,
                    _MAX_WHEEL_DIAMETER_M,
                )
            )
            w_next = float(
                np.clip(
                    w_cur * (d_next / d_cur) * (max(sim_turn_360, 1e-3) / real_turn_360_deg),
                    _MIN_TRACK_WIDTH_M,
                    _MAX_TRACK_WIDTH_M,
                )
            )
            d_cur, w_cur = d_next, w_next
        else:
            # Evaluate final updated candidate so residuals reflect the saved profile
            sim_straight, sim_turn_360 = _eval_candidate(d_cur, w_cur)
    else:
        iterations = 1
        sim_straight, sim_turn_360 = _eval_candidate(d_cur, w_cur)

    # Prepare clean versioned YAML preserving all base sections
    raw_out = copy.deepcopy(prof.raw)
    prev_cal = raw_out.get("calibration", {}) if isinstance(raw_out.get("calibration"), dict) else {}
    version = int(prev_cal.get("version", 0)) + 1
    cal_name = name or _next_calibrated_name(prof.name, version)

    raw_out["name"] = cal_name
    raw_out.setdefault("wheels", {})
    raw_out["wheels"]["diameter_m"] = round(d_cur, 6)
    raw_out["wheels"]["track_width_m"] = round(w_cur, 6)
    raw_out["calibration"] = {
        "version": version,
        "fitted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_profile": prof.name,
        "method": "iterative" if iterative else "analytical",
        "iterations": iterations,
        "nominal_wheel_diameter_m": round(d_nom, 6),
        "nominal_track_width_m": round(w_nom, 6),
        "analytical_wheel_diameter_m": round(d_analytical, 6),
        "analytical_track_width_m": round(w_analytical, 6),
        "fitted_wheel_diameter_m": round(d_cur, 6),
        "fitted_track_width_m": round(w_cur, 6),
        "sim_straight_cm": round(sim_straight, 3),
        "sim_turn_360_deg": round(sim_turn_360, 2),
        "straight_residual_cm": round(sim_straight - real_straight_cm, 3),
        "turn_360_residual_deg": round(sim_turn_360 - real_turn_360_deg, 2),
        "real_measurements": real_measurements.to_dict(),
    }

    out_path = Path(out_yaml_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Calibrated FLL SPIKE Prime Robot Profile (v{version})\n"
        f"# Base: {prof.name} | wheel_diameter_m={d_cur:.6f}, track_width_m={w_cur:.6f}\n"
    )
    out_path.write_text(header + yaml.safe_dump(raw_out, sort_keys=False), encoding="utf-8")

    loaded_profile = RobotProfile.load(out_path)
    return CalibrationFitResult(
        profile=loaded_profile,
        yaml_path=out_path,
        version=version,
        base_wheel_diameter_m=prof.wheel_diameter_m,
        base_track_width_m=prof.track_width_m,
        analytical_wheel_diameter_m=d_analytical,
        analytical_track_width_m=w_analytical,
        calibrated_wheel_diameter_m=loaded_profile.wheel_diameter_m,
        calibrated_track_width_m=loaded_profile.track_width_m,
        iterations=iterations,
        sim_straight_cm=sim_straight,
        sim_turn_360_deg=sim_turn_360,
        straight_residual_cm=sim_straight - real_straight_cm,
        turn_360_residual_deg=sim_turn_360 - real_turn_360_deg,
    )
