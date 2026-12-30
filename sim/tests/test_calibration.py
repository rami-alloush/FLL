"""Tests for Phase 4: Real-Robot Calibration Benchmarks, Profile Fitting, and Trajectory Overlay."""

from pathlib import Path

import numpy as np
from PIL import Image

from fll_sim.assets import MAT_COLOR_PATH
from fll_sim.calibration import (
    CalibrationMeasurement,
    fit_robot_profile,
    pixel_to_world,
    render_trajectory_overlay,
    run_sim_calibration_suite,
    world_to_pixel,
)
from fll_sim.engine import (
    MAT_LENGTH_M,
    MAT_WIDTH_M,
    MAT_X_MIN_M,
    TABLE_LENGTH_M,
    RobotProfile,
)


def test_run_sim_calibration_suite_default_profile():
    profile = RobotProfile.load()
    report = run_sim_calibration_suite(profile)

    assert report.profile_name == profile.name
    # Straight 100 cm drive
    assert 90.0 < report.straight_actual_cm < 105.0
    assert abs(report.straight_lateral_drift_cm) < 1.0
    assert abs(report.straight_heading_drift_deg) < 2.0
    assert 0.5 < report.straight_time_s < 10.0
    assert len(report.straight_trajectory) >= 10

    # 90 deg and 360 deg CW turns
    assert 80.0 < report.turn_90_actual_deg < 100.0
    assert 320.0 < report.turn_360_actual_deg < 390.0
    assert report.turn_90_time_s > 0.1
    assert report.turn_360_time_s > report.turn_90_time_s

    # Wall stall push against East wall
    assert report.wall_stall_detected is True
    assert abs(report.wall_stall_linear_speed_mps) < 0.02
    # The bare base stalls on its chassis, leaving the sensor inside its 40 mm blind zone.
    gap_m = TABLE_LENGTH_M - report.wall_stall_final_x_m
    assert abs(gap_m - profile.chassis_length_m / 2) < 0.002
    assert 0 < gap_m - profile.sensors['distance']['pos_m'][0] < 0.040
    assert report.wall_stall_distance_mm == 2000.0  # no echo

    # Mat reflectance (white Launch Area vs black Home strip)
    assert report.mat_white_reflection > 85
    assert report.mat_white_color == "white"
    assert report.mat_black_reflection < 15
    assert report.mat_black_color == "black"
    assert report.mat_contrast > 70

    # Distance sensor vs East wall from table center
    assert abs(report.distance_east_error_mm) < 10.0
    assert 900.0 < report.distance_east_measured_mm < 1300.0

    # Attachment arm lift benchmark
    assert report.arm_lift_actual_deg > 75.0
    assert 0.1 < report.arm_lift_time_s < 3.0

    # Formatting and serialization helpers
    table = report.format_table()
    assert "Straight" in table and "Wall Stall Push" in table and "Dist East Wall" in table
    as_dict = report.to_dict()
    assert as_dict["profile_name"] == profile.name


def test_fit_robot_profile_improves_straight_and_turn_accuracy(tmp_path: Path):
    base_profile = RobotProfile.load()
    base_report = run_sim_calibration_suite(base_profile)

    # Case 1: Calibrate against an accurately tuned physical robot (100.0 cm straight, 360.0 deg pivot)
    ideal_real = CalibrationMeasurement(
        straight_target_cm=100.0,
        straight_actual_cm=100.0,
        straight_lateral_drift_cm=0.2,
        turn_90_actual_deg=90.0,
        turn_360_actual_deg=360.0,
        arm_lift_time_s=0.65,
        mat_white_reflection=95,
        mat_black_reflection=8,
        notes="Ideal benchmark target",
    )
    # Verify YAML round-trip for CalibrationMeasurement
    meas_yaml = ideal_real.save_yaml(tmp_path / "measurements.yaml")
    reloaded_meas = CalibrationMeasurement.load_yaml(meas_yaml)
    assert reloaded_meas == ideal_real

    out_v1 = tmp_path / "calibrated_v1.yaml"
    fit_v1 = fit_robot_profile(base_profile, ideal_real, out_v1)

    assert out_v1.exists()
    assert fit_v1.version == 1
    assert "cal_v1" in fit_v1.profile.name

    # Verify calibrated YAML loads cleanly via RobotProfile.load()
    loaded_v1 = RobotProfile.load(out_v1)
    assert loaded_v1.wheel_diameter_m == fit_v1.calibrated_wheel_diameter_m
    assert loaded_v1.track_width_m == fit_v1.calibrated_track_width_m
    assert loaded_v1.raw["calibration"]["version"] == 1

    cal_report = run_sim_calibration_suite(loaded_v1)
    # Calibrated profile must significantly improve straight & turn accuracy vs base profile
    assert abs(cal_report.straight_error_cm) < abs(base_report.straight_error_cm)
    assert abs(cal_report.straight_error_cm) < 0.35
    assert abs(cal_report.turn_360_error_deg) < abs(base_report.turn_360_error_deg)
    assert abs(cal_report.turn_360_error_deg) < 1.5
    assert abs(cal_report.turn_90_error_deg) < abs(base_report.turn_90_error_deg)

    # Case 2: Re-calibrate to non-ideal real robot measurements (e.g., worn tires + wider effective track)
    worn_real = CalibrationMeasurement(
        straight_target_cm=100.0,
        straight_actual_cm=94.5,
        straight_lateral_drift_cm=-0.4,
        turn_360_actual_deg=352.0,
    )
    out_v2 = tmp_path / "calibrated_v2.yaml"
    fit_v2 = fit_robot_profile(loaded_v1, worn_real, out_v2)
    assert fit_v2.version == 2
    assert "cal_v2" in fit_v2.profile.name

    loaded_v2 = RobotProfile.load(out_v2)
    worn_report = run_sim_calibration_suite(loaded_v2)
    diffs_base = base_report.compare_with(worn_real)
    diffs_cal = worn_report.compare_with(worn_real)
    assert abs(diffs_cal["straight_cm_diff"]) < abs(diffs_base["straight_cm_diff"])
    assert abs(diffs_cal["straight_cm_diff"]) < 0.35
    assert abs(diffs_cal["turn_360_deg_diff"]) < abs(diffs_base["turn_360_deg_diff"])
    assert abs(diffs_cal["turn_360_deg_diff"]) < 1.5
    assert "Calibrated profile" in fit_v2.format_summary()


def test_render_trajectory_overlay_alignment_and_modes(tmp_path: Path):
    mat_img = Image.open(MAT_COLOR_PATH).convert("RGB")
    mat_w, mat_h = mat_img.size
    mat_arr = np.asarray(mat_img)

    # Verify exact mm-to-pixel alignment at mat boundaries and center
    px0, py0 = world_to_pixel(MAT_X_MIN_M, 0.0, mat_w, mat_h)
    assert abs(px0 - 0.0) < 1e-6
    assert abs(py0 - (mat_h - 1)) < 1e-6

    px1, py1 = world_to_pixel(MAT_X_MIN_M + MAT_LENGTH_M, MAT_WIDTH_M, mat_w, mat_h)
    assert abs(px1 - (mat_w - 1)) < 1e-6
    assert abs(py1 - 0.0) < 1e-6

    wx, wy = pixel_to_world(mat_w / 2.0, mat_h / 2.0, mat_w, mat_h)
    px_rt, py_rt = world_to_pixel(wx, wy, mat_w, mat_h)
    assert abs(px_rt - mat_w / 2.0) < 1e-6
    assert abs(py_rt - mat_h / 2.0) < 1e-6

    # 1. Single simulated trajectory with mission markers
    single_traj = [
        (0.0, 0.35, 0.24, -90.0),
        (1.0, 0.35, 0.56, -45.0),
        (2.0, 0.83, 0.56, 0.0),
        (3.0, 1.45, 0.80, 15.0),
    ]
    missions = {
        "M02": (MAT_X_MIN_M + 0.65, 0.56, 20),
        "M07": {"x_m": MAT_X_MIN_M + 1.54, "y_m": 1.02, "points": 0, "scored": False},
    }
    single_png = render_trajectory_overlay(
        single_traj,
        out_path=tmp_path / "single_overlay.png",
        mission_points=missions,
        title="Single Run Telemetry",
    )
    assert single_png.exists()
    out_single = Image.open(single_png)
    assert out_single.format == "PNG"
    assert out_single.size == (mat_w, mat_h)
    # Verify actual drawing occurred onto the mat image
    assert not np.array_equal(np.asarray(out_single.convert("RGB")), mat_arr)

    # 2. Monte Carlo cloud of 12 jittered trajectories
    rng = np.random.default_rng(7)
    mc_trajs = []
    for _ in range(12):
        dx = float(rng.normal(0.0, 0.015))
        dy = float(rng.normal(0.0, 0.015))
        path = []
        for step in range(25):
            frac = step / 24.0
            x = 0.35 + frac * (1.20 + dx)
            y = 0.30 + frac * (0.55 + dy) + 0.04 * np.sin(frac * np.pi)
            h = -25.0 + frac * 35.0
            path.append((step * 0.1, x, y, h))
        mc_trajs.append(path)

    mc_png = render_trajectory_overlay(
        mc_trajs,
        out_path=tmp_path / "monte_carlo_overlay.png",
        mission_points=[
            (MAT_X_MIN_M + 0.65, 0.56, "M02"),
            (MAT_X_MIN_M + 1.40, 0.85, "Target"),
        ],
        title="Monte Carlo Robustness (12 runs)",
    )
    assert mc_png.exists()
    out_mc = Image.open(mc_png)
    assert out_mc.format == "PNG"
    assert out_mc.size == (mat_w, mat_h)
    assert not np.array_equal(np.asarray(out_mc.convert("RGB")), mat_arr)
