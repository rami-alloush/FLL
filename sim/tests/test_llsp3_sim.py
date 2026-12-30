"""Headless pytest verification suite for the FLL BIOGLOW MuJoCo + Word Blocks simulator."""

from pathlib import Path

import numpy as np
import pytest

from fll_sim.engine import MAT_X_MIN_M, build_scene
from fll_sim.llsp3 import WordBlocksRuntime, load_llsp3
from fll_sim.spike_hal import SpikeHAL

ROBOT_DIR = Path(__file__).resolve().parents[2] / "robot"


def test_arena_settles_and_samples_mat_colors():
    scene = build_scene()
    hal = SpikeHAL(scene)
    for _ in range(300):
        hal.apply_controls(scene.dt)
        import mujoco
        mujoco.mj_step(scene.model, scene.data)
    x, y, h = scene.robot_pose()
    assert abs(x - scene.profile.spawn_x_m) < 0.01
    assert abs(y - scene.profile.spawn_y_m) < 0.01
    assert abs(h - scene.profile.spawn_heading_deg) < 0.5
    # Clear white grid in Left Launch Area is bright; black Home strip outside mat is dark
    assert scene.mat_sampler.sample_reflection(0.24, 0.36) > 85
    assert scene.mat_sampler.sample_reflection(MAT_X_MIN_M - 0.05, 0.5) < 15
    assert 0 <= hal.color_reflection("B") <= 100
    # Forward distance sensor sees the East wall (~2.0 m away, capped <= 2000 mm)
    assert 100.0 <= hal.distance_mm("F") <= 2000.0


def test_scrimmage_3_pd_round_trip_accuracy():
    prog = load_llsp3(ROBOT_DIR / "Scrimmage_3_PD.llsp3")
    scene = build_scene(spawn_x_m=1.18, spawn_y_m=0.57, spawn_heading_deg=0.0)
    hal = SpikeHAL(scene)
    rt = WordBlocksRuntime(prog, scene, hal, max_sim_time_s=25.0)
    res = rt.run_headless()

    assert res.completed is True
    assert res.error is None
    assert res.unknown_opcodes == []
    # Drives -82 cm, turns -180 deg, drives -80 cm => net +2 cm in X and ~180 deg heading
    x, y, h = res.final_pose
    assert abs((x - 1.18) - 0.02) < 0.04
    assert abs(y - 0.57) < 0.05
    assert abs(abs(h) - 180.0) < 4.0


def test_scrimmage_3_move_to_l2_from_left_launch_area():
    prog = load_llsp3(ROBOT_DIR / "Scrimmage 3.llsp3")
    # Start in Left Launch Area facing North (-90 deg CW from +X)
    scene = build_scene(spawn_x_m=0.35, spawn_y_m=0.22, spawn_heading_deg=-90.0)
    hal = SpikeHAL(scene)
    rt = WordBlocksRuntime(prog, scene, hal, max_sim_time_s=25.0)
    res = rt.run_headless()

    assert res.completed is True
    assert res.error is None
    assert res.unknown_opcodes == []
    x, y, h = res.final_pose
    # Should have crossed ~1.0 m East and turned South (+90 deg)
    assert x > 1.25
    assert abs(h - 90.0) < 8.0


def test_pd_straight_line_and_mission_1_complete_deterministically():
    for fname in ("PD_Straight_Line.llsp3", "Mission-1.llsp3"):
        prog = load_llsp3(ROBOT_DIR / fname)
        poses = []
        for _ in range(2):
            scene = build_scene(spawn_x_m=1.18, spawn_y_m=0.57, spawn_heading_deg=0.0)
            hal = SpikeHAL(scene)
            rt = WordBlocksRuntime(prog, scene, hal, max_sim_time_s=25.0)
            res = rt.run_headless()
            assert res.completed is True
            assert res.unknown_opcodes == []
            poses.append(res.final_pose)
        # Bit-for-bit determinism across repeated runs
        assert np.allclose(poses[0], poses[1], atol=1e-6)


def test_scrimmage_3_pd_mission_2_attachment_motor_moves():
    prog = load_llsp3(ROBOT_DIR / "Scrimmage_3_PD.llsp3")
    scene = build_scene(spawn_x_m=1.18, spawn_y_m=0.57, spawn_heading_deg=0.0)
    hal = SpikeHAL(scene)
    rt = WordBlocksRuntime(prog, scene, hal, max_sim_time_s=25.0)
    res = rt.run_headless(procedure_name="Mission 2", procedure_args=["C"])

    assert res.completed is True
    assert res.unknown_opcodes == []
    # Port C attachment arm physically rotates (and interacts with chassis/mat contact limits)
    assert abs(hal.motor_degree_counted("C")) > 15.0
