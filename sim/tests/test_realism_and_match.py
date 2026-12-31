"""Tests for Physics & Sensor Realism upgrades (SpikeHAL) and 2.5-Minute Full Match Runner."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from fll_sim.cad import create_builtin_attachments
from fll_sim.engine import MAT_X_MIN_M, TABLE_LENGTH_M, build_scene
from fll_sim.engine.match import (
    LaunchSpec,
    MatchRunner,
    capture_mission_state,
    check_equipment_inspection,
    precision_token_points,
    restore_mission_state,
)
from fll_sim.spike_hal import SpikeHAL
from fll_sim.spike_hal.hal import ULTRASONIC_GEOMGROUP


def _write_llsp3(path: Path, name: str, blocks: dict[str, dict[str, Any]]) -> Path:
    """Creates a minimal valid SPIKE App 3 .llsp3 Word Blocks archive for testing."""
    project = {
        "targets": [
            {
                "isStage": True,
                "name": "Stage",
                "variables": {},
                "lists": {},
                "blocks": blocks,
            }
        ]
    }
    sb3_buf = io.BytesIO()
    with zipfile.ZipFile(sb3_buf, "w", zipfile.ZIP_DEFLATED) as sb3:
        sb3.writestr("project.json", json.dumps(project))

    manifest = {"type": "word-blocks", "name": name}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("scratch.sb3", sb3_buf.getvalue())
    return path


def _make_m02_sweep_program(path: Path) -> Path:
    """Builds a Word Blocks program that sweeps arm C and drives forward into M02 Exploding Seeds."""
    blocks: dict[str, dict[str, Any]] = {
        "hat": {
            "opcode": "flipperevents_whenProgramStarts",
            "next": "set_pair",
            "parent": None,
            "inputs": {},
            "fields": {},
            "topLevel": True,
        },
        "set_pair": {
            "opcode": "flippermove_setMovementPair",
            "next": "arm_start",
            "parent": "hat",
            "inputs": {"PAIR": [1, [10, "EA"]]},
            "fields": {},
        },
        "arm_start": {
            "opcode": "flippermotor_motorTurnForDirection",
            "next": "drive_fwd",
            "parent": "set_pair",
            "inputs": {
                "PORT": [1, [10, "C"]],
                "DIRECTION": [1, [10, "counterclockwise"]],
                "VALUE": [1, [4, "25"]],
            },
            "fields": {"UNIT": ["degrees", None]},
        },
        "drive_fwd": {
            "opcode": "flippermoremove_startDualSpeed",
            "next": "wait_drive",
            "parent": "arm_start",
            "inputs": {"LEFT": [1, [4, "45"]], "RIGHT": [1, [4, "45"]]},
            "fields": {},
        },
        "wait_drive": {
            "opcode": "control_wait",
            "next": "stop_move",
            "parent": "drive_fwd",
            "inputs": {"DURATION": [1, [4, "1.8"]]},
            "fields": {},
        },
        "stop_move": {
            "opcode": "flippermove_stopMove",
            "next": "wait_settle",
            "parent": "wait_drive",
            "inputs": {},
            "fields": {},
        },
        "wait_settle": {
            "opcode": "control_wait",
            "next": None,
            "parent": "stop_move",
            "inputs": {"DURATION": [1, [4, "0.6"]]},
            "fields": {},
        },
    }
    return _write_llsp3(path, "launch1_m02_sweep", blocks)


def _make_straight_drive_program(path: Path, name: str, cm: float = 30.0, speed_pct: float = 40.0) -> Path:
    """Builds a Word Blocks program that drives straight forward by `cm` centimeters."""
    blocks: dict[str, dict[str, Any]] = {
        "hat": {
            "opcode": "flipperevents_whenProgramStarts",
            "next": "set_pair",
            "parent": None,
            "inputs": {},
            "fields": {},
            "topLevel": True,
        },
        "set_pair": {
            "opcode": "flippermove_setMovementPair",
            "next": "set_speed",
            "parent": "hat",
            "inputs": {"PAIR": [1, [10, "EA"]]},
            "fields": {},
        },
        "set_speed": {
            "opcode": "flippermove_movementSpeed",
            "next": "move_fwd",
            "parent": "set_pair",
            "inputs": {"SPEED": [1, [4, str(speed_pct)]]},
            "fields": {},
        },
        "move_fwd": {
            "opcode": "flippermove_move",
            "next": None,
            "parent": "set_speed",
            "inputs": {
                "DIRECTION": [1, [10, "forward"]],
                "VALUE": [1, [4, str(cm)]],
            },
            "fields": {"UNIT": ["cm", None]},
        },
    }
    return _write_llsp3(path, name, blocks)


def _make_wait_program(path: Path, name: str, duration_s: float) -> Path:
    """Builds a Word Blocks program that simply waits for `duration_s` seconds."""
    blocks: dict[str, dict[str, Any]] = {
        "hat": {
            "opcode": "flipperevents_whenProgramStarts",
            "next": "wait_blk",
            "parent": None,
            "inputs": {},
            "fields": {},
            "topLevel": True,
        },
        "wait_blk": {
            "opcode": "control_wait",
            "next": None,
            "parent": "hat",
            "inputs": {"DURATION": [1, [4, str(duration_s)]]},
            "fields": {},
        },
    }
    return _write_llsp3(path, name, blocks)


# ---------------------------------------------------------------------------
# 1. Physics & Sensor Realism Tests (SpikeHAL)
# ---------------------------------------------------------------------------


def test_dc_motor_torque_speed_back_emf_curve_and_backlash():
    scene = build_scene(spawn_x_m=0.80, spawn_y_m=0.57, spawn_heading_deg=0.0)
    hal = SpikeHAL(scene, enable_dc_torque_curve=True, backlash_deg=1.0)
    ms = hal.motors["E"]
    assert ms.joint_id is not None and ms.actuator_id is not None

    # Analytical curve: stall (0 dps) = full max_torque; high speed << stall torque
    tau_stall = hal.motor_available_torque_nm("E", speed_dps=0.0)
    tau_mid = hal.motor_available_torque_nm("E", speed_dps=525.0)
    tau_high = hal.motor_available_torque_nm("E", speed_dps=1050.0)
    assert tau_stall == pytest.approx(ms.max_torque, rel=1e-6)
    assert tau_high < tau_mid < tau_stall
    assert tau_high == pytest.approx(ms.max_torque * 0.18, rel=1e-3)

    # Verify live apply_controls caps forward torque at high speed while allowing full braking torque
    dof_adr = scene.model.jnt_dofadr[ms.joint_id]
    ms.backlash_offset_deg = 0.5  # fully engaged in + direction
    ms.mode = "velocity"
    ms.target_vel_dps = ms.max_dps
    ms.cmd_vel_dps = ms.max_dps

    # Low speed (0 dps) -> full stall torque available
    scene.data.qvel[dof_adr] = 0.0
    hal.apply_controls(scene.dt)
    low_speed_ctrl = scene.data.ctrl[ms.actuator_id]
    assert low_speed_ctrl == pytest.approx(ms.max_torque, abs=1e-4)

    # High forward speed (900 dps) -> forward driving torque capped below stall torque by back-EMF
    scene.data.qvel[dof_adr] = np.deg2rad(900.0)
    hal.apply_controls(scene.dt)
    high_speed_ctrl = scene.data.ctrl[ms.actuator_id]
    expected_high_cap = hal.motor_available_torque_nm("E", speed_dps=900.0)
    assert high_speed_ctrl <= expected_high_cap + 1e-6
    assert high_speed_ctrl < 0.35 * ms.max_torque

    # Opposing/braking command while spinning fast forward -> full braking torque allowed once lash couples
    ms.backlash_offset_deg = -0.5  # engaged in reverse/braking direction
    ms.target_vel_dps = -ms.max_dps
    ms.cmd_vel_dps = -ms.max_dps
    scene.data.qvel[dof_adr] = np.deg2rad(900.0)
    hal.apply_controls(scene.dt)
    braking_ctrl = scene.data.ctrl[ms.actuator_id]
    assert braking_ctrl == pytest.approx(-ms.max_torque, abs=1e-4)

    # Verify Technic gear backlash absorbs lash on torque reversal within [-backlash_deg/2, +backlash_deg/2]
    hal_lash = SpikeHAL(scene, enable_dc_torque_curve=True, backlash_deg=2.0)
    ms_l = hal_lash.motors["E"]
    ms_l.backlash_offset_deg = 1.0  # engaged forward (+half_lash)
    ms_l.mode = "velocity"
    ms_l.target_vel_dps = -200.0
    ms_l.cmd_vel_dps = -200.0
    scene.data.qvel[dof_adr] = 0.0
    hal_lash.apply_controls(0.001)
    # First 1 ms of reversal is still absorbing the 2.0 deg deadband -> zero shaft torque transmitted
    assert ms_l.last_torque_nm == 0.0
    assert -1.0 <= ms_l.backlash_offset_deg < 1.0

    # Disabling DC torque curve restores flat max_torque cap at high speed
    hal_flat = SpikeHAL(scene, enable_dc_torque_curve=False, backlash_deg=0.0)
    assert hal_flat.motor_available_torque_nm("E", speed_dps=1000.0) == pytest.approx(ms.max_torque)


def test_motor_stall_detection_against_east_wall_and_telemetry():
    scene = build_scene(spawn_x_m=TABLE_LENGTH_M - 0.092 - 0.045, spawn_y_m=0.57, spawn_heading_deg=0.0)
    hal = SpikeHAL(scene)

    # Settle robot
    for _ in range(100):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
    assert hal.motor_is_stalled("E") is False
    assert hal.motor_is_stalled("A") is False

    # Drive forward at wall-squaring speed (6% = 63 dps > 30 dps threshold, below tire slip breakaway)
    hal.start_dual_speed(6.0, 6.0)

    # While moving freely toward the wall, motors are NOT stalled
    for _ in range(200):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
    assert hal.motor_is_stalled("E") is False
    assert hal.motor_is_stalled("A") is False

    # Continue until robot contacts East wall and stalls for > 0.15 s.
    for _ in range(1800):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)

    assert hal.motor_is_stalled("E") is True
    assert hal.motor_is_stalled("A") is True
    assert hal.motor_is_stalled("EA") is True

    # Telemetry snapshot surfaces all required live fields
    hal.set_matrix_display("9" * 25)
    snap = hal.telemetry_snapshot()
    assert snap["sim_time_s"] > 1.0
    assert set(snap["pose"].keys()) == {"x_m", "y_m", "heading_deg"}
    assert isinstance(snap["gyro_yaw_deg"], float)
    assert snap["motor_stalled"]["E"] is True
    assert snap["motor_stalled"]["A"] is True
    assert snap["motors"]["E"]["stalled"] is True
    assert "B" in snap["color"]
    assert 0 <= snap["color"]["B"]["reflection"] <= 100
    assert isinstance(snap["color"]["B"]["name"], str)
    assert len(snap["color"]["B"]["rgb"]) == 3
    assert 40.0 <= snap["distance_mm"] <= 2000.0
    assert snap["led_matrix"] == "9" * 25


def test_ultrasonic_7_ray_cone_detects_off_center_obstacle_and_is_exact_on_flat_wall():
    # 1. Flat perpendicular East wall from table center -> exact (< 1 mm error)
    scene_wall = build_scene(spawn_x_m=1.181, spawn_y_m=0.5715, spawn_heading_deg=0.0, missions=None)
    hal_wall = SpikeHAL(scene_wall)
    for _ in range(100):
        hal_wall.apply_controls(scene_wall.dt)
        mujoco.mj_step(scene_wall.model, scene_wall.data)

    sid = mujoco.mj_name2id(scene_wall.model, mujoco.mjtObj.mjOBJ_SITE, "distance_site")
    expected_mm = (TABLE_LENGTH_M - float(scene_wall.data.site_xpos[sid][0])) * 1000.0
    measured_mm = hal_wall.distance_mm("F")
    assert abs(measured_mm - expected_mm) < 1.0

    # 2. Narrow mission obstacle (M12 tree trunk, 16 mm radius at x=2.117, y=0.759)
    #    placed +/-2.2 cm off the sensor's centerline (~20 cm ahead of sensor).
    #    A single center ray passes 6 mm clear of the trunk and hits the East wall (~445 mm),
    #    while the 7-ray ultrasonic cone detects the trunk at ~185-210 mm!
    trunk_x = 0.181 + 1.936  # 2.117 m
    trunk_y = 0.759
    for lateral_offset_m in (+0.022, -0.022):
        scene_obs = build_scene(
            spawn_x_m=trunk_x - 0.286,  # distance_site at trunk_x - 0.200 m
            spawn_y_m=trunk_y + lateral_offset_m,
            spawn_heading_deg=0.0,
            missions=["M12"],
        )
        hal_obs = SpikeHAL(scene_obs)
        for _ in range(50):
            hal_obs.apply_controls(scene_obs.dt)
            mujoco.mj_step(scene_obs.model, scene_obs.data)

        # At official Rz(6 deg) pose, the full-envelope M12 root seed (height 44.4 mm) sits
        # directly ahead on the West side, and the red Support Tie stands on the South side
        # (y=0.736 m); verify both echoes in order before moving them aside to symmetrically
        # verify both +/-0.022 m off-center echoes against the bare 16 mm trunk.
        if lateral_offset_m < 0.0:
            seed_cone_mm = hal_obs.distance_mm("F")
            assert 70.0 < seed_cone_mm < 105.0, f"Expected West M12 seed echo, got {seed_cone_mm:.1f} mm"
            seed_jid = mujoco.mj_name2id(scene_obs.model, mujoco.mjtObj.mjOBJ_JOINT, "m12_seed_fj")
            seed_qa = int(scene_obs.model.jnt_qposadr[seed_jid])
            scene_obs.data.qpos[seed_qa : seed_qa + 3] = [0.10, 0.12, 0.05]
            mujoco.mj_forward(scene_obs.model, scene_obs.data)

            tie_cone_mm = hal_obs.distance_mm("F")
            assert 140.0 < tie_cone_mm < 210.0, f"Expected South M12 support tie echo, got {tie_cone_mm:.1f} mm"
            tie_jid = mujoco.mj_name2id(scene_obs.model, mujoco.mjtObj.mjOBJ_JOINT, "m12_tie_fj")
            tie_qa = int(scene_obs.model.jnt_qposadr[tie_jid])
            scene_obs.data.qpos[tie_qa : tie_qa + 3] = [0.10, 0.20, 0.05]
            mujoco.mj_forward(scene_obs.model, scene_obs.data)

        # Verify single center ray misses the trunk and hits the East wall (> 400 mm away).
        # Uses the same geomgroup mask as the HAL: group-2 detail geoms are decorative
        # and must not register as obstacles for the ultrasonic cone check.
        sid_o = mujoco.mj_name2id(scene_obs.model, mujoco.mjtObj.mjOBJ_SITE, "distance_site")
        origin = scene_obs.data.site_xpos[sid_o].copy()
        forward = scene_obs.data.site_xmat[sid_o].reshape(3, 3)[:, 0]
        body_exc = mujoco.mj_name2id(scene_obs.model, mujoco.mjtObj.mjOBJ_BODY, "robot")
        gid = np.array([-1], dtype=np.int32)
        center_ray_mm = float(
            mujoco.mj_ray(scene_obs.model, scene_obs.data, origin, forward, ULTRASONIC_GEOMGROUP, 1, body_exc, gid) * 1000.0
        )
        assert center_ray_mm > 400.0, f"Center ray should miss narrow trunk, got {center_ray_mm:.1f} mm"

        # 7-ray ultrasonic cone MUST detect the off-center trunk
        cone_mm = hal_obs.distance_mm("F")
        assert 150.0 < cone_mm < 230.0, f"7-ray cone failed to detect off-center trunk: {cone_mm:.1f} mm"


def test_color_sensor_height_dependent_optical_blur_and_falloff():
    scene = build_scene(spawn_x_m=0.35, spawn_y_m=0.36, spawn_heading_deg=0.0, missions=None)
    hal = SpikeHAL(scene)

    cl_pos = scene.profile.sensors["color_left"]["pos_m"]
    ox, oy, oz = float(cl_pos[0]), float(cl_pos[1]), float(cl_pos[2])
    qadr = scene.model.jnt_qposadr[mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, "robot_root")]

    def sample_at(sensor_x: float, sensor_y: float, sensor_z: float) -> tuple[int, tuple[int, int, int]]:
        scene.data.qpos[qadr : qadr + 3] = [sensor_x - ox, sensor_y - oy, sensor_z - oz]
        scene.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(scene.model, scene.data)
        return hal.color_reflection("B"), hal.color_rgb("B")

    # Sample 8 mm on either side of the sharp black border / white Left Launch Area edge (at MAT_X_MIN_M + 12 mm)
    edge_x = MAT_X_MIN_M + 0.012
    edge_y = 0.36

    ref_w_low, rgb_w_low = sample_at(edge_x + 0.008, edge_y, 0.010)
    ref_b_low, rgb_b_low = sample_at(edge_x - 0.008, edge_y, 0.010)

    ref_w_high, rgb_w_high = sample_at(edge_x + 0.008, edge_y, 0.040)
    ref_b_high, rgb_b_high = sample_at(edge_x - 0.008, edge_y, 0.040)

    # Reflection contrast is much sharper at 10 mm height than at 40 mm height
    contrast_ref_low = ref_w_low - ref_b_low
    contrast_ref_high = ref_w_high - ref_b_high
    assert contrast_ref_low > 75
    assert contrast_ref_high < contrast_ref_low - 25

    # Pure optical spotlight blur (RGB luminance contrast before height falloff) is also strictly softer at 40 mm
    lum = lambda rgb: 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    contrast_rgb_low = lum(rgb_w_low) - lum(rgb_b_low)
    contrast_rgb_high = lum(rgb_w_high) - lum(rgb_b_high)
    assert contrast_rgb_low > 180.0
    assert contrast_rgb_high < contrast_rgb_low - 40.0
    # At 40 mm height, black side brightens from white bleed & white side darkens from black bleed
    assert lum(rgb_b_high) > lum(rgb_b_low) + 15.0
    assert lum(rgb_w_high) < lum(rgb_w_low) - 15.0


# ---------------------------------------------------------------------------
# 2. 2.5-Minute Full Match Multi-Launch Runner Tests (MatchRunner)
# ---------------------------------------------------------------------------


def test_precision_token_official_scoring_table():
    expected = {6: 50, 5: 50, 4: 35, 3: 25, 2: 15, 1: 10, 0: 0}
    for tokens, pts in expected.items():
        assert precision_token_points(tokens) == pts
    # Clamping outside 0..6
    assert precision_token_points(9) == 50
    assert precision_token_points(-2) == 0


def test_match_runner_persists_mission_state_across_attachment_swap(tmp_path: Path):
    create_builtin_attachments()

    prog1 = _make_m02_sweep_program(tmp_path / "launch1_m02.llsp3")
    prog2 = _make_straight_drive_program(tmp_path / "launch2_home.llsp3", "launch2_home", cm=25.0, speed_pct=40.0)

    launches = [
        LaunchSpec(
            name="Launch 1: Exploding Seeds (M02)",
            llsp3_path=prog1,
            attachment="wide_plow_sweeper",
            x_m=0.58,
            y_m=0.541,
            heading_deg=0.0,
            pit_stop_s=0.0,
            max_launch_s=15.0,
        ),
        LaunchSpec(
            name="Launch 2: Fork Scout from Launch Area",
            llsp3_path=prog2,
            attachment="dual_fork_lifter",
            x_m=0.34,
            y_m=0.24,
            heading_deg=0.0,
            pit_stop_s=6.0,
            max_launch_s=15.0,
        ),
    ]

    runner = MatchRunner(
        launches=launches,
        missions=["M02", "M07", "M10"],
        match_limit_s=150.0,
        initial_precision_tokens=5,
    )
    report = runner.run()

    assert report.timed_out is False
    assert len(report.launches) == 2
    lr1, lr2 = report.launches
    assert lr1.completed is True and lr1.error is None
    assert lr2.completed is True and lr2.error is None

    # Pit stop of 6.0 s advances the 2:30 match clock between Launch 1 and Launch 2
    assert lr1.start_time_s == pytest.approx(0.0, abs=1e-6)
    assert lr2.start_time_s == pytest.approx(lr1.end_time_s + 6.0, abs=1e-4)
    assert report.total_match_time_s == pytest.approx(lr2.end_time_s, abs=1e-4)
    assert report.total_match_time_s < 150.0

    # Launch 1 physically dislodged all 3 M02 seeds (30 pts)
    assert lr1.score_delta_pts == 30, f"Expected M02 +30 pts on Launch 1, got {lr1.score_delta_pts}"

    # After Launch 2 swapped to dual_fork_lifter & ran from Launch Area, M02 stayed scored (30 pts)
    by_id = {m.mission_id: m for m in report.mission_score.missions}
    assert by_id["M02"].points == 30, f"M02 did not persist across Launch 2: {by_id['M02']}"
    assert by_id["M10"].points == 20, f"M10 should remain intact: {by_id['M10']}"
    assert lr2.score_delta_pts == 0

    # Launch 2 robot actually moved forward from (0.34, 0.24)
    assert lr2.final_pose[0] > 0.50

    # Precision tokens (5 -> 50 pts) + Mission points (30 + 20 = 50 pts) = 100 pts
    assert report.precision_tokens == 5
    assert report.precision_points == 50
    assert report.total_points == report.mission_score.total_points + 50
    assert report.total_points == 100

    summary = report.format_summary()
    assert "Launch 1: Exploding Seeds (M02)" in summary
    assert "Launch 2: Fork Scout from Launch Area" in summary
    assert "Precision Tokens (5/6): +50 pts" in summary
    assert "GRAND TOTAL: 100 pts" in summary


def test_match_runner_enforces_150s_match_clock_limit(tmp_path: Path):
    # Case 1: 150.0 s official match limit hit across multi-launch pit stops + waits
    wait_short = _make_wait_program(tmp_path / "wait_1s.llsp3", "wait_1s", duration_s=1.0)
    wait_long = _make_wait_program(tmp_path / "wait_10s.llsp3", "wait_10s", duration_s=10.0)

    launches_150 = [
        LaunchSpec(name="L1", llsp3_path=wait_short, pit_stop_s=0.0, max_launch_s=30.0),
        LaunchSpec(name="L2", llsp3_path=wait_short, pit_stop_s=70.0, max_launch_s=30.0),
        LaunchSpec(name="L3", llsp3_path=wait_long, pit_stop_s=75.0, max_launch_s=30.0),
        LaunchSpec(name="L4_never_runs", llsp3_path=wait_short, pit_stop_s=5.0, max_launch_s=30.0),
    ]
    report = MatchRunner(
        launches=launches_150,
        missions=["M02"],
        match_limit_s=150.0,
        initial_precision_tokens=4,
    ).run()

    assert report.timed_out is True
    assert report.match_limit_s == 150.0
    assert report.total_match_time_s == pytest.approx(150.0, abs=1e-4)
    assert report.launches[0].completed is True
    assert report.launches[1].completed is True
    # L3 starts at ~147.2 s and gets cut off at 150.0 s (cannot finish its 10 s wait)
    assert report.launches[2].completed is False
    assert report.launches[2].end_time_s == pytest.approx(150.0, abs=1e-4)
    # L4 never runs because time is already expired
    assert report.launches[3].completed is False
    assert report.launches[3].sim_duration_s == 0.0
    assert report.precision_points == 35
    assert "TIME EXPIRED" in report.format_summary()


def test_capture_and_restore_mission_state_roundtrip():
    create_builtin_attachments()
    s1 = build_scene(attachment="wide_plow_sweeper", missions=["M02", "M07"])
    # Manually displace M02 seed 1 and M07 mycelium slide
    jid_s1 = mujoco.mj_name2id(s1.model, mujoco.mjtObj.mjOBJ_JOINT, "m02_seed_1_fj")
    q_s1 = s1.model.jnt_qposadr[jid_s1]
    s1.data.qpos[q_s1 : q_s1 + 3] = [0.95, 0.42, 0.012]

    jid_m7 = mujoco.mj_name2id(s1.model, mujoco.mjtObj.mjOBJ_JOINT, "m07_mycelium_joint")
    q_m7 = s1.model.jnt_qposadr[jid_m7]
    s1.data.qpos[q_m7] = 0.085
    mujoco.mj_forward(s1.model, s1.data)

    saved = capture_mission_state(s1)
    assert "m02_seed_1_fj" in saved
    assert "m07_mycelium_joint" in saved
    assert "robot_root" not in saved
    assert "joint_drive_left" not in saved

    # Rebuild with a completely different attachment and restore
    s2 = build_scene(attachment="dual_fork_lifter", missions=["M02", "M07"])
    count = restore_mission_state(s2, saved)
    assert count == len(saved)

    jid_s1_2 = mujoco.mj_name2id(s2.model, mujoco.mjtObj.mjOBJ_JOINT, "m02_seed_1_fj")
    q_s1_2 = s2.model.jnt_qposadr[jid_s1_2]
    assert np.allclose(s2.data.qpos[q_s1_2 : q_s1_2 + 3], [0.95, 0.42, 0.012])

    jid_m7_2 = mujoco.mj_name2id(s2.model, mujoco.mjtObj.mjOBJ_JOINT, "m07_mycelium_joint")
    q_m7_2 = s2.model.jnt_qposadr[jid_m7_2]
    assert s2.data.qpos[q_m7_2] == pytest.approx(0.085)


def test_cli_hud_line_formats_telemetry_snapshot():
    from fll_sim.cli import _format_hud_line

    scene = build_scene(missions=[])
    hal = SpikeHAL(scene)
    hud = _format_hud_line(hal.telemetry_snapshot(), 40)
    assert "pos=(" in hud
    assert "score= 40 pts" in hud


def test_equipment_inspection_bonus_and_limits(tmp_path: Path):
    create_builtin_attachments()

    # 1. Legal Left Launch Area start with adb_dozer_blade + Bag 20 m13_keystone passes (+20 pts)
    s_left = build_scene(spawn_x_m=0.34, spawn_y_m=0.24, spawn_heading_deg=0.0, attachment="adb_dozer_blade", missions=["M13"])
    ok_l, pts_l, _ = check_equipment_inspection(s_left)
    assert ok_l is True and pts_l == 20

    # 2. Legal Right Launch Area start without keystone passes (+20 pts)
    s_right = build_scene(spawn_x_m=2.02, spawn_y_m=0.24, spawn_heading_deg=180.0, attachment="adb_dozer_blade", missions=[])
    ok_r, pts_r, _ = check_equipment_inspection(s_right)
    assert ok_r is True and pts_r == 20

    # 3. Mid-field spawn fails inspection (0 pts)
    s_mid = build_scene(spawn_x_m=0.58, spawn_y_m=0.541, spawn_heading_deg=0.0, attachment="adb_dozer_blade", missions=[])
    ok_m, pts_m, _ = check_equipment_inspection(s_mid)
    assert ok_m is False and pts_m == 0

    # 4. Over-height (> 305 mm) equipment fails inspection (0 pts)
    s_tall = build_scene(spawn_x_m=0.34, spawn_y_m=0.24, spawn_heading_deg=0.0, missions=["M13"])
    ks_jid = mujoco.mj_name2id(s_tall.model, mujoco.mjtObj.mjOBJ_JOINT, "m13_keystone_fj")
    ks_qa = int(s_tall.model.jnt_qposadr[ks_jid])
    s_tall.data.qpos[ks_qa : ks_qa + 3] = [0.235, 0.080, 0.315]
    mujoco.mj_forward(s_tall.model, s_tall.data)
    ok_t, pts_t, _ = check_equipment_inspection(s_tall)
    assert ok_t is False and pts_t == 0

    # 5. MatchRunner awards +20 pts Equipment Inspection bonus for a legal Launch Area start
    wait_prog = _make_wait_program(tmp_path / "wait_insp.llsp3", "wait_insp", duration_s=0.2)
    report = MatchRunner(
        launches=[LaunchSpec(name="L1", llsp3_path=wait_prog, x_m=0.34, y_m=0.24, heading_deg=0.0)],
        missions=["M10"],
        initial_precision_tokens=6,
    ).run()
    assert report.equipment_inspection_passed is True
    assert report.equipment_inspection_points == 20
    assert report.total_points == report.mission_score.total_points + report.precision_points + 20
    assert "Equipment Inspection (PASS): +20 pts" in report.format_summary()
