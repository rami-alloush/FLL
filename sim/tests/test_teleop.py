"""Headless unit and physics tests for interactive keyboard teleop driving."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from fll_sim.cad import BUILTIN_ATTACHMENT_NAMES, create_builtin_attachments
from fll_sim.engine import (
    CAMERA_MODES,
    InteractiveProgramRunner,
    TeleopController,
    TeleopInput,
    build_scene,
    discover_workspace_llsp3,
    list_available_attachments,
    normalize_dropped_path,
    select_perturb_body,
    unproject_cursor_to_table_xy,
)
from fll_sim.engine.teleop import (
    _LED_ARM,
    _LED_BACKWARD,
    _LED_FORWARD,
    _LED_IDLE,
    _LED_LEFT,
    _LED_PAUSED,
    _LED_RIGHT,
    _apply_camera_preset,
    _build_controls_overlay,
    _build_telemetry_overlay,
    _update_tracking_camera,
)
from fll_sim.missions import evaluate_bioglow_score
from fll_sim.spike_hal import SpikeHAL


def _step(scene, hal: SpikeHAL, ctrl: TeleopController, inp: TeleopInput, seconds: float) -> None:
    steps = int(round(seconds / scene.dt))
    for _ in range(steps):
        ctrl.apply(inp)
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)


def test_teleop_wheel_mixing_and_speed_controls():
    scene = build_scene(missions="none")
    hal = SpikeHAL(scene)
    ctrl = TeleopController(hal, drive_speed_pct=60.0, turn_ratio=0.65, precision_scale=0.4)

    assert ctrl.compute_wheel_speeds(TeleopInput()) == (0.0, 0.0)
    assert ctrl.compute_wheel_speeds(TeleopInput(forward=True)) == pytest.approx((60.0, 60.0))
    assert ctrl.compute_wheel_speeds(TeleopInput(backward=True)) == pytest.approx((-60.0, -60.0))

    # Pure spin: right turns CW (left > 0, right < 0)
    l_r, r_r = ctrl.compute_wheel_speeds(TeleopInput(right=True))
    assert l_r > 0 and r_r == pytest.approx(-l_r)

    # Arc right while moving forward: left wheel faster than right wheel, both positive
    l_arc, r_arc = ctrl.compute_wheel_speeds(TeleopInput(forward=True, right=True))
    assert l_arc == pytest.approx(60.0)
    assert 0.0 < r_arc < l_arc

    # Precision mode scales speed by precision_scale
    assert ctrl.compute_wheel_speeds(TeleopInput(forward=True, precision=True)) == pytest.approx((24.0, 24.0))

    # Speed adjustments clamp cleanly to [10, 100]
    assert ctrl.adjust_speed(+100.0) == 100.0
    assert ctrl.adjust_speed(-200.0) == 10.0
    assert ctrl.adjust_arm_speed(+100.0) == 100.0
    assert ctrl.adjust_arm_speed(-200.0) == 10.0


def test_teleop_drives_robot_and_updates_hub_leds():
    scene = build_scene(spawn_x_m=1.0, spawn_y_m=0.57, spawn_heading_deg=0.0, missions="none")
    hal = SpikeHAL(scene)
    ctrl = TeleopController(hal, drive_speed_pct=60.0)
    assert hal.matrix_display == _LED_IDLE

    # Drive forward (+X)
    _step(scene, hal, ctrl, TeleopInput(forward=True), 0.7)
    x1, _, h1 = scene.robot_pose()
    assert x1 > 1.12
    assert abs(h1) < 5.0
    assert hal.matrix_display == _LED_FORWARD

    # Release keys -> brakes smoothly to rest and restores idle LED
    _step(scene, hal, ctrl, TeleopInput(), 0.4)
    assert hal.matrix_display == _LED_IDLE
    x_stop, _, _ = scene.robot_pose()
    _step(scene, hal, ctrl, TeleopInput(), 0.2)
    x_after, _, _ = scene.robot_pose()
    assert abs(x_after - x_stop) < 0.005

    # Spin right (CW => positive heading_deg)
    _step(scene, hal, ctrl, TeleopInput(right=True), 0.5)
    assert hal.matrix_display == _LED_RIGHT
    _, _, h_right = scene.robot_pose()
    assert h_right > 15.0

    # Spin left (CCW => decreases heading_deg)
    _step(scene, hal, ctrl, TeleopInput(left=True), 0.7)
    assert hal.matrix_display == _LED_LEFT
    _, _, h_left = scene.robot_pose()
    assert h_left < h_right - 20.0

    # Reverse
    _step(scene, hal, ctrl, TeleopInput(backward=True), 0.4)
    assert hal.matrix_display == _LED_BACKWARD

    # Pause LED
    ctrl.stop_all(paused=True)
    assert hal.matrix_display == _LED_PAUSED


def test_teleop_controls_port_c_and_d_attachments_and_holds_position():
    create_builtin_attachments()
    scene = build_scene(
        spawn_x_m=1.0,
        spawn_y_m=0.57,
        spawn_heading_deg=0.0,
        attachment="adb_dozer_blade",
        missions="none",
    )
    hal = SpikeHAL(scene)
    ctrl = TeleopController(hal, arm_speed_pct=50.0)

    c0 = hal.motor_degree_counted("C")
    d0 = hal.motor_degree_counted("D")

    # Raise Port C (CCW => negative joint angle) and Port D
    _step(scene, hal, ctrl, TeleopInput(port_c_up=True, port_d_up=True), 0.35)
    assert hal.matrix_display == _LED_ARM
    c_up = hal.motor_degree_counted("C")
    d_up = hal.motor_degree_counted("D")
    assert c_up < c0 - 15.0
    assert d_up < d0 - 15.0

    # Release keys -> position hold engages and keeps hold target stable across ticks
    _step(scene, hal, ctrl, TeleopInput(), 0.05)
    hold_c_target = hal.motors["C"].hold_joint_deg
    assert hold_c_target is not None
    _step(scene, hal, ctrl, TeleopInput(), 0.25)
    assert hal.motors["C"].hold_joint_deg == hold_c_target
    assert abs(hal.motor_degree_counted("C") - c_up) < 10.0

    # Lower Port C (CW => increases joint angle)
    _step(scene, hal, ctrl, TeleopInput(port_c_down=True), 0.35)
    c_down = hal.motor_degree_counted("C")
    assert c_down > c_up + 15.0


def test_camera_presets_and_overlays():
    scene = build_scene(spawn_x_m=0.5, spawn_y_m=0.4, spawn_heading_deg=-90.0, missions="M01")
    hal = SpikeHAL(scene)
    ctrl = TeleopController(hal)
    cam = mujoco.MjvCamera()

    for mode in CAMERA_MODES:
        _apply_camera_preset(cam, mode, scene)
        _update_tracking_camera(cam, mode, scene, 0.016)
    assert cam.distance > 0.0

    # Verify MuJoCo 4.x mjv_moveCamera signature for orbit, pan, and zoom
    az0 = cam.azimuth
    dist0 = cam.distance
    mujoco.mjv_moveCamera(scene.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V, 0.1, 0.05, cam)
    assert cam.azimuth != az0
    mujoco.mjv_moveCamera(scene.model, mujoco.mjtMouse.mjMOUSE_MOVE_V, 0.05, 0.05, cam)
    mujoco.mjv_moveCamera(scene.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.1, cam)
    assert cam.distance != dist0

    ctrl_l, ctrl_r = _build_controls_overlay()
    assert "W / S" in ctrl_l and "Port C" in ctrl_r

    snap = hal.telemetry_snapshot()
    score = evaluate_bioglow_score(scene)
    tel_l, tel_r = _build_telemetry_overlay(snap, ctrl, score, "chase", paused=False, precision=True)
    assert "BIOGLOW Score" in tel_l
    assert "PRECISION" in tel_r and "CHASE" in tel_r


def test_cli_drive_help():
    res = subprocess.run(
        [sys.executable, "-m", "fll_sim.cli", "drive", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--drive-speed" in res.stdout
    assert "--camera" in res.stdout
    assert "--attachment" in res.stdout
    assert "--llsp3" in res.stdout


def test_cli_launch_and_shell_script_help():
    res = subprocess.run(
        [sys.executable, "-m", "fll_sim.cli", "launch", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "llsp3" in res.stdout
    assert "--auto-run" in res.stdout

    launcher = Path(__file__).resolve().parents[2] / "launch_sim.sh"
    assert launcher.exists()
    res_sh = subprocess.run([str(launcher), "--help"], capture_output=True, text=True, check=True)
    assert "--auto-run" in res_sh.stdout


def test_set_robot_pose_and_hal_reset_preserve_mission_state():
    scene = build_scene(spawn_x_m=0.34, spawn_y_m=0.24, spawn_heading_deg=0.0, missions=["M02", "M07"])
    hal = SpikeHAL(scene)
    ctrl = TeleopController(hal)

    # Displace M02 seed 1 and flip M07 mycelium trap
    s1_qa = int(scene.model.jnt_qposadr[mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, "m02_seed_1_fj")])
    scene.data.qpos[s1_qa : s1_qa + 3] = [0.95, 0.42, 0.030]
    m7_qa = int(scene.model.jnt_qposadr[mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, "m07_mycelium_joint")])
    scene.data.qpos[m7_qa] = 2.1
    mujoco.mj_forward(scene.model, scene.data)

    # Drive robot forward so velocities, encoders, and yaw are non-zero
    _step(scene, hal, ctrl, TeleopInput(forward=True, right=True), 0.4)
    assert abs(hal.motor_degree_counted("E")) > 10.0
    s1_before = scene.data.qpos[s1_qa : s1_qa + 3].copy()
    m7_before = float(scene.data.qpos[m7_qa])

    # Reposition only robot and reset HAL for program start
    pose = scene.set_robot_pose(1.10, 0.65, -45.0)
    hal.reset_for_program_start()
    assert pose[0] == pytest.approx(1.10, abs=1e-3)
    assert pose[1] == pytest.approx(0.65, abs=1e-3)
    assert pose[2] == pytest.approx(-45.0, abs=0.1)

    # Robot subtree velocities, encoders, and gyro yaw are zeroed
    r_jid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, "robot_root")
    r_da = int(scene.model.jnt_dofadr[r_jid])
    assert np.allclose(scene.data.qvel[r_da : r_da + 6], 0.0)
    assert hal.motor_degree_counted("E") == pytest.approx(0.0, abs=1e-3)
    assert hal.motor_degree_counted("A") == pytest.approx(0.0, abs=1e-3)
    assert hal.orientation_axis("yaw") == pytest.approx(0.0, abs=1e-3)

    # Mission states remain untouched by set_robot_pose + reset_for_program_start
    assert np.allclose(scene.data.qpos[s1_qa : s1_qa + 3], s1_before)
    assert float(scene.data.qpos[m7_qa]) == pytest.approx(m7_before)


def test_unproject_cursor_to_table_xy_and_drop_path_normalization():
    scene = build_scene(missions="none")
    mjv_scene = mujoco.MjvScene(scene.model, maxgeom=1000)
    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()
    pert = mujoco.MjvPerturb()

    for mode in ("overview", "top"):
        _apply_camera_preset(cam, mode, scene)
        mujoco.mjv_updateScene(scene.model, scene.data, opt, pert, cam, mujoco.mjtCatBit.mjCAT_ALL, mjv_scene)
        hit = unproject_cursor_to_table_xy(
            mjv_scene, 720.0, 430.0, 1440, 860, plane_z=float(cam.lookat[2])
        )
        assert hit is not None
        assert hit[0] == pytest.approx(float(cam.lookat[0]), abs=0.001)
        assert hit[1] == pytest.approx(float(cam.lookat[1]), abs=0.001)

    p_uri = normalize_dropped_path("file:///home/rami/Work/FLL/robot/Scrimmage%203.llsp3")
    assert p_uri == Path("/home/rami/Work/FLL/robot/Scrimmage 3.llsp3").resolve()
    p_plain = normalize_dropped_path("  '/home/rami/Work/FLL/robot/Mission 1.llsp3'  ")
    assert p_plain == Path("/home/rami/Work/FLL/robot/Mission 1.llsp3").resolve()


def test_interactive_program_runner_manual_pose_load_run_override_and_reset():
    llsp3_files = discover_workspace_llsp3()
    pd_path = next((p for p in llsp3_files if p.name == "PD_Straight_Line.llsp3"), None)
    assert pd_path is not None, f"PD_Straight_Line.llsp3 not found in {llsp3_files}"

    scene = build_scene(missions=["M02"])
    hal = SpikeHAL(scene)
    ctrl = TeleopController(hal)
    runner = InteractiveProgramRunner(scene, hal, ctrl)

    # 1. Manual positioning helpers
    p_left = runner.snap_to_launch_area("left")
    assert p_left[:2] == pytest.approx((0.34, 0.24), abs=1e-3)
    p_aim = runner.aim_robot_toward(0.34, 0.80)
    assert p_aim[2] == pytest.approx(-90.0, abs=0.5)
    p_nudge = runner.nudge_heading(15.0)
    assert p_nudge[2] == pytest.approx(-75.0, abs=0.5)

    # Place robot in open space facing East (+X) and save manual launch pose
    start_pose = runner.set_manual_pose(0.60, 0.30, 0.0, mark_as_start=True)
    runner.load_file(pd_path, auto_start=False)
    assert runner.running_code is False
    assert runner.program_label == "PD_Straight_Line.llsp3"
    assert runner.start_program(reload_from_disk=True) is True
    assert runner.running_code is True

    # Run briefly and verify robot moves forward (+X) from manual start pose
    for _ in range(35):
        runner.step(0.02, TeleopInput())
    rx, ry, _ = scene.robot_pose()
    assert rx > start_pose[0] + 0.04, f"Expected robot to drive +X from manual pose, got x={rx:.3f}"
    assert abs(ry - start_pose[1]) < 0.05

    # Manual key override immediately stops executing code
    runner.step(0.02, TeleopInput(backward=True))
    assert runner.running_code is False
    assert "MANUAL OVERRIDE" in runner.status_text

    # Return robot to saved manual start (B) preserves displaced mission state
    s1_qa = int(scene.model.jnt_qposadr[mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, "m02_seed_1_fj")])
    scene.data.qpos[s1_qa : s1_qa + 3] = [1.05, 0.45, 0.030]
    mujoco.mj_forward(scene.model, scene.data)
    ret_pose = runner.return_robot_to_start_pose()
    assert ret_pose[:2] == pytest.approx(start_pose[:2], abs=1e-3)
    assert np.allclose(scene.data.qpos[s1_qa : s1_qa + 3], [1.05, 0.45, 0.030])

    # Reset field (R) restores missions while keeping saved manual start pose
    runner.reset_field_to_start_pose()
    assert scene.robot_pose()[:2] == pytest.approx(start_pose[:2], abs=1e-3)
    assert scene.data.qpos[s1_qa + 2] > 0.080


def test_manual_teleop_updates_m04_sticky_habitat_flag():
    scene = build_scene(missions=["M04"], m04_layout=1)
    hal = SpikeHAL(scene)
    ctrl = TeleopController(hal)
    runner = InteractiveProgramRunner(scene, hal, ctrl)
    m, d = scene.model, scene.data

    l1_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m04_leaf_1_fj")])
    l2_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m04_leaf_2_fj")])
    kt_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m04_katydid_fj")])
    kt_orig = d.qpos[kt_qa : kt_qa + 7].copy()

    d.qpos[l1_qa : l1_qa + 3] = [0.85, 0.50, 0.015]
    d.qpos[l2_qa : l2_qa + 3] = [0.95, 0.50, 0.015]
    d.qpos[kt_qa : kt_qa + 3] = [0.90, 0.85, 0.020]
    mujoco.mj_forward(m, d)
    runner.step(0.01, TeleopInput())
    assert scene.m04_katydid_left_habitat is True

    # Returning katydid afterwards keeps sticky penalty (10 pts max instead of 30)
    d.qpos[kt_qa : kt_qa + 7] = kt_orig
    mujoco.mj_forward(m, d)
    assert evaluate_bioglow_score(scene).missions[0].points == 10


def test_live_attachment_hotswap_preserves_missions_pose_and_flags():
    create_builtin_attachments()
    available = list_available_attachments()
    for name in ("default", *BUILTIN_ATTACHMENT_NAMES):
        assert name in available

    scene = build_scene(
        spawn_x_m=0.58,
        spawn_y_m=0.541,
        spawn_heading_deg=0.0,
        attachment="adb_dozer_blade",
        missions=["M02", "M04"],
        m04_layout=0,
    )
    hal = SpikeHAL(scene)
    ctrl = TeleopController(hal)
    runner = InteractiveProgramRunner(scene, hal, ctrl)
    runner.mark_current_pose_as_start()
    saved_start = runner.saved_start_pose

    # Trigger M02 for 30 pts and set sticky M04 flag
    b1 = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "m02_seed_1")
    for step in range(900):
        scene.data.xfrc_applied[b1, :3] = (1.6, 0.0, 0.0) if step < 160 else (0.0, 0.0, 0.0)
        mujoco.mj_step(scene.model, scene.data)
    scene.m04_katydid_left_habitat = True
    assert {r.mission_id: r.points for r in evaluate_bioglow_score(runner.scene).missions}["M02"] == 30
    pose_before = runner.scene.robot_pose()

    seen: set[str] = set()
    for _ in range(len(available)):
        new_name = runner.cycle_attachment(1)
        seen.add(new_name)
        assert runner.scene.attachment_name == new_name
        assert runner.saved_start_pose == pytest.approx(saved_start, abs=1e-4)
        assert runner.scene.robot_pose()[:2] == pytest.approx(pose_before[:2], abs=1e-3)
        assert runner.scene.m04_katydid_left_habitat is True
        assert {r.mission_id: r.points for r in evaluate_bioglow_score(runner.scene).missions}["M02"] == 30
    assert {"default", *BUILTIN_ATTACHMENT_NAMES}.issubset(seen)


def test_headless_3d_mouse_poke_perturbs_mission_body():
    scene = build_scene(missions=["M02"])
    hal = SpikeHAL(scene)
    ctrl = TeleopController(hal)
    runner = InteractiveProgramRunner(scene, hal, ctrl)

    s1_bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "m02_seed_1")
    pod_gid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, "m02_seed_1_geom")
    pod_pos = scene.data.geom_xpos[pod_gid].copy()

    mjv_scene = mujoco.MjvScene(scene.model, maxgeom=2000)
    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()
    pert = mujoco.MjvPerturb()
    cam.lookat[:] = pod_pos
    cam.distance = 0.22
    cam.elevation = -15.0
    cam.azimuth = 0.0
    mujoco.mjv_updateScene(scene.model, scene.data, opt, pert, cam, mujoco.mjtCatBit.mjCAT_ALL, mjv_scene)

    sel_bid, _ = select_perturb_body(scene.model, scene.data, opt, mjv_scene, 720.0, 430.0, 1440, 860)
    assert sel_bid == s1_bid
    assert int(scene.model.body_weldid[sel_bid]) == sel_bid

    # Perturb m02_seed_1 directly using MjvPerturb via runner.step(..., pert=pert)
    pert.select = sel_bid
    pert.active = int(mujoco.mjtPertBit.mjPERT_TRANSLATE)
    mujoco.mjv_initPerturb(scene.model, scene.data, mjv_scene, pert)
    mujoco.mjv_movePerturb(scene.model, scene.data, mujoco.mjtMouse.mjMOUSE_MOVE_H, 0.25, 0.0, mjv_scene, pert)
    for _ in range(18):
        runner.step(0.02, TeleopInput(), pert=pert)
    pert.active = 0
    scene.data.xfrc_applied[:] = 0.0
    for _ in range(45):
        runner.step(0.02, TeleopInput())
    assert evaluate_bioglow_score(scene).missions[0].points == 30
