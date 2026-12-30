"""Headless unit and physics tests for interactive keyboard teleop driving."""

from __future__ import annotations

import subprocess
import sys

import mujoco
import pytest

from fll_sim.cad import create_builtin_attachments
from fll_sim.engine import CAMERA_MODES, TeleopController, TeleopInput, build_scene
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
