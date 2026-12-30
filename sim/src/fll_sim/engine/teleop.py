"""Interactive keyboard teleop controller and GLFW 3D viewer for the FLL BIOGLOW simulator."""

from __future__ import annotations

import math
import signal
import time
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

from fll_sim.engine.scene import FLLScene
from fll_sim.missions.bioglow import ScoreReport, evaluate_bioglow_score
from fll_sim.spike_hal.hal import SpikeHAL

CameraMode = Literal["overview", "chase", "follow", "top"]
CAMERA_MODES: tuple[CameraMode, ...] = ("overview", "chase", "follow", "top")

# 5x5 SPIKE Prime Hub LED matrix icons (row 0 = -X rear .. row 4 = +X front; col 0 = +Y left .. col 4 = -Y right)
_LED_IDLE = "0000000500059500050000000"
_LED_FORWARD = "0090000900909090999000900"
_LED_BACKWARD = "0090009990909090090000900"
_LED_LEFT = "0090009000999990900000900"
_LED_RIGHT = "0090000090999990009000900"
_LED_ARM = "0000009990090900999000000"
_LED_PAUSED = "0000009090090900909000000"


@dataclass(frozen=True)
class TeleopInput:
    """Instantaneous keyboard state sampled once per frame or tick."""

    forward: bool = False
    backward: bool = False
    left: bool = False
    right: bool = False
    port_c_up: bool = False
    port_c_down: bool = False
    port_d_up: bool = False
    port_d_down: bool = False
    precision: bool = False


class TeleopController:
    """Maps live keyboard inputs to SpikeHAL drive and attachment motor commands."""

    def __init__(
        self,
        hal: SpikeHAL,
        drive_speed_pct: float = 55.0,
        arm_speed_pct: float = 45.0,
        turn_ratio: float = 0.50,
        precision_scale: float = 0.4,
    ) -> None:
        self.hal = hal
        self.drive_speed_pct = float(np.clip(drive_speed_pct, 10.0, 100.0))
        self.arm_speed_pct = float(np.clip(arm_speed_pct, 10.0, 100.0))
        self.turn_ratio = float(np.clip(turn_ratio, 0.2, 1.0))
        self.precision_scale = float(np.clip(precision_scale, 0.15, 0.9))

        self._drive_active = False
        self._port_c_dir = 0
        self._port_d_dir = 0
        self._last_led: str = ""
        self.last_left_pct: float = 0.0
        self.last_right_pct: float = 0.0

        self.configure_hal()

    def configure_hal(self) -> None:
        """Configures responsive acceleration, drive braking, and active position-hold on ports C/D."""
        lp, rp = self.hal.movement_pair
        self.hal.motor_set_stop_method(lp + rp, "brake")
        self.hal.motor_set_stop_method("CD", "hold")
        self.hal.motor_set_acceleration(lp + rp, "2800 3500")
        self.hal.motor_set_acceleration("CD", "3000 3500")
        self._drive_active = False
        self._port_c_dir = 0
        self._port_d_dir = 0
        self._last_led = ""
        self._set_led(_LED_IDLE)

    def rebind(self, hal: SpikeHAL) -> None:
        """Rebinds controller to a fresh SpikeHAL instance (e.g. after a full scene reset)."""
        self.hal = hal
        self.configure_hal()

    def adjust_speed(self, delta_pct: float) -> float:
        """Adjusts base drive speed in [10, 100]% and returns the new speed."""
        self.drive_speed_pct = float(np.clip(round(self.drive_speed_pct + delta_pct), 10.0, 100.0))
        return self.drive_speed_pct

    def adjust_arm_speed(self, delta_pct: float) -> float:
        """Adjusts attachment motor speed in [10, 100]% and returns the new speed."""
        self.arm_speed_pct = float(np.clip(round(self.arm_speed_pct + delta_pct), 10.0, 100.0))
        return self.arm_speed_pct

    def stop_all(self, paused: bool = False) -> None:
        """Immediately brakes drive wheels and holds attachment motors."""
        if self._drive_active:
            self.hal.stop_move()
            self._drive_active = False
        if self._port_c_dir != 0:
            self.hal.motor_stop("C")
            self._port_c_dir = 0
        if self._port_d_dir != 0:
            self.hal.motor_stop("D")
            self._port_d_dir = 0
        self.last_left_pct = 0.0
        self.last_right_pct = 0.0
        self._set_led(_LED_PAUSED if paused else _LED_IDLE)

    def compute_wheel_speeds(self, inp: TeleopInput) -> tuple[float, float]:
        """Computes arcade-mixed (left_pct, right_pct) drive wheel speeds in [-100, 100]."""
        throttle = (1 if inp.forward else 0) - (1 if inp.backward else 0)
        steer = (1 if inp.right else 0) - (1 if inp.left else 0)
        if throttle == 0 and steer == 0:
            return (0.0, 0.0)

        eff_speed = self.drive_speed_pct * (self.precision_scale if inp.precision else 1.0)
        if throttle == 0:
            spin = steer * eff_speed * self.turn_ratio
            return (float(spin), float(-spin))

        raw_l = throttle + steer * self.turn_ratio
        raw_r = throttle - steer * self.turn_ratio
        peak = max(1.0, abs(raw_l), abs(raw_r))
        return (float((raw_l / peak) * eff_speed), float((raw_r / peak) * eff_speed))

    def apply(self, inp: TeleopInput) -> None:
        """Applies current keyboard state to drive wheels, ports C/D, and the 5x5 Hub LED matrix."""
        left_pct, right_pct = self.compute_wheel_speeds(inp)
        self.last_left_pct = left_pct
        self.last_right_pct = right_pct

        if left_pct == 0.0 and right_pct == 0.0:
            if self._drive_active:
                self.hal.stop_move()
                self._drive_active = False
        else:
            self.hal.start_dual_speed(left_pct, right_pct)
            self._drive_active = True

        arm_speed = self.arm_speed_pct * (self.precision_scale if inp.precision else 1.0)

        # Port C: +Y hinge axis => CCW (-angle) raises front attachment, CW (+angle) lowers it
        c_dir = (1 if inp.port_c_down else 0) - (1 if inp.port_c_up else 0)
        if c_dir == 0:
            if self._port_c_dir != 0:
                self.hal.motor_stop("C")
                self._port_c_dir = 0
        else:
            self.hal.motor_start_direction(
                "C",
                "clockwise" if c_dir > 0 else "counterclockwise",
                speed_pct=arm_speed,
            )
            self._port_c_dir = c_dir

        # Port D: same convention
        d_dir = (1 if inp.port_d_down else 0) - (1 if inp.port_d_up else 0)
        if d_dir == 0:
            if self._port_d_dir != 0:
                self.hal.motor_stop("D")
                self._port_d_dir = 0
        else:
            self.hal.motor_start_direction(
                "D",
                "clockwise" if d_dir > 0 else "counterclockwise",
                speed_pct=arm_speed,
            )
            self._port_d_dir = d_dir

        # Update 5x5 Hub LED icon
        throttle = (1 if inp.forward else 0) - (1 if inp.backward else 0)
        steer = (1 if inp.right else 0) - (1 if inp.left else 0)
        if throttle > 0:
            self._set_led(_LED_FORWARD)
        elif throttle < 0:
            self._set_led(_LED_BACKWARD)
        elif steer < 0:
            self._set_led(_LED_LEFT)
        elif steer > 0:
            self._set_led(_LED_RIGHT)
        elif c_dir != 0 or d_dir != 0:
            self._set_led(_LED_ARM)
        else:
            self._set_led(_LED_IDLE)

    def _set_led(self, pattern: str) -> None:
        if pattern != self._last_led:
            self._last_led = pattern
            self.hal.set_matrix_display(pattern)


def _apply_camera_preset(cam: mujoco.MjvCamera, mode: CameraMode, scene: FLLScene) -> None:
    """Sets camera parameters for the requested preset."""
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if mode == "overview":
        cam.lookat[:] = [1.181, 0.5715, 0.05]
        cam.distance = 2.45
        cam.elevation = -55.0
        cam.azimuth = 90.0
    elif mode == "top":
        cam.lookat[:] = [1.181, 0.5715, 0.0]
        cam.distance = 2.55
        cam.elevation = -89.5
        cam.azimuth = 90.0
    elif mode == "chase":
        x, y, h = scene.robot_pose()
        cam.lookat[:] = [x, y, 0.06]
        cam.distance = 0.72
        cam.elevation = -26.0
        cam.azimuth = -h
    elif mode == "follow":
        x, y, _ = scene.robot_pose()
        cam.lookat[:] = [x, y, 0.05]
        cam.distance = 0.95
        cam.elevation = -42.0


def _update_tracking_camera(cam: mujoco.MjvCamera, mode: CameraMode, scene: FLLScene, dt_wall: float) -> None:
    """Smoothly updates camera lookat (and heading for chase mode) while driving."""
    if mode not in ("chase", "follow"):
        return
    x, y, h = scene.robot_pose()
    alpha = 1.0 - math.exp(-min(0.1, max(0.001, dt_wall)) * 10.0)
    cam.lookat[0] += (x - cam.lookat[0]) * alpha
    cam.lookat[1] += (y - cam.lookat[1]) * alpha
    cam.lookat[2] = 0.06 if mode == "chase" else 0.05
    if mode == "chase":
        target_az = -h
        diff = ((target_az - cam.azimuth + 180.0) % 360.0) - 180.0
        cam.azimuth += diff * (1.0 - math.exp(-min(0.1, max(0.001, dt_wall)) * 6.0))


def _append_trail_geoms(
    mjv_scene: mujoco.MjvScene,
    trajectory: list[tuple[float, float, float, float]],
) -> None:
    """Appends glowing 3D breadcrumb spheres along the driven path into an MjvScene."""
    if not trajectory:
        return
    step = max(1, len(trajectory) // 180)
    pts = trajectory[::step]
    avail = max(0, mjv_scene.maxgeom - mjv_scene.ngeom)
    count = min(len(pts), avail)
    if count <= 0:
        return
    ident = np.eye(3, dtype=np.float64).ravel()
    size = np.array([0.0045, 0.0, 0.0], dtype=np.float64)
    for idx in range(count):
        _, x, y, _ = pts[idx]
        frac = idx / max(1, count - 1)
        rgba = np.array([0.05 + 0.90 * frac, 0.85, 0.98 - 0.55 * frac, 0.85], dtype=np.float32)
        pos = np.array([x, y, 0.005], dtype=np.float64)
        mujoco.mjv_initGeom(
            mjv_scene.geoms[mjv_scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            size,
            pos,
            ident,
            rgba,
        )
        mjv_scene.ngeom += 1


def _build_controls_overlay() -> tuple[str, str]:
    left = "\n".join([
        "W / S or Up / Down",
        "A / D or Left / Right",
        "Q / E (or U / J)",
        "Z / C (or O / L)",
        "Shift (hold)",
        "- / = (or [ / ])",
        "Space",
        "V",
        "G",
        "T / H / P",
        "R or Backspace",
        "Mouse Drag / Scroll",
        "Esc",
    ])
    right = "\n".join([
        "Drive Forward / Reverse",
        "Steer Left / Right",
        "Port C Attachment Up / Down",
        "Port D Attachment Up / Down",
        "Precision Slow Mode (40%)",
        "Drive Speed - / + 10%",
        "Pause / Resume Physics",
        "Cycle Camera View",
        "Toggle Collision Hulls",
        "Trail / HUD / Print Score",
        "Reset Robot & Missions",
        "Orbit / Pan / Zoom",
        "Quit",
    ])
    return (left, right)


def _build_telemetry_overlay(
    snap: dict,
    controller: TeleopController,
    score: ScoreReport,
    cam_mode: CameraMode,
    paused: bool,
    precision: bool,
) -> tuple[str, str]:
    pose = snap["pose"]
    c_m = snap["motors"]["C"]
    d_m = snap["motors"]["D"]
    c_stall = " [STALL]" if c_m["stalled"] else ""
    d_stall = " [STALL]" if d_m["stalled"] else ""

    color_parts = []
    for port, cinfo in snap["color"].items():
        color_parts.append(f"{port}:{cinfo['reflection']:2d}% ({cinfo['name']})")
    color_str = "  ".join(color_parts) if color_parts else "-"

    scored_ids = [m.mission_id for m in score.missions if m.points > 0]
    scored_str = f"{score.total_points} pts" + (f" ({', '.join(scored_ids)})" if scored_ids else "")

    mode_str = "PAUSED" if paused else ("PRECISION" if precision else "ACTIVE")
    left = "\n".join([
        "Status",
        "Time",
        "Pose (X, Y, Hdg)",
        "Gyro Yaw",
        "Drive Speed",
        "Port C / D",
        "Ultrasonic",
        "Color",
        "BIOGLOW Score",
    ])
    right = "\n".join([
        f"{mode_str}  |  Cam: {cam_mode.upper()}",
        f"{snap['sim_time_s']:6.2f} s",
        f"({pose['x_m']:.2f} m, {pose['y_m']:.2f} m, {pose['heading_deg']:+6.1f} deg)",
        f"{snap['gyro_yaw_deg']:+6.1f} deg",
        f"{controller.drive_speed_pct:3.0f}%  (L:{controller.last_left_pct:+4.0f}% R:{controller.last_right_pct:+4.0f}%)",
        f"C:{c_m['degrees']:+6.1f} deg{c_stall}  |  D:{d_m['degrees']:+6.1f} deg{d_stall}",
        f"{snap['distance_mm']:6.0f} mm",
        color_str,
        scored_str,
    ])
    return (left, right)


def run_interactive_drive(
    scene: FLLScene,
    hal: SpikeHAL,
    *,
    spawn_x_m: float | None = None,
    spawn_y_m: float | None = None,
    spawn_heading_deg: float | None = None,
    dock_assignment: dict[str, str] | None = None,
    m04_layout: int = 0,
    drive_speed_pct: float = 55.0,
    arm_speed_pct: float = 45.0,
    sim_speed: float = 1.0,
    camera_mode: CameraMode = "overview",
    show_trail: bool = True,
    show_hud: bool = True,
    window_title: str = "FLL BIOGLOW — Interactive Robot Drive",
) -> ScoreReport:
    """Opens a dedicated GLFW 3D MuJoCo window for real-time keyboard driving."""
    import glfw

    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW for interactive 3D viewer.")

    controller = TeleopController(
        hal=hal,
        drive_speed_pct=drive_speed_pct,
        arm_speed_pct=arm_speed_pct,
    )
    speed_scale = max(0.1, float(sim_speed))
    cam_idx = CAMERA_MODES.index(camera_mode) if camera_mode in CAMERA_MODES else 0
    paused = False
    trail_enabled = bool(show_trail)
    hud_enabled = bool(show_hud)
    show_colliders = False
    stop_requested = False
    reset_requested = False
    print_score_requested = False

    # Snapshot original geom RGBA values so toggling G restores exact rendering state
    orig_geom_rgba = scene.model.geom_rgba.copy()
    collider_geom_ids = [
        gid
        for gid in range(scene.model.ngeom)
        if (scene.model.geom_contype[gid] != 0 or scene.model.geom_conaffinity[gid] != 0)
        and scene.model.geom_group[gid] != 2
        and (scene.model.geom(gid).name or "") not in ("table_surface", "wall_south", "wall_north", "wall_west", "wall_east")
        and orig_geom_rgba[gid, 3] < 0.05
    ]

    def _set_collider_overlay(enabled: bool) -> None:
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = int(enabled)
        if enabled:
            for gid in collider_geom_ids:
                scene.model.geom_rgba[gid] = [0.05, 0.90, 0.95, 0.35]
        else:
            scene.model.geom_rgba[:] = orig_geom_rgba

    def _on_sigint(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)

    glfw.window_hint(glfw.SAMPLES, 4)
    window = glfw.create_window(1440, 860, window_title, None, None)
    if window is None:
        glfw.terminate()
        signal.signal(signal.SIGINT, prev_handler)
        raise RuntimeError("Failed to create GLFW window (is a graphical display available?).")

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    mjv_scene = mujoco.MjvScene(scene.model, maxgeom=10000)
    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()
    pert = mujoco.MjvPerturb()
    ctx: mujoco.MjrContext | None = None
    try:
        ctx = mujoco.MjrContext(scene.model, mujoco.mjtFontScale.mjFONTSCALE_150)
    except Exception:
        glfw.destroy_window(window)
        glfw.terminate()
        signal.signal(signal.SIGINT, prev_handler)
        raise
    _apply_camera_preset(cam, CAMERA_MODES[cam_idx], scene)

    # Mouse camera interaction state
    mouse_left = False
    mouse_right = False
    mouse_middle = False
    last_mx = 0.0
    last_my = 0.0

    def _on_key(win: object, key: int, _scancode: int, action: int, _mods: int) -> None:
        nonlocal cam_idx, paused, trail_enabled, hud_enabled, show_colliders
        nonlocal stop_requested, reset_requested, print_score_requested
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key == glfw.KEY_ESCAPE:
            stop_requested = True
            glfw.set_window_should_close(win, True)
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD, glfw.KEY_RIGHT_BRACKET):
            controller.adjust_speed(+10.0)
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT, glfw.KEY_LEFT_BRACKET):
            controller.adjust_speed(-10.0)
        elif action == glfw.PRESS:
            if key == glfw.KEY_SPACE:
                paused = not paused
                if paused:
                    controller.stop_all(paused=True)
            elif key == glfw.KEY_V:
                cam_idx = (cam_idx + 1) % len(CAMERA_MODES)
                _apply_camera_preset(cam, CAMERA_MODES[cam_idx], scene)
            elif key == glfw.KEY_G:
                show_colliders = not show_colliders
                _set_collider_overlay(show_colliders)
            elif key == glfw.KEY_T:
                trail_enabled = not trail_enabled
            elif key == glfw.KEY_H:
                hud_enabled = not hud_enabled
            elif key == glfw.KEY_P:
                print_score_requested = True
            elif key in (glfw.KEY_R, glfw.KEY_BACKSPACE):
                reset_requested = True

    def _on_mouse_button(win: object, button: int, action: int, _mods: int) -> None:
        nonlocal mouse_left, mouse_right, mouse_middle, last_mx, last_my
        pressed = action == glfw.PRESS
        if button == glfw.MOUSE_BUTTON_LEFT:
            mouse_left = pressed
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            mouse_right = pressed
        elif button == glfw.MOUSE_BUTTON_MIDDLE:
            mouse_middle = pressed
        last_mx, last_my = glfw.get_cursor_pos(win)

    def _on_cursor_pos(win: object, xpos: float, ypos: float) -> None:
        nonlocal last_mx, last_my
        dx = xpos - last_mx
        dy = ypos - last_my
        last_mx, last_my = xpos, ypos
        if not (mouse_left or mouse_right or mouse_middle):
            return
        _, win_h = glfw.get_window_size(win)
        h = max(1, win_h)
        shift = (
            glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
            or glfw.get_key(win, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
        )
        if mouse_right or (mouse_left and shift):
            act = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif mouse_left:
            act = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            act = mujoco.mjtMouse.mjMOUSE_ZOOM
        mujoco.mjv_moveCamera(scene.model, act, dx / h, dy / h, cam)

    def _on_scroll(_win: object, _xoff: float, yoff: float) -> None:
        mujoco.mjv_moveCamera(scene.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * yoff, cam)

    glfw.set_key_callback(window, _on_key)
    glfw.set_mouse_button_callback(window, _on_mouse_button)
    glfw.set_cursor_pos_callback(window, _on_cursor_pos)
    glfw.set_scroll_callback(window, _on_scroll)

    controls_left, controls_right = _build_controls_overlay()
    score = evaluate_bioglow_score(scene, dock_assignment=dock_assignment, m04_layout=m04_layout)
    last_score_t = -1.0
    last_trail_t = -1.0
    last_wall = time.perf_counter()
    sim_accum = 0.0

    def _poll_input() -> TeleopInput:
        def down(*keys: int) -> bool:
            return any(glfw.get_key(window, k) == glfw.PRESS for k in keys)

        return TeleopInput(
            forward=down(glfw.KEY_W, glfw.KEY_UP),
            backward=down(glfw.KEY_S, glfw.KEY_DOWN),
            left=down(glfw.KEY_A, glfw.KEY_LEFT),
            right=down(glfw.KEY_D, glfw.KEY_RIGHT),
            port_c_up=down(glfw.KEY_Q, glfw.KEY_U),
            port_c_down=down(glfw.KEY_E, glfw.KEY_J),
            port_d_up=down(glfw.KEY_Z, glfw.KEY_O),
            port_d_down=down(glfw.KEY_C, glfw.KEY_L),
            precision=down(glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT),
        )

    try:
        while not glfw.window_should_close(window) and not stop_requested:
            now = time.perf_counter()
            dt_wall = min(0.05, max(0.0, now - last_wall))
            last_wall = now

            glfw.poll_events()

            if reset_requested:
                reset_requested = False
                scene.reset(x_m=spawn_x_m, y_m=spawn_y_m, heading_deg=spawn_heading_deg)
                hal = SpikeHAL(scene)
                controller.rebind(hal)
                score = evaluate_bioglow_score(scene, dock_assignment=dock_assignment, m04_layout=m04_layout)
                last_score_t = scene.sim_time
                last_trail_t = scene.sim_time
                sim_accum = 0.0
                if CAMERA_MODES[cam_idx] in ("chase", "follow"):
                    _apply_camera_preset(cam, CAMERA_MODES[cam_idx], scene)
                print("\n[Reset] Robot and missions restored to starting state.")

            inp = _poll_input()
            if not paused:
                controller.apply(inp)
                sim_accum += dt_wall * speed_scale
                dt = scene.dt
                steps = 0
                max_steps = max(1, int(round(0.05 * speed_scale / dt)))
                while sim_accum >= dt and steps < max_steps:
                    hal.apply_controls(dt)
                    mujoco.mj_step(scene.model, scene.data)
                    sim_accum -= dt
                    steps += 1
                    if scene.sim_time - last_trail_t >= 0.025:
                        last_trail_t = scene.sim_time
                        scene.record_pose()

            if scene.sim_time - last_score_t >= 0.25 or print_score_requested:
                last_score_t = scene.sim_time
                score = evaluate_bioglow_score(scene, dock_assignment=dock_assignment, m04_layout=m04_layout)
                if print_score_requested:
                    print_score_requested = False
                    print(f"\n--- Live Score at t={scene.sim_time:.2f}s ---")
                    if score.missions:
                        print(score.format_table())
                    else:
                        print(f"Total: {score.total_points} pts (no missions loaded)")

            _update_tracking_camera(cam, CAMERA_MODES[cam_idx], scene, dt_wall)

            fb_w, fb_h = glfw.get_framebuffer_size(window)
            if fb_w > 0 and fb_h > 0:
                viewport = mujoco.MjrRect(0, 0, fb_w, fb_h)
                mujoco.mjv_updateScene(
                    scene.model,
                    scene.data,
                    opt,
                    pert,
                    cam,
                    mujoco.mjtCatBit.mjCAT_ALL,
                    mjv_scene,
                )
                if trail_enabled and scene.trajectory:
                    _append_trail_geoms(mjv_scene, scene.trajectory)
                mujoco.mjr_render(viewport, mjv_scene, ctx)

                if hud_enabled:
                    mujoco.mjr_overlay(
                        mujoco.mjtFontScale.mjFONTSCALE_150,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        viewport,
                        controls_left,
                        controls_right,
                        ctx,
                    )
                snap = hal.telemetry_snapshot()
                tel_l, tel_r = _build_telemetry_overlay(
                    snap,
                    controller,
                    score,
                    CAMERA_MODES[cam_idx],
                    paused=paused,
                    precision=inp.precision,
                )
                mujoco.mjr_overlay(
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    viewport,
                    tel_l,
                    tel_r,
                    ctx,
                )

            glfw.swap_buffers(window)
    finally:
        if show_colliders:
            _set_collider_overlay(False)
        controller.stop_all()
        ctx.free()
        glfw.destroy_window(window)
        glfw.terminate()
        signal.signal(signal.SIGINT, prev_handler)

    return evaluate_bioglow_score(scene, dock_assignment=dock_assignment, m04_layout=m04_layout)
