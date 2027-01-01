"""Interactive keyboard teleop controller and GLFW 3D viewer for the FLL BIOGLOW simulator."""

from __future__ import annotations

import math
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlparse

import mujoco
import numpy as np

from fll_sim.assets import ATTACHMENTS_DIR, MAT_COLOR_PATH
from fll_sim.cad import BUILTIN_ATTACHMENT_NAMES, create_builtin_attachments
from fll_sim.engine.match import capture_mission_state, restore_mission_state
from fll_sim.engine.scene import FLLScene, build_scene
from fll_sim.llsp3.parser import LLSP3Program, load_llsp3
from fll_sim.llsp3.runtime import WordBlocksRuntime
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


def unproject_cursor_to_table_xy(
    mjv_scene: mujoco.MjvScene,
    xpos: float,
    ypos: float,
    win_w: int,
    win_h: int,
    plane_z: float = 0.0,
) -> tuple[float, float] | None:
    """Intersects the screen cursor ray (using MuJoCo's active MjvGLCamera) with z=plane_z."""
    c0 = mjv_scene.camera[0]
    c1 = mjv_scene.camera[1]
    eye = 0.5 * (np.asarray(c0.pos, dtype=np.float64) + np.asarray(c1.pos, dtype=np.float64))
    fwd = np.asarray(c0.forward, dtype=np.float64)
    up = np.asarray(c0.up, dtype=np.float64)
    right = np.cross(fwd, up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-9:
        return None
    right /= r_norm

    w = max(1, int(win_w))
    h = max(1, int(win_h))
    ndc_x = 2.0 * (float(xpos) / w) - 1.0
    ndc_y = 1.0 - 2.0 * (float(ypos) / h)
    half_h = 0.5 * float(c0.frustum_top - c0.frustum_bottom)
    half_w = half_h * (w / h)
    center = 0.5 * float(c0.frustum_center + c1.frustum_center)

    if int(c0.orthographic):
        ray_origin = eye + right * (ndc_x * half_w + center) + up * (ndc_y * half_h)
        ray_dir = fwd
    else:
        ray_origin = eye
        ray_dir = (
            fwd * float(c0.frustum_near)
            + right * (ndc_x * half_w + center)
            + up * (ndc_y * half_h)
        )

    if abs(float(ray_dir[2])) < 1e-7:
        return None
    t = (float(plane_z) - float(ray_origin[2])) / float(ray_dir[2])
    if t <= 0.0:
        return None
    return (
        float(ray_origin[0] + t * ray_dir[0]),
        float(ray_origin[1] + t * ray_dir[1]),
    )


def normalize_dropped_path(raw: str) -> Path:
    """Converts a dropped filesystem path or file:// URI into a local Path."""
    text = str(raw).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1]
    if text.lower().startswith("file://"):
        parsed = urlparse(text)
        text = unquote(parsed.path)
    return Path(text).expanduser().resolve()


def discover_workspace_llsp3(extra_dirs: list[Path] | None = None) -> list[Path]:
    """Finds all *.llsp3 programs in standard workspace robot folders."""
    candidates: list[Path] = [
        Path.cwd() / "robot",
        Path.cwd().parent / "robot",
        Path.cwd(),
    ]
    repo_root = Path(__file__).resolve().parents[4]
    candidates.append(repo_root / "robot")
    if extra_dirs:
        candidates.extend(extra_dirs)

    found: dict[Path, Path] = {}
    for folder in candidates:
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.llsp3")):
            if p.is_file():
                rp = p.resolve()
                found.setdefault(rp, rp)
    return sorted(found.values(), key=lambda p: (p.name.lower(), str(p)))


def _open_llsp3_file_dialog(initial_dir: Path | None = None) -> Path | None:
    """Opens a native .llsp3 file chooser (zenity on Linux, Tkinter fallback)."""
    start_dir = str(initial_dir) if initial_dir and initial_dir.is_dir() else str(Path.cwd())
    if shutil.which("zenity"):
        cmd = [
            "zenity",
            "--file-selection",
            "--title=Load SPIKE Prime .llsp3 Program",
            f"--filename={start_dir}/",
            "--file-filter=SPIKE Prime Word Blocks (*.llsp3) | *.llsp3",
            "--file-filter=All files | *",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip():
            return normalize_dropped_path(res.stdout.strip().splitlines()[0])
        return None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            chosen = filedialog.askopenfilename(
                title="Load SPIKE Prime .llsp3 Program",
                initialdir=start_dir,
                filetypes=[("SPIKE Prime Word Blocks", "*.llsp3"), ("All files", "*.*")],
            )
        finally:
            root.destroy()
        return normalize_dropped_path(chosen) if chosen else None
    except Exception:
        return None


def list_available_attachments() -> list[str]:
    """Lists default bare ADB, all built-in attachments, and any custom imported attachment directories."""
    names: list[str] = ["default", *BUILTIN_ATTACHMENT_NAMES]
    if ATTACHMENTS_DIR.is_dir():
        known = set(names)
        for child in sorted(ATTACHMENTS_DIR.iterdir(), key=lambda p: p.name.lower()):
            if child.is_dir() and (child / "attachment.yaml").is_file() and child.name not in known:
                names.append(child.name)
                known.add(child.name)
    return names


def select_perturb_body(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    opt: mujoco.MjvOption,
    mjv_scene: mujoco.MjvScene,
    xpos: float,
    ypos: float,
    win_w: int,
    win_h: int,
) -> tuple[int, np.ndarray]:
    """Raycasts into the 3D scene and returns the movable welded-root body ID (>0) or 0 for static geometry."""
    w = max(1, int(win_w))
    h = max(1, int(win_h))
    relx = float(xpos) / w
    rely = 1.0 - float(ypos) / h
    selpnt = np.zeros(3, dtype=np.float64)
    geomid = np.zeros(1, dtype=np.int32)
    flexid = np.zeros(1, dtype=np.int32)
    skinid = np.zeros(1, dtype=np.int32)
    bid = int(
        mujoco.mjv_select(
            model,
            data,
            opt,
            w / h,
            relx,
            rely,
            mjv_scene,
            selpnt,
            geomid,
            flexid,
            skinid,
        )
    )
    if bid <= 0:
        return (0, selpnt)
    root_bid = int(model.body_weldid[bid])
    if root_bid <= 0:
        return (0, selpnt)
    return (root_bid, selpnt)


def apply_paused_perturb(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pert: mujoco.MjvPerturb,
) -> None:
    """Applies interactive 3D mouse pose drag while simulation physics is paused."""
    if pert.select > 0 and pert.active != 0:
        mujoco.mjv_applyPerturbPose(model, data, pert, 1)
        mujoco.mj_forward(model, data)


def _configure_contact_vis(model: mujoco.MjModel, opt: mujoco.MjvOption, enabled: bool) -> None:
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(enabled)
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = int(enabled)
    if enabled:
        model.vis.scale.contactwidth = 0.04
        model.vis.scale.contactheight = 0.015
        model.vis.scale.forcewidth = 0.025
        model.vis.map.force = 0.05


def _has_manual_input(inp: TeleopInput) -> bool:
    return any((
        inp.forward,
        inp.backward,
        inp.left,
        inp.right,
        inp.port_c_up,
        inp.port_c_down,
        inp.port_d_up,
        inp.port_d_down,
    ))


class InteractiveProgramRunner:
    """Coordinates manual robot placement, .llsp3 loading/drag-and-drop, and live Word Blocks execution."""

    def __init__(
        self,
        scene: FLLScene,
        hal: SpikeHAL,
        controller: TeleopController,
        *,
        extra_search_dirs: list[Path] | None = None,
    ) -> None:
        self.scene = scene
        self.hal = hal
        self.controller = controller
        self._extra_search_dirs = list(extra_search_dirs or [])

        self.program: LLSP3Program | None = None
        self.program_path: Path | None = None
        self.runtime: WordBlocksRuntime | None = None
        self.running_code: bool = False
        self.entry_points: list[str | None] = [None]
        self.entry_idx: int = 0
        self.saved_start_pose: tuple[float, float, float] = scene.robot_pose()
        self.discovered_files: list[Path] = discover_workspace_llsp3(self._extra_search_dirs)
        self.status_text: str = "NO FILE (Drop .llsp3 or press F / N)"
        self._vm_accum_s: float = 0.0
        self._sim_accum_s: float = 0.0
        self._last_trail_t: float = -1.0
        self._run_start_sim_t: float = 0.0

    @property
    def current_procedure(self) -> str | None:
        if not self.entry_points:
            return None
        return self.entry_points[self.entry_idx % len(self.entry_points)]

    @property
    def current_entry_label(self) -> str:
        proc = self.current_procedure
        return "whenProgramStarts" if proc is None else proc

    @property
    def program_label(self) -> str:
        if self.program is None:
            return "None"
        return self.program_path.name if self.program_path else self.program.name

    def load_file(
        self,
        path: str | Path,
        *,
        auto_start: bool = False,
        procedure_name: str | None = None,
    ) -> LLSP3Program:
        p = normalize_dropped_path(str(path))
        if not p.exists():
            raise FileNotFoundError(f"SPIKE program not found: {p}")
        prog = load_llsp3(p)
        if self.running_code:
            self.stop_program("Loaded new program")

        self.program = prog
        self.program_path = p
        self.entry_points = [None, *sorted(prog.procedures.keys())]
        self.entry_idx = 0
        if procedure_name is not None:
            for idx, ep in enumerate(self.entry_points):
                if ep is not None and (ep == procedure_name or ep.lower().startswith(procedure_name.lower())):
                    self.entry_idx = idx
                    break
        if p not in self.discovered_files:
            self.discovered_files.append(p)
            self.discovered_files.sort(key=lambda item: (item.name.lower(), str(item)))

        self.status_text = f"READY: {p.name}"
        if auto_start:
            self.start_program(reload_from_disk=False)
        return prog

    def cycle_discovered_file(self) -> LLSP3Program | None:
        self.discovered_files = discover_workspace_llsp3(self._extra_search_dirs)
        if not self.discovered_files:
            self.status_text = "No .llsp3 files found in robot/"
            return None
        next_idx = 0
        if self.program_path is not None and self.program_path in self.discovered_files:
            next_idx = (self.discovered_files.index(self.program_path) + 1) % len(self.discovered_files)
        return self.load_file(self.discovered_files[next_idx], auto_start=False)

    def cycle_entry_point(self) -> str:
        if len(self.entry_points) > 1:
            self.entry_idx = (self.entry_idx + 1) % len(self.entry_points)
            if self.program is not None and not self.running_code:
                self.status_text = f"READY: {self.program_label} [{self.current_entry_label}]"
        return self.current_entry_label

    def set_manual_pose(
        self,
        x_m: float,
        y_m: float,
        heading_deg: float,
        *,
        mark_as_start: bool = True,
    ) -> tuple[float, float, float]:
        if self.running_code:
            self.stop_program("Manual reposition")
        pose = self.scene.set_robot_pose(x_m, y_m, heading_deg)
        self.hal.reset_for_program_start()
        self.controller.configure_hal()
        self._sim_accum_s = 0.0
        self._vm_accum_s = 0.0
        if mark_as_start:
            self.saved_start_pose = pose
        return pose

    def aim_robot_toward(
        self,
        target_x: float,
        target_y: float,
        *,
        mark_as_start: bool = True,
    ) -> tuple[float, float, float]:
        rx, ry, _ = self.scene.robot_pose()
        dx = float(target_x) - rx
        dy = float(target_y) - ry
        if math.hypot(dx, dy) < 0.015:
            return self.scene.robot_pose()
        heading_cw_deg = float(-np.rad2deg(np.arctan2(dy, dx)))
        return self.set_manual_pose(rx, ry, heading_cw_deg, mark_as_start=mark_as_start)

    def nudge_heading(self, delta_deg: float) -> tuple[float, float, float]:
        rx, ry, h = self.scene.robot_pose()
        wrapped = ((h + float(delta_deg) + 180.0) % 360.0) - 180.0
        return self.set_manual_pose(rx, ry, wrapped, mark_as_start=True)

    def snap_to_launch_area(self, side: Literal["left", "right"]) -> tuple[float, float, float]:
        if side == "left":
            pose = self.set_manual_pose(0.34, 0.24, 0.0, mark_as_start=True)
            self.status_text = "Snapped to Left Launch Area"
            return pose
        pose = self.set_manual_pose(2.02, 0.24, 180.0, mark_as_start=True)
        self.status_text = "Snapped to Right Launch Area"
        return pose

    def mark_current_pose_as_start(self) -> tuple[float, float, float]:
        self.saved_start_pose = self.scene.robot_pose()
        x, y, h = self.saved_start_pose
        self.status_text = f"Saved start ({x:.2f}, {y:.2f}, {h:+.0f} deg)"
        return self.saved_start_pose

    def return_robot_to_start_pose(self) -> tuple[float, float, float]:
        pose = self.set_manual_pose(*self.saved_start_pose, mark_as_start=False)
        self.status_text = "Returned robot to saved start (missions kept)"
        return pose

    def reset_field_to_start_pose(self) -> None:
        if self.running_code:
            self.stop_program("Field reset")
        sx, sy, sh = self.saved_start_pose
        self.scene.reset(x_m=sx, y_m=sy, heading_deg=sh)
        self.hal = SpikeHAL(self.scene)
        self.controller.rebind(self.hal)
        self._vm_accum_s = 0.0
        self._sim_accum_s = 0.0
        self._last_trail_t = self.scene.sim_time
        self.status_text = (
            f"READY: {self.program_label}" if self.program is not None else "Field reset to saved start"
        )

    def swap_attachment(self, attachment_name: str) -> FLLScene:
        """Hot-swaps the robot attachment while preserving all mission states, pose, and sticky flags."""
        if self.running_code:
            self.stop_program("Attachment swap")
        if attachment_name in BUILTIN_ATTACHMENT_NAMES:
            create_builtin_attachments()

        m_state = capture_mission_state(self.scene)
        rx, ry, rh = self.scene.robot_pose()
        saved_start = self.saved_start_pose
        sticky_m04 = bool(self.scene.m04_katydid_left_habitat)
        sim_t = float(self.scene.data.time)
        traj = list(self.scene.trajectory)
        mat_path = getattr(self.scene.mat_sampler, "image_path", MAT_COLOR_PATH)

        new_scene = build_scene(
            profile=self.scene.profile,
            mat_texture_path=mat_path,
            spawn_x_m=rx,
            spawn_y_m=ry,
            spawn_heading_deg=rh,
            friction_scale=self.scene.friction_scale,
            attachment=attachment_name,
            missions=self.scene.missions,
            dock_assignment=self.scene.dock_assignment,
            m04_layout=self.scene.m04_layout,
        )
        restore_mission_state(new_scene, m_state)
        new_scene.m04_katydid_left_habitat = sticky_m04
        new_scene.data.time = sim_t
        new_scene.trajectory = traj
        mujoco.mj_forward(new_scene.model, new_scene.data)

        self.scene = new_scene
        self.hal = SpikeHAL(new_scene)
        self.controller.rebind(self.hal)
        self.saved_start_pose = saved_start
        self._vm_accum_s = 0.0
        self._sim_accum_s = 0.0
        self._last_trail_t = sim_t
        self.status_text = f"ATTACHMENT: {new_scene.attachment_name}"
        return new_scene

    def cycle_attachment(self, delta: int = 1) -> str:
        """Cycles to the next/previous available attachment and preserves mission states."""
        options = list_available_attachments()
        if not options:
            return self.scene.attachment_name
        cur = self.scene.attachment_name
        idx = options.index(cur) if cur in options else 0
        target = options[(idx + int(delta)) % len(options)]
        return self.swap_attachment(target).attachment_name

    def start_program(self, *, reload_from_disk: bool = True) -> bool:
        if self.program is None:
            self.status_text = "NO FILE (Drop .llsp3 or press F / N)"
            return False

        if reload_from_disk and self.program_path is not None and self.program_path.exists():
            prev_proc = self.current_procedure
            prog = load_llsp3(self.program_path)
            self.program = prog
            self.entry_points = [None, *sorted(prog.procedures.keys())]
            if prev_proc in self.entry_points:
                self.entry_idx = self.entry_points.index(prev_proc)
            else:
                self.entry_idx = 0

        self.saved_start_pose = self.scene.robot_pose()
        self.scene.set_robot_pose(*self.saved_start_pose, clear_trajectory=True)
        self.hal.reset_for_program_start()
        self.scene.record_pose()

        self.runtime = WordBlocksRuntime(
            program=self.program,
            scene=self.scene,
            hal=self.hal,
            max_sim_time_s=self.scene.sim_time + 150.0,
        )
        self.runtime.start(procedure_name=self.current_procedure)
        self.running_code = True
        self._vm_accum_s = 0.0
        self._sim_accum_s = 0.0
        self._run_start_sim_t = self.scene.sim_time
        self.status_text = f"RUNNING: {self.program_label}"
        return True

    def stop_program(self, reason: str = "Stopped") -> None:
        self.running_code = False
        self.runtime = None
        self._vm_accum_s = 0.0
        self.controller.stop_all()
        if self.program is not None:
            self.status_text = f"{reason}: {self.program_label}"
        else:
            self.status_text = reason

    def toggle_program(self) -> bool:
        if self.running_code:
            self.stop_program("STOPPED")
            return False
        return self.start_program(reload_from_disk=True)

    def step(
        self,
        dt_sim_budget_s: float,
        inp: TeleopInput,
        *,
        pert: mujoco.MjvPerturb | None = None,
    ) -> bool:
        """Advances either the live .llsp3 runtime or manual teleop controls; returns True when code finishes."""
        budget = max(0.0, float(dt_sim_budget_s))
        pert_active = pert is not None and pert.select > 0 and pert.active != 0
        if self.running_code and self.runtime is not None:
            if _has_manual_input(inp):
                self.stop_program("MANUAL OVERRIDE")
            else:
                self._vm_accum_s += budget
                tick_s = self.runtime.vm_tick_s
                ticks = 0
                max_ticks = max(1, int(round(max(0.05, budget) / tick_s)) + 2)
                while self._vm_accum_s >= tick_s and ticks < max_ticks:
                    if pert_active and pert is not None:
                        self.scene.data.xfrc_applied[:] = 0.0
                        mujoco.mjv_applyPerturbForce(self.scene.model, self.scene.data, pert)
                    alive = self.runtime.step_vm_tick()
                    self._vm_accum_s -= tick_s
                    ticks += 1
                    if not alive or self.scene.sim_time >= self.runtime.max_sim_time_s:
                        elapsed = self.scene.sim_time - self._run_start_sim_t
                        self.stop_program(f"COMPLETED ({elapsed:.2f}s)")
                        return True
                return False

        self.controller.apply(inp)
        self._sim_accum_s += budget
        dt = self.scene.dt
        steps = 0
        max_steps = max(1, int(round(max(0.05, budget) / dt)) + 2)
        while self._sim_accum_s >= dt and steps < max_steps:
            if pert_active and pert is not None:
                self.scene.data.xfrc_applied[:] = 0.0
                mujoco.mjv_applyPerturbForce(self.scene.model, self.scene.data, pert)
            self.hal.apply_controls(dt)
            mujoco.mj_step(self.scene.model, self.scene.data)
            self.scene.update_match_flags()
            self._sim_accum_s -= dt
            steps += 1
            if self.scene.sim_time - self._last_trail_t >= 0.025:
                self._last_trail_t = self.scene.sim_time
                self.scene.record_pose()
        return False


def _append_start_pose_geoms(
    mjv_scene: mujoco.MjvScene,
    start_pose: tuple[float, float, float],
) -> None:
    """Renders a translucent green launch marker and heading arrow at the saved start pose."""
    if mjv_scene.ngeom + 2 > mjv_scene.maxgeom:
        return
    sx, sy, sh = start_pose
    yaw_ccw = -math.radians(sh)
    cz, sz = math.cos(yaw_ccw), math.sin(yaw_ccw)
    ident = np.eye(3, dtype=np.float64).ravel()

    # Flat circular pad at saved start XY
    mujoco.mjv_initGeom(
        mjv_scene.geoms[mjv_scene.ngeom],
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([0.048, 0.0012, 0.0], dtype=np.float64),
        np.array([sx, sy, 0.0018], dtype=np.float64),
        ident,
        np.array([0.10, 0.90, 0.45, 0.28], dtype=np.float32),
    )
    mjv_scene.ngeom += 1

    # Forward nose pointer showing CW heading direction
    tip_x = sx + 0.115 * cz
    tip_y = sy + 0.115 * sz
    p0 = np.array([sx, sy, 0.003], dtype=np.float64)
    p1 = np.array([tip_x, tip_y, 0.003], dtype=np.float64)
    mujoco.mjv_initGeom(
        mjv_scene.geoms[mjv_scene.ngeom],
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.array([0.007, 0.014, 0.0], dtype=np.float64),
        p0,
        ident,
        np.array([0.10, 0.96, 0.45, 0.85], dtype=np.float32),
    )
    mujoco.mjv_connector(
        mjv_scene.geoms[mjv_scene.ngeom],
        mujoco.mjtGeom.mjGEOM_ARROW,
        0.006,
        p0,
        p1,
    )
    mjv_scene.ngeom += 1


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
        "Q / E  |  Z / C",
        "Shift (hold)",
        "- / = (or [ / ])",
        "Drag & Drop .llsp3",
        "Enter",
        "F  |  N  |  Tab",
        "Ctrl + Left Drag",
        "Ctrl + Right Drag",
        "Alt + Left / Right Drag",
        "Ctrl + Scroll / , .",
        "1 / 2  |  M  |  B",
        "K  (Shift + K)",
        "Space  |  R",
        "V  |  G  |  X  |  T/H/P",
        "Mouse Drag / Scroll",
        "Esc",
    ])
    right = "\n".join([
        "Drive Forward / Reverse",
        "Steer Left / Right",
        "Port C / Port D Motors",
        "Precision Slow Mode (40%)",
        "Drive Speed - / + 10%",
        "Load & Run (Shift=Load Only)",
        "Start / Stop SPIKE Code",
        "Browse / Next File / Entry",
        "Move Robot on Mat (X, Y)",
        "Aim Robot Heading",
        "Poke / Twist 3D Mission Part",
        "Rotate Heading +/-5 deg (1 deg)",
        "Left/Right Launch | Mark | Return",
        "Hot-Swap Attachment (Keep Field)",
        "Pause | Reset Field & Missions",
        "Cam | Colliders | Forces | Trail/HUD/Score",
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
    runner: InteractiveProgramRunner | None = None,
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

    if runner is not None and runner.running_code:
        mode_str = "RUNNING CODE"
    elif paused:
        mode_str = "PAUSED"
    elif precision:
        mode_str = "PRECISION"
    else:
        mode_str = "ACTIVE"

    left_lines = [
        "Status",
        "Time",
        "Pose (X, Y, Hdg)",
        "Gyro Yaw",
        "Drive Speed",
        "Port C / D",
        "Ultrasonic",
        "Color",
        "BIOGLOW Score",
    ]
    right_lines = [
        f"{mode_str}  |  Cam: {cam_mode.upper()}",
        f"{snap['sim_time_s']:6.2f} s",
        f"({pose['x_m']:.2f} m, {pose['y_m']:.2f} m, {pose['heading_deg']:+6.1f} deg)",
        f"{snap['gyro_yaw_deg']:+6.1f} deg",
        f"{controller.drive_speed_pct:3.0f}%  (L:{controller.last_left_pct:+4.0f}% R:{controller.last_right_pct:+4.0f}%)",
        f"C:{c_m['degrees']:+6.1f} deg{c_stall}  |  D:{d_m['degrees']:+6.1f} deg{d_stall}",
        f"{snap['distance_mm']:6.0f} mm",
        color_str,
        scored_str,
    ]
    if runner is not None:
        sx, sy, sh = runner.saved_start_pose
        left_lines.extend(["Attachment", "SPIKE Program", "Entry / Start"])
        right_lines.extend([
            f"{runner.scene.attachment_name}  (K to swap)",
            runner.status_text,
            f"{runner.current_entry_label}  |  Start ({sx:.2f}, {sy:.2f}, {sh:+.0f} deg)",
        ])
    return ("\n".join(left_lines), "\n".join(right_lines))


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
    llsp3_path: str | Path | None = None,
    procedure_name: str | None = None,
    auto_run: bool = False,
) -> ScoreReport:
    """Opens a dedicated GLFW 3D MuJoCo window for manual robot positioning, teleop driving, and .llsp3 drag-and-drop."""
    import glfw

    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW for interactive 3D viewer.")

    controller = TeleopController(
        hal=hal,
        drive_speed_pct=drive_speed_pct,
        arm_speed_pct=arm_speed_pct,
    )
    runner = InteractiveProgramRunner(scene=scene, hal=hal, controller=controller)
    if llsp3_path is not None:
        try:
            runner.load_file(llsp3_path, auto_start=auto_run, procedure_name=procedure_name)
            print(f"[Loaded] {runner.program_label} [{runner.current_entry_label}]")
        except Exception as exc:
            runner.status_text = f"LOAD ERROR: {exc}"
            print(f"[Error] Could not load {llsp3_path}: {exc}")

    speed_scale = max(0.1, float(sim_speed))
    cam_idx = CAMERA_MODES.index(camera_mode) if camera_mode in CAMERA_MODES else 0
    paused = False
    trail_enabled = bool(show_trail)
    hud_enabled = bool(show_hud)
    show_colliders = False
    show_contacts = False
    swap_att_delta = 0
    stop_requested = False
    reset_requested = False
    print_score_requested = False
    browse_requested = False

    def _collect_collider_overlay_state(scn: FLLScene) -> tuple[np.ndarray, list[int]]:
        orig_rgba = scn.model.geom_rgba.copy()
        ids = [
            gid
            for gid in range(scn.model.ngeom)
            if (scn.model.geom_contype[gid] != 0 or scn.model.geom_conaffinity[gid] != 0)
            and scn.model.geom_group[gid] != 2
            and (scn.model.geom(gid).name or "") not in ("table_surface", "wall_south", "wall_north", "wall_west", "wall_east")
            and orig_rgba[gid, 3] < 0.05
        ]
        return (orig_rgba, ids)

    orig_geom_rgba, collider_geom_ids = _collect_collider_overlay_state(scene)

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
    opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = 1
    opt.flags[mujoco.mjtVisFlag.mjVIS_PERTOBJ] = 1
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

    # Mouse camera & manual robot placement state
    mouse_left = False
    mouse_right = False
    mouse_middle = False
    dragging_robot = False
    aiming_robot = False
    last_mx = 0.0
    last_my = 0.0

    def _ctrl_down(win: object) -> bool:
        return (
            glfw.get_key(win, glfw.KEY_LEFT_CONTROL) == glfw.PRESS
            or glfw.get_key(win, glfw.KEY_RIGHT_CONTROL) == glfw.PRESS
        )

    def _shift_down(win: object) -> bool:
        return (
            glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
            or glfw.get_key(win, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
        )

    def _alt_down(win: object) -> bool:
        return (
            glfw.get_key(win, glfw.KEY_LEFT_ALT) == glfw.PRESS
            or glfw.get_key(win, glfw.KEY_RIGHT_ALT) == glfw.PRESS
        )

    def _cursor_table_xy(win: object, xpos: float, ypos: float) -> tuple[float, float] | None:
        win_w, win_h = glfw.get_window_size(win)
        return unproject_cursor_to_table_xy(mjv_scene, xpos, ypos, win_w, win_h, plane_z=0.0)

    def _on_key(win: object, key: int, _scancode: int, action: int, mods: int) -> None:
        nonlocal cam_idx, paused, trail_enabled, hud_enabled, show_colliders, show_contacts, swap_att_delta
        nonlocal stop_requested, reset_requested, print_score_requested, browse_requested
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        shift = bool(mods & glfw.MOD_SHIFT) or _shift_down(win)
        if key == glfw.KEY_ESCAPE:
            stop_requested = True
            glfw.set_window_should_close(win, True)
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD, glfw.KEY_RIGHT_BRACKET):
            controller.adjust_speed(+10.0)
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT, glfw.KEY_LEFT_BRACKET):
            controller.adjust_speed(-10.0)
        elif key == glfw.KEY_COMMA:
            runner.nudge_heading(-(1.0 if shift else 5.0))
        elif key == glfw.KEY_PERIOD:
            runner.nudge_heading(+(1.0 if shift else 5.0))
        elif action == glfw.PRESS:
            if key == glfw.KEY_SPACE:
                paused = not paused
                if paused:
                    controller.stop_all(paused=True)
            elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
                started = runner.toggle_program()
                if started:
                    paused = False
                    print(f"\n[Run] Started {runner.program_label} [{runner.current_entry_label}] from {tuple(round(v, 3) for v in runner.saved_start_pose)}")
                elif runner.program is not None:
                    print(f"\n[{runner.status_text}]")
            elif key == glfw.KEY_F:
                browse_requested = True
            elif key == glfw.KEY_N:
                prog = runner.cycle_discovered_file()
                if prog is not None:
                    print(f"\n[Loaded] {runner.program_label} [{runner.current_entry_label}]")
            elif key == glfw.KEY_TAB:
                ep = runner.cycle_entry_point()
                print(f"\n[Entry] {ep}")
            elif key == glfw.KEY_1:
                runner.snap_to_launch_area("left")
            elif key == glfw.KEY_2:
                runner.snap_to_launch_area("right")
            elif key == glfw.KEY_M:
                pose = runner.mark_current_pose_as_start()
                print(f"\n[Start Saved] ({pose[0]:.3f} m, {pose[1]:.3f} m, {pose[2]:+.1f} deg)")
            elif key == glfw.KEY_B:
                runner.return_robot_to_start_pose()
                print("\n[Return] Robot returned to saved start pose (missions preserved).")
            elif key == glfw.KEY_V:
                cam_idx = (cam_idx + 1) % len(CAMERA_MODES)
                _apply_camera_preset(cam, CAMERA_MODES[cam_idx], scene)
            elif key == glfw.KEY_G:
                show_colliders = not show_colliders
                _set_collider_overlay(show_colliders)
            elif key == glfw.KEY_X:
                show_contacts = not show_contacts
                _configure_contact_vis(scene.model, opt, show_contacts)
            elif key == glfw.KEY_K:
                swap_att_delta = -1 if shift else 1
            elif key == glfw.KEY_T:
                trail_enabled = not trail_enabled
            elif key == glfw.KEY_H:
                hud_enabled = not hud_enabled
            elif key == glfw.KEY_P:
                print_score_requested = True
            elif key in (glfw.KEY_R, glfw.KEY_BACKSPACE):
                reset_requested = True

    def _on_drop(win: object, paths: list[str]) -> None:
        nonlocal paused
        llsp3_candidates = [p for p in paths if normalize_dropped_path(p).suffix.lower() == ".llsp3"]
        if not llsp3_candidates:
            runner.status_text = "Ignored drop (expected .llsp3 file)"
            print(f"\n[Drop] Ignored non-.llsp3 drop: {paths}")
            return
        dropped = normalize_dropped_path(llsp3_candidates[0])
        auto_start = not _shift_down(win)
        try:
            runner.load_file(dropped, auto_start=auto_start)
            if auto_start:
                paused = False
            print(f"\n[Drop] {runner.status_text}")
        except Exception as exc:
            runner.status_text = f"LOAD ERROR: {exc}"
            print(f"\n[Drop Error] Could not load {dropped}: {exc}")

    def _on_mouse_button(win: object, button: int, action: int, mods: int) -> None:
        nonlocal mouse_left, mouse_right, mouse_middle, dragging_robot, aiming_robot, last_mx, last_my
        pressed = action == glfw.PRESS
        ctrl = bool(mods & glfw.MOD_CONTROL) or _ctrl_down(win)
        alt = bool(mods & glfw.MOD_ALT) or _alt_down(win)
        cx, cy = glfw.get_cursor_pos(win)
        last_mx, last_my = cx, cy

        if not pressed and pert.active != 0 and button in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
            scene.data.xfrc_applied[:] = 0.0
            pert.active = 0

        if pressed and alt and not ctrl and button in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
            win_w, win_h = glfw.get_window_size(win)
            sel_bid, _ = select_perturb_body(scene.model, scene.data, opt, mjv_scene, cx, cy, win_w, win_h)
            if sel_bid > 0:
                pert.select = sel_bid
                pert.active = int(
                    mujoco.mjtPertBit.mjPERT_TRANSLATE
                    if button == glfw.MOUSE_BUTTON_LEFT
                    else mujoco.mjtPertBit.mjPERT_ROTATE
                )
                mujoco.mjv_initPerturb(scene.model, scene.data, mjv_scene, pert)
            if button == glfw.MOUSE_BUTTON_LEFT:
                mouse_left = True
            else:
                mouse_right = True
            return

        if button == glfw.MOUSE_BUTTON_LEFT:
            mouse_left = pressed
            dragging_robot = bool(pressed and ctrl)
            if dragging_robot:
                hit = _cursor_table_xy(win, cx, cy)
                if hit is not None:
                    _, _, h = scene.robot_pose()
                    runner.set_manual_pose(hit[0], hit[1], h, mark_as_start=True)
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            mouse_right = pressed
            aiming_robot = bool(pressed and ctrl)
            if aiming_robot:
                hit = _cursor_table_xy(win, cx, cy)
                if hit is not None:
                    runner.aim_robot_toward(hit[0], hit[1], mark_as_start=True)
        elif button == glfw.MOUSE_BUTTON_MIDDLE:
            mouse_middle = pressed

    def _on_cursor_pos(win: object, xpos: float, ypos: float) -> None:
        nonlocal last_mx, last_my
        dx = xpos - last_mx
        dy = ypos - last_my
        last_mx, last_my = xpos, ypos
        if pert.active != 0:
            _, win_h = glfw.get_window_size(win)
            h = max(1, win_h)
            shift = _shift_down(win)
            if pert.active == int(mujoco.mjtPertBit.mjPERT_TRANSLATE):
                act = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
            else:
                act = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
            mujoco.mjv_movePerturb(scene.model, scene.data, act, dx / h, dy / h, mjv_scene, pert)
            if paused:
                apply_paused_perturb(scene.model, scene.data, pert)
            return
        if dragging_robot:
            hit = _cursor_table_xy(win, xpos, ypos)
            if hit is not None:
                _, _, h = scene.robot_pose()
                runner.set_manual_pose(hit[0], hit[1], h, mark_as_start=True)
            return
        if aiming_robot:
            hit = _cursor_table_xy(win, xpos, ypos)
            if hit is not None:
                runner.aim_robot_toward(hit[0], hit[1], mark_as_start=True)
            return
        if not (mouse_left or mouse_right or mouse_middle):
            return
        _, win_h = glfw.get_window_size(win)
        h = max(1, win_h)
        shift = _shift_down(win)
        if mouse_right or (mouse_left and shift):
            act = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif mouse_left:
            act = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            act = mujoco.mjtMouse.mjMOUSE_ZOOM
        mujoco.mjv_moveCamera(scene.model, act, dx / h, dy / h, cam)

    def _on_scroll(win: object, _xoff: float, yoff: float) -> None:
        if _ctrl_down(win):
            step = 1.0 if _shift_down(win) else 5.0
            runner.nudge_heading(-step * math.copysign(1.0, yoff) if yoff != 0.0 else 0.0)
            return
        mujoco.mjv_moveCamera(scene.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * yoff, cam)

    glfw.set_key_callback(window, _on_key)
    glfw.set_drop_callback(window, _on_drop)
    glfw.set_mouse_button_callback(window, _on_mouse_button)
    glfw.set_cursor_pos_callback(window, _on_cursor_pos)
    glfw.set_scroll_callback(window, _on_scroll)

    controls_left, controls_right = _build_controls_overlay()
    score = evaluate_bioglow_score(scene, dock_assignment=dock_assignment, m04_layout=m04_layout)
    last_score_t = -1.0
    last_wall = time.perf_counter()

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

            if browse_requested:
                browse_requested = False
                init_dir = runner.program_path.parent if runner.program_path else (
                    runner.discovered_files[0].parent if runner.discovered_files else Path.cwd()
                )
                chosen = _open_llsp3_file_dialog(init_dir)
                if chosen is not None:
                    try:
                        runner.load_file(chosen, auto_start=False)
                        print(f"\n[Loaded] {runner.program_label} [{runner.current_entry_label}] (press Enter to run)")
                    except Exception as exc:
                        runner.status_text = f"LOAD ERROR: {exc}"
                        print(f"\n[Error] Could not load {chosen}: {exc}")
                last_wall = time.perf_counter()

            if swap_att_delta != 0:
                delta = swap_att_delta
                swap_att_delta = 0
                new_name = runner.cycle_attachment(delta)
                scene = runner.scene
                hal = runner.hal
                pert.active = 0
                pert.select = 0
                mjv_scene = mujoco.MjvScene(scene.model, maxgeom=10000)
                if ctx is not None:
                    ctx.free()
                ctx = mujoco.MjrContext(scene.model, mujoco.mjtFontScale.mjFONTSCALE_150)
                orig_geom_rgba, collider_geom_ids = _collect_collider_overlay_state(scene)
                _set_collider_overlay(show_colliders)
                _configure_contact_vis(scene.model, opt, show_contacts)
                score = evaluate_bioglow_score(scene, dock_assignment=dock_assignment, m04_layout=m04_layout)
                last_score_t = scene.sim_time
                print(f"\n[Attachment] Swapped live to '{new_name}' (missions preserved).")
                last_wall = time.perf_counter()

            if reset_requested:
                reset_requested = False
                pert.active = 0
                pert.select = 0
                runner.reset_field_to_start_pose()
                hal = runner.hal
                score = evaluate_bioglow_score(scene, dock_assignment=dock_assignment, m04_layout=m04_layout)
                last_score_t = scene.sim_time
                if CAMERA_MODES[cam_idx] in ("chase", "follow"):
                    _apply_camera_preset(cam, CAMERA_MODES[cam_idx], scene)
                print("\n[Reset] Robot and missions restored to saved start pose.")

            inp = _poll_input()
            program_finished = False
            if not paused:
                program_finished = runner.step(dt_wall * speed_scale, inp, pert=pert)
                hal = runner.hal

            if scene.sim_time - last_score_t >= 0.25 or print_score_requested or program_finished:
                last_score_t = scene.sim_time
                score = evaluate_bioglow_score(scene, dock_assignment=dock_assignment, m04_layout=m04_layout)
                if print_score_requested or program_finished:
                    if program_finished:
                        print(f"\n--- {runner.status_text} ---")
                    else:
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
                _append_start_pose_geoms(mjv_scene, runner.saved_start_pose)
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
                    runner=runner,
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
        runner.stop_program("Closed")
        ctx.free()
        glfw.destroy_window(window)
        glfw.terminate()
        signal.signal(signal.SIGINT, prev_handler)

    return evaluate_bioglow_score(scene, dock_assignment=dock_assignment, m04_layout=m04_layout)
