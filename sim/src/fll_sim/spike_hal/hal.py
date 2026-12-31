"""SPIKE Prime Hardware Abstraction Layer backed by MuJoCo physics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import mujoco
import numpy as np

from fll_sim.engine.scene import FLLScene, LEGO_COLORS

StopMode = Literal["coast", "brake", "hold"]
MotorMode = Literal["idle", "velocity", "target_deg"]

# Approximate real SPIKE Prime motor limits
LARGE_MOTOR_MAX_DPS = 1050.0   # ~175 RPM at 100% speed
MEDIUM_MOTOR_MAX_DPS = 1110.0  # ~185 RPM at 100% speed

# DC motor back-EMF curve & stall detection constants
DC_NO_LOAD_FACTOR = 1.15
DC_MIN_TORQUE_FRAC = 0.18
STALL_CMD_THRESHOLD_DPS = 30.0
STALL_ACTUAL_THRESHOLD_DPS = 8.0
STALL_DURATION_S = 0.15

# Ultrasonic 7-ray cone constants (yaw_deg, pitch_deg) around sensor +X axis
ULTRASONIC_MIN_MM = 40.0
ULTRASONIC_MAX_MM = 2000.0
ULTRASONIC_MIN_COS_INCIDENCE = 0.35  # ~69.5 deg off-normal specular ultrasonic dropout
ULTRASONIC_CONE_RAYS_DEG: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),    # center ray
    (-6.0, 0.0),   # -6 deg yaw
    (6.0, 0.0),    # +6 deg yaw
    (-12.0, 0.0),  # -12 deg yaw
    (12.0, 0.0),   # +12 deg yaw
    (0.0, 4.0),    # +4 deg pitch
    (0.0, -4.0),   # -4 deg pitch
)

# mj_ray geomgroup mask: every group except 2 (decorative detail geoms, which are
# visible in renders but must never register as ultrasonic echoes).
ULTRASONIC_GEOMGROUP = np.array([1, 1, 0, 1, 1, 1], dtype=np.uint8)


@dataclass
class MotorState:
    port: str
    role: str  # drive_left, drive_right, arm_left, arm_right, virtual
    motor_type: str  # large | medium
    invert_cw: bool  # True if motor's CW direction opposes positive joint angle
    joint_id: int | None
    actuator_id: int | None

    # Firmware state
    default_speed_pct: float = 75.0
    acceleration_dps2: float = 1000.0
    deceleration_dps2: float = 1000.0
    stop_mode: StopMode = "brake"

    # Active command state
    mode: MotorMode = "idle"
    target_vel_dps: float = 0.0
    cmd_vel_dps: float = 0.0
    target_joint_deg: float | None = None
    hold_joint_deg: float | None = None
    zero_offset_deg: float = 0.0

    # Realism state: Technic gear backlash, live stall detection, & torque telemetry
    backlash_offset_deg: float = 0.0
    stall_timer_s: float = 0.0
    is_stalled: bool = False
    last_torque_nm: float = 0.0
    last_available_torque_nm: float = 0.0

    # Virtual fallback when a port isn't wired to a physical MuJoCo joint
    virtual_deg: float = 0.0
    virtual_vel_dps: float = 0.0

    @property
    def max_dps(self) -> float:
        return LARGE_MOTOR_MAX_DPS if self.motor_type == "large" else MEDIUM_MOTOR_MAX_DPS

    @property
    def max_torque(self) -> float:
        return 0.38 if self.motor_type == "large" else 0.22


class SpikeHAL:
    """Emulates LEGO SPIKE Prime Hub (motors A-F, movement pair, IMU, sensors, 5x5 matrix)."""

    def __init__(
        self,
        scene: FLLScene,
        yaw_drift_dps: float = 0.0,
        sensor_noise: float = 0.0,
        enable_dc_torque_curve: bool = True,
        backlash_deg: float = 1.0,
    ) -> None:
        self.scene = scene
        self.yaw_drift_dps = yaw_drift_dps
        self.sensor_noise = sensor_noise
        self.enable_dc_torque_curve = bool(enable_dc_torque_curve)
        self.backlash_deg = max(0.0, float(backlash_deg))
        self._rng = np.random.default_rng(0)

        self.motors: dict[str, MotorState] = {}
        self.movement_pair: tuple[str, str] = ("E", "A")
        self.movement_speed_pct: float = 50.0
        self.movement_cm_per_rot: float = float(np.pi * scene.profile.wheel_diameter_m * 100.0)
        self.movement_stop_mode: StopMode = "brake"

        self._yaw_zero_deg: float = 0.0
        self._yaw_reset_time: float = 0.0
        self._last_continuous_yaw: float | None = None
        self._continuous_yaw_deg: float = 0.0

        self.matrix_display: str = "0" * 25
        self.event_log: list[str] = []

        self._init_motors()
        self.reset_yaw()

    def _init_motors(self) -> None:
        role_to_names = {
            "drive_left": ("joint_drive_left", "act_drive_left"),
            "drive_right": ("joint_drive_right", "act_drive_right"),
            "arm_left": ("joint_arm_left", "act_arm_left"),
            "arm_right": ("joint_arm_right", "act_arm_right"),
        }
        m = self.scene.model
        for port, cfg in self.scene.profile.ports.items():
            role = cfg["role"]
            j_id: int | None = None
            a_id: int | None = None
            if role in role_to_names:
                jn, an = role_to_names[role]
                j_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                a_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
            self.motors[port.upper()] = MotorState(
                port=port.upper(),
                role=role,
                motor_type=cfg.get("motor_type", "medium"),
                invert_cw=bool(cfg.get("invert_cw", False)),
                joint_id=j_id,
                actuator_id=a_id,
            )

        # Ensure all ports A-F exist
        for p in "ABCDEF":
            if p not in self.motors:
                self.motors[p] = MotorState(
                    port=p, role="virtual", motor_type="medium", invert_cw=False, joint_id=None, actuator_id=None
                )

    def _joint_deg(self, ms: MotorState) -> float:
        if ms.joint_id is None:
            return ms.virtual_deg
        adr = self.scene.model.jnt_qposadr[ms.joint_id]
        return float(np.rad2deg(self.scene.data.qpos[adr]))

    def _joint_dps(self, ms: MotorState) -> float:
        if ms.joint_id is None:
            return ms.virtual_vel_dps
        adr = self.scene.model.jnt_dofadr[ms.joint_id]
        return float(np.rad2deg(self.scene.data.qvel[adr]))

    # ---------- High-level SPIKE Word Blocks API ----------

    def set_movement_pair(self, pair_str: str) -> None:
        cleaned = "".join(ch for ch in str(pair_str).upper() if ch in "ABCDEF")
        if len(cleaned) != 2:
            return
        left_p, right_p = cleaned[0], cleaned[1]
        self.movement_pair = (left_p, right_p)

        # Rebind physical drive wheel actuators if the program uses a different pair (e.g., BA vs EA)
        m = self.scene.model
        jl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "joint_drive_left")
        al = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_drive_left")
        jr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "joint_drive_right")
        ar = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_drive_right")

        # Detach old drive bindings if different
        for p, ms in self.motors.items():
            if ms.role in ("drive_left", "drive_right") and p not in (left_p, right_p):
                ms.role = "virtual"
                ms.joint_id = None
                ms.actuator_id = None

        self.motors[left_p].role = "drive_left"
        self.motors[left_p].motor_type = "large"
        self.motors[left_p].invert_cw = True
        self.motors[left_p].joint_id = jl
        self.motors[left_p].actuator_id = al

        self.motors[right_p].role = "drive_right"
        self.motors[right_p].motor_type = "large"
        self.motors[right_p].invert_cw = False
        self.motors[right_p].joint_id = jr
        self.motors[right_p].actuator_id = ar

    def set_movement_cm_per_rot(self, cm_per_rot: float) -> None:
        if cm_per_rot > 0:
            self.movement_cm_per_rot = float(cm_per_rot)

    def set_movement_speed(self, speed_pct: float) -> None:
        self.movement_speed_pct = float(np.clip(speed_pct, -100.0, 100.0))

    def _ports_list(self, port_spec: str) -> list[str]:
        s = str(port_spec).upper()
        ports = [ch for ch in s if ch in "ABCDEF"]
        return ports

    def motor_set_speed(self, port_spec: str, speed_pct: float) -> None:
        sp = float(np.clip(speed_pct, -100.0, 100.0))
        for p in self._ports_list(port_spec):
            self.motors[p].default_speed_pct = sp

    def motor_set_acceleration(self, port_spec: str, accel_str: str) -> None:
        parts = str(accel_str).split()
        accel = float(parts[0]) if parts else 1000.0
        decel = float(parts[1]) if len(parts) > 1 else accel
        for p in self._ports_list(port_spec):
            self.motors[p].acceleration_dps2 = max(100.0, accel)
            self.motors[p].deceleration_dps2 = max(100.0, decel)

    def motor_set_stop_method(self, port_spec: str, stop_code: str | int) -> None:
        mapping: dict[str, StopMode] = {
            "0": "coast",
            "coast": "coast",
            "1": "brake",
            "brake": "brake",
            "2": "hold",
            "hold": "hold",
        }
        mode = mapping.get(str(stop_code).lower(), "brake")
        for p in self._ports_list(port_spec):
            self.motors[p].stop_mode = mode

    def motor_set_degree_counted(self, port_spec: str, value_deg: float) -> None:
        for p in self._ports_list(port_spec):
            ms = self.motors[p]
            raw = self._joint_deg(ms) + ms.backlash_offset_deg
            # In SPIKE, clockwise increases degree counted for non-inverted motors,
            # and counterclockwise increases forward angle on inverted left motor.
            signed_raw = -raw if ms.invert_cw else raw
            ms.zero_offset_deg = signed_raw - float(value_deg)

    def motor_degree_counted(self, port: str) -> float:
        ports = self._ports_list(port)
        if not ports:
            return 0.0
        ms = self.motors[ports[0]]
        raw = self._joint_deg(ms) + ms.backlash_offset_deg
        signed_raw = -raw if ms.invert_cw else raw
        return signed_raw - ms.zero_offset_deg

    def reset_for_program_start(self) -> None:
        """Resets motor states, encoders, controls, and IMU yaw at the robot's current pose."""
        for port, ms in self.motors.items():
            ms.mode = "idle"
            ms.target_vel_dps = 0.0
            ms.cmd_vel_dps = 0.0
            ms.target_joint_deg = None
            ms.hold_joint_deg = None
            ms.backlash_offset_deg = 0.0
            ms.stall_timer_s = 0.0
            ms.is_stalled = False
            ms.last_torque_nm = 0.0
            ms.last_available_torque_nm = 0.0
            ms.virtual_deg = 0.0
            ms.virtual_vel_dps = 0.0
            self.motor_set_degree_counted(port, 0.0)
        if self.scene.model.nu > 0:
            self.scene.data.ctrl[:] = 0.0
        self.reset_yaw()

    def motor_is_stalled(self, port: str) -> bool:
        """Returns True when the motor has been commanded >30 deg/s for >0.15 s while actual velocity <8 deg/s."""
        ports = self._ports_list(port)
        if not ports:
            return False
        return any(self.motors[p].is_stalled for p in ports)

    def _available_torque_nm(self, ms: MotorState, abs_speed_dps: float) -> float:
        """DC motor back-EMF torque-speed envelope in the direction of motion."""
        if not self.enable_dc_torque_curve:
            return ms.max_torque
        no_load_dps = ms.max_dps * DC_NO_LOAD_FACTOR
        frac = max(DC_MIN_TORQUE_FRAC, 1.0 - abs_speed_dps / no_load_dps)
        return float(ms.max_torque * frac)

    def motor_available_torque_nm(self, port: str, speed_dps: float | None = None) -> float:
        """Returns peak forward-driving torque (N*m) available at current (or specified) angular speed."""
        ports = self._ports_list(port)
        if not ports:
            return 0.0
        ms = self.motors[ports[0]]
        spd = abs(self._joint_dps(ms)) if speed_dps is None else abs(float(speed_dps))
        return self._available_torque_nm(ms, spd)

    def motor_start_direction(self, port_spec: str, direction: str, speed_pct: float | None = None) -> None:
        d = str(direction).lower()
        cw_sign = 1.0 if d in ("clockwise", "cw", "1") else -1.0
        for p in self._ports_list(port_spec):
            ms = self.motors[p]
            sp = ms.default_speed_pct if speed_pct is None else float(np.clip(speed_pct, -100.0, 100.0))
            # Convert motor CW sign to MuJoCo joint +angle sign
            joint_sign = -cw_sign if ms.invert_cw else cw_sign
            ms.mode = "velocity"
            ms.target_joint_deg = None
            ms.hold_joint_deg = None
            ms.target_vel_dps = joint_sign * (sp / 100.0) * ms.max_dps

    def motor_turn_for_degrees(
        self, port_spec: str, direction: str, degrees: float, speed_pct: float | None = None
    ) -> list[str]:
        d = str(direction).lower()
        cw_sign = 1.0 if d in ("clockwise", "cw", "1") else -1.0
        ports = self._ports_list(port_spec)
        for p in ports:
            ms = self.motors[p]
            sp = abs(ms.default_speed_pct if speed_pct is None else float(speed_pct))
            sp = float(np.clip(sp, 5.0, 100.0))
            joint_sign = -cw_sign if ms.invert_cw else cw_sign
            delta = joint_sign * float(degrees)
            cur = self._joint_deg(ms)
            ms.mode = "target_deg"
            ms.target_joint_deg = cur + delta
            ms.hold_joint_deg = None
            ms.target_vel_dps = np.sign(delta) * (sp / 100.0) * ms.max_dps if delta != 0 else 0.0
        return ports

    def motor_is_busy(self, ports: list[str]) -> bool:
        for p in ports:
            ms = self.motors[p]
            if ms.mode == "target_deg":
                return True
        return False

    def motor_stop(self, port_spec: str) -> None:
        for p in self._ports_list(port_spec):
            ms = self.motors[p]
            ms.mode = "idle"
            ms.target_vel_dps = 0.0
            ms.cmd_vel_dps = 0.0
            ms.target_joint_deg = None
            ms.hold_joint_deg = self._joint_deg(ms) if ms.stop_mode == "hold" else None

    def start_dual_speed(self, left_pct: float, right_pct: float) -> None:
        lp, rp = self.movement_pair
        lm, rm = self.motors[lp], self.motors[rp]
        l_sp = float(np.clip(left_pct, -100.0, 100.0))
        r_sp = float(np.clip(right_pct, -100.0, 100.0))
        # Positive left/right speed moves robot FORWARD (+joint angle on both wheel joints!)
        lm.mode = "velocity"
        lm.target_joint_deg = None
        lm.hold_joint_deg = None
        lm.target_vel_dps = (l_sp / 100.0) * lm.max_dps

        rm.mode = "velocity"
        rm.target_joint_deg = None
        rm.hold_joint_deg = None
        rm.target_vel_dps = (r_sp / 100.0) * rm.max_dps

    def move_for_amount(self, direction: str, value: float, unit: str) -> list[str]:
        lp, rp = self.movement_pair
        d = str(direction).lower()
        u = str(unit).lower()
        val = float(value)
        if u in ("cm", "centimeters"):
            deg = (val / self.movement_cm_per_rot) * 360.0
        elif u in ("in", "inches"):
            deg = ((val * 2.54) / self.movement_cm_per_rot) * 360.0
        elif u in ("rotations", "rot"):
            deg = val * 360.0
        else:
            deg = val  # degrees

        if d in ("forward", "up"):
            l_deg, r_deg = deg, deg
        elif d in ("back", "backward", "down"):
            l_deg, r_deg = -deg, -deg
        elif d in ("right", "clockwise"):
            l_deg, r_deg = deg, -deg
        elif d in ("left", "counterclockwise"):
            l_deg, r_deg = -deg, deg
        else:
            l_deg, r_deg = deg, deg

        sp = max(5.0, abs(self.movement_speed_pct))
        for p, delta in ((lp, l_deg), (rp, r_deg)):
            ms = self.motors[p]
            cur = self._joint_deg(ms)
            ms.mode = "target_deg"
            ms.target_joint_deg = cur + delta
            ms.hold_joint_deg = None
            ms.target_vel_dps = np.sign(delta) * (sp / 100.0) * ms.max_dps if delta != 0 else 0.0
        return [lp, rp]

    def stop_move(self) -> None:
        lp, rp = self.movement_pair
        self.motor_stop(lp + rp)

    # ---------- Sensors ----------

    def _update_continuous_yaw(self) -> None:
        _, _, h_deg = self.scene.robot_pose()
        if self._last_continuous_yaw is None:
            self._last_continuous_yaw = h_deg
            self._continuous_yaw_deg = h_deg
            return
        delta = h_deg - self._last_continuous_yaw
        if delta > 180.0:
            delta -= 360.0
        elif delta < -180.0:
            delta += 360.0
        self._continuous_yaw_deg += delta
        self._last_continuous_yaw = h_deg

    def reset_yaw(self) -> None:
        self._update_continuous_yaw()
        self._yaw_zero_deg = self._continuous_yaw_deg
        self._yaw_reset_time = self.scene.sim_time

    def orientation_axis(self, axis: str) -> float:
        self._update_continuous_yaw()
        ax = str(axis).lower()
        if ax == "yaw":
            drift = self.yaw_drift_dps * (self.scene.sim_time - self._yaw_reset_time)
            raw = (self._continuous_yaw_deg - self._yaw_zero_deg) + drift
            # Wrap to [-180, 180] matching SPIKE 3 yaw range
            wrapped = ((raw + 180.0) % 360.0) - 180.0
            # Avoid flipping -180.0 to +180.0 when turning CCW toward -180
            if abs(wrapped + 180.0) < 1e-6 and raw < 0:
                wrapped = -180.0
            if self.sensor_noise > 0:
                wrapped += float(self._rng.normal(0.0, self.sensor_noise * 0.25))
            return float(round(wrapped, 1))
        # Pitch & roll from robot quaternion
        body_id = mujoco.mj_name2id(self.scene.model, mujoco.mjtObj.mjOBJ_BODY, "robot")
        qw, qx, qy, qz = self.scene.data.xquat[body_id]
        if ax == "roll":
            sinr = 2.0 * (qw * qx + qy * qz)
            cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
            return float(round(np.rad2deg(np.arctan2(sinr, cosr)), 1))
        if ax == "pitch":
            sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
            return float(round(np.rad2deg(np.arcsin(sinp)), 1))
        return 0.0

    def _color_site_pos(self, port: str) -> tuple[float, float, float]:
        p = str(port).upper()
        site_name = "color_left_site"
        for s_key, cfg in self.scene.profile.sensors.items():
            if s_key.startswith("color_") and str(cfg.get("port", "")).upper() == p:
                site_name = f"{s_key}_site"
                break
        sid = mujoco.mj_name2id(self.scene.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        pos = self.scene.data.site_xpos[sid]
        return (float(pos[0]), float(pos[1]), float(pos[2]))

    def _sample_blurred_rgb(self, x: float, y: float, z: float) -> tuple[int, int, int]:
        """Samples a height-dependent 5-point weighted Gaussian optical spotlight on the mat."""
        spot_radius_m = 0.004 + 0.35 * max(0.0, z - 0.006)
        patch_radius_m = max(0.002, 0.5 * spot_radius_m)
        samples = (
            (0.0, 0.0, 0.40),
            (spot_radius_m, 0.0, 0.15),
            (-spot_radius_m, 0.0, 0.15),
            (0.0, spot_radius_m, 0.15),
            (0.0, -spot_radius_m, 0.15),
        )
        r_acc = 0.0
        g_acc = 0.0
        b_acc = 0.0
        sampler = self.scene.mat_sampler
        for dx, dy, weight in samples:
            sr, sg, sb = sampler.sample_rgb(x + dx, y + dy, patch_radius_m=patch_radius_m)
            r_acc += weight * sr
            g_acc += weight * sg
            b_acc += weight * sb
        return (
            int(np.clip(round(r_acc), 0, 255)),
            int(np.clip(round(g_acc), 0, 255)),
            int(np.clip(round(b_acc), 0, 255)),
        )

    def color_rgb(self, port: str) -> tuple[int, int, int]:
        """Returns height-blurred RGB tuple (0..255) under the color sensor."""
        x, y, z = self._color_site_pos(port)
        r, g, b = self._sample_blurred_rgb(x, y, z)
        if self.sensor_noise > 0:
            noise = self._rng.normal(0.0, self.sensor_noise * 4.0, size=3)
            r = int(np.clip(round(r + noise[0]), 0, 255))
            g = int(np.clip(round(g + noise[1]), 0, 255))
            b = int(np.clip(round(b + noise[2]), 0, 255))
        return (r, g, b)

    def color_reflection(self, port: str) -> int:
        x, y, z = self._color_site_pos(port)
        r, g, b = self._sample_blurred_rgb(x, y, z)
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        falloff = 1.0 if z <= 0.020 else max(0.25, 1.0 - (z - 0.020) * 15.0)
        val = int(np.clip(round(lum * falloff * 100.0), 0, 100))
        if self.sensor_noise > 0:
            val = int(np.clip(round(val + self._rng.normal(0.0, self.sensor_noise * 2.0)), 0, 100))
        return val

    def color_name(self, port: str) -> str:
        x, y, z = self._color_site_pos(port)
        if z > 0.055:
            return "none"
        rgb = np.array(self._sample_blurred_rgb(x, y, z), dtype=np.float32)
        best_name = "none"
        best_dist = float("inf")
        for name, ref in LEGO_COLORS.items():
            d = float(np.linalg.norm(rgb - np.array(ref, dtype=np.float32)))
            if d < best_dist:
                best_dist = d
                best_name = name
        return best_name

    def _geom_hit_normal(self, geom_id: int, hit_point: np.ndarray) -> np.ndarray | None:
        """Estimates world-frame outward surface normal at a ray hit point for grazing-angle checks."""
        if geom_id < 0:
            return None
        m = self.scene.model
        d = self.scene.data
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if gname in ("table_surface", "bioglow_mat_visual"):
            return np.array([0.0, 0.0, 1.0], dtype=np.float64)

        gtype = int(m.geom_type[geom_id])
        gpos = d.geom_xpos[geom_id]
        gmat = d.geom_xmat[geom_id].reshape(3, 3)
        gsize = m.geom_size[geom_id]

        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            return gmat[:, 2].copy()
        if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            vec = hit_point - gpos
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-9 else None
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            local = gmat.T @ (hit_point - gpos)
            ratios = np.abs(local) / np.maximum(gsize, 1e-6)
            axis = int(np.argmax(ratios))
            sign = 1.0 if local[axis] >= 0.0 else -1.0
            return (sign * gmat[:, axis]).copy()
        if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            local = gmat.T @ (hit_point - gpos)
            half_h = max(float(gsize[1]), 1e-6)
            if abs(local[2]) >= half_h * 0.96:
                sign = 1.0 if local[2] >= 0.0 else -1.0
                return (sign * gmat[:, 2]).copy()
            radial = np.array([local[0], local[1], 0.0], dtype=np.float64)
            norm = float(np.linalg.norm(radial))
            return (gmat @ (radial / norm)) if norm > 1e-9 else None
        if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            local = gmat.T @ (hit_point - gpos)
            z_clamped = float(np.clip(local[2], -gsize[1], gsize[1]))
            diff = np.array([local[0], local[1], local[2] - z_clamped], dtype=np.float64)
            norm = float(np.linalg.norm(diff))
            return (gmat @ (diff / norm)) if norm > 1e-9 else None
        return None

    def distance_mm(self, port: str) -> float:
        """7-ray ultrasonic cone distance measurement (closest valid echo in [40, 2000] mm)."""
        sid = mujoco.mj_name2id(self.scene.model, mujoco.mjtObj.mjOBJ_SITE, "distance_site")
        origin = self.scene.data.site_xpos[sid].copy()
        xmat = self.scene.data.site_xmat[sid].reshape(3, 3)
        body_exclude = mujoco.mj_name2id(self.scene.model, mujoco.mjtObj.mjOBJ_BODY, "robot")
        geomid = np.array([-1], dtype=np.int32)

        best_mm = ULTRASONIC_MAX_MM + 1.0
        for yaw_deg, pitch_deg in ULTRASONIC_CONE_RAYS_DEG:
            yr = np.deg2rad(yaw_deg)
            pr = np.deg2rad(pitch_deg)
            local_dir = np.array(
                [np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), np.sin(pr)],
                dtype=np.float64,
            )
            ray_dir = xmat @ local_dir
            geomid[0] = -1
            dist = mujoco.mj_ray(
                self.scene.model,
                self.scene.data,
                origin,
                ray_dir,
                ULTRASONIC_GEOMGROUP,
                1,
                body_exclude,
                geomid,
            )
            if dist < 0.0:
                continue
            mm = float(dist * 1000.0)
            if mm < ULTRASONIC_MIN_MM or mm > ULTRASONIC_MAX_MM:
                continue
            hit_pt = origin + dist * ray_dir
            normal = self._geom_hit_normal(int(geomid[0]), hit_pt)
            if normal is not None:
                cos_inc = abs(float(np.dot(ray_dir, normal)))
                if cos_inc < ULTRASONIC_MIN_COS_INCIDENCE:
                    continue
            if mm < best_mm:
                best_mm = mm

        if best_mm > ULTRASONIC_MAX_MM:
            return ULTRASONIC_MAX_MM
        if self.sensor_noise > 0:
            best_mm = float(
                np.clip(
                    best_mm + float(self._rng.normal(0.0, self.sensor_noise * 3.0)),
                    ULTRASONIC_MIN_MM,
                    ULTRASONIC_MAX_MM,
                )
            )
        return best_mm

    def set_matrix_display(self, matrix_str: str) -> None:
        self.matrix_display = str(matrix_str)
        if hasattr(self.scene, "update_hub_leds"):
            self.scene.update_hub_leds(self.matrix_display)

    def telemetry_snapshot(self) -> dict[str, Any]:
        """Returns a live JSON-friendly snapshot of hub pose, IMU, motors, sensors, and LED matrix."""
        x_m, y_m, heading_deg = self.scene.robot_pose()
        color_ports: list[str] = []
        for s_key, cfg in self.scene.profile.sensors.items():
            if s_key.startswith("color_"):
                p = str(cfg.get("port", "")).upper()
                if p and p not in color_ports:
                    color_ports.append(p)
        if not color_ports:
            color_ports = ["B"]
        dist_port = str(self.scene.profile.sensors.get("distance", {}).get("port", "F")).upper()

        return {
            "sim_time_s": self.scene.sim_time,
            "pose": {
                "x_m": x_m,
                "y_m": y_m,
                "heading_deg": heading_deg,
            },
            "gyro_yaw_deg": self.orientation_axis("yaw"),
            "motors": {
                p: {
                    "degrees": round(self.motor_degree_counted(p), 2),
                    "velocity_dps": round(self._joint_dps(ms), 2),
                    "stalled": ms.is_stalled,
                    "mode": ms.mode,
                    "backlash_offset_deg": round(ms.backlash_offset_deg, 3),
                }
                for p, ms in self.motors.items()
            },
            "motor_degrees": {p: round(self.motor_degree_counted(p), 2) for p in self.motors},
            "motor_stalled": {p: ms.is_stalled for p, ms in self.motors.items()},
            "color": {
                p: {
                    "reflection": self.color_reflection(p),
                    "name": self.color_name(p),
                    "rgb": self.color_rgb(p),
                }
                for p in color_ports
            },
            "distance_mm": round(self.distance_mm(dist_port), 1),
            "led_matrix": self.matrix_display,
        }

    # ---------- Low-level physics step control (called every 1 ms MuJoCo step) ----------

    def apply_controls(self, dt: float) -> None:
        """Runs closed-loop motor PID, DC back-EMF curve, backlash, stall detection, and writes torques."""
        if hasattr(self.scene, "update_match_flags"):
            self.scene.update_match_flags()
        self._update_continuous_yaw()
        half_lash = 0.5 * self.backlash_deg

        for ms in self.motors.values():
            cur_deg = self._joint_deg(ms)
            cur_dps = self._joint_dps(ms)

            if ms.mode == "target_deg" and ms.target_joint_deg is not None:
                rem = ms.target_joint_deg - cur_deg
                if abs(rem) <= 1.2 and abs(cur_dps) <= 30.0:
                    ms.mode = "idle"
                    ms.target_vel_dps = 0.0
                    ms.cmd_vel_dps = 0.0
                    ms.hold_joint_deg = ms.target_joint_deg if ms.stop_mode == "hold" else None
                    ms.target_joint_deg = None
                else:
                    # Smooth deceleration profile into target angle
                    max_speed = max(60.0, abs(ms.target_vel_dps))
                    brake_speed = np.sqrt(2.0 * ms.deceleration_dps2 * max(0.0, abs(rem)))
                    des = np.sign(rem) * min(max_speed, max(35.0, brake_speed))
                    ms.cmd_vel_dps = self._ramp_vel(ms.cmd_vel_dps, des, ms.acceleration_dps2, dt)
            elif ms.mode == "velocity":
                ms.cmd_vel_dps = self._ramp_vel(ms.cmd_vel_dps, ms.target_vel_dps, ms.acceleration_dps2, dt)
            else:
                ms.cmd_vel_dps = 0.0

            # Virtual motors simply integrate angle
            if ms.actuator_id is None:
                ms.virtual_vel_dps = ms.cmd_vel_dps
                ms.virtual_deg += ms.cmd_vel_dps * dt
                ms.stall_timer_s = 0.0
                ms.is_stalled = False
                ms.last_torque_nm = 0.0
                ms.last_available_torque_nm = ms.max_torque
                continue

            # Live stall detection: commanded >30 deg/s for >0.15 s while actual velocity <8 deg/s
            if (
                ms.mode in ("velocity", "target_deg")
                and abs(ms.cmd_vel_dps) > STALL_CMD_THRESHOLD_DPS
                and abs(cur_dps) < STALL_ACTUAL_THRESHOLD_DPS
            ):
                ms.stall_timer_s += dt
                if ms.stall_timer_s >= STALL_DURATION_S:
                    ms.is_stalled = True
            else:
                ms.stall_timer_s = 0.0
                ms.is_stalled = False

            # Compute motor torque for physical MuJoCo actuator
            if ms.mode in ("velocity", "target_deg"):
                vel_err_rad = np.deg2rad(ms.cmd_vel_dps - cur_dps)
                kp = 0.09 if ms.motor_type == "large" else 0.05
                torque = kp * vel_err_rad
            elif ms.stop_mode == "hold" and ms.hold_joint_deg is not None:
                pos_err_rad = np.deg2rad(ms.hold_joint_deg - cur_deg)
                vel_rad = np.deg2rad(cur_dps)
                torque = 0.8 * pos_err_rad - 0.05 * vel_rad
            elif ms.stop_mode == "brake":
                vel_rad = np.deg2rad(cur_dps)
                torque = -0.06 * vel_rad
            else:  # coast
                torque = 0.0

            # True DC motor torque-speed back-EMF envelope in the direction of motion
            # (full braking/opposing torque remains available during deceleration)
            tau_avail = self._available_torque_nm(ms, abs(cur_dps))
            ms.last_available_torque_nm = tau_avail
            if self.enable_dc_torque_curve:
                if cur_dps > 1e-6 and torque > 0.0:
                    torque = min(torque, tau_avail)
                elif cur_dps < -1e-6 and torque < 0.0:
                    torque = max(torque, -tau_avail)
            torque = float(np.clip(torque, -ms.max_torque, ms.max_torque))

            # Technic gear backlash: when drive torque reverses, absorb lash within [-backlash_deg/2, +backlash_deg/2]
            if half_lash > 0.0 and abs(torque) > 1e-5:
                sign_t = 1.0 if torque > 0.0 else -1.0
                target_lash = sign_t * half_lash
                gap = target_lash - ms.backlash_offset_deg
                if gap * sign_t > 1e-9:
                    lash_rate_dps = max(abs(ms.cmd_vel_dps), 250.0)
                    step_deg = lash_rate_dps * dt
                    if step_deg >= abs(gap):
                        engage_frac = 1.0 - (abs(gap) / step_deg)
                        ms.backlash_offset_deg = target_lash
                        torque *= engage_frac
                    else:
                        ms.backlash_offset_deg += sign_t * step_deg
                        torque = 0.0

            ms.last_torque_nm = float(torque)
            self.scene.data.ctrl[ms.actuator_id] = float(torque)

    @staticmethod
    def _ramp_vel(current: float, target: float, accel_dps2: float, dt: float) -> float:
        max_step = accel_dps2 * dt
        diff = target - current
        if abs(diff) <= max_step:
            return target
        return current + float(np.sign(diff)) * max_step
