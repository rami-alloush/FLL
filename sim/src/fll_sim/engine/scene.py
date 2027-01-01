"""MuJoCo studio-grade scene generator and simulation container for the FLL BIOGLOW field."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml
from PIL import Image

from fll_sim.assets import MAT_COLOR_PATH, ROBOTS_DIR
from fll_sim.cad.importer import AttachmentSpec, build_attachment_mjcf, load_attachment_spec
from fll_sim.cad.reference import ADB_REFERENCE_KEYS, reference_assemblies
from fll_sim.cad.visuals import (
    ADB_HUB_CENTER_XY,
    ADB_HUB_TOP_Z_M,
    colored_material_name,
    ensure_adb_45681_visuals,
    format_colored_asset_xml,
    format_colored_geom_xml,
)
from fll_sim.missions.bioglow import build_missions_bundle, parse_dock_assignment, resolve_mission_list

# Official FLL Challenge Table & BIOGLOW Mat dimensions (meters)
TABLE_LENGTH_M = 2.362  # 93 in interior wall-to-wall (X: West -> East)
TABLE_WIDTH_M = 1.143   # 45 in interior wall-to-wall (Y: South -> North)
WALL_HEIGHT_M = 0.064   # 2.5 in (official range 64-102 mm)
WALL_THICKNESS_M = 0.038  # 1.5 in (2x3 lumber)

MAT_LENGTH_M = 2.000    # 10 x 20 cm BIOGLOW wireframe grid
MAT_WIDTH_M = 1.143
MAT_X_MIN_M = (TABLE_LENGTH_M - MAT_LENGTH_M) / 2.0  # 0.181 m (centered between L/R walls)
MAT_X_MAX_M = MAT_X_MIN_M + MAT_LENGTH_M             # 2.181 m
MAT_Y_MIN_M = 0.0
MAT_Y_MAX_M = MAT_WIDTH_M

# Canonical LEGO SPIKE Color Sensor RGB prototypes (approximate sRGB)
LEGO_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (20, 20, 22),
    "violet": (110, 50, 150),
    "blue": (20, 95, 200),
    "azure": (45, 165, 215),
    "green": (35, 150, 65),
    "yellow": (235, 200, 35),
    "red": (200, 35, 35),
    "white": (242, 242, 242),
}


@dataclass
class RobotProfile:
    name: str
    raw: dict[str, Any]
    wheel_diameter_m: float
    wheel_width_m: float
    track_width_m: float
    axle_x_offset_m: float
    chassis_length_m: float
    chassis_width_m: float
    chassis_height_m: float
    chassis_mass_kg: float
    com_offset_m: tuple[float, float, float]
    wheel_mass_kg: float
    wheel_friction: tuple[float, float, float]
    caster_x_offset_m: float
    caster_radius_m: float
    caster_friction: tuple[float, float, float]
    ports: dict[str, dict[str, Any]]
    sensors: dict[str, dict[str, Any]]
    spawn_x_m: float
    spawn_y_m: float
    spawn_heading_deg: float

    @property
    def wheel_radius_m(self) -> float:
        return self.wheel_diameter_m / 2.0

    @classmethod
    def load(cls, path: Path | str | None = None) -> "RobotProfile":
        if path is not None:
            cfg_path = Path(path)
            if not cfg_path.exists() and (ROBOTS_DIR / f"{path}.yaml").exists():
                cfg_path = ROBOTS_DIR / f"{path}.yaml"
        else:
            adb = ROBOTS_DIR / "spike_adb_45681.yaml"
            cfg_path = adb if adb.exists() else (ROBOTS_DIR / "default_spike.yaml")
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        c = data["chassis"]
        w = data["wheels"]
        cs = data["caster"]
        sp = data.get("spawn", {})
        return cls(
            name=data.get("name", cfg_path.stem),
            raw=data,
            wheel_diameter_m=float(w["diameter_m"]),
            wheel_width_m=float(w["width_m"]),
            track_width_m=float(w["track_width_m"]),
            axle_x_offset_m=float(w["axle_x_offset_m"]),
            chassis_length_m=float(c["length_m"]),
            chassis_width_m=float(c["width_m"]),
            chassis_height_m=float(c["height_m"]),
            chassis_mass_kg=float(c["mass_kg"]),
            com_offset_m=tuple(float(v) for v in c["com_offset_m"]),
            wheel_mass_kg=float(w["mass_kg"]),
            wheel_friction=tuple(float(v) for v in w["friction"]),
            caster_x_offset_m=float(cs["x_offset_m"]),
            caster_radius_m=float(cs["radius_m"]),
            caster_friction=tuple(float(v) for v in cs["friction"]),
            ports=dict(data["ports"]),
            sensors=dict(data.get("sensors", {})),
            spawn_x_m=float(sp.get("x_m", 0.34)),
            spawn_y_m=float(sp.get("y_m", 0.24)),
            spawn_heading_deg=float(sp.get("heading_deg", 0.0)),
        )


class MatSampler:
    """Samples RGB, reflected light intensity, and LEGO color name from the BIOGLOW mat."""

    def __init__(self, image_path: Path = MAT_COLOR_PATH) -> None:
        self.image_path = image_path
        img = Image.open(image_path).convert("RGB")
        self._rgb = np.asarray(img, dtype=np.uint8)
        self._h, self._w, _ = self._rgb.shape

    def sample_rgb(self, x_m: float, y_m: float, patch_radius_m: float = 0.005) -> tuple[int, int, int]:
        if not (MAT_X_MIN_M <= x_m <= MAT_X_MAX_M and MAT_Y_MIN_M <= y_m <= MAT_Y_MAX_M):
            return (18, 18, 20)

        u = (x_m - MAT_X_MIN_M) / MAT_LENGTH_M
        v = 1.0 - (y_m - MAT_Y_MIN_M) / MAT_WIDTH_M
        cx = int(np.clip(u * (self._w - 1), 0, self._w - 1))
        cy = int(np.clip(v * (self._h - 1), 0, self._h - 1))
        r_px = max(1, int(round(patch_radius_m / MAT_LENGTH_M * self._w)))

        x0 = max(0, cx - r_px)
        x1 = min(self._w, cx + r_px + 1)
        y0 = max(0, cy - r_px)
        y1 = min(self._h, cy + r_px + 1)
        patch = self._rgb[y0:y1, x0:x1]
        mean = patch.mean(axis=(0, 1))
        return (int(round(mean[0])), int(round(mean[1])), int(round(mean[2])))

    def sample_reflection(self, x_m: float, y_m: float, height_m: float = 0.014) -> int:
        r, g, b = self.sample_rgb(x_m, y_m)
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        falloff = 1.0 if height_m <= 0.020 else max(0.25, 1.0 - (height_m - 0.020) * 15.0)
        return int(np.clip(round(lum * falloff * 100.0), 0, 100))

    def sample_color_name(self, x_m: float, y_m: float, height_m: float = 0.014) -> str:
        if height_m > 0.055:
            return "none"
        rgb = np.array(self.sample_rgb(x_m, y_m), dtype=np.float32)
        best_name = "none"
        best_dist = float("inf")
        for name, ref in LEGO_COLORS.items():
            d = float(np.linalg.norm(rgb - np.array(ref, dtype=np.float32)))
            if d < best_dist:
                best_dist = d
                best_name = name
        return best_name


def _build_hub_led_matrix_xml(z_top: float, center_xy: tuple[float, float]) -> str:
    """Emits 25 live-updatable LED geoms flush on top of the SPIKE Prime Large Hub (5x5 matrix)."""
    cx, cy = center_xy
    # Official hub LED grid: rows pitch 8 mm along X, columns pitch 8.4 mm along Y.
    # Unlit pixels are dim white so they blend into the white hub face.
    pitch_x = 0.008
    pitch_y = 0.0084
    led_z = z_top + 0.0003
    lines = ["      <!-- Live 5x5 SPIKE Prime Hub LED Matrix -->"]
    for row in range(5):
        for col in range(5):
            # Row 0..4 maps along X (-X to +X), Col 0..4 maps along Y (+Y to -Y)
            lx = cx + (row - 2) * pitch_x
            ly = cy + (2 - col) * pitch_y
            lines.append(
                f'      <geom name="hub_led_{row}_{col}" type="box" '
                f'pos="{lx:.4f} {ly:.4f} {led_z:.4f}" size="0.0024 0.0024 0.0005" '
                f'rgba="0.78 0.79 0.82 0.16" contype="0" conaffinity="0" mass="0"/>'
            )
    return "\n".join(lines)


# Official LDraw wheel axle offset baked into the canonical `adb_wheel` mesh.
ADB_WHEEL_AXLE_Y_M = 0.0724
# Official 28T gear centers on motor ports C (+X) and D (-X), robot-local meters.
ADB_GEAR_C_CENTER = (0.062, 0.024, 0.05990584)
ADB_GEAR_D_CENTER = (-0.062, -0.024, 0.05950584)


def _ref_mesh_geoms_xml(
    parts: list,
    pos: str = "0 0 0",
    indent: str = "      ",
    name_tag: str = "",
) -> str:
    """Massless group-2 mesh geoms for baked part-by-part reference assemblies."""
    return "\n".join(
        f'{indent}<geom name="{p.mesh_name}{name_tag}" type="mesh" mesh="{p.mesh_name}" '
        f'pos="{pos}" material="{colored_material_name(p)}" '
        f'contype="0" conaffinity="0" mass="0" group="2"/>'
        for p in parts
    )


def _generate_mjcf(
    profile: RobotProfile,
    mat_texture_path: Path,
    spawn_x_m: float,
    spawn_y_m: float,
    spawn_heading_deg: float,
    friction_scale: float = 1.0,
    attachment: AttachmentSpec | None = None,
    missions: list[str] | None = None,
    dock_assignment: dict[str, str] | None = None,
    m04_layout: int = 0,
) -> str:
    """Generates a studio-grade MuJoCo MJCF XML string for the FLL BIOGLOW arena + robot."""
    wt = WALL_THICKNESS_M
    wh = WALL_HEIGHT_M
    tl = TABLE_LENGTH_M
    tw = TABLE_WIDTH_M

    r_w = profile.wheel_radius_m
    w_w = profile.wheel_width_m
    half_track = profile.track_width_m / 2.0
    axle_x = profile.axle_x_offset_m

    ch_hx = profile.chassis_length_m / 2.0
    ch_hy = profile.chassis_width_m / 2.0
    ch_hz = profile.chassis_height_m / 2.0
    ch_z_center = 0.012 + ch_hz
    caster_r = profile.caster_radius_m
    caster_z = caster_r

    wf = tuple(v * friction_scale for v in profile.wheel_friction)
    cf = tuple(v * friction_scale for v in profile.caster_friction)

    yaw_rad = -np.deg2rad(spawn_heading_deg)
    qw = float(np.cos(yaw_rad / 2.0))
    qz = float(np.sin(yaw_rad / 2.0))

    x0, x1 = MAT_X_MIN_M, MAT_X_MAX_M
    y0, y1 = MAT_Y_MIN_M, MAT_Y_MAX_M
    mz = 0.0004

    s_cl = profile.sensors.get("color_left", {}).get("pos_m", [0.072, 0.024, 0.014])
    s_cr = profile.sensors.get("color_right", {}).get("pos_m", [0.072, -0.024, 0.014])
    s_dist = profile.sensors.get("distance", {}).get("pos_m", [0.086, 0.0, 0.044])
    s_force = profile.sensors.get("force", {}).get("pos_m", [0.086, 0.0, 0.032])

    # Baked part-by-part LDraw reconstructions (assets/ldraw_cache/builds/) take
    # precedence over the legacy OBJ approximations when all robot parts exist.
    adb_ref_all = reference_assemblies()
    adb_ref = {k: adb_ref_all.get(k, []) for k in ADB_REFERENCE_KEYS}
    has_adb_ref = all(adb_ref[k] for k in ADB_REFERENCE_KEYS)

    # Swappable 3D attachment vs default built-in arms on Ports C & D
    if attachment is not None:
        att_assets_xml, att_bodies_xml, att_actuators_xml = build_attachment_mjcf(attachment)
    elif has_adb_ref:
        # Stock tool outputs: the official 28T gears on motor ports C (+X) and D (-X)
        # spin about Z; arm_left/right + joint/actuator names are kept for the HAL.
        att_assets_xml = ""
        att_bodies_xml = f"""      <!-- Motor C gear output (+X port) -->
      <body name="arm_left" pos="{ADB_GEAR_C_CENTER[0]:.4f} {ADB_GEAR_C_CENTER[1]:.4f} {ADB_GEAR_C_CENTER[2]:.4f}">
        <joint name="joint_arm_left" type="hinge" axis="0 0 1" damping="0.003" armature="0.0004"/>
        <inertial pos="0 0 0" mass="0.045" diaginertia="0.00002 0.00008 0.00008"/>
{_ref_mesh_geoms_xml(adb_ref["adb_gear_c"], indent="        ")}
      </body>

      <!-- Motor D gear output (-X port) -->
      <body name="arm_right" pos="{ADB_GEAR_D_CENTER[0]:.4f} {ADB_GEAR_D_CENTER[1]:.4f} {ADB_GEAR_D_CENTER[2]:.4f}">
        <joint name="joint_arm_right" type="hinge" axis="0 0 1" damping="0.003" armature="0.0004"/>
        <inertial pos="0 0 0" mass="0.045" diaginertia="0.00002 0.00008 0.00008"/>
{_ref_mesh_geoms_xml(adb_ref["adb_gear_d"], indent="        ")}
      </body>"""
        att_actuators_xml = """    <motor name="act_arm_left"    joint="joint_arm_left"    gear="1" ctrllimited="true" ctrlrange="-0.22 0.22"/>
    <motor name="act_arm_right"   joint="joint_arm_right"   gear="1" ctrllimited="true" ctrlrange="-0.22 0.22"/>"""
    else:
        att_assets_xml = ""
        att_bodies_xml = f"""      <!-- Front-Left Motorized Attachment Arm (Default Port C) -->
      <body name="arm_left" pos="{ch_hx + 0.006:.4f} 0.038 {ch_z_center:.4f}">
        <joint name="joint_arm_left" type="hinge" axis="0 1 0" damping="0.003" armature="0.0004"/>
        <inertial pos="0.045 0 0" mass="0.045" diaginertia="0.00002 0.00008 0.00008"/>
        <geom name="geom_arm_left" type="box" pos="0.048 0 0" size="0.052 0.007 0.007"
              material="spike_magenta" friction="0.6 0.005 0.0005"/>
      </body>

      <!-- Front-Right Motorized Attachment Arm (Default Port D) -->
      <body name="arm_right" pos="{ch_hx + 0.006:.4f} -0.038 {ch_z_center:.4f}">
        <joint name="joint_arm_right" type="hinge" axis="0 1 0" damping="0.003" armature="0.0004"/>
        <inertial pos="0.045 0 0" mass="0.045" diaginertia="0.00002 0.00008 0.00008"/>
        <geom name="geom_arm_right" type="box" pos="0.048 0 0" size="0.052 0.007 0.007"
              material="spike_yellow" friction="0.6 0.005 0.0005"/>
      </body>"""
        att_actuators_xml = """    <motor name="act_arm_left"    joint="joint_arm_left"    gear="1" ctrllimited="true" ctrlrange="-0.22 0.22"/>
    <motor name="act_arm_right"   joint="joint_arm_right"   gear="1" ctrllimited="true" ctrlrange="-0.22 0.22"/>"""

    # Brick-accurate official LDraw SPIKE Prime 45681 ADB visuals + glossy ABS materials
    adb_vis = {} if has_adb_ref else ensure_adb_45681_visuals()
    has_adb_vis = bool(adb_vis.get("chassis")) and bool(adb_vis.get("wheel"))

    extra_assets: list[str] = []
    if has_adb_ref:
        for key in ADB_REFERENCE_KEYS:
            extra_assets.append(format_colored_asset_xml(adb_ref[key], include_materials=True))
    elif has_adb_vis:
        extra_assets.append(format_colored_asset_xml(adb_vis["chassis"], include_materials=True))
        extra_assets.append(format_colored_asset_xml(adb_vis["wheel"], include_materials=True))

    # Brick-accurate BIOGLOW mission bundle (meshes, glossy materials, worldbody, <equality>, <tendon>)
    missions_xml = ""
    equality_section = ""
    tendon_section = ""
    if missions:
        bundle = build_missions_bundle(
            missions,
            dock_assignment=dock_assignment,
            m04_layout=m04_layout,
            use_lego_visuals=True,
        )
        if bundle.assets_xml:
            extra_assets.append(bundle.assets_xml)
        if bundle.materials_xml:
            extra_assets.append(bundle.materials_xml)
        missions_xml = bundle.worldbody_xml
        if bundle.equality_xml.strip():
            equality_section = f"\n  <equality>\n{bundle.equality_xml}\n  </equality>"
        if bundle.tendon_xml.strip():
            tendon_section = f"\n  <tendon>\n{bundle.tendon_xml}\n  </tendon>"

    ldraw_assets_xml = "\n".join(extra_assets)

    if has_adb_ref:
        fixed_gears_xml = ""
        if attachment is not None:
            # The custom tool replaces the arm bodies; the stock C/D gears stay
            # fixed on the chassis at the same centers (no extra actuators).
            fixed_gears_xml = (
                "\n" + _ref_mesh_geoms_xml(adb_ref["adb_gear_c"], pos=f"{ADB_GEAR_C_CENTER[0]:.4f} {ADB_GEAR_C_CENTER[1]:.4f} {ADB_GEAR_C_CENTER[2]:.4f}", indent="      ")
                + "\n" + _ref_mesh_geoms_xml(adb_ref["adb_gear_d"], pos=f"{ADB_GEAR_D_CENTER[0]:.4f} {ADB_GEAR_D_CENTER[1]:.4f} {ADB_GEAR_D_CENTER[2]:.4f}", indent="      ")
            )
        chassis_vis_xml = (
            f'      <!-- Calibrated invisible collision hull + part-by-part LDraw SPIKE Prime 45681 ADB -->\n'
            f'      <geom name="chassis_lower" type="box"\n'
            f'            pos="0 0 {ch_z_center - 0.016:.4f}"\n'
            f'            size="{ch_hx:.4f} {ch_hy:.4f} {ch_hz * 0.55:.4f}"\n'
            f'            rgba="0.44 0.14 0.42 0.0" mass="0" friction="0.4 0.005 0.0005"/>\n'
            f'      <geom name="chassis_fender_l" type="box"\n'
            f'            pos="0.0180 0.0860 0.0460" size="0.0520 0.0060 0.0340"\n'
            f'            rgba="0.1 0.1 0.1 0.0" mass="0" friction="0.18 0.002 0.0002"/>\n'
            f'      <geom name="chassis_fender_r" type="box"\n'
            f'            pos="0.0180 -0.0860 0.0460" size="0.0520 0.0060 0.0340"\n'
            f'            rgba="0.1 0.1 0.1 0.0" mass="0" friction="0.18 0.002 0.0002"/>\n'
            f'      <geom name="chassis_upper_hub" type="box"\n'
            f'            pos="-0.0080 0.0000 0.0720" size="0.0800 0.0440 0.0230"\n'
            f'            rgba="0.9 0.9 0.9 0.0" mass="0" friction="0.25 0.003 0.0003"/>\n'
            f'      <geom name="chassis_sensor_guard" type="box"\n'
            f'            pos="0.0720 0.0000 0.0240" size="0.0180 0.0460 0.0120"\n'
            f'            rgba="0.9 0.9 0.9 0.0" mass="0" friction="0.30 0.003 0.0003"/>\n'
            + _ref_mesh_geoms_xml(adb_ref["adb_chassis"], indent="      ")
            + "\n" + _ref_mesh_geoms_xml(adb_ref["adb_frame_c"], indent="      ")
            + "\n" + _ref_mesh_geoms_xml(adb_ref["adb_frame_d"], indent="      ")
            + fixed_gears_xml
        )
        wheel_l_vis_xml = (
            f'        <geom name="geom_wheel_left_tire" type="cylinder" size="{r_w:.4f} {w_w/2:.4f}"\n'
            f'              euler="1.5707963 0 0" rgba="0.05 0.66 0.84 0.0"\n'
            f'              friction="{wf[0]:.4f} {wf[1]:.5f} {wf[2]:.5f}" condim="4"/>\n'
            + _ref_mesh_geoms_xml(
                adb_ref["adb_wheel"],
                pos=f"0 {ADB_WHEEL_AXLE_Y_M - half_track:.4f} 0",
                indent="        ",
                name_tag="_l",
            )
        )
        wheel_r_vis_xml = (
            f'        <geom name="geom_wheel_right_tire" type="cylinder" size="{r_w:.4f} {w_w/2:.4f}"\n'
            f'              euler="1.5707963 0 0" rgba="0.05 0.66 0.84 0.0"\n'
            f'              friction="{wf[0]:.4f} {wf[1]:.5f} {wf[2]:.5f}" condim="4"/>\n'
            + _ref_mesh_geoms_xml(
                adb_ref["adb_wheel"],
                pos=f"0 {half_track - ADB_WHEEL_AXLE_Y_M:.4f} 0",
                indent="        ",
                name_tag="_r",
            )
        )
        # Reference hub: white top at z=0.09630584, LED row 0 at x=-0.022 m (official .ldr).
        led_matrix_xml = _build_hub_led_matrix_xml(0.09630584, (-0.006, 0.0))
    elif has_adb_vis:
        chassis_vis_xml = (
            f'      <!-- Calibrated invisible collision hull + stud-accurate LDraw SPIKE Prime 45681 ADB -->\n'
            f'      <geom name="chassis_lower" type="box"\n'
            f'            pos="0 0 {ch_z_center - 0.016:.4f}"\n'
            f'            size="{ch_hx:.4f} {ch_hy:.4f} {ch_hz * 0.55:.4f}"\n'
            f'            rgba="0.44 0.14 0.42 0.0" mass="0" friction="0.4 0.005 0.0005"/>\n'
            f'      <geom name="chassis_fender_l" type="box"\n'
            f'            pos="0.0180 0.0860 0.0460" size="0.0520 0.0060 0.0340"\n'
            f'            rgba="0.1 0.1 0.1 0.0" mass="0" friction="0.18 0.002 0.0002"/>\n'
            f'      <geom name="chassis_fender_r" type="box"\n'
            f'            pos="0.0180 -0.0860 0.0460" size="0.0520 0.0060 0.0340"\n'
            f'            rgba="0.1 0.1 0.1 0.0" mass="0" friction="0.18 0.002 0.0002"/>\n'
            f'      <geom name="chassis_upper_hub" type="box"\n'
            f'            pos="-0.0080 0.0000 0.0720" size="0.0800 0.0440 0.0230"\n'
            f'            rgba="0.9 0.9 0.9 0.0" mass="0" friction="0.25 0.003 0.0003"/>\n'
            f'      <geom name="chassis_sensor_guard" type="box"\n'
            f'            pos="0.0720 0.0000 0.0240" size="0.0180 0.0460 0.0120"\n'
            f'            rgba="0.9 0.9 0.9 0.0" mass="0" friction="0.30 0.003 0.0003"/>\n'
            + format_colored_geom_xml(adb_vis["chassis"], prefix="adb_chassis", pos="0 0 0", use_material=True)
        )
        wheel_l_vis_xml = (
            f'        <geom name="geom_wheel_left_tire" type="cylinder" size="{r_w:.4f} {w_w/2:.4f}"\n'
            f'              euler="1.5707963 0 0" rgba="0.05 0.66 0.84 0.0"\n'
            f'              friction="{wf[0]:.4f} {wf[1]:.5f} {wf[2]:.5f}" condim="4"/>\n'
            + format_colored_geom_xml(adb_vis["wheel"], prefix="wheel_l", pos="0 0 0", indent="        ", use_material=True)
        )
        wheel_r_vis_xml = (
            f'        <geom name="geom_wheel_right_tire" type="cylinder" size="{r_w:.4f} {w_w/2:.4f}"\n'
            f'              euler="1.5707963 0 0" rgba="0.05 0.66 0.84 0.0"\n'
            f'              friction="{wf[0]:.4f} {wf[1]:.5f} {wf[2]:.5f}" condim="4"/>\n'
            + format_colored_geom_xml(adb_vis["wheel"], prefix="wheel_r", pos="0 0 0", indent="        ", use_material=True)
        )
        led_matrix_xml = _build_hub_led_matrix_xml(ADB_HUB_TOP_Z_M, ADB_HUB_CENTER_XY)
    else:
        chassis_vis_xml = f"""      <geom name="chassis_lower" type="box"
            pos="0 0 {ch_z_center - 0.016:.4f}"
            size="{ch_hx:.4f} {ch_hy:.4f} {ch_hz * 0.55:.4f}"
            material="spike_purple" mass="0" friction="0.4 0.005 0.0005"/>
      <geom name="spike_hub_yellow" type="box"
            pos="-0.008 0 {ch_z_center + 0.012:.4f}"
            size="0.044 0.028 0.012"
            material="spike_yellow" mass="0" contype="0" conaffinity="0"/>
      <geom name="spike_hub_top" type="box"
            pos="-0.008 0 {ch_z_center + 0.028:.4f}"
            size="0.044 0.028 0.008"
            material="spike_white" mass="0" contype="0" conaffinity="0"/>"""
        wheel_l_vis_xml = f"""        <geom name="geom_wheel_left_tire" type="cylinder" size="{r_w:.4f} {w_w/2:.4f}"
              euler="1.5707963 0 0" material="tire_rubber"
              friction="{wf[0]:.4f} {wf[1]:.5f} {wf[2]:.5f}" condim="4"/>
        <geom name="geom_wheel_left_hub" type="cylinder" size="{r_w * 0.76:.4f} {w_w/2 + 0.001:.4f}"
              euler="1.5707963 0 0" material="spike_darkgray" contype="0" conaffinity="0"/>"""
        wheel_r_vis_xml = f"""        <geom name="geom_wheel_right_tire" type="cylinder" size="{r_w:.4f} {w_w/2:.4f}"
              euler="1.5707963 0 0" material="tire_rubber"
              friction="{wf[0]:.4f} {wf[1]:.5f} {wf[2]:.5f}" condim="4"/>
        <geom name="geom_wheel_right_hub" type="cylinder" size="{r_w * 0.76:.4f} {w_w/2 + 0.001:.4f}"
              euler="1.5707963 0 0" material="spike_darkgray" contype="0" conaffinity="0"/>"""
        led_matrix_xml = _build_hub_led_matrix_xml(ch_z_center + 0.036, (-0.008, 0.0))

    # The reconstructed ADB has no protruding support caster; keep the collision
    # sphere but make it invisible so no invented pillar shows.
    caster_shade = 'rgba="0.72 0.75 0.78 0.0"' if has_adb_ref else 'material="steel_caster"'

    xml = f"""<mujoco model="fll_bioglow_arena">
  <compiler angle="radian" coordinate="local" inertiafromgeom="auto"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="50" cone="elliptic"/>

  <visual>
    <global offwidth="1600" offheight="900"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.35 0.36 0.39" diffuse="0.34 0.34 0.33" specular="0.15 0.15 0.15"/>
    <rgba haze="0.16 0.19 0.24 1"/>
    <map znear="0.01" zfar="25" shadowclip="4.0"/>
  </visual>

  <asset>
    <!-- Studio Tournament Venue Skybox & Hall Floor -->
    <texture name="studio_skybox" type="skybox" builtin="gradient"
             rgb1="0.78 0.84 0.91" rgb2="0.16 0.20 0.26" width="512" height="512"/>
    <texture name="hall_floor_tex" type="2d" builtin="checker"
             rgb1="0.23 0.25 0.29" rgb2="0.27 0.29 0.33" width="256" height="256"/>
    <material name="hall_floor_mat" texture="hall_floor_tex" texrepeat="14 14"
              specular="0.12" shininess="0.20" reflectance="0.04"/>

    <!-- Official BIOGLOW Satin Vinyl Mat -->
    <texture name="bioglow_mat_tex" type="2d" file="{mat_texture_path.as_posix()}"/>
    <material name="bioglow_mat_material" texture="bioglow_mat_tex" specular="0.14" shininess="0.28" reflectance="0.02"/>

    <!-- Painted FLL Plywood Table & Natural Wood Underframe -->
    <material name="table_black" rgba="0.09 0.09 0.10 1" specular="0.14" shininess="0.22"/>
    <material name="wall_black" rgba="0.11 0.11 0.13 1" specular="0.16" shininess="0.24"/>
    <material name="table_wood" rgba="0.62 0.46 0.30 1" specular="0.10" shininess="0.15"/>

    <!-- Glossy LEGO ABS Fallback Materials -->
    <material name="spike_yellow" rgba="0.96 0.80 0.08 1" specular="0.55" shininess="0.65" reflectance="0.04"/>
    <material name="spike_white" rgba="0.94 0.95 0.96 1" specular="0.55" shininess="0.65" reflectance="0.04"/>
    <material name="spike_azure" rgba="0.00 0.68 0.86 1" specular="0.55" shininess="0.65" reflectance="0.04"/>
    <material name="spike_magenta" rgba="0.86 0.18 0.50 1" specular="0.55" shininess="0.65" reflectance="0.04"/>
    <material name="spike_purple" rgba="0.40 0.14 0.44 1" specular="0.55" shininess="0.65" reflectance="0.04"/>
    <material name="spike_red" rgba="0.86 0.16 0.14 1" specular="0.55" shininess="0.65" reflectance="0.04"/>
    <material name="spike_darkgray" rgba="0.24 0.25 0.28 1" specular="0.45" shininess="0.55"/>
    <material name="tire_rubber" rgba="0.05 0.66 0.84 1" specular="0.04" shininess="0.08"/>
    <material name="steel_caster" rgba="0.76 0.79 0.82 1" specular="0.75" shininess="0.80" reflectance="0.12"/>

    <mesh name="bioglow_mat_quad"
          inertia="shell"
          vertex="{x0} {y0} {mz}  {x1} {y0} {mz}  {x1} {y1} {mz}  {x0} {y1} {mz}"
          texcoord="0 1  1 1  1 0  0 0"
          face="0 1 2  0 2 3"/>
{att_assets_xml}
{ldraw_assets_xml}
  </asset>

  <worldbody>
    <!-- Studio 3-Point Tournament Hall Lighting with 4K Shadows -->
    <light name="key_overhead" pos="0.85 0.20 2.60" dir="0.14 0.16 -1.0"
           diffuse="0.54 0.52 0.49" specular="0.32 0.32 0.30" castshadow="true"/>
    <light name="fill_right" pos="2.10 1.25 2.10" dir="-0.35 -0.25 -1.0"
           diffuse="0.20 0.22 0.26" specular="0.14 0.16 0.18" castshadow="false"/>
    <light name="rim_north" pos="1.18 2.20 1.50" dir="0.0 -0.75 -0.65"
           diffuse="0.16 0.17 0.19" specular="0.12 0.12 0.14" castshadow="false"/>

    <!-- Tournament Hall Floor & Wooden FLL Table Legs (visual only) -->
    <geom name="hall_floor" type="plane" pos="1.181 0.5715 -0.76" size="8 8 0.1"
          material="hall_floor_mat" contype="0" conaffinity="0"/>
    <geom name="table_apron" type="box" pos="{tl/2:.4f} {tw/2:.4f} -0.055"
          size="{tl/2 - 0.04:.4f} {tw/2 - 0.04:.4f} 0.025" material="table_wood" contype="0" conaffinity="0"/>
    <geom name="table_leg_sw" type="box" pos="0.10 0.10 -0.40" size="0.032 0.032 0.36" material="table_wood" contype="0" conaffinity="0"/>
    <geom name="table_leg_se" type="box" pos="{tl - 0.10:.4f} 0.10 -0.40" size="0.032 0.032 0.36" material="table_wood" contype="0" conaffinity="0"/>
    <geom name="table_leg_nw" type="box" pos="0.10 {tw - 0.10:.4f} -0.40" size="0.032 0.032 0.36" material="table_wood" contype="0" conaffinity="0"/>
    <geom name="table_leg_ne" type="box" pos="{tl - 0.10:.4f} {tw - 0.10:.4f} -0.40" size="0.032 0.032 0.36" material="table_wood" contype="0" conaffinity="0"/>

    <!-- Official FLL Tabletop (matte black plywood + flat collision plane at z=0) -->
    <geom name="table_surface" type="box"
          pos="{tl/2:.4f} {tw/2:.4f} -0.015"
          size="{tl/2 + wt:.4f} {tw/2 + wt:.4f} 0.015"
          material="table_black" friction="1.0 0.005 0.0005" condim="4"/>

    <!-- BIOGLOW Mat Visual Quad (centered between left/right walls) -->
    <geom name="bioglow_mat_visual" type="mesh" mesh="bioglow_mat_quad"
          material="bioglow_mat_material" contype="0" conaffinity="0"/>

    <!-- Official Border Walls (64 mm high, 38 mm thick) -->
    <geom name="wall_south" type="box"
          pos="{tl/2:.4f} {-wt/2:.4f} {wh/2:.4f}"
          size="{tl/2 + wt:.4f} {wt/2:.4f} {wh/2:.4f}"
          material="wall_black" friction="0.5 0.005 0.0005"/>
    <geom name="wall_north" type="box"
          pos="{tl/2:.4f} {tw + wt/2:.4f} {wh/2:.4f}"
          size="{tl/2 + wt:.4f} {wt/2:.4f} {wh/2:.4f}"
          material="wall_black" friction="0.5 0.005 0.0005"/>
    <geom name="wall_west" type="box"
          pos="{-wt/2:.4f} {tw/2:.4f} {wh/2:.4f}"
          size="{wt/2:.4f} {tw/2:.4f} {wh/2:.4f}"
          material="wall_black" friction="0.5 0.005 0.0005"/>
    <geom name="wall_east" type="box"
          pos="{tl + wt/2:.4f} {tw/2:.4f} {wh/2:.4f}"
          size="{wt/2:.4f} {tw/2:.4f} {wh/2:.4f}"
          material="wall_black" friction="0.5 0.005 0.0005"/>

    <!-- Official SPIKE Prime Expansion Set (45681) Advanced Driving Base -->
    <body name="robot" pos="{spawn_x_m:.4f} {spawn_y_m:.4f} 0.0005" quat="{qw:.6f} 0 0 {qz:.6f}">
      <freejoint name="robot_root"/>
      <inertial pos="{profile.com_offset_m[0]:.4f} {profile.com_offset_m[1]:.4f} {profile.com_offset_m[2]:.4f}"
                mass="{profile.chassis_mass_kg:.4f}" diaginertia="0.0028 0.0034 0.0046"/>

{chassis_vis_xml}
{led_matrix_xml}

      <!-- Low-friction support caster + anti-tip skid on opposite end -->
      <geom name="primary_caster" type="sphere"
            pos="{profile.caster_x_offset_m:.4f} 0 {caster_z:.4f}"
            size="{caster_r:.4f}"
            {caster_shade} mass="0"
            friction="{cf[0]:.4f} {cf[1]:.5f} {cf[2]:.5f}" condim="3"/>
      <geom name="antitip_skid" type="sphere"
            pos="{-profile.caster_x_offset_m:.4f} 0 {caster_z + 0.004:.4f}"
            size="{caster_r:.4f}"
            rgba="0.72 0.75 0.78 0.0" mass="0"
            friction="{cf[0]:.4f} {cf[1]:.5f} {cf[2]:.5f}" condim="3"/>

      <!-- Sensor Sites (group=4: hidden in studio renders, toggleable via Shift+4 in MuJoCo viewer) -->
      <site name="imu_site" group="4" pos="0 0 {ch_z_center:.4f}" size="0.006" rgba="1 0.8 0 0.8"/>
      <site name="color_left_site" group="4" pos="{s_cl[0]:.4f} {s_cl[1]:.4f} {s_cl[2]:.4f}" size="0.005" rgba="0 1 0 0.9"/>
      <site name="color_right_site" group="4" pos="{s_cr[0]:.4f} {s_cr[1]:.4f} {s_cr[2]:.4f}" size="0.005" rgba="0 1 0 0.9"/>
      <site name="distance_site" group="4" pos="{s_dist[0]:.4f} {s_dist[1]:.4f} {s_dist[2]:.4f}" size="0.005" rgba="0 0.7 1 0.9"/>
      <site name="force_site" group="4" pos="{s_force[0]:.4f} {s_force[1]:.4f} {s_force[2]:.4f}" size="0.005" rgba="1 0.2 0.2 0.9"/>

      <!-- Left Drive Wheel (Default Port E, +Y axis => +angular velocity moves robot +X forward) -->
      <body name="wheel_left" pos="{axle_x:.4f} {half_track:.4f} {r_w:.4f}">
        <joint name="joint_drive_left" type="hinge" axis="0 1 0" damping="0.002" armature="0.0006"/>
        <inertial pos="0 0 0" mass="{profile.wheel_mass_kg:.4f}" diaginertia="0.00004 0.000065 0.00004"/>
{wheel_l_vis_xml}
      </body>

      <!-- Right Drive Wheel (Default Port A, +Y axis => +angular velocity moves robot +X forward) -->
      <body name="wheel_right" pos="{axle_x:.4f} {-half_track:.4f} {r_w:.4f}">
        <joint name="joint_drive_right" type="hinge" axis="0 1 0" damping="0.002" armature="0.0006"/>
        <inertial pos="0 0 0" mass="{profile.wheel_mass_kg:.4f}" diaginertia="0.00004 0.000065 0.00004"/>
{wheel_r_vis_xml}
      </body>

{att_bodies_xml}
    </body>
{missions_xml}
  </worldbody>{equality_section}{tendon_section}

  <actuator>
    <!-- Torque-controlled motors driven by SPIKE HAL closed-loop PID + DC torque-speed curve -->
    <motor name="act_drive_left"  joint="joint_drive_left"  gear="1" ctrllimited="true" ctrlrange="-0.38 0.38"/>
    <motor name="act_drive_right" joint="joint_drive_right" gear="1" ctrllimited="true" ctrlrange="-0.38 0.38"/>
{att_actuators_xml}
  </actuator>

  <sensor>
    <framequat name="robot_quat" objtype="body" objname="robot"/>
    <gyro name="robot_gyro" site="imu_site"/>
  </sensor>
</mujoco>
"""
    return xml


@dataclass
class FLLScene:
    model: mujoco.MjModel
    data: mujoco.MjData
    profile: RobotProfile
    mat_sampler: MatSampler
    mjcf_xml: str
    m04_layout: int = 0
    m04_katydid_left_habitat: bool = False
    attachment_name: str = "default"
    missions: list[str] = field(default_factory=list)
    dock_assignment: dict[str, str] = field(default_factory=dict)
    friction_scale: float = 1.0
    trajectory: list[tuple[float, float, float, float]] = field(default_factory=list)
    _led_geom_ids: list[int] = field(default_factory=list, repr=False)
    _m04_katydid_bid: int = field(default=-1, init=False, repr=False)

    def __post_init__(self) -> None:
        self._led_geom_ids = []
        for row in range(5):
            for col in range(5):
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"hub_led_{row}_{col}")
                self._led_geom_ids.append(gid)
        self._m04_katydid_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "m04_katydid")
        for s_jname in (
            "m02_seed_1_fj",
            "m02_seed_2_fj",
            "m02_seed_3_fj",
            "m09_seed_fj",
            "m11_seed_fj",
            "m12_seed_fj",
        ):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, s_jname)
            if jid >= 0:
                dadr = int(self.model.jnt_dofadr[jid])
                self.model.dof_damping[dadr : dadr + 3] = 0.08
                self.model.dof_damping[dadr + 3 : dadr + 6] = 0.0003

    def update_match_flags(self) -> None:
        """Tracks sticky rulebook flags (e.g., M04 Update 01 katydid leaving leaf habitat)."""
        if self._m04_katydid_bid < 0 or self.m04_katydid_left_habitat:
            return
        from fll_sim.missions.bioglow import is_m04_katydid_outside_habitat

        if is_m04_katydid_outside_habitat(self):
            self.m04_katydid_left_habitat = True

    @property
    def sim_time(self) -> float:
        return float(self.data.time)

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    def update_hub_leds(self, matrix_str: str) -> None:
        """Updates the 25 glowing 5x5 LED pixels atop the 3D SPIKE Prime Hub."""
        cleaned = "".join(ch for ch in str(matrix_str) if ch.isdigit())
        if len(cleaned) < 25:
            cleaned = cleaned.ljust(25, "0")
        for idx, gid in enumerate(self._led_geom_ids):
            if gid < 0:
                continue
            level = int(cleaned[idx]) / 9.0
            if level > 0.05:
                # Warm bright yellow-white SPIKE Prime LED glow
                self.model.geom_rgba[gid] = [
                    0.95 + 0.05 * level,
                    0.78 + 0.20 * level,
                    0.20 + 0.55 * level,
                    1.0,
                ]
            else:
                self.model.geom_rgba[gid] = [0.78, 0.79, 0.82, 0.16]

    def reset(
        self,
        x_m: float | None = None,
        y_m: float | None = None,
        heading_deg: float | None = None,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        sx = self.profile.spawn_x_m if x_m is None else x_m
        sy = self.profile.spawn_y_m if y_m is None else y_m
        sh = self.profile.spawn_heading_deg if heading_deg is None else heading_deg

        yaw_rad = -np.deg2rad(sh)
        qpos_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "robot_root")]
        self.data.qpos[qpos_adr : qpos_adr + 3] = [sx, sy, 0.0005]
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = [np.cos(yaw_rad / 2.0), 0.0, 0.0, np.sin(yaw_rad / 2.0)]
        mujoco.mj_forward(self.model, self.data)
        self.m04_katydid_left_habitat = False
        self.trajectory.clear()

    def set_robot_pose(
        self,
        x_m: float,
        y_m: float,
        heading_deg: float,
        *,
        clear_trajectory: bool = False,
    ) -> tuple[float, float, float]:
        """Moves only the robot to (x_m, y_m, heading_deg_cw) while preserving all mission states."""
        cx = float(np.clip(x_m, 0.085, TABLE_LENGTH_M - 0.085))
        cy = float(np.clip(y_m, 0.085, TABLE_WIDTH_M - 0.085))
        yaw_rad = -np.deg2rad(float(heading_deg))

        qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "robot_root")])
        self.data.qpos[qpos_adr : qpos_adr + 3] = [cx, cy, 0.0005]
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = [np.cos(yaw_rad / 2.0), 0.0, 0.0, np.sin(yaw_rad / 2.0)]

        # Zero only the robot subtree generalized velocities (root, wheels, attachments)
        robot_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot")
        robot_bodies: set[int] = {robot_bid} if robot_bid >= 0 else set()
        for bid in range(self.model.nbody):
            if int(self.model.body_parentid[bid]) in robot_bodies:
                robot_bodies.add(bid)
        dof_sizes = {
            int(mujoco.mjtJoint.mjJNT_FREE): 6,
            int(mujoco.mjtJoint.mjJNT_BALL): 3,
            int(mujoco.mjtJoint.mjJNT_SLIDE): 1,
            int(mujoco.mjtJoint.mjJNT_HINGE): 1,
        }
        for jid in range(self.model.njnt):
            if int(self.model.jnt_bodyid[jid]) in robot_bodies:
                dadr = int(self.model.jnt_dofadr[jid])
                nv = dof_sizes.get(int(self.model.jnt_type[jid]), 0)
                if nv > 0:
                    self.data.qvel[dadr : dadr + nv] = 0.0
        if self.model.nu > 0:
            self.data.ctrl[:] = 0.0

        mujoco.mj_forward(self.model, self.data)
        if clear_trajectory:
            self.trajectory.clear()
        return self.robot_pose()

    def robot_pose(self) -> tuple[float, float, float]:
        """Returns (x_m, y_m, heading_deg_cw) in world frame."""
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot")
        pos = self.data.xpos[body_id]
        qw, qx, qy, qz = self.data.xquat[body_id]
        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw_ccw = np.arctan2(siny_cosp, cosy_cosp)
        heading_cw_deg = float(np.rad2deg(-yaw_ccw))
        return (float(pos[0]), float(pos[1]), heading_cw_deg)

    def record_pose(self) -> None:
        x, y, h = self.robot_pose()
        self.trajectory.append((self.sim_time, x, y, h))


def build_scene(
    profile: RobotProfile | None = None,
    mat_texture_path: Path = MAT_COLOR_PATH,
    spawn_x_m: float | None = None,
    spawn_y_m: float | None = None,
    spawn_heading_deg: float | None = None,
    friction_scale: float = 1.0,
    attachment: str | Path | AttachmentSpec | None = None,
    missions: str | list[str] | None = None,
    dock_assignment: str | dict[str, str] | None = None,
    m04_layout: int = 0,
) -> FLLScene:
    prof = profile or RobotProfile.load()
    sx = prof.spawn_x_m if spawn_x_m is None else spawn_x_m
    sy = prof.spawn_y_m if spawn_y_m is None else spawn_y_m
    sh = prof.spawn_heading_deg if spawn_heading_deg is None else spawn_heading_deg

    att_spec: AttachmentSpec | None = None
    if isinstance(attachment, AttachmentSpec):
        att_spec = attachment
    elif attachment is not None and str(attachment).lower() not in ("", "default", "none"):
        att_spec = load_attachment_spec(attachment)

    mission_list = resolve_mission_list(missions) if missions is not None else []
    docks = parse_dock_assignment(dock_assignment)

    xml = _generate_mjcf(
        profile=prof,
        mat_texture_path=mat_texture_path,
        spawn_x_m=sx,
        spawn_y_m=sy,
        spawn_heading_deg=sh,
        friction_scale=friction_scale,
        attachment=att_spec,
        missions=mission_list,
        dock_assignment=docks,
        m04_layout=int(m04_layout),
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return FLLScene(
        model=model,
        data=data,
        profile=prof,
        mat_sampler=MatSampler(mat_texture_path),
        mjcf_xml=xml,
        m04_layout=int(m04_layout),
        attachment_name=att_spec.name if att_spec is not None else "default",
        missions=list(mission_list),
        dock_assignment=dict(docks),
        friction_scale=float(friction_scale),
    )
