"""All 15 Official FLL BIOGLOW (2026-27) 3D MuJoCo Mission Models & Scoring Evaluators.

Coordinates and orientations are calibrated directly from the official BIOGLOW Wireframe & Grid
diagram (2000 x 1143 mm mat centered at X = [0.181, 2.181] m on the 2362 x 1143 mm FLL table)
and verified against all 17 pages of the official BIOGLOW Field Setup Reference Guide.

Supports:
- Brick-accurate multi-part LDraw LEGO visual assemblies cached under `assets/ldraw_cache/missions/`
  with glossy ABS materials (`specular="0.52" shininess="0.62"`).
- Real MuJoCo `<equality><joint>` mechanical couplings (M06 rack-and-gear spin, M07 scissor linkage).
- Real MuJoCo `<tendon><spatial>` elastic restoring element (M02 Exploding Seeds trigger).
- Official M04 Lucky Leaves referee randomization (`m04_layout in (0, 1, 2)` for West/Center/East).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from fll_sim.cad.visuals import ColoredMeshPart
    from fll_sim.engine.scene import FLLScene

from fll_sim.cad.reference import reference_assemblies, reference_available
from fll_sim.cad.visuals import colored_material_properties, format_colored_geom_xml
from fll_sim.missions.lego_parts import (
    MISSIONS_LDRAW_CACHE_DIR,
    ensure_bioglow_mission_assemblies,
)

# Mat origin on the 2362 x 1143 mm FLL table (2000 mm mat centered left-to-right)
_MAT_X0 = 0.181

ALL_MISSIONS: tuple[str, ...] = (
    "M01", "M02", "M03", "M04", "M05",
    "M06", "M07", "M08", "M09", "M10",
    "M11", "M12", "M13", "M14", "M15",
)

# Interchangeable Model Dock world poses (mat_x, mat_y, yaw_rad) from wireframe pixel measurements
DOCK_POSES: dict[str, tuple[float, float, float]] = {
    "mine": (1.884, 1.035, np.deg2rad(-135.0)),   # NE corner dock (open toward SW field)
    "farm": (1.006, 0.645, np.deg2rad(0.0)),      # Center farm dock
    "city": (1.278, 0.094, np.deg2rad(-90.0)),    # South-East city dock (open toward North field)
}

DEFAULT_DOCK_ASSIGNMENT: dict[str, str] = {
    "M13": "mine",
    "M14": "farm",
    "M15": "city",
}

# M04 Lucky Leaves referee randomization slot offsets (relative to nest center at mat 0.128, 1.014)
# Slot 0 = West, Slot 1 = Center, Slot 2 = East (radiating outward from NW corner per Prepack p. 4)
M04_SLOT_OFFSETS: tuple[tuple[float, float], ...] = (
    (-0.048, -0.010),  # 0: West slot
    (-0.004,  0.032),  # 1: Center slot
    ( 0.046,  0.048),  # 2: East slot
)
M04_SLOT_YAWS: tuple[float, ...] = (-1.18, -0.785, -0.38)
M04_SLOT_NAMES: tuple[str, ...] = ("west", "center", "east")

# Assembly keys emitted by tools/build_reference_models.py per mission.  The baked
# .msh meshes already contain every body-local offset, so `asm_xml` runs them at the
# identity pose in reference mode (no invented connector details either).
REFERENCE_MISSION_KEYS: dict[str, tuple[str, ...]] = {
    "M01": ("m01_west_anchor", "m01_east_turntable", "m01_drone", "m01_lidar_base", "m01_lidar_map"),
    "M02": ("m02_base", "m02_trigger", "m02_seed_1", "m02_seed_2", "m02_seed_3"),
    "M03": ("m03_base", "m03_rock", "m03_flag_beam"),
    "M04": (
        "m04_nest",
        *(f"m04_leaf_{s}" for s in M04_SLOT_NAMES),
        *(f"m04_katydid_{s}" for s in M04_SLOT_NAMES),
    ),
    "M05": ("m05_base", "m05_root_arm"),
    "M06": ("m06_m07_base_plate", "m06_nest", "m06_gear_wheel", "m06_ant"),
    "M07": ("m06_m07_base_plate", "m07_tower", "m07_mycelium", "m07_scissor_arm"),
    "M08": ("m08_m09_tree", "m08_vine"),
    "M09": ("m08_m09_tree", "m09_platform", "m09_camera", "m09_seed"),
    "M10": ("m10_snail", "m10_spider"),
    "M11": ("m11_base", "m11_cover"),
    "M12": ("m12_tree", "m12_cane", "m12_tie", "m12_post"),
    "M13": ("m13_dock", "m13_trees"),
    "M14": ("m14_station",),
    "M15": ("m15_building", "m15_canopy", "m15_skylight", "m15_compost"),
}


@dataclass
class MissionSceneBundle:
    """Complete MJCF XML fragments for BIOGLOW mission models, assets, materials, and mechanisms.

    Each field contains inner XML elements intended for its corresponding MJCF section:
    - `assets_xml`: `<mesh .../>` declarations for `<asset>`
    - `materials_xml`: glossy ABS `<material .../>` declarations for `<asset>`
    - `worldbody_xml`: mission `<body>` trees for `<worldbody>`
    - `equality_xml`: `<joint .../>` mechanical gear/linkage couplings for `<equality>`
    - `tendon_xml`: `<spatial ...>...</spatial>` elastic restoring tendons for `<tendon>`
    """

    assets_xml: str = ""
    materials_xml: str = ""
    worldbody_xml: str = ""
    equality_xml: str = ""
    tendon_xml: str = ""


@dataclass
class MissionScore:
    mission_id: str
    name: str
    points: int
    max_points: int
    details: str


@dataclass
class ScoreReport:
    missions: list[MissionScore] = field(default_factory=list)

    @property
    def total_points(self) -> int:
        return sum(m.points for m in self.missions)

    @property
    def max_points(self) -> int:
        return sum(m.max_points for m in self.missions)

    def format_table(self) -> str:
        lines = ["BIOGLOW Mission Scorecard:"]
        for m in self.missions:
            status = "SCORE" if m.points > 0 else "  -  "
            lines.append(f"  [{status}] {m.mission_id} {m.name:24s}: {m.points:2d}/{m.max_points:2d} pts  ({m.details})")
        lines.append(f"  TOTAL: {self.total_points}/{self.max_points} pts")
        return "\n".join(lines)


def resolve_mission_list(spec: str | list[str] | None) -> list[str]:
    if spec is None:
        return list(ALL_MISSIONS)
    if isinstance(spec, list):
        raw = spec
    else:
        s = spec.strip().lower()
        if s in ("", "none", "off"):
            return []
        if s == "all":
            return list(ALL_MISSIONS)
        raw = [tok.strip().upper() for tok in spec.split(",") if tok.strip()]
    out: list[str] = []
    for item in raw:
        code = item.upper()
        if code.isdigit():
            code = f"M{int(code):02d}"
        if code in ALL_MISSIONS and code not in out:
            out.append(code)
    return out


def parse_dock_assignment(spec: str | dict[str, str] | None) -> dict[str, str]:
    docks = dict(DEFAULT_DOCK_ASSIGNMENT)
    if spec is None:
        return docks
    if isinstance(spec, dict):
        for k, v in spec.items():
            if k.upper() in ("M13", "M14", "M15") and v.lower() in DOCK_POSES:
                docks[k.upper()] = v.lower()
        return docks
    for pair in str(spec).split(","):
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        ku, vl = k.strip().upper(), v.strip().lower()
        if ku in ("M13", "M14", "M15") and vl in DOCK_POSES:
            docks[ku] = vl
    return docks


def _validate_m04_layout(m04_layout: int) -> int:
    val = int(m04_layout)
    if val not in (0, 1, 2):
        raise ValueError(f"m04_layout must be 0 (west), 1 (center), or 2 (east); got {m04_layout!r}")
    return val


def _mat_xy(x_mat_m: float, y_mat_m: float) -> tuple[float, float]:
    return (_MAT_X0 + x_mat_m, y_mat_m)


# ---------------------------------------------------------------------------
# Visual Material & Assembly Formatting Helpers
# ---------------------------------------------------------------------------

class _RenderCtx:
    """Tracks glossy ABS materials and cached LDraw assemblies during MJCF emission."""

    def __init__(
        self,
        assemblies: dict[str, list["ColoredMeshPart"]] | None = None,
        legacy_lv: dict[str, list["ColoredMeshPart"]] | None = None,
        emit_materials: bool = False,
        ref_mode: bool = False,
    ) -> None:
        self.assemblies = assemblies or {}
        self.legacy_lv = legacy_lv or {}
        self.emit_materials = emit_materials
        self.ref_mode = ref_mode
        self._meshes: dict[str, Path] = {}
        self._materials: dict[str, tuple[int, tuple[float, float, float, float]]] = {}

    def has_asm(self, key: str) -> bool:
        return bool(self.assemblies.get(key))

    def has_legacy(self, key: str) -> bool:
        return bool(self.legacy_lv.get(key))

    def register_color_material(
        self,
        name: str,
        rgba: tuple[float, float, float, float],
        color_code: int = 16,
    ) -> str:
        self._materials.setdefault(name, (color_code, rgba))
        return name

    def appearance(self, rgba_str: str, hidden: bool = False, ray_visible: bool = True) -> str:
        """Returns a near-invisible `rgba` when hidden, or glossy ABS `material=` / `rgba=`.

        Hidden collision proxies keep alpha=0.000001 in reference mode so the
        ultrasonic ray still registers them; non-colliding proxies pass
        ``ray_visible=False`` to stay exactly alpha 0.
        """
        parts = [float(v) for v in rgba_str.split()]
        if hidden:
            alpha = "0.000001" if (self.ref_mode and ray_visible) else "0.0"
            return f'rgba="{parts[0]:.2f} {parts[1]:.2f} {parts[2]:.2f} {alpha}"'
        if not self.emit_materials:
            return f'rgba="{rgba_str}"'
        r, g, b = parts[0], parts[1], parts[2]
        a = parts[3] if len(parts) >= 4 else 1.0
        mname = f"lego_abs_p_{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}{int(round(a * 255)):02x}"
        self.register_color_material(mname, (r, g, b, a))
        return f'material="{mname}"'

    def asm_xml(
        self,
        key: str,
        prefix: str,
        pos: str = "0 0 0",
        euler: str | None = None,
        indent: str = "      ",
    ) -> str:
        parts = self.assemblies.get(key)
        if not parts:
            return ""
        if self.ref_mode:
            # Baked .msh meshes already carry every body-local offset; emit them at
            # the identity pose as massless group-2 visuals (excluded from raycasts).
            pos, euler = "0 0 0", None
        eu = f' euler="{euler}"' if euler else ""
        grp = ' group="2"' if self.ref_mode else ""
        lines: list[str] = []
        for p in parts:
            self._meshes.setdefault(p.mesh_name, p.obj_path)
            if self.emit_materials:
                mname = f"lego_abs_c{p.color_code}"
                self.register_color_material(mname, p.rgba, p.color_code)
                lines.append(
                    f'{indent}<geom name="{prefix}_{p.mesh_name}" type="mesh" mesh="{p.mesh_name}" '
                    f'pos="{pos}"{eu}{grp} material="{mname}" contype="0" conaffinity="0" mass="0"/>'
                )
            else:
                r, g, b, a = p.rgba
                lines.append(
                    f'{indent}<geom name="{prefix}_{p.mesh_name}" type="mesh" mesh="{p.mesh_name}" '
                    f'pos="{pos}"{eu}{grp} rgba="{r:.3f} {g:.3f} {b:.3f} {a:.2f}" contype="0" conaffinity="0" mass="0"/>'
                )
        return "\n" + "\n".join(lines)

    def legacy_xml(
        self,
        key: str,
        prefix: str,
        pos: str = "0 0 0",
        euler: str | None = None,
        indent: str = "      ",
    ) -> str:
        parts = self.legacy_lv.get(key)
        if not parts:
            return ""
        return "\n" + format_colored_geom_xml(parts, prefix=prefix, pos=pos, euler=euler, indent=indent)

    def build_assets_xml(self) -> str:
        return "\n".join(
            f'    <mesh name="{mname}" file="{opath.as_posix()}" inertia="shell"/>'
            for mname, opath in sorted(self._meshes.items())
        )

    def build_materials_xml(self) -> str:
        lines: list[str] = []
        for mname, (code, rgba) in sorted(self._materials.items()):
            r, g, b, a = rgba
            props = colored_material_properties(code, rgba)
            refl = f' reflectance="{props["reflectance"]:.2f}"' if props["reflectance"] > 0.0 else ""
            lines.append(
                f'    <material name="{mname}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.2f}" '
                f'specular="{props["specular"]:.2f}" shininess="{props["shininess"]:.2f}"{refl}/>'
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Individual BIOGLOW (2026-27) Mission Model Builders (Exact Wireframe Poses)
# ---------------------------------------------------------------------------

def _mjcf_m01_drone_survey(ctx: _RenderCtx) -> str:
    """Mission 01: Drone Survey (Field Setup p. 3).
    - 55 cm twin-rail drone zip-line along South wall: West red block (0.625, 0.058),
      Drone carriage (0.888, 0.058), East circular crank tower (1.151, 0.058).
    - Separate angled LiDAR map flipper at (1.052, 0.229), yaw = +29 deg.
    """
    xw, yw = _mat_xy(0.625, 0.058)
    xd, yd = _mat_xy(0.888, 0.058)
    xe, ye = _mat_xy(1.151, 0.058)
    xl, yl = _mat_xy(1.052, 0.229)
    mid_x = (xw + xe) / 2.0
    half_span = (xe - xw) / 2.0

    h_w = ctx.has_asm("m01_west_anchor")
    h_e = ctx.has_asm("m01_east_turntable")
    h_d = ctx.has_asm("m01_drone")
    h_lb = ctx.has_asm("m01_lidar_base")
    h_lm = ctx.has_asm("m01_lidar_map")

    v_w = ctx.asm_xml("m01_west_anchor", "m01_wa", pos=f"{-half_span:.4f} 0 0")
    v_e = ctx.asm_xml("m01_east_turntable", "m01_et", pos=f"{half_span:.4f} 0 0")
    v_d = ctx.asm_xml("m01_drone", "m01_dr", pos="0 0 0", indent="        ")
    v_lb = ctx.asm_xml("m01_lidar_base", "m01_lb", pos="0 0 0")
    v_lm = ctx.asm_xml("m01_lidar_map", "m01_lm", pos="0 0 0", indent="        ")

    return f"""
    <!-- Mission 01: Drone Survey (Twin-Rail Track + Drone + Separate LiDAR Map) -->
    <body name="m01_track_base" pos="{mid_x:.4f} {yw:.4f} 0.0">
      <!-- West red anchor block -->
      <geom name="m01_west_anchor" type="box" pos="{-half_span:.4f} 0 0.018" size="0.024 0.020 0.018" {ctx.appearance("0.82 0.14 0.12 1", h_w)}/>{v_w}
      <!-- East circular gray turntable tower + minifig operator -->
      <geom name="m01_east_turntable" type="cylinder" pos="{half_span:.4f} 0 0.018" size="0.036 0.018" {ctx.appearance("0.45 0.47 0.50 1", h_e)}/>
      <geom name="m01_operator" type="cylinder" pos="{half_span + 0.008:.4f} 0 0.048" size="0.010 0.016" {ctx.appearance("0.95 0.80 0.12 1", h_e)}/>{v_e}
      <!-- Twin black guide rails (gently sloped upward from West anchor to East turntable per Prepack p. 1) -->
      <geom name="m01_rail_s" type="box" pos="0 -0.020 0.025" euler="0 -0.0114 0" size="{half_span:.4f} 0.003 0.003" {ctx.appearance("0.12 0.12 0.14 1", ctx.ref_mode, ray_visible=False)} contype="0" conaffinity="0"/>
      <geom name="m01_rail_n" type="box" pos="0  0.020 0.025" euler="0 -0.0114 0" size="{half_span:.4f} 0.003 0.003" {ctx.appearance("0.12 0.12 0.14 1", ctx.ref_mode, ray_visible=False)} contype="0" conaffinity="0"/>
      <!-- Sliding Drone Carriage (slides East along gently sloped +X rail, lifting blue under-brick off mat) -->
      <body name="m01_drone" pos="{xd - mid_x:.4f} 0 0.025">
        <joint name="m01_drone_slide" type="slide" axis="0.9999 0 0.0114" range="-0.18 0.20" damping="0.04" frictionloss="0.06"/>
        <inertial pos="0 0 0.006" mass="0.032" diaginertia="0.00002 0.00002 0.00003"/>
        <geom name="m01_drone_core" type="box" pos="0 0 0.006" size="0.022 0.022 0.008" {ctx.appearance("0.92 0.92 0.94 1", h_d)}/>
        <geom name="m01_rotor_1" type="cylinder" pos=" 0.018  0.018 0.014" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)}/>
        <geom name="m01_rotor_2" type="cylinder" pos="-0.018  0.018 0.014" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)}/>
        <geom name="m01_rotor_3" type="cylinder" pos=" 0.018 -0.018 0.014" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)}/>
        <geom name="m01_rotor_4" type="cylinder" pos="-0.018 -0.018 0.014" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)}/>{v_d}
      </body>
    </body>
    <!-- Mission 01: Separate Angled LiDAR Map Flipper -->
    <body name="m01_lidar_base" pos="{xl:.4f} {yl:.4f} 0.0" euler="0 0 0.50">
      <geom name="m01_lidar_frame" type="box" pos="0 0 0.010" size="0.048 0.036 0.010" {ctx.appearance("0.34 0.36 0.38 1", h_lb)}/>{v_lb}
      <body name="m01_lidar_map" pos="0 0.024 0.023">
        <joint name="m01_lidar_joint" type="hinge" axis="-1 0 0" range="0.0 2.95" damping="0.005" frictionloss="0.008"/>
        <inertial pos="0 -0.024 0.008" mass="0.026" diaginertia="0.000015 0.000015 0.000025"/>
        <geom name="m01_lidar_plate" type="box" pos="0 -0.024 0.006" size="0.036 0.026 0.006" {ctx.appearance("0.52 0.55 0.58 1", h_lm)}/>
        <geom name="m01_lidar_green" type="box" pos="0 -0.024 0.013" size="0.028 0.018 0.002" {ctx.appearance("0.18 0.72 0.32 1", h_lm)}/>
        <geom name="m01_lidar_tab" type="box" pos="-0.034 -0.024 0.018" size="0.008 0.016 0.012" {ctx.appearance("0.86 0.62 0.16 1", h_lm)}/>{v_lm}
      </body>
    </body>
"""


def _mjcf_m02_exploding_seeds(ctx: _RenderCtx) -> str:
    """Mission 02: Exploding Seeds (Field Setup p. 4).
    Exact wireframe: mat_x=0.636, mat_y=0.541 (87x86 mm base, rotated ~45 deg).
    Tall lime-green stalk with 3 brown seed pods perched on upper cradle + elastic restoring tendon.
    """
    x, y = _mat_xy(0.636, 0.541)
    h_b = ctx.has_asm("m02_base")
    h_t = ctx.has_asm("m02_trigger")
    # Reference builds bake each of the 3 seed pods separately; the legacy catalog
    # reuses one "m02_seed" assembly for all three bodies.
    seed_keys = (
        ("m02_seed_1", "m02_seed_2", "m02_seed_3")
        if ctx.ref_mode
        else ("m02_seed", "m02_seed", "m02_seed")
    )
    h_s = any(ctx.has_asm(k) for k in seed_keys)

    v_b = ctx.asm_xml("m02_base", "m02_bs", pos="0 0 0")
    v_t = ctx.asm_xml("m02_trigger", "m02_tr", pos="0 0 0", indent="        ")
    v_s1 = ctx.asm_xml(seed_keys[0], "m02_sd1", pos="0 0 0")
    v_s2 = ctx.asm_xml(seed_keys[1], "m02_sd2", pos="0 0 0")
    v_s3 = ctx.asm_xml(seed_keys[2], "m02_sd3", pos="0 0 0")

    return f"""
    <!-- Mission 02: Exploding Seeds -->
    <body name="m02_stalk_base" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 0.785">
      <geom name="m02_foot" type="box" pos="0 0 0.007" size="0.038 0.034 0.007" {ctx.appearance("0.46 0.48 0.50 1", h_b)}/>
      <!-- Lower lime stalk (ends cleanly below trigger hinge) -->
      <geom name="m02_stem" type="box" pos="0 0 0.032" size="0.010 0.010 0.022" {ctx.appearance("0.56 0.80 0.22 1", h_b)}/>{v_b}
      <!-- Elastic tendon anchor site on base (below hinge for restoring geometry) -->
      <site name="m02_tendon_base_site" pos="0 0 0.018" size="0.002" rgba="0.62 0.86 0.22 0.0"/>
      <!-- Hinged upper stalk trigger (tips cleanly when bumped/swept, launching 3 brown seeds) -->
      <body name="m02_trigger" pos="0 0 0.058">
        <joint name="m02_trigger_joint" type="hinge" axis="0 1 0" range="-0.95 0.95" damping="0.006" frictionloss="0.030"/>
        <inertial pos="0 0 0.044" mass="0.026" diaginertia="0.00002 0.00002 0.00001"/>
        <site name="m02_tendon_arm_site" pos="0 0 -0.018" size="0.002" rgba="0.62 0.86 0.22 0.0"/>
        <geom name="m02_lever_bar" type="box" pos="0 0 0.040" size="0.010 0.044 0.036" {ctx.appearance("0.58 0.82 0.24 1", h_t)}/>
        <!-- Decorative yellow/lime seed hoops (non-colliding visual cues) -->
        <geom name="m02_hoop_l" type="capsule" pos="0  0.042 0.088" size="0.004 0.024" euler="0.6 0 0" {ctx.appearance("0.62 0.86 0.22 1", h_t, ray_visible=False)} contype="0" conaffinity="0"/>
        <geom name="m02_hoop_r" type="capsule" pos="0 -0.042 0.088" size="0.004 0.024" euler="-0.6 0 0" {ctx.appearance("0.62 0.86 0.22 1", h_t, ray_visible=False)} contype="0" conaffinity="0"/>
        <!-- Balanced top seed perch tray with subtle 3 mm side lips so seeds never drift at rest -->
        <geom name="m02_perch_tray" type="box" pos="0 0 0.078" size="0.018 0.048 0.004" {ctx.appearance("0.90 0.78 0.18 1", h_t)}/>
        <geom name="m02_perch_lip_f" type="box" pos=" 0.015 0 0.083" size="0.0025 0.048 0.0025" rgba="0.90 0.78 0.18 0.0"/>
        <geom name="m02_perch_lip_b" type="box" pos="-0.015 0 0.083" size="0.0025 0.048 0.0025" rgba="0.90 0.78 0.18 0.0"/>{v_t}
      </body>
    </body>
    <!-- 3 Loose Physical Brown Seed Pods resting symmetrically on perch (world-aligned along 45 deg tray) -->
    <body name="m02_seed_1" pos="{x - 0.021:.4f} {y + 0.021:.4f} 0.1515">
      <freejoint name="m02_seed_1_fj"/>
      <inertial pos="0 0 0" mass="0.012" diaginertia="0.000002 0.000002 0.000002"/>
      <geom name="m02_seed_1_geom" type="sphere" size="0.011" {ctx.appearance("0.48 0.24 0.12 1", h_s)} friction="0.8 0.01 0.002"/>{v_s1}
    </body>
    <body name="m02_seed_2" pos="{x:.4f} {y:.4f} 0.1515">
      <freejoint name="m02_seed_2_fj"/>
      <inertial pos="0 0 0" mass="0.012" diaginertia="0.000002 0.000002 0.000002"/>
      <geom name="m02_seed_2_geom" type="sphere" size="0.011" {ctx.appearance("0.48 0.24 0.12 1", h_s)} friction="0.8 0.01 0.002"/>{v_s2}
    </body>
    <body name="m02_seed_3" pos="{x + 0.021:.4f} {y - 0.021:.4f} 0.1515">
      <freejoint name="m02_seed_3_fj"/>
      <inertial pos="0 0 0" mass="0.012" diaginertia="0.000002 0.000002 0.000002"/>
      <geom name="m02_seed_3_geom" type="sphere" size="0.011" {ctx.appearance("0.48 0.24 0.12 1", h_s)} friction="0.8 0.01 0.002"/>{v_s3}
    </body>
"""


def _mjcf_m03_flip_the_rock(ctx: _RenderCtx) -> str:
    """Mission 03: Flip the Rock (Field Setup p. 5).
    Exact wireframe: mat_x=0.081, mat_y=0.660 (156x83 mm along West red edge).
    Lime-green base, hinged gray rock with mossy green front, and TWO tall red upright levers/flags.
    """
    x, y = _mat_xy(0.081, 0.660)
    h_b = ctx.has_asm("m03_base")
    h_r = ctx.has_asm("m03_rock")
    h_f = ctx.has_asm("m03_flag_beam") or ctx.has_legacy("beam_11_red")

    v_b = ctx.asm_xml("m03_base", "m03_bs", pos="0 0 0")
    if h_r:
        v_r = ctx.asm_xml("m03_rock", "m03_rk", pos="0 0 0", indent="        ")
    else:
        v_r = ctx.legacy_xml("leaves_green", "m03_leaves", pos="0.044 0.022 0.040", indent="        ")

    if ctx.has_asm("m03_flag_beam"):
        if ctx.ref_mode:
            # The baked mesh already contains both red levers in flag-body coords.
            v_b1 = ctx.asm_xml("m03_flag_beam", "m03_fb", pos="0 0 0", indent="        ")
            v_b2 = ""
        else:
            v_b1 = ctx.asm_xml("m03_flag_beam", "m03_fb1", pos="0 0 0.046", indent="        ")
            v_b2 = ctx.asm_xml("m03_flag_beam", "m03_fb2", pos="-0.072 0.084 0.046", indent="        ")
    else:
        v_b1 = ctx.legacy_xml("beam_11_red", "m03_fb1", pos="0 0 0.046", indent="        ")
        v_b2 = ctx.legacy_xml("beam_11_red", "m03_fb2", pos="-0.072 0.084 0.046", indent="        ")

    return f"""
    <!-- Mission 03: Flip the Rock -->
    <body name="m03_base" pos="{x:.4f} {y:.4f} 0.0">
      <geom name="m03_lime_frame" type="box" pos="0 0 0.010" size="0.072 0.038 0.010" {ctx.appearance("0.58 0.80 0.22 1", h_b)}/>
      <geom name="m03_west_bracket" type="box" pos="-0.064 0 0.032" size="0.010 0.038 0.022" {ctx.appearance("0.22 0.24 0.26 1", h_b)}/>{v_b}
      <!-- Hinged mossy gray rock body -->
      <body name="m03_rock" pos="-0.044 0 0.024">
        <joint name="m03_rock_joint" type="hinge" axis="0 -1 0" range="-0.02 2.25" damping="0.008" frictionloss="0.010"/>
        <inertial pos="0.042 0 0.020" mass="0.075" diaginertia="0.00009 0.00009 0.00012"/>
        <geom name="m03_rock_shell" type="box" pos="0.044 0 0.020" size="0.048 0.030 0.020" {ctx.appearance("0.52 0.54 0.56 1", h_r)}/>
        <geom name="m03_rock_moss" type="box" pos="0.044 0.028 0.018" size="0.040 0.006 0.016" {ctx.appearance("0.18 0.62 0.24 1", h_r)}/>
        <geom name="m03_rock_lip" type="box" pos="0.094 0 0.008" size="0.012 0.028 0.006" {ctx.appearance("0.58 0.80 0.22 1", h_r)}/>{v_r}
      </body>
      <!-- Short Angled Red Research Levers (Prepack p. 3: 5L red beams; drop down when flipped/pushed) -->
      <body name="m03_flag" pos="0.042 -0.042 0.022">
        <joint name="m03_flag_joint" type="hinge" axis="0 1 0" range="-0.05 1.55" damping="0.005" frictionloss="0.006"/>
        <inertial pos="0 0 0.022" mass="0.014" diaginertia="0.000010 0.000010 0.000005"/>
        <geom name="m03_flag_beam_1" type="box" pos="0.005 0 0.022" size="0.008 0.006 0.022" {ctx.appearance("0.86 0.14 0.12 1", h_f)}/>
        <geom name="m03_flag_beam_2" type="box" pos="-0.067 0.084 0.022" size="0.008 0.006 0.022" {ctx.appearance("0.86 0.14 0.12 1", h_f)}/>{v_b1}{v_b2}
      </body>
    </body>
"""


def _mjcf_m04_lucky_leaves(ctx: _RenderCtx, m04_layout: int = 0) -> str:
    """Mission 04: Lucky Leaves (Field Setup p. 6).
    Exact wireframe: mat_x=0.128, mat_y=1.014 (149x151 mm, 45 deg in NW corner).
    3 removable green leaf/katydid blocks with tall tan loop handles (2 leaves + 1 katydid).
    Referee randomization: `m04_layout` places katydid in West (0), Center (1), or East (2) slot.
    """
    layout = _validate_m04_layout(m04_layout)
    x, y = _mat_xy(0.128, 1.014)

    kat_dx, kat_dy = M04_SLOT_OFFSETS[layout]
    kat_yaw = M04_SLOT_YAWS[layout]
    leaf_slots = [idx for idx in (0, 1, 2) if idx != layout]
    l1_dx, l1_dy = M04_SLOT_OFFSETS[leaf_slots[0]]
    l1_yaw = M04_SLOT_YAWS[leaf_slots[0]]
    l2_dx, l2_dy = M04_SLOT_OFFSETS[leaf_slots[1]]
    l2_yaw = M04_SLOT_YAWS[leaf_slots[1]]

    if ctx.ref_mode:
        # Baked meshes are per-slot variants: leaf_west/center/east and
        # katydid_west/center/east, plus the nest itself.
        leaf_key1 = f"m04_leaf_{M04_SLOT_NAMES[leaf_slots[0]]}"
        leaf_key2 = f"m04_leaf_{M04_SLOT_NAMES[leaf_slots[1]]}"
        kat_key = f"m04_katydid_{M04_SLOT_NAMES[layout]}"
    else:
        leaf_key1 = leaf_key2 = "m04_leaf"
        kat_key = "m04_katydid"
    h_lf = ctx.has_asm(leaf_key1) or ctx.has_asm(leaf_key2) or ctx.has_asm("m04_leaf")
    h_kt = ctx.has_asm(kat_key)
    v_nest = ctx.asm_xml("m04_nest", "m04_nest", pos="0 0 0")
    v_l1 = ctx.asm_xml(leaf_key1, "m04_lf1", pos="0 0 0")
    v_l2 = ctx.asm_xml(leaf_key2, "m04_lf2", pos="0 0 0")
    v_kt = ctx.asm_xml(kat_key, "m04_kt", pos="0 0 0")
    slot_label = M04_SLOT_NAMES[layout]

    return f"""
    <!-- Mission 04: Lucky Leaves (layout={layout}:{slot_label}, 2 Removable Leaves + 1 Katydid) -->
    <body name="m04_nest_marker" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 -0.785">
      <geom name="m04_nest_rim" type="box" pos="0 -0.02 0.003" size="0.056 0.042 0.003" rgba="0.18 0.45 0.20 0.0" contype="0" conaffinity="0"/>{v_nest}
    </body>
    <!-- Leaf 1 (slot {leaf_slots[0]}: {M04_SLOT_NAMES[leaf_slots[0]]}) -->
    <body name="m04_leaf_1" pos="{x + l1_dx:.4f} {y + l1_dy:.4f} 0.014" euler="0 0 {l1_yaw:.4f}">
      <freejoint name="m04_leaf_1_fj"/>
      <inertial pos="0 0 0.01" mass="0.028" diaginertia="0.00002 0.00002 0.00002"/>
      <geom name="m04_leaf_1_base" type="box" pos="0 0 0" size="0.024 0.018 0.012" {ctx.appearance("0.14 0.62 0.26 1", h_lf)} friction="0.5 0.005 0.001"/>
      <geom name="m04_leaf_1_loop" type="box" pos="0 0 0.044" size="0.006 0.018 0.032" {ctx.appearance("0.78 0.56 0.28 1", h_lf)}/>{v_l1}
    </body>
    <!-- Katydid (slot {layout}: {slot_label} — bonus requires leaving katydid in starting position) -->
    <body name="m04_katydid" pos="{x + kat_dx:.4f} {y + kat_dy:.4f} 0.014" euler="0 0 {kat_yaw:.4f}">
      <freejoint name="m04_katydid_fj"/>
      <inertial pos="0 0 0.01" mass="0.028" diaginertia="0.00002 0.00002 0.00002"/>
      <geom name="m04_katydid_base" type="box" pos="0 0 0" size="0.024 0.018 0.012" {ctx.appearance("0.22 0.76 0.30 1", h_kt)} friction="0.5 0.005 0.001"/>
      <geom name="m04_katydid_loop" type="box" pos="0 0 0.044" size="0.006 0.018 0.032" {ctx.appearance("0.78 0.56 0.28 1", h_kt)}/>{v_kt}
    </body>
    <!-- Leaf 2 (slot {leaf_slots[1]}: {M04_SLOT_NAMES[leaf_slots[1]]}) -->
    <body name="m04_leaf_2" pos="{x + l2_dx:.4f} {y + l2_dy:.4f} 0.014" euler="0 0 {l2_yaw:.4f}">
      <freejoint name="m04_leaf_2_fj"/>
      <inertial pos="0 0 0.01" mass="0.028" diaginertia="0.00002 0.00002 0.00002"/>
      <geom name="m04_leaf_2_base" type="box" pos="0 0 0" size="0.024 0.018 0.012" {ctx.appearance("0.14 0.62 0.26 1", h_lf)} friction="0.5 0.005 0.001"/>
      <geom name="m04_leaf_2_loop" type="box" pos="0 0 0.044" size="0.006 0.018 0.032" {ctx.appearance("0.78 0.56 0.28 1", h_lf)}/>{v_l2}
    </body>
"""


def _mjcf_m05_reaching_roots(ctx: _RenderCtx) -> str:
    """Mission 05: Reaching Roots (Field Setup p. 7).
    Exact wireframe: mat_x=0.407, mat_y=1.096 (60x104 mm flush against North wall).
    Gray Technic frame + brown hinged root beam + two red push balls facing South.
    """
    x, y = _mat_xy(0.407, 1.096)
    h_b = ctx.has_asm("m05_base")
    h_arm = ctx.has_asm("m05_root_arm")
    h_fr = h_b or ctx.has_legacy("frame_7x5_gray")
    h_bm = h_arm or ctx.has_legacy("beam_9_brown")

    v_b = (
        ctx.asm_xml("m05_base", "m05_bs", pos="0 0 0")
        if h_b
        else ctx.legacy_xml("frame_7x5_gray", "m05_fr", pos="-0.024 0 0.036")
    )
    v_arm = (
        ctx.asm_xml("m05_root_arm", "m05_ra", pos="0 0 0", indent="        ")
        if h_arm
        else ctx.legacy_xml("beam_9_brown", "m05_bm", pos="0 -0.020 0.026", indent="        ")
    )

    return f"""
    <!-- Mission 05: Reaching Roots -->
    <body name="m05_base" pos="{x:.4f} {y:.4f} 0.0">
      <geom name="m05_gray_frame" type="box" pos="-0.024 0 0.036" size="0.012 0.034 0.036" {ctx.appearance("0.54 0.56 0.58 1", h_fr)}/>
      <geom name="m05_brown_base" type="box" pos="0.010 0.002 0.019" size="0.022 0.028 0.019" {ctx.appearance("0.46 0.26 0.14 1", h_b)}/>{v_b}
      <body name="m05_root_arm" pos="0.006 0.004 0.068">
        <joint name="m05_root_joint" type="hinge" axis="1 0 0" range="-0.05 1.55" damping="0.007" frictionloss="0.012"/>
        <inertial pos="0 -0.024 0.024" mass="0.038" diaginertia="0.00003 0.00003 0.00002"/>
        <geom name="m05_brown_arm" type="box" pos="0 -0.020 0.026" size="0.012 0.050 0.010" {ctx.appearance("0.48 0.28 0.14 1", h_bm)}/>
        <!-- Lower & upper red push-ball actuators facing South -->
        <geom name="m05_red_rod" type="capsule" pos="0 -0.058 -0.020" size="0.006 0.018" euler="1.5708 0 0" {ctx.appearance("0.86 0.14 0.12 1", h_arm)}/>
        <geom name="m05_red_ball" type="sphere" pos="0 -0.078 -0.020" size="0.011" {ctx.appearance("0.92 0.16 0.14 1", h_arm)}/>{v_arm}
      </body>
    </body>
"""


def _mjcf_m06_m07_fungus_and_ants(
    include_m06: bool,
    include_m07: bool,
    ctx: _RenderCtx,
) -> str:
    """Missions 06 & 07 Combined Model (Field Setup p. 8).
    Exact wireframe: mat_x=1.536, mat_y=1.068 (175x140 mm against North wall).
    - M06 (West half): Tan leafcutter nest + rotating 24T gear coupled via <equality><joint> to
      m06_ant_slide + 4 colored leaf blades + white gear rack with red Ant at (1.431, 0.960).
    - M07 (East half): White Technic mycelium tower + red crossbar + scissor linkage coupled via
      <equality><joint> to m07_mycelium_joint; extends North over the 64 mm wall.
    """
    x, y = _mat_xy(1.536, 1.068)
    xa, ya = _mat_xy(1.431, 0.960)

    h_plt = ctx.has_asm("m06_m07_base_plate")
    v_plt = ctx.asm_xml("m06_m07_base_plate", "m0607_pl", pos="0 0 0")

    parts: list[str] = [f"""
    <!-- Missions 06 & 07 Combined Base (Leafcutter Frenzy + Humongous Fungus) -->
    <body name="m06_m07_base" pos="{x:.4f} {y:.4f} 0.0">
      <geom name="m06_m07_plate" type="box" pos="0 0 0.007" size="0.088 0.048 0.007" {ctx.appearance("0.46 0.48 0.50 1", h_plt)}/>{v_plt}"""]

    if include_m06:
        h_nst = ctx.has_asm("m06_nest")
        h_gr = ctx.has_asm("m06_gear_wheel") or ctx.has_legacy("gear_24_gray")
        h_ant = ctx.has_asm("m06_ant")

        v_nst = ctx.asm_xml("m06_nest", "m06_nst", pos="0 0 0")
        v_gr = (
            ctx.asm_xml("m06_gear_wheel", "m06_gw", pos="0 0 0", indent="        ")
            if ctx.has_asm("m06_gear_wheel")
            else ctx.legacy_xml("gear_24_gray", "m06_gear", pos="0 0 0", indent="        ")
        )
        v_ant = ctx.asm_xml("m06_ant", "m06_ant", pos="0 0 0", indent="        ")

        parts.append(f"""
      <!-- M06: Tan Leafcutter Nest Tunnel (West half of combined model) -->
      <geom name="m06_nest_wall_l" type="box" pos="-0.086  0.008 0.036" size="0.005 0.024 0.028" {ctx.appearance("0.82 0.72 0.54 1", h_nst)}/>
      <geom name="m06_nest_wall_r" type="box" pos="-0.012 -0.006 0.036" size="0.006 0.040 0.028" {ctx.appearance("0.82 0.72 0.54 1", h_nst)}/>
      <geom name="m06_nest_roof"   type="box" pos="-0.048 -0.006 0.062" size="0.042 0.040 0.008" {ctx.appearance("0.86 0.76 0.58 1", h_nst)}/>{v_nst}
      <!-- Rotating 24-tooth Nest Gear (coupled via <equality><joint> to m06_ant_slide!) -->
      <body name="m06_gear" pos="-0.048 -0.042 0.036">
        <joint name="m06_gear_joint" type="hinge" axis="0 1 0" damping="0.00002"/>
        <inertial pos="0 0 0" mass="0.006" diaginertia="0.000002 0.000002 0.000002"/>
        <geom name="m06_gear_disc" type="cylinder" pos="0 0 0" size="0.013 0.004" euler="1.5708 0 0" {ctx.appearance("0.64 0.66 0.68 1", h_gr, ray_visible=False)} contype="0" conaffinity="0"/>{v_gr}
      </body>
      <!-- 4 Vertical Leaf Fragments inside nest (visual + lightly held) -->
      <geom name="m06_leaf_g" type="box" pos="-0.062 -0.020 0.088" size="0.005 0.010 0.024" {ctx.appearance("0.14 0.68 0.28 1", h_nst)}/>
      <geom name="m06_leaf_o" type="box" pos="-0.052  0.002 0.092" size="0.005 0.010 0.026" {ctx.appearance("0.95 0.52 0.12 1", h_nst)}/>
      <geom name="m06_leaf_y" type="box" pos="-0.038  0.004 0.090" size="0.005 0.010 0.025" {ctx.appearance("0.95 0.82 0.14 1", h_nst)}/>
      <geom name="m06_leaf_w" type="box" pos="-0.026  0.010 0.086" size="0.005 0.010 0.022" {ctx.appearance("0.94 0.94 0.94 1", h_nst)}/>
      <!-- White geared rack extending South-West toward Ant -->
      <geom name="m06_rack_rail" type="box" pos="-0.064 -0.072 0.012" size="0.010 0.045 0.006" euler="0 0 -0.45" {ctx.appearance("0.92 0.92 0.94 1", h_nst, ray_visible=False)} contype="0" conaffinity="0"/>
      <!-- Red Leafcutter Ant sliding along rack into nest -->
      <body name="m06_ant" pos="{xa - x:.4f} {ya - y:.4f} 0.020">
        <joint name="m06_ant_slide" type="slide" axis="0.488 0.873 0" range="-0.02 0.115" damping="0.05" frictionloss="0.06"/>
        <inertial pos="0 0 0.005" mass="0.028" diaginertia="0.000015 0.000015 0.000015"/>
        <geom name="m06_ant_body" type="box" pos="0 0 0.006" size="0.012 0.016 0.010" {ctx.appearance("0.84 0.14 0.14 1", h_ant)}/>
        <geom name="m06_ant_leaf" type="box" pos="0.014 0.006 0.012" size="0.010 0.008 0.010" {ctx.appearance("0.14 0.68 0.28 1", h_ant, ray_visible=False)} contype="0" conaffinity="0"/>{v_ant}
      </body>""")

    if include_m07:
        h_tw = ctx.has_asm("m07_tower")
        h_my = ctx.has_asm("m07_mycelium")
        h_wb = h_my or ctx.has_legacy("beam_11_white")
        h_sc = ctx.has_asm("m07_scissor_arm")

        v_tw = ctx.asm_xml("m07_tower", "m07_tw", pos="0 0 0")
        if h_my:
            v_my = ctx.asm_xml("m07_mycelium", "m07_my", pos="0 0 0", indent="        ")
        else:
            v_my = (
                ctx.legacy_xml("beam_11_white", "m07_bl", pos="-0.016 0.036 0.032", indent="        ")
                + ctx.legacy_xml("beam_11_white", "m07_br", pos=" 0.016 0.036 0.032", indent="        ")
            )
        v_sc = ctx.asm_xml("m07_scissor_arm", "m07_sc", pos="0 0 0", indent="        ")

        parts.append(f"""
      <!-- M07: White Humongous Fungus Mycelium Tower (East half, clears 64 mm North wall at z=0.084) -->
      <geom name="m07_tower_l" type="box" pos="0.022 0.026 0.036" size="0.007 0.012 0.030" {ctx.appearance("0.54 0.56 0.58 1", h_tw)}/>
      <geom name="m07_tower_r" type="box" pos="0.084 0.026 0.036" size="0.007 0.012 0.030" {ctx.appearance("0.54 0.56 0.58 1", h_tw)}/>{v_tw}
      <!-- Coupled Scissor Linkage (actuated via <equality><joint> by m07_mycelium_joint!) -->
      <body name="m07_scissor" pos="0.053 0.014 0.048">
        <joint name="m07_scissor_joint" type="hinge" axis="1 0 0" range="-0.15 1.45" damping="0.0004"/>
        <inertial pos="0 0 0" mass="0.008" diaginertia="0.000003 0.000003 0.000003"/>
        <geom name="m07_scissor_bar" type="box" pos="0 0 0" size="0.028 0.005 0.026" {ctx.appearance("0.92 0.93 0.95 1", h_sc, ray_visible=False)} contype="0" conaffinity="0"/>{v_sc}
      </body>
      <body name="m07_mycelium" pos="0.053 -0.052 0.052">
        <joint name="m07_mycelium_joint" type="slide" axis="0 1 0" range="0.0 0.098" damping="0.06" frictionloss="0.14"/>
        <inertial pos="0 0.02 0.02" mass="0.058" diaginertia="0.00005 0.00006 0.00005"/>
        <!-- White mycelium twin beams at z = 0.084 m (above both tower pillars and 64 mm North border wall!) -->
        <geom name="m07_beam_l" type="box" pos="-0.016 0.036 0.032" size="0.007 0.068 0.011" {ctx.appearance("0.93 0.93 0.95 1", h_wb)}/>
        <geom name="m07_beam_r" type="box" pos=" 0.016 0.036 0.032" size="0.007 0.068 0.011" {ctx.appearance("0.93 0.93 0.95 1", h_wb)}/>
        <!-- Red horizontal handle crossbar on South front (z = 0.042 m) -->
        <geom name="m07_red_crossbar" type="capsule" pos="0 -0.042 -0.010" size="0.009 0.038" euler="0 1.5708 0" {ctx.appearance("0.88 0.16 0.14 1", h_my)}/>{v_my}
      </body>""")

    parts.append("    </body>")
    return "\n".join(parts)


def _mjcf_m08_m09_rainforest_tree(
    include_m08: bool,
    include_m09: bool,
    ctx: _RenderCtx,
) -> str:
    """Missions 08 & 09 Combined Tall Rainforest Tree (Field Setup p. 9).
    Exact wireframe: mat_x=0.576, mat_y=1.069 (171x149 mm against North wall).
    - M08: Winding green/brown Vine on East side of trunk; drops onto mat (30 pts).
    - M09: Tan Research Platform with 2 minifigures (10 pts), red Camera Trap lever (10 pts), hanging Seed (10 pts).
    """
    x, y = _mat_xy(0.576, 1.069)
    h_tr = ctx.has_asm("m08_m09_tree")
    if h_tr:
        v_tr = ctx.asm_xml("m08_m09_tree", "m0809_tr", pos="0 0 0")
        h_can = True
    else:
        v_tr = (
            ctx.legacy_xml("leaves_green", "m08_cl1", pos="-0.055 0.012 0.242", euler="0 0 0.4")
            + ctx.legacy_xml("leaves_lime", "m08_cl2", pos=" 0.055 0.012 0.242", euler="0 0 -0.4")
            + ctx.legacy_xml("leaves_green", "m08_cl3", pos=" 0.000 -0.025 0.245", euler="0 0 1.57")
        )
        h_can = bool(v_tr)

    parts: list[str] = [f"""
    <!-- Missions 08 & 09: Tall Rainforest Tree (Tangled + Research Platform) -->
    <body name="m08_m09_tree_base" pos="{x:.4f} {y:.4f} 0.0">
      <geom name="m08_m09_roots" type="box" pos="0 0 0.008" size="0.072 0.056 0.008" {ctx.appearance("0.34 0.22 0.12 1", h_tr)}/>
      <!-- Tall brown tree trunk (~24 cm) + green canopy branches -->
      <geom name="m08_m09_trunk" type="box" pos="0 0.012 0.125" size="0.028 0.028 0.118" {ctx.appearance("0.46 0.24 0.12 1", h_tr)}/>
      <geom name="m08_m09_canopy_l" type="box" pos="-0.065 0.012 0.238" size="0.065 0.042 0.010" {ctx.appearance("0.16 0.66 0.24 1", h_can, ray_visible=False)} contype="0" conaffinity="0"/>
      <geom name="m08_m09_canopy_r" type="box" pos=" 0.065 0.012 0.238" size="0.065 0.042 0.010" {ctx.appearance("0.16 0.66 0.24 1", h_can, ray_visible=False)} contype="0" conaffinity="0"/>{v_tr}"""]

    if include_m08:
        h_vn = ctx.has_asm("m08_vine")
        v_vn = ctx.asm_xml("m08_vine", "m08_vn", pos="0 0 0", indent="        ")
        parts.append(f"""
      <!-- M08: Hinged Winding Vine on East side of tree (drops down to touch mat when nudged) -->
      <body name="m08_vine" pos="0.044 -0.010 0.088">
        <joint name="m08_vine_joint" type="hinge" axis="0 1 0" range="-0.05 1.35" damping="0.006" frictionloss="0.010"/>
        <inertial pos="0.024 -0.015 -0.010" mass="0.032" diaginertia="0.00003 0.00003 0.00002"/>
        <geom name="m08_vine_upper" type="capsule" pos="0.020 -0.010 0.010" size="0.008 0.032" {ctx.appearance("0.18 0.64 0.26 1", h_vn)}/>
        <geom name="m08_vine_lower" type="capsule" pos="0.042 -0.026 -0.028" size="0.008 0.026" euler="0 0.4 0" {ctx.appearance("0.56 0.42 0.24 1", h_vn)}/>{v_vn}
      </body>""")

    if include_m09:
        h_pl = ctx.has_asm("m09_platform")
        h_cm = ctx.has_asm("m09_camera")
        h_sd = ctx.has_asm("m09_seed")
        v_pl = ctx.asm_xml("m09_platform", "m09_pl", pos="0 0 0", indent="        ")
        v_cm = ctx.asm_xml("m09_camera", "m09_cm", pos="0 0 0", indent="        ")
        v_sd = ctx.asm_xml("m09_seed", "m09_sd", pos="0 0 0", indent="        ")
        parts.append(f"""
      <!-- M09: Research Platform (slides upward 55 mm when lower red bar is pushed) -->
      <body name="m09_platform" pos="-0.012 -0.052 0.062">
        <joint name="m09_platform_joint" type="slide" axis="0 0 1" range="0.0 0.065" damping="0.08" frictionloss="0.20"/>
        <inertial pos="0 0 0.015" mass="0.060" diaginertia="0.00006 0.00006 0.00008"/>
        <geom name="m09_deck" type="box" pos="0 0 0.036" size="0.046 0.032 0.008" {ctx.appearance("0.86 0.78 0.58 1", h_pl)}/>
        <geom name="m09_push_bar" type="capsule" pos="0 -0.032 -0.024" size="0.008 0.038" euler="0 1.5708 0" {ctx.appearance("0.88 0.16 0.14 1", h_pl)}/>{v_pl}
      </body>
      <!-- M09: Camera Trap Hinged Lever -->
      <body name="m09_camera_trap" pos="0.034 -0.032 0.036">
        <joint name="m09_camera_joint" type="hinge" axis="0 0 1" range="-0.05 1.45" damping="0.012" frictionloss="0.035" solreffriction="0.002 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0.018 0 0" mass="0.014" diaginertia="0.00001 0.00001 0.00001"/>
        <geom name="m09_cam_arm" type="box" pos="0.022 0 0" size="0.022 0.006 0.008" {ctx.appearance("0.86 0.16 0.14 1", h_cm)}/>{v_cm}
      </body>
      <!-- M09: Loose Tree Seed perched on West branch (friction detent > mg holds at rest indefinitely) -->
      <body name="m09_seed" pos="-0.072 -0.022 0.116">
        <joint name="m09_seed_joint" type="slide" axis="0 0 -1" range="0.0 0.105" damping="0.025" frictionloss="0.28" solreffriction="0.002 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0 0 0" mass="0.012" diaginertia="0.000002 0.000002 0.000002"/>
        <geom name="m09_seed_geom" type="sphere" size="0.011" {ctx.appearance("0.48 0.24 0.12 1", h_sd)}/>{v_sd}
      </body>""")

    parts.append("    </body>")
    return "\n".join(parts)


def _mjcf_m10_fragile_microhabitats(ctx: _RenderCtx) -> str:
    """Mission 10: Fragile Microhabitats (Field Setup p. 2 & p. 10).
    - Snail Habitat (angled green/brown beam + yellow dish): Col D Row 6 at mat_x=0.750, mat_y=1.051.
    - Spider Habitat (tall white Technic grid + black spider): Col F Row 4 at mat_x=1.096, mat_y=0.781.
    """
    x_sn, y_sn = _mat_xy(0.750, 1.051)
    x_sp, y_sp = _mat_xy(1.096, 0.781)

    h_sn = ctx.has_asm("m10_snail")
    h_sp_full = ctx.has_asm("m10_spider")
    h_sp_grid = h_sp_full or ctx.has_legacy("frame_11x7_white")
    h_sp_bug = h_sp_full or ctx.has_legacy("spider_black")

    v_sn = ctx.asm_xml("m10_snail", "m10_sn", pos="0 0 0")
    if h_sp_full:
        v_sp = ctx.asm_xml("m10_spider", "m10_sp", pos="0 0 0")
    else:
        v_sp = (
            ctx.legacy_xml("frame_11x7_white", "m10_spfr", pos="0 0 0.002", euler="0 0 1.5708")
            + ctx.legacy_xml("spider_black", "m10_spbug", pos="0 -0.008 0.004")
        )

    return f"""
    <!-- Mission 10: Fragile Microhabitats (Snail near M08/North wall, Spider above Farm Dock) -->
    <!-- Snail Habitat (angled stalk with yellow radar dish shell) -->
    <body name="m10_snail" pos="{x_sn:.4f} {y_sn:.4f} 0.032" euler="0 0 0.55">
      <freejoint name="m10_snail_fj"/>
      <inertial pos="0 0 0" mass="0.034" diaginertia="0.00003 0.00003 0.00002"/>
      <geom name="m10_snail_base" type="box" pos="0 0 -0.024" size="0.022 0.016 0.008" {ctx.appearance("0.52 0.54 0.56 1", h_sn)} friction="0.65 0.005 0.001"/>
      <geom name="m10_snail_stalk" type="box" pos="-0.010 0 0.010" size="0.008 0.008 0.032" euler="0 -0.45 0" {ctx.appearance("0.54 0.76 0.20 1", h_sn)}/>
      <geom name="m10_snail_shell" type="cylinder" pos="-0.022 0 0.038" size="0.014 0.007" euler="1.5708 0 0" {ctx.appearance("0.96 0.80 0.10 1", h_sn)}/>{v_sn}
    </body>
    <!-- Spider Habitat (tall white Technic grid frame with real LDraw LEGO spider) -->
    <body name="m10_spider" pos="{x_sp:.4f} {y_sp:.4f} 0.048" euler="0 0 -0.35">
      <freejoint name="m10_spider_fj"/>
      <inertial pos="0 0 0" mass="0.042" diaginertia="0.00005 0.00003 0.00004"/>
      <geom name="m10_spider_foot" type="box" pos="0 0 -0.042" size="0.042 0.016 0.006" {ctx.appearance("0.16 0.62 0.28 1", h_sp_full)} friction="0.65 0.005 0.001"/>
      <geom name="m10_spider_grid" type="box" pos="0 0 0.002" size="0.040 0.007 0.044" {ctx.appearance("0.92 0.93 0.95 1", h_sp_grid)}/>
      <geom name="m10_spider_bug"  type="sphere" pos="0 -0.009 0.004" size="0.009" {ctx.appearance("0.10 0.10 0.12 1", h_sp_bug, ray_visible=False)} contype="0" conaffinity="0"/>{v_sp}
    </body>
"""


def _mjcf_m11_window_to_the_past(ctx: _RenderCtx) -> str:
    """Mission 11: Window to the Past (Field Setup p. 11).
    Exact wireframe: mat_x=1.405, mat_y=0.596 (129x129 mm, rotated ~45 deg).
    Brown tree-root mound, green floral top, hinged brown Root Cover with red release bar.
    """
    x, y = _mat_xy(1.405, 0.596)
    h_b = ctx.has_asm("m11_base")
    h_c = ctx.has_asm("m11_cover")

    v_b = (
        ctx.asm_xml("m11_base", "m11_bs", pos="0 0 0")
        if h_b
        else ctx.legacy_xml("leaves_green", "m11_fol", pos="-0.010 0 0.098")
    )
    v_c = ctx.asm_xml("m11_cover", "m11_cv", pos="0 0 0", indent="        ")

    return f"""
    <!-- Mission 11: Window to the Past -->
    <body name="m11_base" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 0.785">
      <geom name="m11_plate" type="box" pos="0 0 0.007" size="0.056 0.052 0.007" {ctx.appearance("0.68 0.18 0.14 1", h_b)}/>
      <geom name="m11_mound" type="box" pos="-0.010 0 0.046" size="0.038 0.042 0.038" {ctx.appearance("0.44 0.24 0.14 1", h_b)}/>
      <geom name="m11_garden_top" type="box" pos="-0.010 0 0.088" size="0.040 0.044 0.008" {ctx.appearance("0.16 0.66 0.26 1", h_b)}/>
      <geom name="m11_flower" type="cylinder" pos="-0.010 0 0.116" size="0.014 0.022" {ctx.appearance("0.96 0.68 0.16 1", h_b, ray_visible=False)} contype="0" conaffinity="0"/>{v_b}
      <!-- Hinged brown Root Cover door (folds down flat onto mat when red bar is pushed/pulled) -->
      <body name="m11_cover" pos="0.034 0 0.017">
        <joint name="m11_cover_joint" type="hinge" axis="0 1 0" range="0.0 1.54" damping="0.005" frictionloss="0.007"/>
        <inertial pos="0.006 0 0.036" mass="0.028" diaginertia="0.00002 0.00002 0.00001"/>
        <geom name="m11_cover_door" type="box" pos="0.006 0 0.036" size="0.007 0.038 0.034" {ctx.appearance("0.54 0.30 0.16 1", h_c)}/>
        <!-- Red horizontal release handle extending out the side -->
        <geom name="m11_red_bar" type="box" pos="0.012 0.032 0.068" size="0.008 0.042 0.008" {ctx.appearance("0.88 0.16 0.14 1", h_c)}/>{v_c}
      </body>
    </body>
"""


def _mjcf_m12_forest_elder(ctx: _RenderCtx) -> str:
    """Mission 12: Forest Elder (Field Setup p. 12).
    Exact wireframes:
    - Tree trunk at mat_x=1.936, mat_y=0.759 (near East blue edge) with hinged brown Cane + red Support Tie.
    - Separate Post at mat_x=1.935, mat_y=0.544 (just South of tree along East blue edge).
    """
    xt, yt = _mat_xy(1.936, 0.759)
    xp, yp = _mat_xy(1.935, 0.544)

    h_tr = ctx.has_asm("m12_tree")
    h_cn = ctx.has_asm("m12_cane")
    h_ti = ctx.has_asm("m12_tie")
    h_ps = ctx.has_asm("m12_post")

    if h_tr:
        v_tr = ctx.asm_xml("m12_tree", "m12_tr", pos="0 0 0")
        h_can = True
    else:
        v_tr = (
            ctx.legacy_xml("leaves_green", "m12_lf1", pos="-0.020 0.012 0.176")
            + ctx.legacy_xml("leaves_lime", "m12_lf2", pos="-0.020 0.012 0.180", euler="0 0 2.1")
        )
        h_can = bool(v_tr)

    v_cn = ctx.asm_xml("m12_cane", "m12_cn", pos="0 0 0", indent="        ")
    v_ti = ctx.asm_xml("m12_tie", "m12_ti", pos="0 0 0", indent="        ")
    v_ps = ctx.asm_xml("m12_post", "m12_ps", pos="0 0 0")

    return f"""
    <!-- Mission 12: Forest Elder (Tree + Hinged Cane + Red Support Tie + Separate Post) -->
    <body name="m12_tree_base" pos="{xt:.4f} {yt:.4f} 0.0">
      <geom name="m12_round_base" type="cylinder" pos="0 0 0.008" size="0.038 0.008" {ctx.appearance("0.16 0.58 0.24 1", h_tr)}/>
      <geom name="m12_trunk" type="cylinder" pos="0 0 0.088" size="0.016 0.076" {ctx.appearance("0.82 0.72 0.52 1", h_tr)}/>
      <geom name="m12_canopy" type="box" pos="-0.020 0.012 0.172" size="0.046 0.036 0.012" {ctx.appearance("0.16 0.64 0.24 1", h_can, ray_visible=False)} contype="0" conaffinity="0"/>{v_tr}
      <!-- Hinged brown Cane (starts flat on mat pointing North-West; raises up to touch tree = 20 pts) -->
      <body name="m12_cane" pos="-0.038 0.016 0.020" euler="0 0 0.40">
        <joint name="m12_cane_joint" type="hinge" axis="0 1 0" range="-0.05 1.48" damping="0.006" frictionloss="0.008"/>
        <inertial pos="-0.065 0 0" mass="0.026" diaginertia="0.00001 0.00006 0.00006"/>
        <geom name="m12_cane_shaft" type="capsule" pos="-0.068 0 0" size="0.006 0.058" euler="0 1.5708 0" {ctx.appearance("0.48 0.28 0.14 1", h_cn)}/>
        <geom name="m12_cane_crutch" type="box" pos="-0.125 0 0" size="0.012 0.022 0.008" {ctx.appearance("0.48 0.28 0.14 1", h_cn)}/>{v_cn}
      </body>
      <!-- Hinged red Support Tie arch on South side (swings toward Post = 10 pts) -->
      <body name="m12_tie" pos="0 -0.034 0.042">
        <joint name="m12_tie_joint" type="hinge" axis="1 0 0" range="-0.05 1.55" damping="0.005" frictionloss="0.008"/>
        <inertial pos="0 -0.045 0" mass="0.022" diaginertia="0.00002 0.00002 0.00002"/>
        <geom name="m12_tie_arch" type="box" pos="0 -0.045 0" size="0.010 0.046 0.010" {ctx.appearance("0.88 0.16 0.14 1", h_ti)}/>{v_ti}
      </body>
    </body>
    <!-- Mission 12: Separate Gray/Red Anchor Post South of Tree -->
    <body name="m12_post" pos="{xp:.4f} {yp:.4f} 0.0">
      <geom name="m12_post_base" type="box" pos="0 0 0.008" size="0.022 0.034 0.008" {ctx.appearance("0.46 0.48 0.50 1", h_ps)}/>
      <geom name="m12_post_peg" type="box" pos="0 0.018 0.028" size="0.010 0.010 0.020" {ctx.appearance("0.88 0.16 0.14 1", h_ps)}/>{v_ps}
    </body>
"""


def _mjcf_m13_keystone_species(dock: str, ctx: _RenderCtx) -> str:
    """Mission 13: Keystone Species (Interchangeable Dock Model, Field Setup p. 13)."""
    mx, my, yaw = DOCK_POSES[dock]
    x, y = _mat_xy(mx, my)
    h_dk = ctx.has_asm("m13_dock")
    h_tr = ctx.has_asm("m13_trees")

    v_dk = (
        ctx.asm_xml("m13_dock", "m13_dk", pos="0 0 0")
        if h_dk
        else ctx.legacy_xml("frame_11x7_black", "m13_fr_t", pos="0 0 0.072", euler="0 0 1.5708")
    )
    if h_tr:
        v_tr = ctx.asm_xml("m13_trees", "m13_tr", pos="0 0 0", indent="        ")
    else:
        v_tr = (
            ctx.legacy_xml("leaves_green", "m13_lf1", pos="-0.024 0.024 0.046", indent="        ")
            + ctx.legacy_xml("leaves_lime", "m13_lf2", pos=" 0.024 -0.024 0.046", indent="        ")
        )

    return f"""
    <!-- Mission 13: Keystone Species (in {dock.upper()} dock) -->
    <body name="m13_dock_base" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 {yaw:.4f}">
      <!-- Black/green Technic dock cage -->
      <geom name="m13_floor"  type="box" pos="0 0 0.006" size="0.068 0.052 0.006" {ctx.appearance("0.14 0.14 0.16 1", h_dk)}/>
      <geom name="m13_wall_l" type="box" pos="0  0.048 0.042" size="0.068 0.006 0.036" {ctx.appearance("0.14 0.14 0.16 1", h_dk)}/>
      <geom name="m13_wall_r" type="box" pos="0 -0.048 0.042" size="0.068 0.006 0.036" {ctx.appearance("0.14 0.14 0.16 1", h_dk)}/>
      <geom name="m13_trim_g" type="box" pos="0 -0.050 0.072" size="0.068 0.008 0.008" {ctx.appearance("0.16 0.66 0.26 1", h_dk)}/>{v_dk}
      <!-- Hinged Young Trees + Restoration Platform trigger (pushing platform raises trees = 30 pts) -->
      <body name="m13_trees" pos="0.012 0 0.048">
        <joint name="m13_trees_joint" type="hinge" axis="0 1 0" range="-0.05 1.35" damping="0.007" frictionloss="0.012"/>
        <inertial pos="0 0 0.025" mass="0.036" diaginertia="0.00003 0.00003 0.00003"/>
        <geom name="m13_tree_1" type="box" pos="-0.024  0.024 0.026" size="0.010 0.015 0.028" {ctx.appearance("0.18 0.68 0.26 1", h_tr)}/>
        <geom name="m13_tree_2" type="box" pos=" 0.024 -0.024 0.026" size="0.010 0.015 0.028" {ctx.appearance("0.18 0.68 0.26 1", h_tr)}/>
        <geom name="m13_trigger_plate" type="box" pos="-0.052 0 -0.024" size="0.022 0.032 0.008" {ctx.appearance("0.72 0.74 0.76 1", h_tr)}/>{v_tr}
      </body>
    </body>
"""


def _mjcf_m14_seeds_of_renewal(dock: str, ctx: _RenderCtx) -> str:
    """Mission 14: Seeds of Renewal (Interchangeable Dock Model, Field Setup p. 14)."""
    mx, my, yaw = DOCK_POSES[dock]
    x, y = _mat_xy(mx, my)
    h_st = ctx.has_asm("m14_station")
    v_st = (
        ctx.asm_xml("m14_station", "m14_st", pos="0 0 0")
        if h_st
        else ctx.legacy_xml("frame_11x7_black", "m14_fr_b", pos="0 0 0.008", euler="0 0 1.5708")
    )
    return f"""
    <!-- Mission 14: Seeds of Renewal — Replantation Station (in {dock.upper()} dock) -->
    <body name="m14_station_base" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 {yaw:.4f}">
      <geom name="m14_wall_l" type="box" pos="0  0.048 0.038" size="0.068 0.007 0.038" {ctx.appearance("0.14 0.14 0.16 1", h_st)}/>
      <geom name="m14_wall_r" type="box" pos="0 -0.048 0.038" size="0.068 0.007 0.038" {ctx.appearance("0.14 0.14 0.16 1", h_st)}/>
      <geom name="m14_wall_b" type="box" pos=" 0.062 0 0.038" size="0.007 0.052 0.038" {ctx.appearance("0.48 0.26 0.14 1", h_st)}/>
      <geom name="m14_rail_t" type="box" pos="0  0.048 0.078" size="0.068 0.009 0.007" {ctx.appearance("0.52 0.28 0.16 1", h_st)}/>
      <geom name="m14_rail_b" type="box" pos="0 -0.048 0.078" size="0.068 0.009 0.007" {ctx.appearance("0.52 0.28 0.16 1", h_st)}/>{v_st}
    </body>
"""


def _mjcf_m15_biocentric_architecture(dock: str, ctx: _RenderCtx) -> str:
    """Mission 15: Biocentric Architecture (Interchangeable Dock Model, Field Setup p. 15)."""
    mx, my, yaw = DOCK_POSES[dock]
    x, y = _mat_xy(mx, my)
    h_bd = ctx.has_asm("m15_building")
    h_cn = ctx.has_asm("m15_canopy")
    h_sk = ctx.has_asm("m15_skylight")
    h_cm = ctx.has_asm("m15_compost")

    v_bd = (
        ctx.asm_xml("m15_building", "m15_bd", pos="0 0 0")
        if h_bd
        else ctx.legacy_xml("leaves_lime", "m15_roof_lf", pos="0.022 0 0.088")
    )
    v_cn = ctx.asm_xml("m15_canopy", "m15_cn", pos="0 0 0", indent="        ")
    v_sk = ctx.asm_xml("m15_skylight", "m15_sk", pos="0 0 0", indent="        ")
    v_cm = ctx.asm_xml("m15_compost", "m15_cm", pos="0 0 0", indent="        ")

    return f"""
    <!-- Mission 15: Biocentric Architecture (in {dock.upper()} dock) -->
    <body name="m15_building_base" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 {yaw:.4f}">
      <geom name="m15_body" type="box" pos="0 0 0.032" size="0.064 0.052 0.032" {ctx.appearance("0.80 0.72 0.52 1", h_bd)}/>
      <geom name="m15_green_roof" type="box" pos="0.030 0 0.072" size="0.032 0.048 0.006" {ctx.appearance("0.58 0.80 0.22 1", h_bd)}/>{v_bd}
      <!-- Nesting Canopy (hinged black roof panel; raises when red arm pushed = 10 pts) -->
      <body name="m15_canopy" pos="-0.006 0 0.082">
        <joint name="m15_canopy_joint" type="hinge" axis="0 1 0" range="-0.05 1.15" damping="0.006" frictionloss="0.010"/>
        <inertial pos="-0.024 0 0.006" mass="0.026" diaginertia="0.00002 0.00002 0.00002"/>
        <geom name="m15_canopy_roof" type="box" pos="-0.028 0 0.008" size="0.026 0.044 0.005" {ctx.appearance("0.14 0.14 0.16 1", h_cn)}/>
        <geom name="m15_canopy_lever" type="capsule" pos="-0.012 -0.060 -0.008" size="0.006 0.028" euler="0 1.2 0" {ctx.appearance("0.88 0.16 0.14 1", h_cn)}/>{v_cn}
      </body>
      <!-- Sliding Red Garden Skylight (slides +X completely in = 10 pts) -->
      <body name="m15_skylight" pos="-0.072 0.012 0.072">
        <joint name="m15_skylight_joint" type="slide" axis="1 0 0" range="0.0 0.055" damping="0.05" frictionloss="0.10"/>
        <inertial pos="0 0 0" mass="0.022" diaginertia="0.00001 0.00001 0.00002"/>
        <geom name="m15_skylight_frame" type="box" pos="0 0 0" size="0.028 0.032 0.007" {ctx.appearance("0.88 0.18 0.16 1", h_sk)}/>{v_sk}
      </body>
      <!-- Hinged Lower Compost Hatch (opens down flat onto mat = 10 pts) -->
      <body name="m15_compost" pos="0.016 -0.056 0.012">
        <joint name="m15_compost_joint" type="hinge" axis="1 0 0" range="-0.05 1.50" damping="0.012" frictionloss="0.035" solreffriction="0.002 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0 -0.004 0.016" mass="0.018" diaginertia="0.00001 0.00001 0.00001"/>
        <geom name="m15_compost_door" type="box" pos="0 -0.004 0.016" size="0.026 0.005 0.016" {ctx.appearance("0.54 0.78 0.22 1", h_cm)}/>
        <geom name="m15_compost_knob" type="capsule" pos="0 -0.014 0.024" size="0.006 0.014" euler="0 1.5708 0" {ctx.appearance("0.88 0.16 0.14 1", h_cm)}/>{v_cm}
      </body>
    </body>
"""


def _build_worldbody_chunks(
    mset: set[str],
    docks: dict[str, str],
    ctx: _RenderCtx,
    m04_layout: int = 0,
) -> str:
    chunks: list[str] = []
    if "M01" in mset:
        chunks.append(_mjcf_m01_drone_survey(ctx))
    if "M02" in mset:
        chunks.append(_mjcf_m02_exploding_seeds(ctx))
    if "M03" in mset:
        chunks.append(_mjcf_m03_flip_the_rock(ctx))
    if "M04" in mset:
        chunks.append(_mjcf_m04_lucky_leaves(ctx, m04_layout=m04_layout))
    if "M05" in mset:
        chunks.append(_mjcf_m05_reaching_roots(ctx))
    if "M06" in mset or "M07" in mset:
        chunks.append(_mjcf_m06_m07_fungus_and_ants("M06" in mset, "M07" in mset, ctx))
    if "M08" in mset or "M09" in mset:
        chunks.append(_mjcf_m08_m09_rainforest_tree("M08" in mset, "M09" in mset, ctx))
    if "M10" in mset:
        chunks.append(_mjcf_m10_fragile_microhabitats(ctx))
    if "M11" in mset:
        chunks.append(_mjcf_m11_window_to_the_past(ctx))
    if "M12" in mset:
        chunks.append(_mjcf_m12_forest_elder(ctx))
    if "M13" in mset:
        chunks.append(_mjcf_m13_keystone_species(docks["M13"], ctx))
    if "M14" in mset:
        chunks.append(_mjcf_m14_seeds_of_renewal(docks["M14"], ctx))
    if "M15" in mset:
        chunks.append(_mjcf_m15_biocentric_architecture(docks["M15"], ctx))
    return "\n".join(chunks)


def _build_equality_xml(mset: set[str]) -> str:
    lines: list[str] = []
    if "M06" in mset:
        lines.append(
            '    <joint name="m06_rack_gear_coupling" joint1="m06_gear_joint" '
            'joint2="m06_ant_slide" polycoef="0 65 0 0 0"/>'
        )
    if "M07" in mset:
        lines.append(
            '    <joint name="m07_mycelium_scissor_coupling" joint1="m07_scissor_joint" '
            'joint2="m07_mycelium_joint" polycoef="0 10.5 0 0 0"/>'
        )
    return "\n".join(lines)


def _build_tendon_xml(mset: set[str]) -> str:
    lines: list[str] = []
    if "M02" in mset:
        lines.append(
            '    <spatial name="m02_hoop_tendon" stiffness="140.0" damping="0.15" '
            'springlength="0.017" width="0.0018" rgba="0.62 0.86 0.22 0.85">\n'
            '      <site site="m02_tendon_base_site"/>\n'
            '      <site site="m02_tendon_arm_site"/>\n'
            '    </spatial>'
        )
    return "\n".join(lines)


def build_missions_bundle(
    missions: list[str] | str,
    dock_assignment: dict[str, str] | str | None = None,
    m04_layout: int = 0,
    use_lego_visuals: bool = True,
    cache_dir: Path = MISSIONS_LDRAW_CACHE_DIR,
    ldraw_dir: Path | None = None,
) -> MissionSceneBundle:
    """Builds a full `MissionSceneBundle` with rich LDraw LEGO assemblies, glossy ABS materials,
    MuJoCo `<equality>` gear/scissor couplings, `<tendon>` restoring springs, and M04 layout.
    """
    mission_list = resolve_mission_list(missions)
    mset = set(mission_list)
    if not mset:
        return MissionSceneBundle()

    docks = parse_dock_assignment(dock_assignment)
    layout = _validate_m04_layout(m04_layout)

    # Prefer the baked part-by-part .msh reconstructions when available and the
    # caller did not request a custom legacy cache/ldraw override.
    ref_mode = (
        use_lego_visuals
        and Path(cache_dir) == MISSIONS_LDRAW_CACHE_DIR
        and ldraw_dir is None
        and reference_available()
    )
    if ref_mode:
        all_ref = reference_assemblies()
        wanted = {k for mid in mission_list for k in REFERENCE_MISSION_KEYS.get(mid, ())}
        assemblies = {k: all_ref[k] for k in wanted if k in all_ref}
    else:
        assemblies = (
            ensure_bioglow_mission_assemblies(mission_list, cache_dir=cache_dir, ldraw_dir=ldraw_dir)
            if use_lego_visuals
            else {}
        )
    ctx = _RenderCtx(assemblies=assemblies, emit_materials=True, ref_mode=ref_mode)
    worldbody_xml = _build_worldbody_chunks(mset, docks, ctx, m04_layout=layout)

    return MissionSceneBundle(
        assets_xml=ctx.build_assets_xml(),
        materials_xml=ctx.build_materials_xml(),
        worldbody_xml=worldbody_xml,
        equality_xml=_build_equality_xml(mset),
        tendon_xml=_build_tendon_xml(mset),
    )


def build_missions_mjcf(
    missions: list[str],
    dock_assignment: dict[str, str] | None = None,
    lego_visuals: dict[str, list["ColoredMeshPart"]] | None = None,
    m04_layout: int = 0,
) -> str:
    """Backwards-compatible worldbody-only MJCF builder for BIOGLOW missions."""
    mset = set(resolve_mission_list(missions))
    if not mset:
        return ""
    docks = parse_dock_assignment(dock_assignment)
    layout = _validate_m04_layout(m04_layout)
    ctx = _RenderCtx(legacy_lv=lego_visuals, emit_materials=False)
    return _build_worldbody_chunks(mset, docks, ctx, m04_layout=layout)


# ---------------------------------------------------------------------------
# Official BIOGLOW Scoring Evaluator (All 15 Missions)
# ---------------------------------------------------------------------------

def _joint_qpos(scene: "FLLScene", name: str) -> float | None:
    jid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        return None
    return float(scene.data.qpos[scene.model.jnt_qposadr[jid]])


def _body_pos(scene: "FLLScene", name: str) -> np.ndarray | None:
    bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        return None
    return scene.data.xpos[bid].copy()


def _detect_m04_layout(scene: "FLLScene") -> int:
    """Infers M04 katydid slot (0=West, 1=Center, 2=East) from the model's initial `qpos0`."""
    jid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, "m04_katydid_fj")
    if jid < 0:
        return 0
    qadr = int(scene.model.jnt_qposadr[jid])
    init_xy = scene.model.qpos0[qadr : qadr + 2]
    nest_xy = np.array(_mat_xy(0.128, 1.014))
    best_slot = 0
    best_dist = float("inf")
    for idx, (dx, dy) in enumerate(M04_SLOT_OFFSETS):
        d = float(np.linalg.norm(init_xy - (nest_xy + np.array([dx, dy]))))
        if d < best_dist:
            best_dist = d
            best_slot = idx
    return best_slot


def evaluate_bioglow_score(
    scene: "FLLScene",
    dock_assignment: dict[str, str] | str | None = None,
    m04_layout: int | None = None,
) -> ScoreReport:
    """Evaluates official BIOGLOW (2026-27) Robot Game scoring from live MuJoCo state."""
    docks = parse_dock_assignment(dock_assignment)
    scores: list[MissionScore] = []

    # M01: Drone Survey
    drone_q = _joint_qpos(scene, "m01_drone_slide")
    lidar_q = _joint_qpos(scene, "m01_lidar_joint")
    if drone_q is not None and lidar_q is not None:
        drone_mm = abs(drone_q) * 1000.0
        lidar_deg = float(np.rad2deg(lidar_q))
        drone_ok = drone_mm >= 80.0
        lidar_ok = lidar_deg >= 135.0
        pts = (20 if drone_ok else 0) + (10 if (drone_ok and lidar_ok) else 0)
        scores.append(
            MissionScore("M01", "Drone Survey", pts, 30, f"drone_slide={drone_mm:.0f}mm, lidar={lidar_deg:.0f}deg")
        )

    # M02: Exploding Seeds
    stalk_pos = _body_pos(scene, "m02_stalk_base")
    if stalk_pos is not None:
        dislodged = 0
        for idx in (1, 2, 3):
            spos = _body_pos(scene, f"m02_seed_{idx}")
            if spos is not None:
                horiz = float(np.linalg.norm(spos[:2] - stalk_pos[:2]))
                if spos[2] < 0.060 or horiz > 0.070:
                    dislodged += 1
        scores.append(MissionScore("M02", "Exploding Seeds", dislodged * 10, 30, f"{dislodged}/3 seeds dislodged"))

    # M03: Flip the Rock
    rock_q = _joint_qpos(scene, "m03_rock_joint")
    flag_q = _joint_qpos(scene, "m03_flag_joint")
    if rock_q is not None and flag_q is not None:
        rock_deg = float(np.rad2deg(rock_q))
        flag_deg = float(np.rad2deg(flag_q))
        flag_down = flag_deg >= 60.0
        rock_back = rock_deg <= 15.0
        pts = (20 if flag_down else 0) + (10 if (flag_down and rock_back) else 0)
        scores.append(MissionScore("M03", "Flip the Rock", pts, 30, f"flag={flag_deg:.0f}deg, rock={rock_deg:.0f}deg"))

    # M04: Lucky Leaves (supports referee randomization layout 0=West, 1=Center, 2=East)
    l1 = _body_pos(scene, "m04_leaf_1")
    l2 = _body_pos(scene, "m04_leaf_2")
    kat = _body_pos(scene, "m04_katydid")
    if l1 is not None and l2 is not None and kat is not None:
        layout = _detect_m04_layout(scene) if m04_layout is None else _validate_m04_layout(m04_layout)
        nest_xy = np.array(_mat_xy(0.128, 1.014))
        kat_dx, kat_dy = M04_SLOT_OFFSETS[layout]
        kat_orig = np.array([nest_xy[0] + kat_dx, nest_xy[1] + kat_dy])
        l1_out = float(np.linalg.norm(l1[:2] - nest_xy)) > 0.11
        l2_out = float(np.linalg.norm(l2[:2] - nest_xy)) > 0.11
        kat_ok = float(np.linalg.norm(kat[:2] - kat_orig)) < 0.025
        removed = int(l1_out) + int(l2_out)
        pts = (10 if removed >= 1 else 0) + (20 if (removed == 2 and kat_ok) else 0)
        scores.append(
            MissionScore(
                "M04",
                "Lucky Leaves",
                pts,
                30,
                f"layout={layout}({M04_SLOT_NAMES[layout]}), removed={removed}/2, katydid={'ok' if kat_ok else 'moved'}",
            )
        )

    # M05: Reaching Roots
    root_q = _joint_qpos(scene, "m05_root_joint")
    if root_q is not None:
        rdeg = float(np.rad2deg(root_q))
        pts = 20 if rdeg >= 65.0 else (10 if rdeg >= 30.0 else 0)
        scores.append(MissionScore("M05", "Reaching Roots", pts, 20, f"root={rdeg:.0f}deg"))

    # M06: Leafcutter Frenzy
    ant_q = _joint_qpos(scene, "m06_ant_slide")
    if ant_q is not None:
        ant_mm = ant_q * 1000.0
        pts = 40 if ant_mm >= 85.0 else 0
        scores.append(MissionScore("M06", "Leafcutter Frenzy", pts, 40, f"ant_slide={ant_mm:.0f}mm"))

    # M07: Humongous Fungus
    myc_q = _joint_qpos(scene, "m07_mycelium_joint")
    if myc_q is not None:
        ext_mm = myc_q * 1000.0
        pts = 20 if ext_mm >= 65.0 else 0
        scores.append(MissionScore("M07", "Humongous Fungus", pts, 20, f"extended={ext_mm:.0f}mm"))

    # M08: Tangled
    vine_q = _joint_qpos(scene, "m08_vine_joint")
    if vine_q is not None:
        vdeg = float(np.rad2deg(vine_q))
        pts = 30 if vdeg >= 55.0 else 0
        scores.append(MissionScore("M08", "Tangled", pts, 30, f"vine={vdeg:.0f}deg"))

    # M09: Research Platform
    plat_q = _joint_qpos(scene, "m09_platform_joint")
    cam_q = _joint_qpos(scene, "m09_camera_joint")
    seed_q = _joint_qpos(scene, "m09_seed_joint")
    if plat_q is not None and cam_q is not None and seed_q is not None:
        p_ok = plat_q * 1000.0 >= 40.0
        c_ok = float(np.rad2deg(cam_q)) >= 55.0
        s_ok = seed_q * 1000.0 >= 55.0
        pts = (10 if p_ok else 0) + (10 if c_ok else 0) + (10 if s_ok else 0)
        scores.append(
            MissionScore(
                "M09",
                "Research Platform",
                pts,
                30,
                f"plat={plat_q*1000:.0f}mm, cam={np.rad2deg(cam_q):.0f}deg, seed={seed_q*1000:.0f}mm",
            )
        )

    # M10: Fragile Microhabitats
    sp_pos = _body_pos(scene, "m10_spider")
    sn_pos = _body_pos(scene, "m10_snail")
    if sp_pos is not None and sn_pos is not None:
        sn_orig = np.array([*_mat_xy(0.750, 1.051), 0.032])
        sp_orig = np.array([*_mat_xy(1.096, 0.781), 0.048])
        sp_ok = float(np.linalg.norm(sp_pos - sp_orig)) < 0.022
        sn_ok = float(np.linalg.norm(sn_pos - sn_orig)) < 0.022
        pts = (10 if sp_ok else 0) + (10 if sn_ok else 0)
        scores.append(
            MissionScore(
                "M10",
                "Fragile Microhabitats",
                pts,
                20,
                f"spider={'intact' if sp_ok else 'moved'}, snail={'intact' if sn_ok else 'moved'}",
            )
        )

    # M11: Window to the Past
    cov_q = _joint_qpos(scene, "m11_cover_joint")
    if cov_q is not None:
        cdeg = float(np.rad2deg(cov_q))
        pts = 20 if cdeg >= 70.0 else 0
        scores.append(MissionScore("M11", "Window to the Past", pts, 20, f"cover={cdeg:.0f}deg"))

    # M12: Forest Elder
    cane_q = _joint_qpos(scene, "m12_cane_joint")
    tie_q = _joint_qpos(scene, "m12_tie_joint")
    if cane_q is not None and tie_q is not None:
        c_deg = float(np.rad2deg(cane_q))
        t_deg = float(np.rad2deg(tie_q))
        pts = (20 if c_deg >= 65.0 else 0) + (10 if t_deg >= 60.0 else 0)
        scores.append(MissionScore("M12", "Forest Elder", pts, 30, f"cane={c_deg:.0f}deg, tie={t_deg:.0f}deg"))

    # M13: Keystone Species
    trees_q = _joint_qpos(scene, "m13_trees_joint")
    if trees_q is not None:
        tdeg = float(np.rad2deg(trees_q))
        pts = 30 if tdeg >= 55.0 else 0
        scores.append(MissionScore("M13", "Keystone Species", pts, 30, f"dock={docks['M13']}, trees={tdeg:.0f}deg"))

    # M14: Seeds of Renewal (check any dislodged M02 seeds inside the Replantation Station dock)
    st_pos = _body_pos(scene, "m14_station_base")
    if st_pos is not None:
        in_station = 0
        on_mat = 0
        for idx in (1, 2, 3):
            spos = _body_pos(scene, f"m02_seed_{idx}")
            if spos is not None and float(np.linalg.norm(spos[:2] - st_pos[:2])) < 0.068:
                in_station += 1
                if spos[2] < 0.025:
                    on_mat += 1
        pts = in_station * 5 + on_mat * 5
        scores.append(
            MissionScore("M14", "Seeds of Renewal", pts, 30, f"dock={docks['M14']}, seeds={in_station} (mat={on_mat})")
        )

    # M15: Biocentric Architecture
    can_q = _joint_qpos(scene, "m15_canopy_joint")
    sky_q = _joint_qpos(scene, "m15_skylight_joint")
    cmp_q = _joint_qpos(scene, "m15_compost_joint")
    if can_q is not None and sky_q is not None and cmp_q is not None:
        can_ok = float(np.rad2deg(can_q)) >= 45.0
        sky_ok = sky_q * 1000.0 >= 40.0
        cmp_ok = float(np.rad2deg(cmp_q)) >= 65.0
        dock = docks["M15"]
        env_bonus = (
            (dock == "mine" and can_ok)
            or (dock == "city" and sky_ok)
            or (dock == "farm" and cmp_ok)
        )
        pts = (10 if can_ok else 0) + (10 if sky_ok else 0) + (10 if cmp_ok else 0) + (10 if env_bonus else 0)
        scores.append(
            MissionScore(
                "M15",
                "Biocentric Architecture",
                pts,
                40,
                f"dock={dock}, canopy={np.rad2deg(can_q):.0f}deg, sky={sky_q*1000:.0f}mm, compost={np.rad2deg(cmp_q):.0f}deg",
            )
        )

    return ScoreReport(missions=scores)
