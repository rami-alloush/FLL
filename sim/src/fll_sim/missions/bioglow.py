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

import math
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

# Interchangeable Model Dock world poses (mat_x, mat_y, yaw_rad) from official season.json / wireframe
DOCK_POSES: dict[str, tuple[float, float, float]] = {
    "mine": (1.894, 1.041, np.deg2rad(45.5)),    # NE corner dock (open toward SW field)
    "farm": (1.010, 0.627, np.deg2rad(90.0)),    # Center farm dock (front faces East +X)
    "city": (1.282, 0.094, np.deg2rad(90.0)),    # South-East city dock (front faces East +X)
}

DEFAULT_DOCK_ASSIGNMENT: dict[str, str] = {
    "M13": "mine",
    "M14": "farm",
    "M15": "city",
}

# Missions carrying the official Rulebook "No Equipment Constraint" symbol (Rulebook p. 8)
NO_EQUIPMENT_MISSIONS: frozenset[str] = frozenset({
    "M01", "M04", "M05", "M07", "M09", "M10", "M12", "M15",
})

# M04 Lucky Leaves referee randomization slot offsets (relative to nest center at mat 0.128, 1.014)
# Slot 0 = West, Slot 1 = Center, Slot 2 = East (radiating outward from NW corner per Prepack p. 4)
M04_SLOT_OFFSETS: tuple[tuple[float, float], ...] = (
    (-0.048, -0.010),  # 0: West slot
    (-0.004,  0.032),  # 1: Center slot
    ( 0.046,  0.048),  # 2: East slot
)
M04_SLOT_YAWS: tuple[float, ...] = (-1.18, -0.785, -0.38)
M04_SLOT_NAMES: tuple[str, ...] = ("west", "center", "east")

# M04 Update 01 Leaf Habitat marked mat polygon (world XY meters, in addition to the nest footprint)
M04_LEAF_HABITAT_WORLD_XY: tuple[tuple[float, float], ...] = (
    (0.2779, 1.0115),
    (0.3122, 1.0459),
    (0.3576, 1.0459),
    (0.3576, 0.9646),
    (0.2779, 0.9646),
)

# M01 Drone Survey printed Survey Area square on the mat (world XY meters, in front of m01_lidar_base)
M01_SURVEY_AREA_WORLD_XY: tuple[tuple[float, float], ...] = (
    (1.1985, 0.2306),
    (1.2523, 0.2606),
    (1.2804, 0.2143),
    (1.2251, 0.1831),
)
M01_SURVEY_AREA_CENTER_XY: tuple[float, float] = (1.2391, 0.2222)

# Assembly keys emitted by tools/build_reference_models.py per mission.  The baked
# .msh meshes already contain every body-local offset, so `asm_xml` runs them at the
# identity pose in reference mode (no invented connector details either).
REFERENCE_MISSION_KEYS: dict[str, tuple[str, ...]] = {
    "M01": (
        "m01_west_anchor",
        "m01_east_turntable",
        "m01_chair",
        "m01_bar_b",
        "m01_bar_a",
        "m01_drone",
        "m01_lidar_base",
        "m01_lidar_map",
    ),
    "M02": (
        "m02_base",
        "m02_trigger",
        "m02_seed_1",
        "m02_seed_2",
        "m02_seed_3",
        *(f"m02_hose2_{k}" for k in range(1, 7)),
        *(f"m02_hose3_{k}" for k in range(1, 7)),
    ),
    "M03": ("m03_base", "m03_link", "m03_rock", "m03_levers", "m03_flag"),
    "M04": (
        "m04_nest",
        *(f"m04_leaf_{s}" for s in M04_SLOT_NAMES),
        *(f"m04_katydid_{s}" for s in M04_SLOT_NAMES),
    ),
    "M05": ("m05_base", "m05_root_arm"),
    "M06": (
        "m06_m07_base_plate",
        "m06_nest",
        "m06_gear_wheel",
        "m06_camshaft",
        "m06_frag_1",
        "m06_frag_2",
        "m06_frag_3",
        "m06_frag_4",
        "m06_ant",
    ),
    "M07": ("m06_m07_base_plate", "m07_tower", "m07_mycelium", "m07_scissor_arm"),
    "M08": ("m08_m09_tree", "m08_vine"),
    "M09": ("m08_m09_tree", "m09_platform", "m09_camera", "m09_seed"),
    "M10": ("m10_snail", "m10_spider"),
    "M11": ("m11_base", "m11_cover", "m11_seed"),
    "M12": ("m12_tree", "m12_cane", "m12_tie", "m12_seed", "m12_post"),
    "M13": ("m13_dock", "m13_trees", "m13_keystone"),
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
    - Articulated polar A-frame rig along South wall: Dual-Locked East turntable base (1.151, 0.058),
      swiveling pilot chair, sliding red Scan Marker (starts at 0.625, 0.058) riding on smooth boat studs,
      twin 26.4 cm folding 32L cable bars lifting the level Drone (starts at 0.888, 0.058).
    - Separate angled LiDAR map flipper at (1.052, 0.229), yaw = +29 deg, with open U-frame and rounded
      nose capsule so a horizontal blade flips it cleanly over the printed Survey Area.
    """
    xw, yw = _mat_xy(0.625, 0.058)
    xe, ye = _mat_xy(1.151, 0.058)
    xl, yl = _mat_xy(1.052, 0.229)
    mid_x = (xw + xe) / 2.0
    half_span = (xe - xw) / 2.0
    _ = ye

    h_w = ctx.has_asm("m01_west_anchor")
    h_e = ctx.has_asm("m01_east_turntable")
    h_ch = ctx.has_asm("m01_chair")
    h_bb = ctx.has_asm("m01_bar_b")
    h_ba = ctx.has_asm("m01_bar_a")
    h_d = ctx.has_asm("m01_drone")
    h_lb = ctx.has_asm("m01_lidar_base")
    h_lm = ctx.has_asm("m01_lidar_map")

    v_e = ctx.asm_xml("m01_east_turntable", "m01_et", pos=f"{half_span:.4f} 0 0")
    v_ch = ctx.asm_xml("m01_chair", "m01_et_ch", pos="0 0 0", indent="        ")
    v_w = ctx.asm_xml("m01_west_anchor", "m01_wa", pos="0 0 0", indent="          ")
    v_bb = ctx.asm_xml("m01_bar_b", "m01_bb", pos="0 0 0", indent="          ")
    v_d = ctx.asm_xml("m01_drone", "m01_dr", pos="0 0 0", indent="            ")
    v_ba = ctx.asm_xml("m01_bar_a", "m01_ba", pos="0 0 0", indent="            ")
    v_lb = ctx.asm_xml("m01_lidar_base", "m01_lb", pos="0 0 0")
    v_lm = ctx.asm_xml("m01_lidar_map", "m01_lm", pos="0 0 0", indent="        ")

    return f"""
    <!-- Mission 01: Drone Survey (Polar A-Frame Linkage + Turntable + Separate LiDAR Map) -->
    <body name="m01_track_base" pos="{mid_x:.4f} {yw:.4f} 0.0">
      <!-- Dual-Locked East 4x4 turntable base -->
      <geom name="m01_east_turntable" type="cylinder" pos="{half_span:.4f} 0 0.004" size="0.032 0.004" {ctx.appearance("0.45 0.47 0.50 1", h_e)}/>{v_e}
      <!-- Rotating Pilot Chair on turntable (vertical Z yaw) -->
      <body name="m01_chair" pos="{half_span:.4f} 0 0.0080">
        <joint name="m01_chair_yaw" type="hinge" axis="0 0 1" range="-2.96 2.96" damping="0.04" frictionloss="0.025" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0 0 0.016" mass="0.045" diaginertia="0.00004 0.00004 0.00005"/>
        <geom name="m01_operator" type="cylinder" pos="0.004 0 0.024" size="0.022 0.022" {ctx.appearance("0.95 0.80 0.12 1", h_ch)}/>{v_ch}
        <!-- Sliding Red Scan Marker on smooth boat studs (radial slide folds A-frame & lifts drone) -->
        <body name="m01_scan_marker" pos="{-2.0 * half_span:.4f} 0 -0.0080">
          <joint name="m01_marker_slide" type="slide" axis="1 0 0" range="0.0 0.42" damping="0.30" frictionloss="0.32" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
          <inertial pos="0 0 0.015" mass="0.036" diaginertia="0.00002 0.00002 0.00003"/>
          <geom name="m01_west_anchor" type="box" pos="0 0 0.016" size="0.024 0.020 0.014" {ctx.appearance("0.82 0.14 0.12 1", h_w)} friction="0.15 0.005 0.001"/>{v_w}
        </body>
        <!-- East twin 32L cable bars (fold upward via quartic <equality> coupling to m01_marker_slide) -->
        <body name="m01_bar_b" pos="0 0 0.0072">
          <joint name="m01_bar_b_hinge" type="hinge" axis="0 1 0" range="0.0 1.45" damping="0.01"/>
          <inertial pos="-0.13 0 0.005" mass="0.016" diaginertia="0.00002 0.00010 0.00010"/>
          <geom name="m01_bar_b_rail_s" type="box" pos="{-0.5 * half_span:.4f} -0.028 0.010" size="{0.5 * half_span:.4f} 0.003 0.003" {ctx.appearance("0.12 0.12 0.14 1", h_bb or ctx.ref_mode, ray_visible=False)} contype="0" conaffinity="0"/>
          <geom name="m01_bar_b_rail_n" type="box" pos="{-0.5 * half_span:.4f}  0.028 0.010" size="{0.5 * half_span:.4f} 0.003 0.003" {ctx.appearance("0.12 0.12 0.14 1", h_bb or ctx.ref_mode, ray_visible=False)} contype="0" conaffinity="0"/>{v_bb}
          <!-- Level Drone carriage at A-frame apex -->
          <body name="m01_drone" pos="{-half_span:.4f} 0 0.0098">
            <joint name="m01_drone_hinge" type="hinge" pos="0 0 0.0094" axis="0 1 0" range="-1.50 0.10" damping="0.005"/>
            <inertial pos="0 0 0.006" mass="0.032" diaginertia="0.00002 0.00002 0.00003"/>
            <geom name="m01_drone_core" type="box" pos="0 0 0.007" size="0.024 0.024 0.012" {ctx.appearance("0.92 0.92 0.94 1", h_d)}/>
            <geom name="m01_drone_skid" type="box" pos="0 0 -0.014" size="0.008 0.008 0.010" {ctx.appearance("0.22 0.65 0.92 1", h_d)}/>
            <geom name="m01_rotor_1" type="cylinder" pos=" 0.018  0.018 0.014" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)}/>
            <geom name="m01_rotor_2" type="cylinder" pos="-0.018  0.018 0.014" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)}/>
            <geom name="m01_rotor_3" type="cylinder" pos=" 0.018 -0.018 0.014" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)}/>
            <geom name="m01_rotor_4" type="cylinder" pos="-0.018 -0.018 0.014" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)}/>{v_d}
          </body>
          <!-- West twin 32L cable bars (fold down to meet sliding Red Scan Marker) -->
          <body name="m01_bar_a" pos="{-half_span:.4f} 0 0.0192">
            <joint name="m01_bar_a_hinge" type="hinge" axis="0 -1 0" range="0.0 2.90" damping="0.005"/>
            <inertial pos="-0.13 0 -0.010" mass="0.016" diaginertia="0.00002 0.00010 0.00010"/>
            <geom name="m01_bar_a_rail_s" type="box" pos="{-0.5 * half_span:.4f} -0.020 -0.010" size="{0.5 * half_span:.4f} 0.003 0.003" {ctx.appearance("0.12 0.12 0.14 1", h_ba or ctx.ref_mode, ray_visible=False)} contype="0" conaffinity="0"/>
            <geom name="m01_bar_a_rail_n" type="box" pos="{-0.5 * half_span:.4f}  0.020 -0.010" size="{0.5 * half_span:.4f} 0.003 0.003" {ctx.appearance("0.12 0.12 0.14 1", h_ba or ctx.ref_mode, ray_visible=False)} contype="0" conaffinity="0"/>{v_ba}
          </body>
        </body>
      </body>
    </body>
    <!-- Mission 01: Separate Angled LiDAR Map Flipper (open U-frame + rounded capsule nose) -->
    <body name="m01_lidar_base" pos="{xl:.4f} {yl:.4f} 0.0" euler="0 0 0.50">
      <geom name="m01_lidar_foot_l" type="box" pos="-0.042 0.041 0.010" size="0.008 0.009 0.010" {ctx.appearance("0.34 0.36 0.38 1", h_lb)}/>
      <geom name="m01_lidar_foot_r" type="box" pos=" 0.042 0.041 0.010" size="0.008 0.009 0.010" {ctx.appearance("0.34 0.36 0.38 1", h_lb)}/>
      <geom name="m01_lidar_back"   type="box" pos=" 0.000 0.048 0.003" size="0.040 0.004 0.003" {ctx.appearance("0.34 0.36 0.38 1", h_lb)}/>{v_lb}
      <body name="m01_lidar_map" pos="0 0.024 0.023">
        <joint name="m01_lidar_joint" type="hinge" pos="0 0 -0.011" axis="-1 0 0" range="0.0 2.55" damping="0.003" frictionloss="0.003" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0 -0.024 -0.011" mass="0.026" diaginertia="0.000015 0.000015 0.000025"/>
        <geom name="m01_lidar_nose"  type="capsule" pos="0 -0.038  0.001" euler="0 1.5708 0" size="0.005 0.028" {ctx.appearance("0.86 0.62 0.16 1", h_lm)} friction="0.05 0.002 0.001"/>
        <geom name="m01_lidar_heel"  type="capsule" pos="0 -0.016 -0.008" euler="0 1.5708 0" size="0.005 0.028" {ctx.appearance("0.52 0.55 0.58 1", h_lm)} friction="0.05 0.002 0.001"/>
        <geom name="m01_lidar_plate" type="box"     pos="0 -0.025  0.003" size="0.032 0.015 0.005" {ctx.appearance("0.18 0.72 0.32 1", h_lm)} friction="0.05 0.002 0.001"/>{v_lm}
      </body>
    </body>
"""


def _mjcf_m01_drone_survey(ctx: _RenderCtx) -> str:
    """Mission 01: Drone Survey (Field Setup p. 3).
    - Exact pin-connected serial kinematic tree along South wall: Dual-Locked East turntable base
      (1.151, 0.058), swiveling pilot chair (+263.3 mm), twin 26.4 cm folding 32L cable bars lifting
      the level Drone from the exact apex pin (0, 0, 34.4 mm), and the red Scan Marker hinged at the
      exact West tan axle-pin (-263.048, 0, 12.0 mm).
    - Separate angled LiDAR map flipper at (1.052, 0.229), yaw = +29 deg, with open U-frame and rounded
      nose capsule so a horizontal blade flips it cleanly over the printed Survey Area.
    """
    xw, yw = _mat_xy(0.625, 0.058)
    xe, ye = _mat_xy(1.151, 0.058)
    xl, yl = _mat_xy(1.052, 0.229)
    mid_x = (xw + xe) / 2.0
    east_x = 0.2633
    _ = ye

    h_w = ctx.has_asm("m01_west_anchor")
    h_e = ctx.has_asm("m01_east_turntable")
    h_ch = ctx.has_asm("m01_chair")
    h_bb = ctx.has_asm("m01_bar_b")
    h_ba = ctx.has_asm("m01_bar_a")
    h_d = ctx.has_asm("m01_drone")
    h_lb = ctx.has_asm("m01_lidar_base")
    h_lm = ctx.has_asm("m01_lidar_map")

    v_e = ctx.asm_xml("m01_east_turntable", "m01_et", pos=f"{east_x:.4f} 0 0")
    v_ch = ctx.asm_xml("m01_chair", "m01_et_ch", pos="0 0 0", indent="        ")
    v_bb = ctx.asm_xml("m01_bar_b", "m01_bb", pos="0 0 0", indent="          ")
    v_d = ctx.asm_xml("m01_drone", "m01_dr", pos="0 0 0", indent="            ")
    v_ba = ctx.asm_xml("m01_bar_a", "m01_ba", pos="0 0 0", indent="            ")
    v_w = ctx.asm_xml("m01_west_anchor", "m01_wa", pos="0 0 0", indent="              ")
    v_lb = ctx.asm_xml("m01_lidar_base", "m01_lb", pos="0 0 0")
    v_lm = ctx.asm_xml("m01_lidar_map", "m01_lm", pos="0 0 0", indent="        ")

    return f"""
    <!-- Mission 01: Drone Survey (Exact Pin-Connected Serial A-Frame Linkage + Turntable + Separate LiDAR Map) -->
    <body name="m01_track_base" pos="{mid_x:.4f} {yw:.4f} 0.0">
      <!-- Dual-Locked East 4x4 turntable base -->
      <geom name="m01_east_turntable" type="cylinder" pos="{east_x:.4f} 0 0.004" size="0.032 0.004" {ctx.appearance("0.45 0.47 0.50 1", h_e)}/>{v_e}
      <!-- Rotating Pilot Chair on turntable (vertical Z yaw) -->
      <body name="m01_chair" pos="{east_x:.4f} 0 0.0080">
        <joint name="m01_chair_yaw" type="hinge" axis="0 0 1" range="-2.96 2.96" damping="0.04" frictionloss="0.025" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0 0 0.016" mass="0.045" diaginertia="0.00004 0.00004 0.00005"/>
        <geom name="m01_operator" type="cylinder" pos="0.004 0 0.024" size="0.022 0.022" {ctx.appearance("0.95 0.80 0.12 1", h_ch)}/>{v_ch}
        <!-- East twin 32L cable bars hinged at exact East pin (+263.3, 0, 15.2 mm) -->
        <body name="m01_bar_b" pos="0 0 0.0072">
          <joint name="m01_bar_b_hinge" type="hinge" axis="0 1 0" range="0.0 1.45" damping="0.030" frictionloss="0.024" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
          <inertial pos="-0.13165 0 0.0096" mass="0.002" diaginertia="0.000005 0.000025 0.000025"/>
          <site name="m01_apex_b_site" pos="-0.26330 0 0.01920" size="0.001" rgba="0 0 0 0"/>
          <geom name="m01_bar_b_rail_s" type="box" pos="{-0.5 * east_x:.4f} -0.028 0.010" size="{0.5 * east_x:.4f} 0.003 0.003" {ctx.appearance("0.12 0.12 0.14 1", h_bb or ctx.ref_mode, ray_visible=False)} contype="0" conaffinity="0"/>
          <geom name="m01_bar_b_rail_n" type="box" pos="{-0.5 * east_x:.4f}  0.028 0.010" size="{0.5 * east_x:.4f} 0.003 0.003" {ctx.appearance("0.12 0.12 0.14 1", h_bb or ctx.ref_mode, ray_visible=False)} contype="0" conaffinity="0"/>{v_bb}
          <!-- Level Drone carriage hinged at exact A-frame apex pin (0, 0, 34.4 mm) -->
          <body name="m01_drone" pos="-0.26330 0 0.01920">
            <joint name="m01_drone_hinge" type="hinge" axis="0 1 0" range="-1.60 0.20" damping="0.004"/>
            <inertial pos="0 0 -0.012" mass="0.007" diaginertia="0.000006 0.000006 0.000008"/>
            <site name="m01_apex_drone_site" pos="0 0 0" size="0.001" rgba="0 0 0 0"/>
            <geom name="m01_drone_core" type="box" pos="0 0 -0.0024" size="0.024 0.024 0.012" {ctx.appearance("0.92 0.92 0.94 1", h_d)} contype="0" conaffinity="1"/>
            <geom name="m01_drone_skid" type="box" pos="0 0 -0.0234" size="0.008 0.008 0.010" {ctx.appearance("0.22 0.65 0.92 1", h_d)} contype="0" conaffinity="1"/>
            <geom name="m01_rotor_1" type="cylinder" pos=" 0.018  0.018 0.0046" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)} contype="0" conaffinity="1"/>
            <geom name="m01_rotor_2" type="cylinder" pos="-0.018  0.018 0.0046" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)} contype="0" conaffinity="1"/>
            <geom name="m01_rotor_3" type="cylinder" pos=" 0.018 -0.018 0.0046" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)} contype="0" conaffinity="1"/>
            <geom name="m01_rotor_4" type="cylinder" pos="-0.018 -0.018 0.0046" size="0.009 0.004" {ctx.appearance("0.12 0.12 0.14 1", h_d)} contype="0" conaffinity="1"/>{v_d}
          </body>
          <!-- West twin 32L cable bars hinged at exact A-frame apex pin (0, 0, 34.4 mm) -->
          <body name="m01_bar_a" pos="-0.26330 0 0.01920">
            <joint name="m01_bar_a_hinge" type="hinge" axis="0 -1 0" range="0.0 2.95" damping="0.010"/>
            <inertial pos="-0.13152 0 -0.0112" mass="0.002" diaginertia="0.000005 0.000025 0.000025"/>
            <site name="m01_west_bar_site" pos="-0.263048 0 -0.022400" size="0.001" rgba="0 0 0 0"/>
            <geom name="m01_bar_a_rail_s" type="box" pos="{-0.5 * east_x:.4f} -0.020 -0.010" size="{0.5 * east_x:.4f} 0.003 0.003" {ctx.appearance("0.12 0.12 0.14 1", h_ba or ctx.ref_mode, ray_visible=False)} contype="0" conaffinity="0"/>
            <geom name="m01_bar_a_rail_n" type="box" pos="{-0.5 * east_x:.4f}  0.020 -0.010" size="{0.5 * east_x:.4f} 0.003 0.003" {ctx.appearance("0.12 0.12 0.14 1", h_ba or ctx.ref_mode, ray_visible=False)} contype="0" conaffinity="0"/>{v_ba}
            <!-- Red Scan Marker hinged directly on West tan axle-pins (-263.048, 0, 12.0 mm): zero pin separation! -->
            <body name="m01_scan_marker" pos="-0.263048 0 -0.022400">
              <joint name="m01_marker_hinge" type="hinge" axis="0 1 0" range="-0.25 1.85" damping="0.008"/>
              <inertial pos="0 0 0.003" mass="0.032" diaginertia="0.00002 0.00002 0.00003"/>
              <site name="m01_west_marker_site" pos="0 0 0" size="0.001" rgba="0 0 0 0"/>
              <geom name="m01_west_anchor" type="box" pos="-0.0005 0 0.0034" size="0.024 0.020 0.0134" {ctx.appearance("0.82 0.14 0.12 1", h_w)} priority="1" friction="0.12 0.005 0.001"/>{v_w}
            </body>
          </body>
        </body>
      </body>
    </body>
    <!-- Mission 01: Separate Angled LiDAR Map Flipper (open U-frame + rounded capsule nose) -->
    <body name="m01_lidar_base" pos="{xl:.4f} {yl:.4f} 0.0" euler="0 0 0.50">
      <geom name="m01_lidar_foot_l" type="box" pos="-0.042 0.041 0.010" size="0.008 0.009 0.010" {ctx.appearance("0.34 0.36 0.38 1", h_lb)}/>
      <geom name="m01_lidar_foot_r" type="box" pos=" 0.042 0.041 0.010" size="0.008 0.009 0.010" {ctx.appearance("0.34 0.36 0.38 1", h_lb)}/>
      <geom name="m01_lidar_back"   type="box" pos=" 0.000 0.048 0.003" size="0.040 0.004 0.003" {ctx.appearance("0.34 0.36 0.38 1", h_lb)}/>{v_lb}
      <body name="m01_lidar_map" pos="0 0.024 0.023">
        <joint name="m01_lidar_joint" type="hinge" pos="0 0 -0.011" axis="-1 0 0" range="0.0 2.55" damping="0.003" frictionloss="0.003" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0 -0.024 -0.011" mass="0.026" diaginertia="0.000015 0.000015 0.000025"/>
        <geom name="m01_lidar_nose"  type="capsule" pos="0 -0.038  0.001" euler="0 1.5708 0" size="0.005 0.028" {ctx.appearance("0.86 0.62 0.16 1", h_lm)} friction="0.05 0.002 0.001"/>
        <geom name="m01_lidar_heel"  type="capsule" pos="0 -0.016 -0.008" euler="0 1.5708 0" size="0.005 0.028" {ctx.appearance("0.52 0.55 0.58 1", h_lm)} friction="0.05 0.002 0.001"/>
        <geom name="m01_lidar_plate" type="box"     pos="0 -0.025  0.003" size="0.032 0.015 0.005" {ctx.appearance("0.18 0.72 0.32 1", h_lm)} friction="0.05 0.002 0.001"/>{v_lm}
      </body>
    </body>
"""


_M02_HOSE2_PTS_M: tuple[tuple[float, float, float], ...] = (
    (0.03164, 0.04231, 0.15265),
    (0.00931, 0.05504, 0.14970),
    (-0.01285, 0.05644, 0.14345),
    (-0.03173, 0.05141, 0.13628),
    (-0.04922, 0.03929, 0.12744),
    (-0.05639, 0.02165, 0.12007),
    (-0.04389, -0.00051, 0.11728),
)

_M02_HOSE3_PTS_M: tuple[tuple[float, float, float], ...] = (
    (0.04951, 0.01500, 0.14785),
    (0.06197, -0.00761, 0.14577),
    (0.06308, -0.03020, 0.14126),
    (0.05753, -0.04955, 0.13601),
    (0.04451, -0.06739, 0.12948),
    (0.02604, -0.07418, 0.12412),
    (0.00405, -0.06108, 0.12217),
)


def _mjcf_m02_hose_chain(
    ctx: _RenderCtx,
    hose_num: int,
    pts: tuple[tuple[float, float, float], ...],
    base_indent: str = "          ",
) -> str:
    """Builds a 6-link spring-preloaded 2-DOF flexible ribbed hose anchored at the top yellow T-connector."""
    yaw_sign = -1.0 if hose_num == 2 else 1.0
    srefs_z = (0.44, 0.38, 0.42, 0.58, 0.76, 0.30)
    srefs_p = (0.34, 0.30, 0.26, 0.20, 0.16, 0.10)

    def _rec(k: int, prev: tuple[float, float, float], indent: str) -> str:
        p = pts[k]
        p_next = pts[k + 1]
        rel = (p[0] - prev[0], p[1] - prev[1], p[2] - prev[2])
        seg = (p_next[0] - p[0], p_next[1] - p[1], p_next[2] - p[2])
        mid = (0.5 * seg[0], 0.5 * seg[1], 0.5 * seg[2])
        horiz_nrm = max(1e-6, math.hypot(seg[0], seg[1]))
        ax_px = seg[1] / horiz_nrm
        ax_py = -seg[0] / horiz_nrm
        key = f"m02_hose{hose_num}_{k + 1}"
        has_mesh = ctx.has_asm(key)
        mesh_xml = ctx.asm_xml(key, f"m02_tr_h{hose_num}_{k + 1}", pos="0 0 0", indent=indent + "  ")
        child_xml = (
            _rec(k + 1, p, indent + "  ")
            if k < 5
            else f'{indent}  <site name="m02_hose{hose_num}_tip_site" pos="{seg[0]:.5f} {seg[1]:.5f} {seg[2]:.5f}" size="0.001" rgba="0 0 0 0"/>'
        )
        return (
            f'{indent}<body name="{key}" pos="{rel[0]:.5f} {rel[1]:.5f} {rel[2]:.5f}">\n'
            f'{indent}  <joint name="{key}_jz" type="hinge" axis="0 0 1" limited="true" range="-1.65 1.65" stiffness="0.22" springref="{yaw_sign * srefs_z[k]:.4f}" damping="0.016"/>\n'
            f'{indent}  <joint name="{key}_jp" type="hinge" axis="{ax_px:.5f} {ax_py:.5f} 0" limited="true" range="-1.35 1.15" stiffness="0.24" springref="{srefs_p[k]:.4f}" damping="0.018"/>\n'
            f'{indent}  <inertial pos="{mid[0]:.5f} {mid[1]:.5f} {mid[2]:.5f}" mass="0.0012" diaginertia="0.0000004 0.0000004 0.0000004"/>\n'
            f'{indent}  <geom name="{key}_seg" type="capsule" fromto="0 0 0 {seg[0]:.5f} {seg[1]:.5f} {seg[2]:.5f}" '
            f'size="0.0032" {ctx.appearance("0.62 0.86 0.22 1", has_mesh, ray_visible=False)} contype="0" conaffinity="0"/>'
            f"{mesh_xml}\n"
            f"{child_xml}\n"
            f"{indent}</body>"
        )

    return _rec(0, (0.0, 0.0, 0.0), base_indent)


def _mjcf_m02_exploding_seeds(ctx: _RenderCtx) -> str:
    """Mission 02: Exploding Seeds (Field Setup p. 4, Instructions-02.pdf steps 17-35).
    Exact wireframe: mat_x=0.636, mat_y=0.541 (87x86 mm base, rotated ~45 deg).
    - Rigid lime-green stalk + angled 6L bright-green bar (`m02_base`, `m02_trigger`).
    - Two spring-preloaded 6-link flexible lime-green ribbed hoses (`m02_hose2_1..6`, `m02_hose3_1..6`)
      anchored at the top yellow T-connector and attached to `m02_seed_2` and `m02_seed_3`.
    - Coaxial withdrawing deadbolt + over-center toggle snaps all 3 seeds free from any 360-deg push,
      upward lift, or stalk jar; `m02_seed_1` drops free onto the mat while `m02_seed_2/3` spring outward
      into suspended side arches.
    """
    x, y = _mat_xy(0.636, 0.541)
    h_b = ctx.has_asm("m02_base")
    h_t = ctx.has_asm("m02_trigger")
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
    hoses_xml = (
        _mjcf_m02_hose_chain(ctx, 2, _M02_HOSE2_PTS_M)
        + "\n"
        + _mjcf_m02_hose_chain(ctx, 3, _M02_HOSE3_PTS_M)
    )
    g2_attr = ' group="2"' if ctx.ref_mode else ""

    seed_positions = (
        (x - 0.00413, y - 0.03011, 0.09174),
        (x - 0.02934, y - 0.01537, 0.11728),
        (x - 0.01051, y - 0.04621, 0.12217),
    )

    # Exact 6L angled bar frame in world-aligned latch coordinates (origin = (x, y, 0.058))
    root = np.array([0.00000, -0.01122, 0.05080], dtype=np.float64)
    u_bar = np.array([-0.61403, -0.60340, 0.50879], dtype=np.float64)
    u_bar /= float(np.linalg.norm(u_bar))
    e_nw = np.array([-u_bar[1], u_bar[0], 0.0], dtype=np.float64)
    e_nw /= float(np.linalg.norm(e_nw))
    if e_nw[0] > 0.0:
        e_nw = -e_nw
    e_up = np.cross(u_bar, e_nw)
    if e_up[2] < 0.0:
        e_up = -e_up

    def _rail_xml(name: str, bit: int, offset_vec: np.ndarray, t0: float, t1: float) -> str:
        p0 = root + t0 * u_bar + offset_vec
        p1 = root + t1 * u_bar + offset_vec
        return (
            f'        <geom name="{name}" type="capsule" '
            f'fromto="{p0[0]:.5f} {p0[1]:.5f} {p0[2]:.5f} {p1[0]:.5f} {p1[1]:.5f} {p1[2]:.5f}" '
            f'size="0.0018" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="{bit}" condim="1" '
            f'solref="0.002 1" solimp="0.99 0.999 0.0001"/>'
        )

    d_off = 0.0052
    rails: list[str] = []
    for idx, bit, tmax in ((2, 16, 0.0320), (3, 32, 0.0420)):
        for k_ang in range(8):
            ang = k_ang * (math.pi / 4.0)
            off = d_off * (math.cos(ang) * e_nw + math.sin(ang) * e_up)
            rails.append(_rail_xml(f"m02_r{idx}_{k_ang}", bit, off, 0.002, tmax))
    rails_str = "\n".join(rails)

    p_stop2 = root + 0.0298 * u_bar
    p_stop3 = root + 0.0394 * u_bar
    p_ne2 = root + 0.0185 * u_bar
    p_ne3 = root + 0.0280 * u_bar
    cx1, cy1, cz1 = -0.00983, -0.02087, 0.05894

    return f"""
    <!-- Mission 02: Exploding Seeds (Pre-Loaded Spring Hoses on Seeds 2 & 3, Untethered Seed 1) -->
    <body name="m02_stalk_base" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 0.785">
      <geom name="m02_foot" type="box" pos="0 0 0.005" size="0.028 0.034 0.005" {ctx.appearance("0.46 0.48 0.50 1", h_b)} contype="0" conaffinity="1"/>
      <geom name="m02_stem" type="box" pos="0.016 -0.016 0.036" size="0.009 0.009 0.028" {ctx.appearance("0.56 0.80 0.22 1", h_b)} contype="0" conaffinity="1"/>
      <site name="m02_toggle_anchor" pos="0.030 0.000 0.0610" size="0.001" rgba="0 0 0 0"/>{v_b}
      <!-- Welded rigid stalk body (never separates from gray 5x7 base!) -->
      <body name="m02_trigger" pos="0 0 0.058">
        <geom name="m02_stalk_post" type="cylinder" pos="0.016 -0.016 0.030" size="0.009 0.030" {ctx.appearance("0.56 0.80 0.22 1", h_t)} contype="0" conaffinity="1"/>
        <!-- World-aligned mount for the two 6-link spring-preloaded lime-green ribbed hoses -->
        <body name="m02_hose_mount" pos="0 0 -0.058" euler="0 0 -0.785">
{hoses_xml}
        </body>{v_t}
      </body>
      <!-- Over-center toggle tumbler (fires once nudged past dead-center, zero idle drift) -->
      <body name="m02_tumbler" pos="0 0 0.058">
        <joint name="m02_tumbler_joint" type="hinge" axis="0 -1 0" limited="true" range="0.0 1.45" damping="0.003" frictionloss="0.002" solreffriction="0.002 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="-0.010 0 0" mass="0.005" diaginertia="0.000002 0.000002 0.000002"/>
        <site name="m02_toggle_arm" pos="-0.020 0.000 0.000" size="0.001" rgba="0 0 0 0"/>
      </body>
      <!-- Coaxial withdrawing 6L bar deadbolt holding S2 & S3 rings against hose spring tension -->
      <body name="m02_release_latch" pos="0 0 0.058" euler="0 0 -0.785">
        <joint name="m02_trigger_joint" type="slide" axis="0.61403 0.60340 -0.50879" limited="true" range="0.0 0.044" damping="0.06"/>
        <inertial pos="-0.015 -0.026 0.063" mass="0.002" diaginertia="0.000001 0.000001 0.000001"/>
{rails_str}
      </body>
      <!-- Purely horizontal NE carrier (decouples S1 weight from toggle; carries S1 perch + stalk jar + NE poke tabs) -->
      <body name="m02_s1_carrier" pos="0 0 0.058" euler="0 0 -0.785">
        <joint name="m02_s1_carrier_joint" type="slide" axis="0.70711 0.70711 0" limited="true" range="0.0 0.056" damping="0.04"/>
        <inertial pos="{cx1:.5f} {cy1:.5f} {cz1 - 0.0046:.5f}" mass="0.002" diaginertia="0.000001 0.000001 0.000001"/>
        <geom name="m02_s1_perch" type="box" pos="{cx1:.5f} {cy1:.5f} {cz1 - 0.0046:.5f}" size="0.0160 0.0160 0.0012" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="8" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
        <geom name="m02_stem_jar" type="box" pos="-0.018 -0.018 -0.026" euler="0 0 0.7854" size="0.014 0.020 0.008" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="1" friction="0.08 0.002 0.001"/>
        <geom name="m02_ne_s2" type="box" pos="{p_ne2[0]:.5f} {p_ne2[1]:.5f} {p_ne2[2]:.5f}" euler="0 0 0.7854" size="0.0012 0.0055 0.0055" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="16" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
        <geom name="m02_ne_s3" type="box" pos="{p_ne3[0]:.5f} {p_ne3[1]:.5f} {p_ne3[2]:.5f}" euler="0 0 0.7854" size="0.0012 0.0055 0.0055" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="32" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
      </body>
      <!-- Downward-retracting cam (no conaffinity="1" geoms so it clears table_surface freely) -->
      <body name="m02_cam_down" pos="0 0 0.058" euler="0 0 -0.785">
        <joint name="m02_cam_down_joint" type="slide" axis="0 0 -1" limited="true" range="0.0 0.098" damping="0.02"/>
        <inertial pos="-0.010 -0.021 0.054" mass="0.001" diaginertia="0.000001 0.000001 0.000001"/>
        <geom name="m02_stop_s2" type="box" pos="{p_stop2[0]:.5f} {p_stop2[1]:.5f} {p_stop2[2]:.5f}" euler="0 0 0.7854" size="0.0012 0.0055 0.0055" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="16" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
        <geom name="m02_stop_s3" type="box" pos="{p_stop3[0]:.5f} {p_stop3[1]:.5f} {p_stop3[2]:.5f}" euler="0 0 0.7854" size="0.0012 0.0055 0.0055" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="32" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
        <geom name="m02_saucer_px" type="box" pos="{cx1 + 0.0074:.5f} {cy1:.5f} {cz1 - 0.0006:.5f}" euler="0 -0.7854 0" size="0.0100 0.0130 0.0010" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="4" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
        <geom name="m02_saucer_nx" type="box" pos="{cx1 - 0.0074:.5f} {cy1:.5f} {cz1 - 0.0006:.5f}" euler="0  0.7854 0" size="0.0100 0.0130 0.0010" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="4" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
        <geom name="m02_saucer_py" type="box" pos="{cx1:.5f} {cy1 + 0.0074:.5f} {cz1 - 0.0006:.5f}" euler=" 0.7854 0 0" size="0.0130 0.0100 0.0010" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="4" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
        <geom name="m02_saucer_ny" type="box" pos="{cx1:.5f} {cy1 - 0.0074:.5f} {cz1 - 0.0006:.5f}" euler="-0.7854 0 0" size="0.0130 0.0100 0.0010" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="4" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
      </body>
      <!-- Upward-lift cam tab above S1 ring -->
      <body name="m02_cam_up" pos="0 0 0.058" euler="0 0 -0.785">
        <joint name="m02_cam_up_joint" type="slide" axis="0 0 1" limited="true" range="0.0 0.045" damping="0.02"/>
        <inertial pos="-0.010 -0.021 0.064" mass="0.001" diaginertia="0.000001 0.000001 0.000001"/>
        <geom name="m02_ceil_s1" type="box" pos="{cx1:.5f} {cy1:.5f} {cz1 + 0.0046:.5f}" size="0.0120 0.0120 0.0010" rgba="0 0 0 0"{g2_attr} contype="0" conaffinity="64" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
      </body>
    </body>
    <!-- 3 Heavy Compound-Collider Brown Seed Pods (collide with each other & all structures via contype=1 conaffinity=1) -->
    <body name="m02_seed_1" pos="{seed_positions[0][0]:.5f} {seed_positions[0][1]:.5f} {seed_positions[0][2]:.5f}">
      <freejoint name="m02_seed_1_fj"/>
      <inertial pos="0 0 0" mass="0.055" diaginertia="0.000018 0.000018 0.000008"/>
      <geom name="m02_seed_1_geom" type="box" pos="0.0051 -0.0052 -0.0167" size="0.0102 0.0102 0.0128" {ctx.appearance("0.48 0.24 0.12 1", h_s)} priority="1" contype="1" conaffinity="1" condim="4" friction="0.95 0.030 0.020" solref="0.004 1.15" solimp="0.98 0.995 0.0005"/>
      <geom name="m02_seed_1_stem" type="box" pos="-0.0065 0.0065 0.0135" size="0.0038 0.0038 0.0145" {ctx.appearance("0.48 0.24 0.12 1", h_s)} priority="1" contype="1" conaffinity="1" condim="4" friction="0.45 0.010 0.005" solref="0.004 1.15" solimp="0.98 0.995 0.0005"/>
      <geom name="m02_seed_1_ring" type="sphere" pos="-0.00570 0.00924 0.02520" size="0.0034" rgba="0 0 0 0"{g2_attr} contype="76" conaffinity="0" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>{v_s1}
    </body>
    <body name="m02_seed_2" pos="{seed_positions[1][0]:.5f} {seed_positions[1][1]:.5f} {seed_positions[1][2]:.5f}">
      <freejoint name="m02_seed_2_fj"/>
      <inertial pos="0 0 0" mass="0.055" diaginertia="0.000012 0.000012 0.000016"/>
      <site name="m02_seed_2_socket_site" pos="-0.01455 0.01486 0.0" size="0.001" rgba="0 0 0 0"/>
      <geom name="m02_seed_2_geom" type="box" pos="-0.0060 0.0060 0.0" euler="0 0 -0.7854" size="0.0125 0.0102 0.0118" {ctx.appearance("0.48 0.24 0.12 1", h_s)} priority="1" contype="1" conaffinity="1" condim="4" friction="0.95 0.030 0.020" solref="0.004 1.15" solimp="0.98 0.995 0.0005"/>
      <geom name="m02_seed_2_stem" type="box" pos="0.0085 -0.0065 0.0025" euler="0 0 -0.7854" size="0.0080 0.0040 0.0045" {ctx.appearance("0.48 0.24 0.12 1", h_s)} priority="1" contype="1" conaffinity="1" condim="4" friction="0.45 0.010 0.005" solref="0.004 1.15" solimp="0.98 0.995 0.0005"/>
      <geom name="m02_seed_2_ring" type="sphere" pos="0.01411 -0.01081 0.00413" size="0.0034" rgba="0 0 0 0"{g2_attr} contype="16" conaffinity="0" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>{v_s2}
    </body>
    <body name="m02_seed_3" pos="{seed_positions[2][0]:.5f} {seed_positions[2][1]:.5f} {seed_positions[2][2]:.5f}">
      <freejoint name="m02_seed_3_fj"/>
      <inertial pos="0 0 0" mass="0.055" diaginertia="0.000012 0.000012 0.000016"/>
      <site name="m02_seed_3_socket_site" pos="0.01456 -0.01487 0.0" size="0.001" rgba="0 0 0 0"/>
      <geom name="m02_seed_3_geom" type="box" pos="0.0060 -0.0060 0.0" euler="0 0 -0.7854" size="0.0125 0.0102 0.0118" {ctx.appearance("0.48 0.24 0.12 1", h_s)} priority="1" contype="1" conaffinity="1" condim="4" friction="0.95 0.030 0.020" solref="0.004 1.15" solimp="0.98 0.995 0.0005"/>
      <geom name="m02_seed_3_stem" type="box" pos="-0.0065 0.0085 0.0025" euler="0 0 -0.7854" size="0.0080 0.0040 0.0045" {ctx.appearance("0.48 0.24 0.12 1", h_s)} priority="1" contype="1" conaffinity="1" condim="4" friction="0.45 0.010 0.005" solref="0.004 1.15" solimp="0.98 0.995 0.0005"/>
      <geom name="m02_seed_3_ring" type="sphere" pos="-0.01062 0.01423 0.00413" size="0.0034" rgba="0 0 0 0"{g2_attr} contype="32" conaffinity="0" condim="1" solref="0.002 1" solimp="0.99 0.999 0.0001"/>{v_s3}
    </body>
"""


def _mjcf_m03_flip_the_rock(ctx: _RenderCtx) -> str:
    """Mission 03: Flip the Rock (Field Setup p. 5).
    Official pose: mat_x=0.0730, mat_y=0.6681 (world 0.2540, 0.6681), heading=181 deg.
    Two red levers sit on the South face toward the Left Launch Area; pulling them South flips
    the rock via the Book 3 four-bar linkage, withdrawing the prop finger so the NW lime Research
    Flag drops flat onto the mat permanently (20 pts). Pushing the flipped rock North returns it
    to 0 deg (+10 bonus = 30 pts).
    """
    x, y = _mat_xy(0.0730, 0.6681)
    h_b = ctx.has_asm("m03_base")
    h_lk = ctx.has_asm("m03_link")
    h_r = ctx.has_asm("m03_rock")
    h_lv = ctx.has_asm("m03_levers") or ctx.has_legacy("beam_11_red")
    h_fl = ctx.has_asm("m03_flag")

    v_b = ctx.asm_xml("m03_base", "m03_bs", pos="0 0 0")
    v_lk = ctx.asm_xml("m03_link", "m03_lk", pos="0 0 0", indent="        ")
    if h_r:
        v_r = ctx.asm_xml("m03_rock", "m03_rk", pos="0 0 0", indent="          ")
    else:
        v_r = ctx.legacy_xml("leaves_green", "m03_leaves", pos="0.0 0.022 0.016", indent="          ")
    v_lv = (
        ctx.asm_xml("m03_levers", "m03_lv", pos="0 0 0", indent="        ")
        if ctx.has_asm("m03_levers")
        else (
            ctx.legacy_xml("beam_11_red", "m03_fb1", pos="-0.052 0.008 0.014", indent="        ")
            + ctx.legacy_xml("beam_11_red", "m03_fb2", pos=" 0.052 0.008 0.014", indent="        ")
        )
    )
    v_fl = ctx.asm_xml("m03_flag", "m03_fl", pos="0 0 0", indent="        ")

    return f"""
    <!-- Mission 03: Flip the Rock (Official 181 deg heading; South red levers -> North rock flip) -->
    <body name="m03_base" pos="{x:.4f} {y:.4f} 0.0">
      <geom name="m03_lime_frame" type="box" pos="0.000 0.002 0.006" size="0.066 0.028 0.006" {ctx.appearance("0.58 0.80 0.22 1", h_b)} contype="0" conaffinity="1"/>{v_b}
      <!-- Book 3 Four-Bar Linkage Rear Link (carries hinged mossy gray rock) -->
      <body name="m03_link" pos="0.0 0.0 0.0120">
        <joint name="m03_link_joint" type="hinge" axis="1 0 0" limited="true" range="-0.95 0.08" damping="0.001"/>
        <inertial pos="0 -0.013 0.008" mass="0.006" diaginertia="0.000002 0.000002 0.000002"/>{v_lk}
        <body name="m03_rock" pos="0.0 -0.0271 0.0170">
          <joint name="m03_rock_joint" type="hinge" axis="1 0 0" limited="true" range="-0.08 2.75" damping="0.004" frictionloss="0.002" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
          <inertial pos="0.0 0.0411 0.0125" mass="0.048" diaginertia="0.00002 0.00002 0.00003"/>
          <geom name="m03_rock_shell" type="box" pos="0.0 0.020 0.006" size="0.048 0.030 0.014" {ctx.appearance("0.52 0.54 0.56 1", h_r)} contype="2" conaffinity="3"/>{v_r}
        </body>
      </body>
      <!-- Two South Red Levers (pulled South toward Left Launch Area -> flips rock over via <equality><connect>) -->
      <body name="m03_levers" pos="0.0004 -0.0240 0.0440">
        <joint name="m03_levers_joint" type="hinge" axis="1 0 0" limited="true" range="0.0 1.80" damping="0.003" frictionloss="0.003" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0.0 0.004 0.014" mass="0.016" diaginertia="0.00001 0.00001 0.00001"/>
        <geom name="m03_lever_w" type="box" pos="-0.052 0.008 0.014" size="0.006 0.014 0.026" euler="0.35 0 0" {ctx.appearance("0.86 0.14 0.12 1", h_lv)} contype="0" conaffinity="1"/>
        <geom name="m03_lever_e" type="box" pos=" 0.052 0.008 0.014" size="0.006 0.014 0.026" euler="0.35 0 0" {ctx.appearance("0.86 0.14 0.12 1", h_lv)} contype="0" conaffinity="1"/>
        <!-- Prop finger holding NW lime research flag up until levers swing forward -->
        <geom name="m03_flag_prop" type="box" pos="-0.044 0.0510 -0.0160" size="0.006 0.0025 0.0040" rgba="0.86 0.14 0.12 0.0" contype="4" conaffinity="4" condim="1"/>{v_lv}
      </body>
      <!-- Separate NW Lime Research Flag (starts raised 50 deg; drops flat permanently when rock flips) -->
      <body name="m03_flag" pos="-0.0483 0.0152 0.0060">
        <joint name="m03_flag_joint" type="hinge" axis="-1 0 0" limited="true" range="0.0 0.90" damping="0.0015" frictionloss="0.0001"/>
        <inertial pos="0.004 0.010 0.012" mass="0.014" diaginertia="0.000004 0.000004 0.000004"/>
        <geom name="m03_flag_arm" type="box" pos="0.004 0.010 0.013" size="0.007 0.005 0.008" {ctx.appearance("0.58 0.80 0.22 1", h_fl)} contype="0" conaffinity="1"/>
        <geom name="m03_flag_tab" type="sphere" pos="0.004 0.0070 0.0220" size="0.0025" rgba="0.58 0.80 0.22 0.0" contype="4" conaffinity="4" condim="1"/>{v_fl}
      </body>
    </body>
"""

def _m04_piece_colliders(
    ctx: _RenderCtx,
    prefix: str,
    slot_idx: int,
    base_rgba: str,
    hide_vis: bool,
) -> tuple[str, tuple[float, float, float]]:
    """Emits base + 3-part open hollow nougat loop colliders aligned to the baked slot `.msh`."""
    if ctx.ref_mode:
        # Measured body-local base center/half-size and loop center/major-axis yaw per slot
        specs = {
            0: ((0.0120, -0.0240, -0.0010), (0.0160, 0.0420, 0.0110), (0.0256, 0.0149), -0.382),
            1: ((-0.0298, -0.0205, -0.0010), (0.0420, 0.0130, 0.0110), (0.0138, -0.0202), -1.562),
            2: ((-0.0227, 0.0100, -0.0010), (0.0160, 0.0420, 0.0110), (-0.0089, -0.0288), 0.389),
        }
        bpos, bsz, (lcx, lcy), lyaw = specs[slot_idx]
    else:
        bpos, bsz, (lcx, lcy), lyaw = ((0.0, 0.0, 0.0), (0.024, 0.018, 0.012), (0.0, 0.0), 1.5708)

    dx = float(np.cos(lyaw)) * 0.018
    dy = float(np.sin(lyaw)) * 0.018
    b_app = ctx.appearance(base_rgba, hide_vis)
    l_app = ctx.appearance("0.78 0.56 0.28 1", hide_vis)
    xml = "\n".join([
        f'      <geom name="{prefix}_base" type="box" pos="{bpos[0]:.4f} {bpos[1]:.4f} {bpos[2]:.4f}" '
        f'size="{bsz[0]:.4f} {bsz[1]:.4f} {bsz[2]:.4f}" {b_app} friction="0.5 0.005 0.001"/>',
        f'      <geom name="{prefix}_loop_l" type="box" pos="{lcx - dx:.4f} {lcy - dy:.4f} 0.0540" '
        f'euler="0 0 {lyaw:.4f}" size="0.0035 0.0045 0.0340" {l_app}/>',
        f'      <geom name="{prefix}_loop_r" type="box" pos="{lcx + dx:.4f} {lcy + dy:.4f} 0.0540" '
        f'euler="0 0 {lyaw:.4f}" size="0.0035 0.0045 0.0340" {l_app}/>',
        f'      <geom name="{prefix}_loop_top" type="box" pos="{lcx:.4f} {lcy:.4f} 0.0900" '
        f'euler="0 0 {lyaw:.4f}" size="0.0200 0.0045 0.0045" {l_app}/>',
    ])
    return xml, (bpos[0], bpos[1], 0.015)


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
    h_ns = ctx.has_asm("m04_nest")
    v_nest = ctx.asm_xml("m04_nest", "m04_nest", pos="0 0 0")
    v_l1 = ctx.asm_xml(leaf_key1, "m04_lf1", pos="0 0 0")
    v_l2 = ctx.asm_xml(leaf_key2, "m04_lf2", pos="0 0 0")
    v_kt = ctx.asm_xml(kat_key, "m04_kt", pos="0 0 0")
    c_l1, com_l1 = _m04_piece_colliders(ctx, "m04_leaf_1", leaf_slots[0], "0.14 0.62 0.26 1", h_lf)
    c_kt, com_kt = _m04_piece_colliders(ctx, "m04_katydid", layout, "0.22 0.76 0.30 1", h_kt)
    c_l2, com_l2 = _m04_piece_colliders(ctx, "m04_leaf_2", leaf_slots[1], "0.14 0.62 0.26 1", h_lf)
    slot_label = M04_SLOT_NAMES[layout]

    return f"""
    <!-- Mission 04: Lucky Leaves (layout={layout}:{slot_label}, 2 Removable Leaves + 1 Katydid) -->
    <body name="m04_nest_marker" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 -0.785">
      <geom name="m04_nest_spine" type="box" pos="0.0118 0.0000 0.0090" size="0.0042 0.0850 0.0090" {ctx.appearance("0.18 0.45 0.20 1", h_ns)} contype="0" conaffinity="1"/>
      <geom name="m04_nest_div_e" type="box" pos="-0.0250 0.0170 0.0090" size="0.0360 0.0028 0.0090" {ctx.appearance("0.18 0.45 0.20 1", h_ns)} contype="0" conaffinity="1"/>
      <geom name="m04_nest_div_w" type="box" pos="-0.0250 -0.0180 0.0090" size="0.0360 0.0028 0.0090" {ctx.appearance("0.18 0.45 0.20 1", h_ns)} contype="0" conaffinity="1"/>{v_nest}
    </body>
    <!-- Leaf 1 (slot {leaf_slots[0]}: {M04_SLOT_NAMES[leaf_slots[0]]}) -->
    <body name="m04_leaf_1" pos="{x + l1_dx:.4f} {y + l1_dy:.4f} 0.014" euler="0 0 {l1_yaw:.4f}">
      <freejoint name="m04_leaf_1_fj"/>
      <inertial pos="{com_l1[0]:.4f} {com_l1[1]:.4f} {com_l1[2]:.4f}" mass="0.028" diaginertia="0.00002 0.00002 0.00002"/>
{c_l1}{v_l1}
    </body>
    <!-- Katydid (slot {layout}: {slot_label} — bonus requires leaving katydid in starting position) -->
    <body name="m04_katydid" pos="{x + kat_dx:.4f} {y + kat_dy:.4f} 0.014" euler="0 0 {kat_yaw:.4f}">
      <freejoint name="m04_katydid_fj"/>
      <inertial pos="{com_kt[0]:.4f} {com_kt[1]:.4f} {com_kt[2]:.4f}" mass="0.028" diaginertia="0.00002 0.00002 0.00002"/>
{c_kt}{v_kt}
    </body>
    <!-- Leaf 2 (slot {leaf_slots[1]}: {M04_SLOT_NAMES[leaf_slots[1]]}) -->
    <body name="m04_leaf_2" pos="{x + l2_dx:.4f} {y + l2_dy:.4f} 0.014" euler="0 0 {l2_yaw:.4f}">
      <freejoint name="m04_leaf_2_fj"/>
      <inertial pos="{com_l2[0]:.4f} {com_l2[1]:.4f} {com_l2[2]:.4f}" mass="0.028" diaginertia="0.00002 0.00002 0.00002"/>
{c_l2}{v_l2}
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
      <geom name="m05_gray_frame" type="box" pos="0 0.004 0.028" size="0.020 0.016 0.028" {ctx.appearance("0.54 0.56 0.58 1", h_fr)}/>
      <geom name="m05_brown_base" type="box" pos="0 -0.010 0.014" size="0.018 0.014 0.014" {ctx.appearance("0.46 0.26 0.14 1", h_b)}/>{v_b}
      <body name="m05_root_arm" pos="0.006 0.004 0.068">
        <joint name="m05_root_joint" type="hinge" pos="-0.006 -0.020 0.016" axis="-1 0 0" range="-0.05 2.70" damping="0.010" frictionloss="0.020" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="-0.008 -0.046 0.004" mass="0.038" diaginertia="0.00003 0.00003 0.00002"/>
        <geom name="m05_brown_arm" type="box" pos="-0.002 -0.050 -0.008" size="0.009 0.030 0.028" {ctx.appearance("0.48 0.28 0.14 1", h_bm)}/>
        <!-- Lower & upper red push-ball actuators facing South -->
        <geom name="m05_red_rod" type="capsule" pos="-0.010 -0.052 -0.020" size="0.007 0.018" euler="1.5708 0 0" {ctx.appearance("0.86 0.14 0.12 1", h_arm)}/>
        <geom name="m05_red_ball" type="sphere" pos="-0.010 -0.070 -0.020" size="0.011" {ctx.appearance("0.92 0.16 0.14 1", h_arm)}/>
        <geom name="m05_red_ball_2" type="sphere" pos="-0.038 -0.052 0.010" size="0.011" {ctx.appearance("0.92 0.16 0.14 1", h_arm)}/>{v_arm}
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
      <geom name="m06_m07_plate" type="box" pos="0 0 0.007" size="0.088 0.048 0.007" {ctx.appearance("0.46 0.48 0.50 1", h_plt)} contype="0" conaffinity="1"/>{v_plt}"""]

    if include_m06:
        h_nst = ctx.has_asm("m06_nest")
        h_gr = ctx.has_asm("m06_gear_wheel") or ctx.has_legacy("gear_24_gray")
        h_cs = ctx.has_asm("m06_camshaft")
        h_ant = ctx.has_asm("m06_ant")

        v_nst = ctx.asm_xml("m06_nest", "m06_nst", pos="0 0 0")
        v_gr = (
            ctx.asm_xml("m06_gear_wheel", "m06_gw", pos="0 0 0", indent="        ")
            if ctx.has_asm("m06_gear_wheel")
            else ctx.legacy_xml("gear_24_gray", "m06_gear", pos="0 0 0", indent="        ")
        )
        v_cs = ctx.asm_xml("m06_camshaft", "m06_cs", pos="0 0 0", indent="        ")
        v_ant = ctx.asm_xml("m06_ant", "m06_ant", pos="0 0 0", indent="        ")

        leaf_specs = (
            (1, -0.0361, -0.0030, "0.14 0.68 0.28 1"),
            (2, -0.0248,  0.00835, "0.95 0.52 0.12 1"),
            (3, -0.0078,  0.0253, "0.95 0.82 0.14 1"),
            (4,  0.0035,  0.0366, "0.94 0.94 0.94 1"),
        )
        leaf_chunks: list[str] = []
        for idx, lx, ly, lrgba in leaf_specs:
            fkey = f"m06_frag_{idx}"
            h_fg = ctx.has_asm(fkey)
            v_fg = ctx.asm_xml(fkey, f"m06_fg{idx}", pos="0 0 0", indent="        ")
            leaf_chunks.append(f"""
      <body name="m06_leaf_{idx}" pos="{lx:.5f} {ly:.5f} 0.0600">
        <joint name="m06_leaf_{idx}_lift" type="slide" axis="0 0 1" range="0.0 0.060" damping="0.004"/>
        <joint name="m06_leaf_{idx}_tip" type="hinge" pos="0 0 -0.024" axis="-0.7071 -0.7071 0" range="0.0 1.85" stiffness="0.004" springref="1.55" damping="0.0006"/>
        <inertial pos="0 0 0.012" mass="0.006" diaginertia="0.000002 0.000002 0.000001"/>
        <geom name="m06_leaf_{idx}_stem" type="box" pos="0 0 0.015" euler="0 0 0.7854" size="0.0045 0.009 0.036" {ctx.appearance(lrgba, h_fg)} contype="0" conaffinity="1"/>
        <geom name="m06_leaf_{idx}_tab" type="sphere" pos="-0.00247 0.00247 -0.0040" size="0.0020" rgba="0 0 0 0" contype="4" conaffinity="4" friction="0.01 0.001 0.001"/>
        <geom name="m06_leaf_{idx}_foot" type="sphere" pos="0 0 -0.0220" size="0.0040" rgba="0 0 0 0" contype="2" conaffinity="2" solref="0.008 0.65" friction="0.01 0.001 0.001"/>{v_fg}
      </body>""")
        leaves_xml = "".join(leaf_chunks)

        parts.append(f"""
      <!-- M06: Tan Leafcutter Nest Tunnel (West half of combined model, diagonal rack channel open) -->
      <geom name="m06_nest_wall_l" type="box" pos="-0.052  0.022 0.034" size="0.026 0.012 0.030" euler="0 0 0.785" {ctx.appearance("0.82 0.72 0.54 1", h_nst)} contype="0" conaffinity="1"/>
      <geom name="m06_nest_wall_r" type="box" pos="-0.012 -0.052 0.034" size="0.018 0.006 0.028" euler="0 0 0.785" {ctx.appearance("0.82 0.72 0.54 1", h_nst)} contype="0" conaffinity="1"/>
      <geom name="m06_nest_roof"   type="box" pos="-0.018  0.015 0.062" size="0.034 0.034 0.008" euler="0 0 0.785" {ctx.appearance("0.86 0.76 0.58 1", h_nst)} contype="0" conaffinity="1"/>{v_nst}
      <!-- Keeper rail holding leaf tabs inside roof slots until bounced too high by a fast slam -->
      <body name="m06_chimney_guard" pos="0 0 0">
        <geom name="m06_keeper_rail" type="box" pos="-0.02081 0.02181 0.0640" euler="0 0 0.7854" size="0.048 0.0015 0.0300" rgba="0 0 0 0" contype="4" conaffinity="4" friction="0.01 0.001 0.001"/>
      </body>
      <!-- Rotating 24-tooth Nest Gear (coupled via <equality><joint> to m06_ant_slide!) -->
      <body name="m06_gear" pos="-0.048 -0.042 0.036">
        <joint name="m06_gear_joint" type="hinge" pos="0.0124 0.0115 -0.0112" axis="0.7071 -0.7071 0" damping="0.00002"/>
        <inertial pos="0.009 0.015 -0.011" mass="0.006" diaginertia="0.000002 0.000002 0.000002"/>
        <geom name="m06_gear_disc" type="cylinder" pos="0.0124 0.0115 -0.0112" size="0.013 0.004" euler="1.5708 0 0.785" {ctx.appearance("0.64 0.66 0.68 1", h_gr, ray_visible=False)} contype="0" conaffinity="0"/>{v_gr}
      </body>
      <!-- Rotating Nest Camshaft (coupled visually via <equality><joint> to m06_ant_slide) -->
      <body name="m06_camshaft" pos="-0.0157 0.0174 0.0248">
        <joint name="m06_camshaft_joint" type="hinge" axis="0.7071 0.7071 0" damping="0.00002"/>
        <inertial pos="0 0 0" mass="0.006" diaginertia="0.000002 0.000002 0.000002"/>
        <geom name="m06_camshaft_bar" type="cylinder" pos="0 0 0" size="0.006 0.030" euler="1.5708 0 -0.7854" {ctx.appearance("0.42 0.44 0.46 1", h_cs, ray_visible=False)} contype="0" conaffinity="0"/>{v_cs}
      </body>
      <!-- 4 Articulated Colored Leaf Fragments (bounce gently inside nest; launch out on fast slam) -->{leaves_xml}
      <!-- White geared rack extending South-West toward Ant -->
      <geom name="m06_rack_rail" type="box" pos="-0.064 -0.072 0.012" size="0.010 0.045 0.006" euler="0 0 -0.45" {ctx.appearance("0.92 0.92 0.94 1", h_nst, ray_visible=False)} contype="0" conaffinity="0"/>
      <!-- Red Leafcutter Ant sliding along 45 deg rack into nest -->
      <body name="m06_ant" pos="{xa - x:.4f} {ya - y:.4f} 0.020">
        <joint name="m06_ant_slide" type="slide" axis="0.7071 0.7071 0" range="-0.01 0.085" damping="4.2" frictionloss="0.08" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0.004 0.014 0.014" mass="0.028" diaginertia="0.000015 0.000015 0.000015"/>
        <geom name="m06_ant_body" type="box" pos="0.004 0.014 0.014" size="0.018 0.020 0.016" {ctx.appearance("0.84 0.14 0.14 1", h_ant)}/>
        <geom name="m06_ant_rack" type="box" pos="0.036 0.042 0.000" size="0.042 0.009 0.004" euler="0 0 0.785" rgba="0.92 0.92 0.94 0.0"/>
        <geom name="m06_ant_leaf" type="box" pos="0.014 0.006 0.012" size="0.010 0.008 0.010" {ctx.appearance("0.14 0.68 0.28 1", h_ant, ray_visible=False)} contype="0" conaffinity="0"/>{v_ant}
        <!-- Traveling cam lobes (child body keeps m06_ant direct alignment bbox unchanged) -->
        <body name="m06_cam_rack" pos="0 0 0">
          <geom name="m06_cam_1" type="sphere" pos="0.05476 0.09086 0.0120" size="0.0140" rgba="0 0 0 0" contype="2" conaffinity="2" solref="0.008 0.65" friction="0.01 0.001 0.001"/>
          <geom name="m06_cam_2" type="sphere" pos="0.04415 0.08025 0.0120" size="0.0140" rgba="0 0 0 0" contype="2" conaffinity="2" solref="0.008 0.65" friction="0.01 0.001 0.001"/>
        </body>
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
      <!-- M07: White Humongous Fungus Mycelium Tower (East half, flips UP & OVER 64 mm North wall) -->
      <geom name="m07_tower_l" type="box" pos="0.046 0.000 0.058" size="0.006 0.016 0.050" {ctx.appearance("0.54 0.56 0.58 1", h_tw)} contype="0" conaffinity="1"/>
      <geom name="m07_tower_r" type="box" pos="0.077 0.000 0.058" size="0.006 0.016 0.050" {ctx.appearance("0.54 0.56 0.58 1", h_tw)} contype="0" conaffinity="1"/>{v_tw}
      <!-- Release Handle (194: m07-handle.ldr); pushing North OR pulling South unlatches web trap! -->
      <body name="m07_scissor" pos="0.0616 -0.0192 0.0576">
        <joint name="m07_scissor_joint" type="slide" axis="0 1 0" range="-0.022 0.022" damping="0.30" frictionloss="0.06" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0 0 0" mass="0.022" diaginertia="0.00001 0.00001 0.00001"/>
        <geom name="m07_handle_bar" type="capsule" pos="0.000 -0.046 -0.032" size="0.012 0.034" euler="0 1.5708 0" {ctx.appearance("0.88 0.16 0.14 1", h_sc)} contype="0" conaffinity="1" friction="0.25 0.005 0.001"/>
        <geom name="m07_handle_stem" type="box" pos="0.000 0.004 0.000" size="0.008 0.010 0.042" rgba="0.92 0.93 0.95 0.0" contype="0" conaffinity="1"/>
        <geom name="m07_latch_pin" type="box" pos="0.000 -0.0043 0.0620" size="0.014 0.0065 0.0060" rgba="0 0 0 0" contype="4" conaffinity="4" condim="1"/>{v_sc}
      </body>
      <!-- Hinged Mycelium Web Trap (195: m07-trap.ldr); flips ~173 deg UP & OVER North wall when unlatched -->
      <body name="m07_mycelium" pos="0.0616 0.0025 0.1103">
        <joint name="m07_mycelium_joint" type="hinge" axis="-1 0 0" range="0.0 3.02" stiffness="0.034" springref="3.02" damping="0.008" frictionloss="0.002" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="-0.004 -0.048 -0.020" mass="0.024" diaginertia="0.00003 0.00003 0.00002"/>
        <geom name="m07_trap_web" type="box" pos="-0.004 -0.072 -0.026" size="0.038 0.036 0.012" {ctx.appearance("0.93 0.93 0.95 1", h_wb)} contype="0" conaffinity="1"/>
        <geom name="m07_trap_arm" type="box" pos="-0.004 -0.030 -0.014" size="0.022 0.026 0.014" {ctx.appearance("0.93 0.93 0.95 1", h_wb)} contype="0" conaffinity="1"/>
        <geom name="m07_trap_keeper" type="box" pos="0.000 -0.0235 0.0000" size="0.008 0.0030 0.0030" rgba="0 0 0 0" contype="4" conaffinity="4" condim="1"/>{v_my}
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
      <geom name="m08_m09_roots" type="box" pos="0 0.004 0.005" size="0.058 0.048 0.005" {ctx.appearance("0.34 0.22 0.12 1", h_tr)} contype="0" conaffinity="1"/>
      <!-- Tall brown tree trunk (~24 cm) + green canopy branches (clear of M09 camera/platform/seed) -->
      <geom name="m08_m09_trunk" type="box" pos="0.010 0.016 0.125" size="0.016 0.018 0.118" {ctx.appearance("0.46 0.24 0.12 1", h_tr)} contype="0" conaffinity="1"/>
      <geom name="m08_m09_canopy_l" type="box" pos="-0.065 0.012 0.238" size="0.065 0.042 0.010" {ctx.appearance("0.16 0.66 0.24 1", h_can, ray_visible=False)} contype="0" conaffinity="0"/>
      <geom name="m08_m09_canopy_r" type="box" pos=" 0.065 0.012 0.238" size="0.065 0.042 0.010" {ctx.appearance("0.16 0.66 0.24 1", h_can, ray_visible=False)} contype="0" conaffinity="0"/>{v_tr}"""]

    if include_m08:
        h_vn = ctx.has_asm("m08_vine")
        v_vn = ctx.asm_xml("m08_vine", "m08_vn", pos="0 0 0", indent="        ")
        parts.append(f"""
      <!-- M08: Hinged Winding Vine on East side of tree (drops down to touch mat when nudged) -->
      <body name="m08_vine" pos="0.044 -0.010 0.088">
        <joint name="m08_vine_joint" type="hinge" pos="0.0 -0.002 -0.059" axis="0.85 0.52 0" range="-0.05 1.85" damping="0.006" frictionloss="0.012" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0.024 -0.004 0.035" mass="0.032" diaginertia="0.00003 0.00003 0.00002"/>
        <geom name="m08_vine_top" type="box" pos="0.026 0.008 0.092" size="0.032 0.014 0.042" {ctx.appearance("0.18 0.64 0.26 1", h_vn)}/>
        <geom name="m08_vine_mid" type="box" pos="0.022 0.005 0.024" size="0.026 0.013 0.028" {ctx.appearance("0.18 0.64 0.26 1", h_vn)}/>
        <geom name="m08_vine_lower" type="box" pos="0.016 0.004 -0.036" size="0.022 0.012 0.032" {ctx.appearance("0.56 0.42 0.24 1", h_vn)}/>{v_vn}
      </body>""")

    if include_m09:
        h_pl = ctx.has_asm("m09_platform")
        h_cm = ctx.has_asm("m09_camera")
        h_sd = ctx.has_asm("m09_seed")
        v_pl = ctx.asm_xml("m09_platform", "m09_pl", pos="0 0 0", indent="        ")
        v_cm = ctx.asm_xml("m09_camera", "m09_cm", pos="0 0 0", indent="        ")
        v_sd = ctx.asm_xml("m09_seed", "m09_sd", pos="0 0 0", indent="        ")
        parts.append(f"""
      <!-- M09: Research Platform (ratchets up and holds against gravity; triggers camera trap & seed latch) -->
      <body name="m09_platform" pos="-0.012 -0.052 0.062">
        <joint name="m09_platform_joint" type="slide" axis="0 0 1" range="0.0 0.072" damping="0.08" frictionloss="0.85" solreffriction="0.002 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0.008 -0.044 0.055" mass="0.060" diaginertia="0.00006 0.00006 0.00008"/>
        <geom name="m09_deck" type="box" pos="0.008 -0.044 0.067" size="0.054 0.038 0.010" {ctx.appearance("0.86 0.78 0.58 1", h_pl)}/>
        <geom name="m09_push_bar" type="capsule" pos="0.012 -0.034 -0.022" size="0.009 0.042" euler="0 1.5708 0" {ctx.appearance("0.88 0.16 0.14 1", h_pl)}/>
        <geom name="m09_plat_cam_kicker" type="box" pos="0.008 0.040 -0.042" size="0.004 0.005 0.003" rgba="0.88 0.16 0.14 0.0"/>
        <geom name="m09_plat_seed_kicker" type="box" pos="-0.017 0.079 0.082" size="0.003 0.006 0.003" rgba="0.88 0.16 0.14 0.0"/>{v_pl}
      </body>
      <!-- M09: Camera Trap Hinged Lever (aligned to visible red/black L-arm, deployed West by rising platform) -->
      <body name="m09_camera_trap" pos="0.034 -0.032 0.036">
        <joint name="m09_camera_joint" type="hinge" pos="-0.058 0.032 -0.008" axis="0 -1 0" range="-0.05 1.65" damping="0.002" frictionloss="0.0018" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="-0.064 0.033 0.012" mass="0.014" diaginertia="0.00001 0.00001 0.00001"/>
        <geom name="m09_cam_arm" type="box" pos="-0.063 0.033 0.012" size="0.014 0.010 0.022" {ctx.appearance("0.86 0.16 0.14 1", h_cm)}/>
        <geom name="m09_cam_trip" type="box" pos="-0.038 0.020 -0.004" size="0.008 0.005 0.003" rgba="0.86 0.16 0.14 0.0"/>{v_cm}
      </body>
      <!-- M09: Physical rocker latch holding the high tree seed until platform rises > 38 mm -->
      <body name="m09_seed_latch" pos="-0.0600 0.0268 0.1860">
        <joint name="m09_seed_latch_joint" type="hinge" axis="0 -1 0" range="-0.02 1.55" damping="0.005" frictionloss="0.018" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0.005 0 0" mass="0.012" diaginertia="0.00001 0.00001 0.00001"/>
        <geom name="m09_latch_shelf" type="box" pos="-0.00913 0.0 0.00749" size="0.0100 0.0100 0.0020" rgba="0 0 0 0" contype="4" conaffinity="4" condim="3" friction="0.35 0.005 0.001"/>
        <geom name="m09_latch_trigger" type="box" pos="0.0310 0.0 -0.0080" size="0.0080 0.0120 0.0030" rgba="0 0 0 0"/>
      </body>""")

    parts.append("    </body>")
    if include_m09:
        h_sd = ctx.has_asm("m09_seed")
        v_sd = ctx.asm_xml("m09_seed", "m09_sd", pos="0 0 0")
        parts.append(f"""    <!-- M09: Heavy 3D Free Tree Seed perched on West branch latch (drops onto mat when released) -->
    <body name="m09_seed" pos="{x - 0.06913:.5f} {y + 0.02680:.5f} 0.20749">
      <freejoint name="m09_seed_fj"/>
      <inertial pos="0 0 0" mass="0.055" diaginertia="0.000014 0.000014 0.000011"/>
      <geom name="m09_seed_geom" type="box" pos="0 0 0" size="0.0179 0.0177 0.0231" {ctx.appearance("0.48 0.24 0.12 1", h_sd)} priority="1" contype="1" conaffinity="1" condim="4" friction="0.95 0.030 0.020" solref="0.004 1.15" solimp="0.98 0.995 0.0005"/>
      <geom name="m09_seed_cup" type="box" pos="0 0 -0.0060" size="0.0060 0.0060 0.0060" rgba="0 0 0 0" contype="4" conaffinity="4" condim="3" friction="0.35 0.005 0.001"/>{v_sd}
    </body>""")
    return "\n".join(parts)


def _mjcf_m10_fragile_microhabitats(ctx: _RenderCtx) -> str:
    """Mission 10: Fragile Microhabitats (Field Setup p. 2 & p. 10).
    Official orientations baked into reference meshes:
    - Snail Habitat (m10a.mpd, Rz(240 deg)) at world (0.9184, 1.0365, 0.032) beside M08/North wall.
    - Spider Habitat (m10b.mpd, Rz(45 deg)) at world (1.2407, 0.7530, 0.040) above Farm Dock.
    """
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
    <!-- Mission 10: Fragile Microhabitats (Official Snail Rz(240 deg), Spider Rz(45 deg)) -->
    <body name="m10_snail" pos="0.9184 1.0365 0.032">
      <freejoint name="m10_snail_fj"/>
      <inertial pos="0.0 0.0 -0.012" mass="0.034" diaginertia="0.00003 0.00003 0.00002"/>
      <geom name="m10_snail_base" type="box" pos="0 0 -0.024" size="0.024 0.034 0.008" {ctx.appearance("0.52 0.54 0.56 1", h_sn)} friction="0.65 0.005 0.001"/>
      <geom name="m10_snail_stalk" type="box" pos="0 0 0.008" size="0.018 0.028 0.024" {ctx.appearance("0.54 0.76 0.20 1", h_sn)}/>
      <geom name="m10_snail_shell" type="cylinder" pos="0 -0.012 0.042" size="0.016 0.014" euler="0 1.5708 0" {ctx.appearance("0.96 0.80 0.10 1", h_sn)}/>{v_sn}
    </body>
    <body name="m10_spider" pos="1.2407 0.7530 0.040">
      <freejoint name="m10_spider_fj"/>
      <inertial pos="0.0 0.0 -0.018" mass="0.042" diaginertia="0.00005 0.00003 0.00004"/>
      <geom name="m10_spider_foot" type="box" pos="0 0 -0.034" euler="0 0 0.7854" size="0.048 0.018 0.006" {ctx.appearance("0.16 0.62 0.28 1", h_sp_full)} friction="0.65 0.005 0.001"/>
      <geom name="m10_spider_grid" type="box" pos="0 0 0.004" euler="0 0 0.7854" size="0.046 0.010 0.034" {ctx.appearance("0.92 0.93 0.95 1", h_sp_grid)}/>
      <geom name="m10_spider_bug"  type="sphere" pos="0 0 0.004" size="0.009" {ctx.appearance("0.10 0.10 0.12 1", h_sp_bug, ray_visible=False)} contype="0" conaffinity="0"/>{v_sp}
    </body>
"""


def _mjcf_m11_window_to_the_past(ctx: _RenderCtx) -> str:
    """Mission 11: Window to the Past (Field Setup p. 11).
    Official pose: mat_x=1.3931, mat_y=0.5834 (world 1.5741, 0.5834), heading=-44.5 deg.
    Root cover tips outward toward South-East (+X_local) onto the mat (20 pts).
    Includes removable collectible seed pod (m11_seed) for M14 Seeds of Renewal.
    """
    x, y = _mat_xy(1.3931, 0.5834)
    h_b = ctx.has_asm("m11_base")
    h_c = ctx.has_asm("m11_cover")
    h_s = ctx.has_asm("m11_seed")

    v_b = (
        ctx.asm_xml("m11_base", "m11_bs", pos="0 0 0")
        if h_b
        else ctx.legacy_xml("leaves_green", "m11_fol", pos="-0.010 0 0.098")
    )
    v_c = ctx.asm_xml("m11_cover", "m11_cv", pos="0 0 0", indent="        ")
    v_s = ctx.asm_xml("m11_seed", "m11_sd", pos="0 0 0")

    return f"""
    <!-- Mission 11: Window to the Past (Official -44.5 deg heading; SE cover + collectible seed) -->
    <body name="m11_base" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 -0.7767">
      <geom name="m11_plate" type="box" pos="0.0 0.005 0.007" size="0.044 0.056 0.007" {ctx.appearance("0.68 0.18 0.14 1", h_b)} contype="0" conaffinity="1"/>
      <geom name="m11_mound" type="box" pos="-0.004 0.005 0.048" size="0.036 0.048 0.040" {ctx.appearance("0.44 0.24 0.14 1", h_b)} contype="0" conaffinity="1"/>
      <geom name="m11_garden_top" type="box" pos="0.0 0.005 0.092" size="0.038 0.048 0.008" {ctx.appearance("0.16 0.66 0.26 1", h_b)} contype="0" conaffinity="1"/>
      <geom name="m11_flower" type="cylinder" pos="0.0 0.0 0.116" size="0.014 0.022" {ctx.appearance("0.96 0.68 0.16 1", h_b, ray_visible=False)} contype="0" conaffinity="0"/>
      <!-- Flat condim=3 perch supporting removable m11_seed on NW stem -->
      <geom name="m11_seed_perch" type="box" pos="-0.0137 -0.0703 0.08567" size="0.0100 0.0100 0.0020" rgba="0 0 0 0" contype="4" conaffinity="4" condim="3" friction="0.30 0.005 0.001"/>{v_b}
      <!-- Hinged brown Root Cover door (tips outward SE +X_local flat onto mat = 20 pts) -->
      <body name="m11_cover" pos="0.0423 0.0238 0.0088">
        <joint name="m11_cover_joint" type="hinge" axis="0 1 0" range="0.0 1.77" damping="0.005" frictionloss="0.006" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="-0.005 0.016 0.030" mass="0.028" diaginertia="0.00002 0.00002 0.00001"/>
        <geom name="m11_cover_door" type="box" pos="-0.0049 0.0160 0.0280" size="0.009 0.038 0.028" {ctx.appearance("0.54 0.30 0.16 1", h_c)} contype="0" conaffinity="1"/>
        <geom name="m11_red_bar" type="box" pos="-0.0050 0.0400 0.0560" size="0.007 0.032 0.006" {ctx.appearance("0.88 0.16 0.14 1", h_c)} contype="0" conaffinity="1"/>{v_c}
      </body>
    </body>
    <!-- Collectible Heavy M11 Seed (for M14 Seeds of Renewal) -->
    <body name="m11_seed" pos="1.51464 0.54245 0.09967">
      <freejoint name="m11_seed_fj"/>
      <inertial pos="0 0 0" mass="0.055" diaginertia="0.000014 0.000010 0.000014"/>
      <geom name="m11_seed_geom" type="box" pos="0.0004 0.0004 0.0" euler="0 0 -0.7767" size="0.0094 0.0246 0.0146" {ctx.appearance("0.48 0.24 0.12 1", h_s)} priority="1" contype="1" conaffinity="1" condim="4" friction="0.95 0.030 0.020" solref="0.004 1.15" solimp="0.98 0.995 0.0005"/>
      <geom name="m11_seed_cup" type="box" pos="0 0 -0.0060" size="0.0060 0.0060 0.0060" rgba="0 0 0 0" contype="4" conaffinity="4" condim="3" friction="0.30 0.005 0.001"/>{v_s}
    </body>
"""


def _mjcf_m12_forest_elder(ctx: _RenderCtx) -> str:
    """Mission 12: Forest Elder (Field Setup p. 12).
    Official orientations:
    - Tree trunk at mat_x=1.936, mat_y=0.759 (world 2.1170, 0.7590), Rz(+6 deg).
    - Cane starts flat on mat pointing North (+Y); lifting South & Up raises it onto trunk (20 pts).
    - Loose red Support Tie ring stands in South slot, chain-tethered to tree; place around post (10 pts).
    - Collectible root Seed (m12_seed) hangs on West curved stem for M14.
    - Separate Anchor Post at mat_x=1.935, mat_y=0.544 (world 2.1160, 0.5440), Rz(+90 deg).
    """
    xt, yt = _mat_xy(1.936, 0.759)
    xp, yp = _mat_xy(1.935, 0.544)

    h_tr = ctx.has_asm("m12_tree")
    h_cn = ctx.has_asm("m12_cane")
    h_ti = ctx.has_asm("m12_tie")
    h_sd = ctx.has_asm("m12_seed")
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
    v_ti = ctx.asm_xml("m12_tie", "m12_ti", pos="0 0 0")
    v_sd = ctx.asm_xml("m12_seed", "m12_sd", pos="0 0 0")
    v_ps = ctx.asm_xml("m12_post", "m12_ps", pos="0 0 0")

    return f"""
    <!-- Mission 12: Forest Elder (Tree Rz(6 deg) + North Cane + Loose Chain-Tethered Tie + Root Seed + Post Rz(90 deg)) -->
    <body name="m12_tree_base" pos="{xt:.4f} {yt:.4f} 0.0">
      <geom name="m12_round_base" type="cylinder" pos="0 0 0.008" size="0.038 0.008" {ctx.appearance("0.16 0.58 0.24 1", h_tr)} contype="0" conaffinity="1"/>
      <geom name="m12_trunk" type="cylinder" pos="0 0 0.088" size="0.016 0.076" {ctx.appearance("0.82 0.72 0.52 1", h_tr)} contype="0" conaffinity="1"/>
      <geom name="m12_canopy" type="box" pos="-0.020 0.012 0.172" size="0.046 0.036 0.012" {ctx.appearance("0.16 0.64 0.24 1", h_can, ray_visible=False)} contype="0" conaffinity="0"/>
      <!-- Cradle supporting loose red Support Tie upright in South slot -->
      <geom name="m12_tie_cradle" type="box" pos="0.0023 -0.0230 0.0040" size="0.040 0.012 0.0030" rgba="0 0 0 0" contype="0" conaffinity="1"/>
      <!-- Chain anchor site on South side of trunk -->
      <site name="m12_chain_tree_site" pos="0.000 -0.012 0.070" size="0.002" rgba="0.72 0.74 0.78 0.0"/>
      <!-- Flat condim=3 perch supporting collectible M12 root seed on West curved bar -->
      <geom name="m12_seed_perch" type="box" pos="-0.09134 -0.01516 0.0089" size="0.0080 0.0080 0.0020" rgba="0 0 0 0" contype="4" conaffinity="4" condim="3" friction="0.30 0.005 0.001"/>{v_tr}
      <!-- Hinged brown Cane (starts flat on mat pointing North; raises South & Up onto trunk = 20 pts) -->
      <body name="m12_cane" pos="0.0078 0.0410 0.0088">
        <joint name="m12_cane_joint" type="hinge" axis="0.9945 0.1045 0" range="0.0 1.95" damping="0.006" frictionloss="0.005" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="-0.009 0.049 0.000" mass="0.024" diaginertia="0.00006 0.00001 0.00006"/>
        <geom name="m12_cane_shaft" type="capsule" fromto="-0.006 0.006 0.0 -0.010 0.082 0.0" size="0.005" {ctx.appearance("0.48 0.28 0.14 1", h_cn)} contype="0" conaffinity="1"/>
        <geom name="m12_cane_crutch" type="box" pos="-0.010 0.086 0.0" size="0.016 0.006 0.005" {ctx.appearance("0.48 0.28 0.14 1", h_cn)} contype="0" conaffinity="1"/>
        <geom name="m12_cane_tip_l" type="box" pos="-0.022 0.094 0.0" size="0.004 0.007 0.005" {ctx.appearance("0.48 0.28 0.14 1", h_cn)} contype="0" conaffinity="1"/>
        <geom name="m12_cane_tip_r" type="box" pos="0.002 0.094 0.0" size="0.004 0.007 0.005" {ctx.appearance("0.48 0.28 0.14 1", h_cn)} contype="0" conaffinity="1"/>{v_cn}
      </body>
    </body>
    <!-- Loose red Support Tie hollow ring (tethered by m12_chain_tendon; slips over m12_post peg = 10 pts) -->
    <body name="m12_tie" pos="{xt + 0.0023:.4f} {yt - 0.0230:.4f} 0.0492">
      <freejoint name="m12_tie_fj"/>
      <inertial pos="0 0 0" mass="0.020" diaginertia="0.00002 0.00002 0.00002"/>
      <site name="m12_chain_tie_site" pos="0 0 0.015" size="0.002" rgba="0.72 0.74 0.78 0.0"/>
      <geom name="m12_tie_w" type="box" pos="-0.032 0 0" size="0.007 0.009 0.040" {ctx.appearance("0.88 0.16 0.14 1", h_ti)} friction="0.65 0.005 0.001"/>
      <geom name="m12_tie_e" type="box" pos=" 0.032 0 0" size="0.007 0.009 0.040" {ctx.appearance("0.88 0.16 0.14 1", h_ti)} friction="0.65 0.005 0.001"/>
      <geom name="m12_tie_top" type="box" pos="0 0  0.036" size="0.038 0.009 0.006" {ctx.appearance("0.88 0.16 0.14 1", h_ti)} friction="0.65 0.005 0.001"/>
      <geom name="m12_tie_bot" type="box" pos="0 0 -0.036" size="0.038 0.009 0.006" {ctx.appearance("0.88 0.16 0.14 1", h_ti)} friction="0.65 0.005 0.001"/>{v_ti}
    </body>
    <!-- Collectible Heavy M12 Root Seed (for M14 Seeds of Renewal; sits at z=0.022 well below 88 mm ultrasonic ray) -->
    <body name="m12_seed" pos="{xt - 0.09134:.5f} {yt - 0.01516:.5f} 0.0229">
      <freejoint name="m12_seed_fj"/>
      <inertial pos="0 0 0" mass="0.055" diaginertia="0.000012 0.000018 0.000014"/>
      <geom name="m12_seed_geom" type="box" pos="0 0 0" size="0.0250 0.0098 0.0228" {ctx.appearance("0.48 0.24 0.12 1", h_sd)} priority="1" contype="1" conaffinity="1" condim="4" friction="0.95 0.030 0.020" solref="0.004 1.15" solimp="0.98 0.995 0.0005"/>
      <geom name="m12_seed_cup" type="box" pos="0 0 -0.0060" size="0.0060 0.0060 0.0060" rgba="0 0 0 0" contype="4" conaffinity="4" condim="3" friction="0.30 0.005 0.001"/>{v_sd}
    </body>
    <!-- Mission 12: Separate Gray/Red Anchor Post South of Tree (aligned North-South via Rz(90 deg)) -->
    <body name="m12_post" pos="{xp:.4f} {yp:.4f} 0.0">
      <geom name="m12_post_base" type="box" pos="0.0 -0.006 0.004" size="0.012 0.030 0.004" {ctx.appearance("0.46 0.48 0.50 1", h_ps)}/>
      <geom name="m12_post_peg" type="box" pos="0.0 0.026 0.020" size="0.008 0.007 0.019" {ctx.appearance("0.88 0.16 0.14 1", h_ps)}/>
      <geom name="m12_post_back" type="box" pos="0.0 -0.020 0.014" size="0.008 0.008 0.010" {ctx.appearance("0.46 0.48 0.50 1", h_ps)}/>{v_ps}
    </body>
"""


def _mjcf_m13_keystone_species(dock: str, ctx: _RenderCtx) -> str:
    """Mission 13: Keystone Species (Interchangeable Dock Model, Field Setup p. 13).
    Canonical native P_mm dock frame; includes team Bag 20 Keystone Species (m13_keystone)
    spawned in the Left Launch Area (counts as equipment during inspection).
    """
    mx, my, yaw = DOCK_POSES[dock]
    x, y = _mat_xy(mx, my)
    h_dk = ctx.has_asm("m13_dock")
    h_tr = ctx.has_asm("m13_trees")
    h_ks = ctx.has_asm("m13_keystone")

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
    v_ks = ctx.asm_xml("m13_keystone", "m13_ks", pos="0 0 0")

    return f"""
    <!-- Mission 13: Keystone Species (in {dock.upper()} dock) -->
    <body name="m13_dock_base" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 {yaw:.4f}">
      <!-- Black/green Technic dock cage -->
      <geom name="m13_floor"  type="box" pos="0 0 0.006" size="0.068 0.052 0.006" {ctx.appearance("0.14 0.14 0.16 1", h_dk)} contype="0" conaffinity="1"/>
      <geom name="m13_wall_l" type="box" pos="0  0.048 0.042" size="0.068 0.006 0.036" {ctx.appearance("0.14 0.14 0.16 1", h_dk)} contype="0" conaffinity="1"/>
      <geom name="m13_wall_r" type="box" pos="0 -0.048 0.042" size="0.068 0.006 0.036" {ctx.appearance("0.14 0.14 0.16 1", h_dk)} contype="0" conaffinity="1"/>
      <geom name="m13_trim_g" type="box" pos="0 -0.050 0.072" size="0.068 0.008 0.008" {ctx.appearance("0.16 0.66 0.26 1", h_dk)} contype="0" conaffinity="1"/>{v_dk}
      <!-- Weight-activated Restoration Platform carrying Hinged Young Trees (placing keystone sinks platform & raises trees = 30 pts) -->
      <body name="m13_platform" pos="0.0 0.0 0.048">
        <joint name="m13_platform_slide" type="slide" axis="0 0 -1" limited="true" range="0.0 0.014" stiffness="18.0" springref="-0.013" damping="0.8" frictionloss="0.04" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0 0 -0.010" mass="0.012" diaginertia="0.00001 0.00001 0.00001"/>
        <geom name="m13_trigger_plate" type="box" pos="0.0 0.0 -0.010" size="0.038 0.032 0.008" {ctx.appearance("0.72 0.74 0.76 1", h_tr)}/>
        <body name="m13_trees" pos="0.0 0.0 0.0">
          <joint name="m13_trees_joint" type="hinge" axis="0 1 0" limited="true" range="-0.05 1.25" damping="0.003"/>
          <inertial pos="0.0 0.0 0.012" mass="0.008" diaginertia="0.00001 0.00001 0.00001"/>
          <geom name="m13_tree_1" type="box" pos="0.0  0.030 0.014" size="0.036 0.010 0.028" {ctx.appearance("0.18 0.68 0.26 1", h_tr)} contype="0" conaffinity="1"/>
          <geom name="m13_tree_2" type="box" pos="0.0 -0.030 0.014" size="0.036 0.010 0.028" {ctx.appearance("0.18 0.68 0.26 1", h_tr)} contype="0" conaffinity="1"/>{v_tr}
        </body>
      </body>
    </body>
    <!-- Team Bag 20 Keystone Species (starts in Left Launch Area) -->
    <body name="m13_keystone" pos="0.2350 0.0800 0.0232">
      <freejoint name="m13_keystone_fj"/>
      <inertial pos="0 0 0" mass="0.052" diaginertia="0.000008 0.000008 0.000004"/>
      <geom name="m13_keystone_geom" type="box" pos="0 0 0" size="0.010 0.008 0.023" {ctx.appearance("0.78 0.14 0.14 1", h_ks)} friction="0.65 0.005 0.001"/>
      <geom name="m13_keystone_wings" type="box" pos="0 0 -0.004" size="0.016 0.006 0.014" {ctx.appearance("0.78 0.14 0.14 1", h_ks)} friction="0.65 0.005 0.001"/>{v_ks}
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
    """Mission 15: Biocentric Architecture (Interchangeable Dock Model, Field Setup p. 15).
    Canonical native P_mm dock frame (matches M13 & M14): front=-Y_local, back=+Y_local,
    left=-X_local, right=+X_local. In `farm` and `city` (yaw=+90 deg), front faces East (+X).
    """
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
    <!-- Mission 15: Biocentric Architecture (in {dock.upper()} dock, canonical native P_mm frame) -->
    <body name="m15_building_base" pos="{x:.4f} {y:.4f} 0.0" euler="0 0 {yaw:.4f}">
      <geom name="m15_wall_back" type="box" pos="0.0 0.044 0.028" size="0.056 0.006 0.028" {ctx.appearance("0.80 0.72 0.52 1", h_bd)} contype="0" conaffinity="1"/>
      <geom name="m15_wall_left" type="box" pos="-0.056 0.0 0.036" size="0.006 0.048 0.036" {ctx.appearance("0.80 0.72 0.52 1", h_bd)} contype="0" conaffinity="1"/>
      <geom name="m15_wall_right" type="box" pos="0.052 0.0 0.036" size="0.006 0.048 0.036" {ctx.appearance("0.80 0.72 0.52 1", h_bd)} contype="0" conaffinity="1"/>
      <geom name="m15_green_roof" type="box" pos="0.020 0.004 0.068" size="0.034 0.046 0.006" {ctx.appearance("0.58 0.80 0.22 1", h_bd)} contype="0" conaffinity="1"/>{v_bd}
      <!-- Nesting Canopy (hinged along back +Y_local edge; lifting front -Y_local edge UP +Z = 10 pts) -->
      <body name="m15_canopy" pos="-0.0360 0.0480 0.0696">
        <joint name="m15_canopy_joint" type="hinge" axis="-1 0 0" range="-0.02 2.15" damping="0.008" frictionloss="0.032" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="-0.017 -0.042 0.012" mass="0.022" diaginertia="0.00002 0.00002 0.00002"/>
        <geom name="m15_canopy_roof" type="box" pos="-0.017 -0.042 0.010" size="0.038 0.044 0.008" {ctx.appearance("0.14 0.14 0.16 1", h_cn)} contype="0" conaffinity="1"/>
        <geom name="m15_canopy_lever" type="box" pos="-0.050 -0.042 0.006" size="0.010 0.032 0.006" {ctx.appearance("0.88 0.16 0.14 1", h_cn)} contype="0" conaffinity="1"/>{v_cn}
      </body>
      <!-- Sliding Red Garden Skylight (starts pulled out +40 mm behind +Y back wall; push -Y_local in = 10 pts) -->
      <body name="m15_skylight" pos="0.0200 0.0400 0.0576">
        <joint name="m15_skylight_joint" type="slide" axis="0 -1 0" range="0.0 0.044" damping="0.05" frictionloss="0.08" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="0 0 0" mass="0.022" diaginertia="0.00001 0.00001 0.00002"/>
        <geom name="m15_skylight_frame" type="box" pos="0 0 0" size="0.027 0.047 0.006" {ctx.appearance("0.88 0.18 0.16 1", h_sk)} contype="0" conaffinity="1"/>{v_sk}
      </body>
      <!-- Hinged Lower Compost Hatch (pressing front -Y_local red knob OR spinning side crank opens hatch = 10 pts) -->
      <body name="m15_compost" pos="-0.0234 -0.0440 0.0184">
        <joint name="m15_compost_joint" type="hinge" axis="1 0 0" range="-0.02 2.35" damping="0.004" frictionloss="0.006" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="-0.008 0.0 0.009" mass="0.018" diaginertia="0.00001 0.00001 0.00001"/>
        <geom name="m15_compost_door" type="box" pos="-0.008 0.000 0.008" size="0.024 0.018 0.010" {ctx.appearance("0.54 0.78 0.22 1", h_cm)} contype="0" conaffinity="1"/>
        <geom name="m15_compost_knob" type="box" pos="-0.036 -0.010 0.016" size="0.012 0.008 0.006" {ctx.appearance("0.88 0.16 0.14 1", h_cm)} contype="0" conaffinity="1"/>{v_cm}
      </body>
      <!-- Articulated Side Red Crank Handle coupled via <equality><joint> to m15_compost_joint -->
      <body name="m15_crank" pos="-0.0520 0.0160 0.0517">
        <joint name="m15_crank_joint" type="hinge" axis="-1 0 0" range="-0.05 2.35" damping="0.001" frictionloss="0.001" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.0001"/>
        <inertial pos="-0.008 0 -0.008" mass="0.005" diaginertia="0.000002 0.000002 0.000002"/>
        <geom name="m15_crank_arm" type="capsule" fromto="-0.006 0 0 -0.010 0 -0.016" size="0.004" {ctx.appearance("0.88 0.16 0.14 1", h_bd)} contype="0" conaffinity="1"/>
        <geom name="m15_crank_knob" type="sphere" pos="-0.010 0 -0.016" size="0.009" {ctx.appearance("0.92 0.16 0.14 1", h_bd)} contype="0" conaffinity="1"/>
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
    if "M01" in mset:
        lines.append(
            '    <joint name="m01_aframe_fold" joint1="m01_bar_a_hinge" '
            'joint2="m01_bar_b_hinge" polycoef="0 2.0004 0.0050 0.0088 0" '
            'solref="0.002 1" solimp="0.99 0.999 0.0001"/>'
        )
        lines.append(
            '    <joint name="m01_drone_level" joint1="m01_drone_hinge" '
            'joint2="m01_bar_b_hinge" polycoef="0 -1.0 0 0 0" '
            'solref="0.002 1" solimp="0.99 0.999 0.0001"/>'
        )
        lines.append(
            '    <joint name="m01_marker_level" joint1="m01_marker_hinge" '
            'joint2="m01_bar_b_hinge" polycoef="0 1.0004 0.0050 0.0088 0" '
            'solref="0.002 1" solimp="0.99 0.999 0.0001"/>'
        )
    if "M02" in mset:
        lines.append(
            '    <connect name="m02_hose2_attach" body1="m02_hose2_6" body2="m02_seed_2" '
            'anchor="0.01250 -0.02216 -0.00279" solref="0.003 1.0"/>'
        )
        lines.append(
            '    <connect name="m02_hose3_attach" body1="m02_hose3_6" body2="m02_seed_3" '
            'anchor="-0.02199 0.01310 -0.00195" solref="0.003 1.0"/>'
        )
        lines.append(
            '    <joint name="m02_tumbler_latch_eq" joint1="m02_trigger_joint" joint2="m02_tumbler_joint" '
            'polycoef="0 0.0300 0 0 0" solref="0.002 1" solimp="0.99 0.999 0.0001"/>'
        )
        lines.append(
            '    <joint name="m02_tumbler_s1_eq" joint1="m02_s1_carrier_joint" joint2="m02_tumbler_joint" '
            'polycoef="0 0.0380 0 0 0" solref="0.002 1" solimp="0.99 0.999 0.0001"/>'
        )
        lines.append(
            '    <joint name="m02_tumbler_down_eq" joint1="m02_cam_down_joint" joint2="m02_tumbler_joint" '
            'polycoef="0 0.0200 0.0350 0 0" solref="0.002 1" solimp="0.99 0.999 0.0001"/>'
        )
        lines.append(
            '    <joint name="m02_tumbler_up_eq" joint1="m02_cam_up_joint" joint2="m02_tumbler_joint" '
            'polycoef="0 0.0300 0 0 0" solref="0.002 1" solimp="0.99 0.999 0.0001"/>'
        )
    if "M03" in mset:
        lines.append(
            '    <connect name="m03_fourbar_pin" body1="m03_levers" body2="m03_rock" '
            'anchor="0.0 0.0207 -0.0121" solref="0.002 1"/>'
        )
    if "M06" in mset:
        lines.append(
            '    <joint name="m06_rack_gear_coupling" joint1="m06_gear_joint" '
            'joint2="m06_ant_slide" polycoef="0 65 0 0 0"/>'
        )
        lines.append(
            '    <joint name="m06_rack_camshaft_coupling" joint1="m06_camshaft_joint" '
            'joint2="m06_ant_slide" polycoef="0 -65 0 0 0"/>'
        )
    if "M13" in mset:
        lines.append(
            '    <joint name="m13_platform_trees_coupling" joint1="m13_trees_joint" '
            'joint2="m13_platform_slide" polycoef="0 60.0 0 0 0"/>'
        )
    if "M15" in mset:
        lines.append(
            '    <joint name="m15_crank_compost_coupling" joint1="m15_compost_joint" '
            'joint2="m15_crank_joint" polycoef="0 1.0 0 0 0" solref="0.003 1"/>'
        )
    return "\n".join(lines)


def _build_tendon_xml(mset: set[str]) -> str:
    lines: list[str] = []
    if "M02" in mset:
        lines.append(
            '    <spatial name="m02_overcenter_spring" stiffness="135.0" springlength="0.028" '
            'damping="0.25" width="0.001" rgba="0 0 0 0">\n'
            '      <site site="m02_toggle_anchor"/>\n'
            '      <site site="m02_toggle_arm"/>\n'
            '    </spatial>'
        )
    if "M12" in mset:
        lines.append(
            '    <spatial name="m12_chain_tendon" limited="true" range="0.0 0.220" '
            'damping="0.02" width="0.0018" rgba="0.72 0.74 0.78 0.90">\n'
            '      <site site="m12_chain_tree_site"/>\n'
            '      <site site="m12_chain_tie_site"/>\n'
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


def _body_com(scene: "FLLScene", name: str) -> np.ndarray | None:
    bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        return None
    return scene.data.xipos[bid].copy()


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


def _point_in_poly_xy(pt: tuple[float, float], poly: tuple[tuple[float, float], ...]) -> bool:
    """Standard ray-casting point-in-polygon test in 2D XY."""
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _orient_xy(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect_xy(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    o1 = _orient_xy(a, b, c)
    o2 = _orient_xy(a, b, d)
    o3 = _orient_xy(c, d, a)
    o4 = _orient_xy(c, d, b)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    return False


def _poly_overlaps_poly_xy(
    poly_a: tuple[tuple[float, float], ...],
    poly_b: tuple[tuple[float, float], ...],
) -> bool:
    """Returns True if two 2D polygons overlap (any vertex inside or any edge crossing)."""
    if any(_point_in_poly_xy(p, poly_b) for p in poly_a):
        return True
    if any(_point_in_poly_xy(p, poly_a) for p in poly_b):
        return True
    na, nb = len(poly_a), len(poly_b)
    for i in range(na):
        a1, a2 = poly_a[i], poly_a[(i + 1) % na]
        for j in range(nb):
            b1, b2 = poly_b[j], poly_b[(j + 1) % nb]
            if _segments_intersect_xy(a1, a2, b1, b2):
                return True
    return False


def _body_rect_world_xy(
    scene: "FLLScene",
    body_name: str,
    local_center_xy: tuple[float, float],
    half_extents_xy: tuple[float, float],
) -> tuple[tuple[float, float], ...] | None:
    bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        return None
    bpos = scene.data.xpos[bid]
    bmat = scene.data.xmat[bid].reshape(3, 3)
    cx, cy = local_center_xy
    hx, hy = half_extents_xy
    corners = []
    for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
        pw = bpos + bmat @ np.array([cx + sx * hx, cy + sy * hy, 0.0], dtype=np.float64)
        corners.append((float(pw[0]), float(pw[1])))
    return tuple(corners)


def is_m04_katydid_outside_habitat(scene: "FLLScene") -> bool:
    """Returns True if m04_katydid is completely outside the Update 01 Leaf Habitat (nest + marked mat area)."""
    corners = _body_rect_world_xy(scene, "m04_katydid", (0.0, 0.0), (0.022, 0.022))
    if corners is None:
        return False
    if _poly_overlaps_poly_xy(corners, M04_LEAF_HABITAT_WORLD_XY):
        return False
    nest_xy = np.array(_mat_xy(0.128, 1.014))
    kat_com = _body_com(scene, "m04_katydid")
    if kat_com is not None and float(np.linalg.norm(kat_com[:2] - nest_xy)) <= 0.110:
        return False
    return True


def _equipment_body_ids(model: mujoco.MjModel) -> set[int]:
    """Returns body IDs of robot, attachments, and team equipment (Bag 20 keystone)."""
    eq_bodies: set[int] = set()
    robot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot")
    if robot_bid >= 0:
        eq_bodies.add(robot_bid)
        for bid in range(model.nbody):
            if int(model.body_parentid[bid]) in eq_bodies:
                eq_bodies.add(bid)
    ks_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "m13_keystone")
    if ks_bid >= 0:
        eq_bodies.add(ks_bid)
    return eq_bodies


def _is_touching_equipment(scene: "FLLScene", body_names: tuple[str, ...]) -> bool:
    """Returns True if any geom on `body_names` is in active contact with robot or team equipment."""
    m, d = scene.model, scene.data
    eq_bodies = _equipment_body_ids(m)
    if not eq_bodies:
        return False
    target_bodies: set[int] = set()
    for name in body_names:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            target_bodies.add(bid)
    if not target_bodies:
        return False
    for ci in range(int(d.ncon)):
        con = d.contact[ci]
        b1 = int(m.geom_bodyid[int(con.geom1)])
        b2 = int(m.geom_bodyid[int(con.geom2)])
        if (b1 in eq_bodies and b2 in target_bodies) or (b2 in eq_bodies and b1 in target_bodies):
            return True
    return False


def _body_world_pitch_around_x_deg(scene: "FLLScene", body_name: str) -> float | None:
    bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        return None
    R = scene.data.xmat[bid].reshape(3, 3)
    return float(np.rad2deg(np.arctan2(R[2, 1], R[1, 1])))


def evaluate_bioglow_score(
    scene: "FLLScene",
    dock_assignment: dict[str, str] | str | None = None,
    m04_layout: int | None = None,
    *,
    enforce_no_equipment: bool = False,
    opposing_m05_extended: bool | None = None,
    opposing_m07_extended: bool | None = None,
) -> ScoreReport:
    """Evaluates official BIOGLOW (2026-27) Robot Game scoring from live MuJoCo state."""
    docks = parse_dock_assignment(dock_assignment)
    scores: list[MissionScore] = []

    def _no_eq_zero(mid: str, bodies: tuple[str, ...]) -> bool:
        return bool(enforce_no_equipment and mid in NO_EQUIPMENT_MISSIONS and _is_touching_equipment(scene, bodies))

    # M01: Drone Survey (No Equipment Constraint)
    bar_b_q = _joint_qpos(scene, "m01_bar_b_hinge")
    lidar_q = _joint_qpos(scene, "m01_lidar_joint")
    drone_pos = _body_pos(scene, "m01_drone")
    marker_pos = _body_pos(scene, "m01_scan_marker")
    if bar_b_q is not None and lidar_q is not None and drone_pos is not None and marker_pos is not None:
        drone_lift_mm = max(0.0, (float(drone_pos[2]) - 0.0344) * 1000.0)
        lidar_deg = float(np.rad2deg(lidar_q))
        survey_dist_mm = float(np.linalg.norm(marker_pos[:2] - np.array(M01_SURVEY_AREA_CENTER_XY))) * 1000.0
        marker_rect = _body_rect_world_xy(scene, "m01_scan_marker", (0.0, 0.0), (0.024, 0.020))
        in_survey = bool(marker_rect is not None and _poly_overlaps_poly_xy(marker_rect, M01_SURVEY_AREA_WORLD_XY))
        drone_ok = drone_lift_mm >= 15.0
        lidar_ok = lidar_deg >= 118.0
        pts = (20 if drone_ok else 0) + (10 if (drone_ok and lidar_ok and in_survey) else 0)
        detail = f"drone_lift={drone_lift_mm:.0f}mm, lidar={lidar_deg:.0f}deg, survey_dist={survey_dist_mm:.0f}mm, in_survey={in_survey}"
        if _no_eq_zero("M01", ("m01_track_base", "m01_chair", "m01_scan_marker", "m01_bar_b", "m01_drone", "m01_bar_a", "m01_lidar_base", "m01_lidar_map")):
            pts = 0
            detail += " [NO_EQUIPMENT]"
        scores.append(MissionScore("M01", "Drone Survey", pts, 30, detail))

    # M02: Exploding Seeds
    stalk_pos = _body_pos(scene, "m02_stalk_base")
    if stalk_pos is not None:
        dislodged = 0
        for idx in (1, 2, 3):
            spos = _body_com(scene, f"m02_seed_{idx}")
            if spos is not None:
                horiz = float(np.linalg.norm(spos[:2] - stalk_pos[:2]))
                if spos[2] < 0.074 or horiz > 0.068:
                    dislodged += 1
        scores.append(MissionScore("M02", "Exploding Seeds", dislodged * 10, 30, f"{dislodged}/3 seeds dislodged"))

    # M03: Flip the Rock
    flag_q = _joint_qpos(scene, "m03_flag_joint")
    rock_deg = _body_world_pitch_around_x_deg(scene, "m03_rock")
    if flag_q is not None and rock_deg is not None:
        flag_deg = float(np.rad2deg(flag_q))
        flag_down = flag_deg >= 38.0
        rock_back = abs(rock_deg) <= 18.0
        pts = (20 if flag_down else 0) + (10 if (flag_down and rock_back) else 0)
        scores.append(MissionScore("M03", "Flip the Rock", pts, 30, f"flag={flag_deg:.0f}deg, rock={rock_deg:.0f}deg"))

    # M04: Lucky Leaves (Update 01 habitat rule + No Equipment Constraint)
    l1 = _body_com(scene, "m04_leaf_1")
    l2 = _body_com(scene, "m04_leaf_2")
    kat = _body_com(scene, "m04_katydid")
    if l1 is not None and l2 is not None and kat is not None:
        layout = _detect_m04_layout(scene) if m04_layout is None else _validate_m04_layout(m04_layout)
        nest_xy = np.array(_mat_xy(0.128, 1.014))

        def _start_com_xy(jname: str, bname: str) -> np.ndarray:
            jid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            qadr = int(scene.model.jnt_qposadr[jid])
            p0 = scene.model.qpos0[qadr : qadr + 3]
            q0 = scene.model.qpos0[qadr + 3 : qadr + 7]
            rot0 = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rot0, q0)
            return (p0 + rot0.reshape(3, 3) @ scene.model.body_ipos[bid])[:2]

        l1_orig = _start_com_xy("m04_leaf_1_fj", "m04_leaf_1")
        l2_orig = _start_com_xy("m04_leaf_2_fj", "m04_leaf_2")
        kat_orig = _start_com_xy("m04_katydid_fj", "m04_katydid")
        l1_out = float(np.linalg.norm(l1[:2] - l1_orig)) > 0.085 and float(np.linalg.norm(l1[:2] - nest_xy)) > 0.11
        l2_out = float(np.linalg.norm(l2[:2] - l2_orig)) > 0.085 and float(np.linalg.norm(l2[:2] - nest_xy)) > 0.11
        kat_dist = float(np.linalg.norm(kat[:2] - kat_orig))
        kat_ok = kat_dist < 0.025
        kat_outside_now = is_m04_katydid_outside_habitat(scene)
        ever_left = bool(getattr(scene, "m04_katydid_left_habitat", False) or kat_outside_now)
        removed = int(l1_out) + int(l2_out)
        if kat_outside_now:
            pts = 0
            kat_label = "outside_habitat"
        else:
            pts = (10 if removed >= 1 else 0) + (20 if (removed == 2 and kat_ok and not ever_left) else 0)
            kat_label = "left_earlier" if ever_left else ("ok" if kat_ok else "moved")
        detail = f"layout={layout}({M04_SLOT_NAMES[layout]}), removed={removed}/2, katydid={kat_label}"
        if _no_eq_zero("M04", ("m04_nest_marker", "m04_leaf_1", "m04_leaf_2", "m04_katydid")):
            pts = 0
            detail += " [NO_EQUIPMENT]"
        scores.append(MissionScore("M04", "Lucky Leaves", pts, 30, detail))

    # M05: Reaching Roots (No Equipment Constraint)
    root_q = _joint_qpos(scene, "m05_root_joint")
    m05_full = False
    if root_q is not None:
        rdeg = float(np.rad2deg(root_q))
        m05_full = rdeg >= 110.0
        pts = 20 if m05_full else (10 if rdeg >= 35.0 else 0)
        detail = f"root={rdeg:.0f}deg"
        if _no_eq_zero("M05", ("m05_base", "m05_root_arm")):
            pts = 0
            m05_full = False
            detail += " [NO_EQUIPMENT]"
        scores.append(MissionScore("M05", "Reaching Roots", pts, 20, detail))

    # M06: Leafcutter Frenzy
    ant_q = _joint_qpos(scene, "m06_ant_slide")
    if ant_q is not None:
        ant_mm = ant_q * 1000.0
        in_nest = 0
        for idx in (1, 2, 3, 4):
            tip_q = _joint_qpos(scene, f"m06_leaf_{idx}_tip")
            if tip_q is None or float(np.rad2deg(tip_q)) < 35.0:
                in_nest += 1
        pts = (in_nest * 10) if ant_mm >= 60.0 else 0
        scores.append(
            MissionScore(
                "M06",
                "Leafcutter Frenzy",
                pts,
                40,
                f"ant_slide={ant_mm:.0f}mm, leaves_in_nest={in_nest}/4",
            )
        )

    # M07: Humongous Fungus (No Equipment Constraint + optional paired-table symbiosis bonus)
    myc_q = _joint_qpos(scene, "m07_mycelium_joint")
    if myc_q is not None:
        myc_deg = float(np.rad2deg(myc_q))
        myc_ok = myc_deg >= 115.0
        no_eq_m07 = _no_eq_zero("M07", ("m07_scissor", "m07_mycelium"))
        bonus_pts = 0
        max_pts = 20
        conn_count = 0
        if opposing_m05_extended is not None or opposing_m07_extended is not None:
            max_pts = 40
            if myc_ok and not no_eq_m07 and bool(opposing_m05_extended):
                bonus_pts += 10
                conn_count += 1
            if m05_full and not no_eq_m07 and bool(opposing_m07_extended):
                bonus_pts += 10
                conn_count += 1
        pts = 0 if no_eq_m07 else ((20 if myc_ok else 0) + bonus_pts)
        detail = f"trap={myc_deg:.0f}deg"
        if opposing_m05_extended is not None or opposing_m07_extended is not None:
            detail += f", connections={conn_count}/2"
        if no_eq_m07:
            detail += " [NO_EQUIPMENT]"
        scores.append(MissionScore("M07", "Humongous Fungus", pts, max_pts, detail))

    # M08: Tangled
    vine_q = _joint_qpos(scene, "m08_vine_joint")
    if vine_q is not None:
        vdeg = float(np.rad2deg(vine_q))
        pts = 30 if vdeg >= 55.0 else 0
        scores.append(MissionScore("M08", "Tangled", pts, 30, f"vine={vdeg:.0f}deg"))

    # M09: Research Platform (No Equipment Constraint)
    plat_q = _joint_qpos(scene, "m09_platform_joint")
    cam_q = _joint_qpos(scene, "m09_camera_joint")
    seed_com = _body_com(scene, "m09_seed")
    if plat_q is not None and cam_q is not None and seed_com is not None:
        tx, ty = _mat_xy(0.576, 1.069)
        seed_drop_mm = max(0.0, (0.2075 - float(seed_com[2])) * 1000.0)
        seed_horiz_m = float(np.linalg.norm(seed_com[:2] - np.array([tx - 0.06913, ty + 0.02680])))
        p_ok = plat_q * 1000.0 >= 40.0
        c_ok = float(np.rad2deg(cam_q)) >= 55.0
        s_ok = seed_drop_mm >= 55.0 or seed_horiz_m >= 0.045
        pts = (10 if p_ok else 0) + (10 if c_ok else 0) + (10 if s_ok else 0)
        detail = f"plat={plat_q*1000:.0f}mm, cam={np.rad2deg(cam_q):.0f}deg, seed={seed_drop_mm:.0f}mm"
        if _no_eq_zero("M09", ("m09_platform", "m09_camera_trap", "m09_seed_latch")):
            pts = 0
            detail += " [NO_EQUIPMENT]"
        scores.append(MissionScore("M09", "Research Platform", pts, 30, detail))

    # M10: Fragile Microhabitats (No Equipment Constraint evaluated per habitat per Rulebook p. 8)
    sp_pos = _body_pos(scene, "m10_spider")
    sn_pos = _body_pos(scene, "m10_snail")
    if sp_pos is not None and sn_pos is not None:
        sn_orig = np.array([0.9184, 1.0365, 0.032])
        sp_orig = np.array([1.2407, 0.7530, 0.040])
        sp_ok = float(np.linalg.norm(sp_pos - sp_orig)) < 0.022 and not _no_eq_zero("M10", ("m10_spider",))
        sn_ok = float(np.linalg.norm(sn_pos - sn_orig)) < 0.022 and not _no_eq_zero("M10", ("m10_snail",))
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

    # M12: Forest Elder (No Equipment Constraint; loose tie ring around m12_post peg)
    cane_q = _joint_qpos(scene, "m12_cane_joint")
    tie_com = _body_com(scene, "m12_tie")
    post_pos = _body_pos(scene, "m12_post")
    if cane_q is not None and tie_com is not None and post_pos is not None:
        c_deg = float(np.rad2deg(cane_q))
        peg_xy = post_pos[:2] + np.array([0.0, 0.028])
        tie_dist_mm = float(np.linalg.norm(tie_com[:2] - peg_xy)) * 1000.0
        tie_ok = tie_dist_mm <= 36.0 and float(tie_com[2]) <= 0.052
        pts = (20 if c_deg >= 70.0 else 0) + (10 if tie_ok else 0)
        detail = f"cane={c_deg:.0f}deg, tie_post_dist={tie_dist_mm:.0f}mm"
        if _no_eq_zero("M12", ("m12_tree_base", "m12_cane", "m12_tie", "m12_post")):
            pts = 0
            detail += " [NO_EQUIPMENT]"
        scores.append(MissionScore("M12", "Forest Elder", pts, 30, detail))

    # M13: Keystone Species (keystone on restoration platform AND young trees raised)
    trees_q = _joint_qpos(scene, "m13_trees_joint")
    dock_bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "m13_dock_base")
    ks_com = _body_com(scene, "m13_keystone")
    if trees_q is not None and dock_bid >= 0:
        tdeg = float(np.rad2deg(trees_q))
        ks_on_plat = False
        if ks_com is not None:
            rel = (ks_com - scene.data.xpos[dock_bid]) @ scene.data.xmat[dock_bid].reshape(3, 3)
            ks_on_plat = abs(float(rel[0])) <= 0.055 and abs(float(rel[1])) <= 0.045 and float(rel[2]) >= 0.018
        pts = 30 if (tdeg >= 35.0 and ks_on_plat) else 0
        scores.append(
            MissionScore(
                "M13",
                "Keystone Species",
                pts,
                30,
                f"dock={docks['M13']}, trees={tdeg:.0f}deg, keystone={'on_platform' if ks_on_plat else 'off'}",
            )
        )

    # M14: Seeds of Renewal (all 6 field seeds: M02 x3, M09 x1, M11 x1, M12 x1; cap 4 in station + 4 on mat)
    st_bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "m14_station_base")
    if st_bid >= 0:
        st_pos = scene.data.xpos[st_bid]
        st_mat = scene.data.xmat[st_bid].reshape(3, 3)
        in_station = 0
        on_mat = 0
        seed_positions: list[np.ndarray] = []
        for sname in ("m02_seed_1", "m02_seed_2", "m02_seed_3", "m09_seed", "m11_seed", "m12_seed"):
            spos = _body_com(scene, sname)
            if spos is not None:
                seed_positions.append(spos)
        for spos in seed_positions:
            loc = (spos - st_pos) @ st_mat
            if abs(float(loc[0])) <= 0.068 and abs(float(loc[1])) <= 0.052 and 0.0 <= float(loc[2]) <= 0.085:
                in_station += 1
                if float(spos[2]) <= 0.032:
                    on_mat += 1
        in_station = min(4, in_station)
        on_mat = min(4, on_mat)
        pts = in_station * 5 + on_mat * 5
        scores.append(
            MissionScore("M14", "Seeds of Renewal", pts, 40, f"dock={docks['M14']}, seeds={in_station} (mat={on_mat})")
        )

    # M15: Biocentric Architecture (No Equipment Constraint + dock-specific Environmental Bonus)
    can_q = _joint_qpos(scene, "m15_canopy_joint")
    sky_q = _joint_qpos(scene, "m15_skylight_joint")
    cmp_q = _joint_qpos(scene, "m15_compost_joint")
    if can_q is not None and sky_q is not None and cmp_q is not None:
        can_ok = float(np.rad2deg(can_q)) >= 45.0
        sky_ok = sky_q * 1000.0 >= 35.0
        cmp_ok = float(np.rad2deg(cmp_q)) >= 65.0
        dock = docks["M15"]
        env_bonus = (
            (dock == "mine" and can_ok)
            or (dock == "city" and sky_ok)
            or (dock == "farm" and cmp_ok)
        )
        pts = (10 if can_ok else 0) + (10 if sky_ok else 0) + (10 if cmp_ok else 0) + (10 if env_bonus else 0)
        detail = f"dock={dock}, canopy={np.rad2deg(can_q):.0f}deg, sky={sky_q*1000:.0f}mm, compost={np.rad2deg(cmp_q):.0f}deg"
        if _no_eq_zero("M15", ("m15_building_base", "m15_canopy", "m15_skylight", "m15_compost", "m15_crank")):
            pts = 0
            detail += " [NO_EQUIPMENT]"
        scores.append(MissionScore("M15", "Biocentric Architecture", pts, 40, detail))

    return ScoreReport(missions=scores)
