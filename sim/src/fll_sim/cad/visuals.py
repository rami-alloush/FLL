"""Multi-color LDraw LEGO visual mesh builder & cache for MuJoCo rendering.

Triangulates official LDraw `.dat` parts from `~/ldraw` with true LEGO `LDConfig.ldr` colors,
caches compact `.obj` files under `assets/ldraw_cache/`, and provides reusable asset/geom XML
for both the SPIKE Prime Expansion Set (45681) Advanced Driving Base and BIOGLOW mission models.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from fll_sim.assets import ASSETS_DIR
from fll_sim.cad.ldraw import (
    LDRAW_TO_MUJOCO_4X4,
    LDU_TO_METERS,
    _LDrawLibraryResolver,
    _parse_ldraw_text,
    find_ldraw_dir,
)

LDRAW_CACHE_DIR = ASSETS_DIR / "ldraw_cache"

# Exact SPIKE Prime Large Hub (45601c01.dat) top surface coordinates in robot body frame (meters)
# Hub sits flush on the structural cradle at z = 0.040 m and is 32 mm tall -> flat white top at z = 0.072 m.
ADB_HUB_BOTTOM_Z_M: float = 0.040
ADB_HUB_TOP_Z_M: float = 0.072
ADB_HUB_CENTER_XY: tuple[float, float] = (-0.014, 0.0)

# LDraw rubber & metallic color classification for physically-based MuJoCo materials
RUBBER_COLOR_CODES: frozenset[int] = frozenset(
    {65, 66, 67, 256, 273, 324, 350, 375, 406, 449, 490, 496, 504, 511}
)
METALLIC_COLOR_CODES: frozenset[int] = frozenset({80, 81, 82, 334, 383, 494})

# Official LEGO sRGB fallback table (supplemented automatically by ~/ldraw/LDConfig.ldr)
DEFAULT_LEGO_COLORS: dict[int, tuple[float, float, float, float]] = {
    0: (0.11, 0.12, 0.13, 1.0),    # Black
    1: (0.08, 0.32, 0.68, 1.0),    # Blue
    2: (0.10, 0.50, 0.22, 1.0),    # Green
    4: (0.78, 0.12, 0.12, 1.0),    # Red
    14: (0.96, 0.80, 0.08, 1.0),   # Yellow
    15: (0.94, 0.95, 0.96, 1.0),   # White
    16: (0.68, 0.70, 0.72, 1.0),   # Main color fallback
    19: (0.85, 0.76, 0.56, 1.0),   # Tan
    25: (0.95, 0.48, 0.08, 1.0),   # Orange
    26: (0.58, 0.12, 0.36, 1.0),   # Magenta
    27: (0.62, 0.82, 0.16, 1.0),   # Lime
    28: (0.58, 0.44, 0.28, 1.0),   # Dark Tan
    70: (0.38, 0.21, 0.11, 1.0),   # Reddish Brown
    71: (0.64, 0.66, 0.68, 1.0),   # Light Bluish Gray
    72: (0.36, 0.38, 0.40, 1.0),   # Dark Bluish Gray
    85: (0.34, 0.16, 0.45, 1.0),   # Dark Purple (SPIKE frame purple)
    124: (0.66, 0.16, 0.48, 1.0),  # Bright Reddish Violet (SPIKE magenta)
    322: (0.04, 0.66, 0.85, 1.0),  # Medium Azure (SPIKE teal/azure)
    323: (0.56, 0.82, 0.92, 1.0),  # Light Aqua
    378: (0.48, 0.64, 0.50, 1.0),  # Sand Green
}

_LDCONFIG_CACHE: dict[int, tuple[float, float, float, float]] | None = None


def load_ldraw_colors(ldraw_dir: Path | None = None) -> dict[int, tuple[float, float, float, float]]:
    """Loads official LEGO RGBA colors from `LDConfig.ldr`."""
    global _LDCONFIG_CACHE
    if _LDCONFIG_CACHE is not None:
        return _LDCONFIG_CACHE

    colors = dict(DEFAULT_LEGO_COLORS)
    ldir = find_ldraw_dir(ldraw_dir)
    if ldir is not None:
        cfg = ldir / "LDConfig.ldr"
        if cfg.is_file():
            pat = re.compile(r"CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})(?:.*?ALPHA\s+(\d+))?")
            for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
                if "!COLOUR" not in line:
                    continue
                m = pat.search(line)
                if not m:
                    continue
                code = int(m.group(1))
                hx = m.group(2)
                alpha = int(m.group(3)) / 255.0 if m.group(3) else 1.0
                r = int(hx[0:2], 16) / 255.0
                g = int(hx[2:4], 16) / 255.0
                b = int(hx[4:6], 16) / 255.0
                colors[code] = (r, g, b, max(0.25, alpha))
    _LDCONFIG_CACHE = colors
    return colors


@dataclass
class ColoredMeshPart:
    mesh_name: str
    obj_path: Path
    color_code: int
    rgba: tuple[float, float, float, float]


class _ColoredLDrawResolver(_LDrawLibraryResolver):
    """Extends _LDrawLibraryResolver to preserve per-triangle LEGO color codes."""

    def __init__(self, ldraw_dir: Path) -> None:
        super().__init__(ldraw_dir)
        self._color_cache: dict[Path, list[tuple[int, np.ndarray, np.ndarray]] | None] = {}

    def load_dat_colored_ldu(
        self,
        ref_name: str,
        parent_color: int = 16,
        _depth: int = 0,
    ) -> dict[int, tuple[list[np.ndarray], list[np.ndarray]]]:
        """Returns `{resolved_color_code: ([verts_list], [faces_list])}` in LDU."""
        out: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
        if _depth > 48:
            return out
        fp = self.resolve_path(ref_name)
        if fp is None:
            return out

        raw_chunks = self._load_dat_raw_chunks(fp, _depth=_depth)
        if not raw_chunks:
            return out

        for raw_col, v, f in raw_chunks:
            col = parent_color if raw_col in (16, 24) else raw_col
            vlist, flist = out.setdefault(col, ([], []))
            vlist.append(v)
            flist.append(f)
        return out

    def _load_dat_raw_chunks(
        self,
        fp: Path,
        _depth: int = 0,
    ) -> list[tuple[int, np.ndarray, np.ndarray]] | None:
        """Caches raw `(color_code_or_16, verts_ldu, faces)` chunks for a `.dat` file."""
        if fp in self._color_cache:
            return self._color_cache[fp]
        if _depth > 48:
            return None

        text = fp.read_text(encoding="utf-8-sig", errors="replace")
        # Parse lines directly to capture color on type 1, 3, and 4 lines
        by_col_v: dict[int, list[np.ndarray]] = {}
        by_col_f: dict[int, list[np.ndarray]] = {}
        by_col_n: dict[int, int] = {}

        def _add_tri(col: int, pts: np.ndarray, inv: bool) -> None:
            off = by_col_n.get(col, 0)
            by_col_v.setdefault(col, []).append(pts)
            face = np.array([[0, 2, 1]] if inv else [[0, 1, 2]], dtype=np.int64) + off
            by_col_f.setdefault(col, []).append(face)
            by_col_n[col] = off + 3

        def _add_quad(col: int, pts: np.ndarray, inv: bool) -> None:
            off = by_col_n.get(col, 0)
            by_col_v.setdefault(col, []).append(pts)
            faces = (
                np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
                if inv
                else np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
            ) + off
            by_col_f.setdefault(col, []).append(faces)
            by_col_n[col] = off + 4

        cw_winding = False
        invert_next = False
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            toks = line.split()
            ltype = toks[0]
            if ltype == "0":
                up = line.upper()
                if "BFC" in up:
                    if "INVERTNEXT" in up:
                        invert_next = True
                    if "CERTIFY CW" in up or up.endswith(" CW"):
                        cw_winding = True
                    elif "CERTIFY CCW" in up or up.endswith(" CCW"):
                        cw_winding = False
                continue
            if ltype == "3" and len(toks) >= 11:
                try:
                    col = int(toks[1])
                    coords = [float(x) for x in toks[2:11]]
                except ValueError:
                    invert_next = False
                    continue
                pts = np.array(coords, dtype=np.float64).reshape(3, 3)
                _add_tri(col, pts, cw_winding ^ invert_next)
                invert_next = False
            elif ltype == "4" and len(toks) >= 14:
                try:
                    col = int(toks[1])
                    coords = [float(x) for x in toks[2:14]]
                except ValueError:
                    invert_next = False
                    continue
                pts = np.array(coords, dtype=np.float64).reshape(4, 3)
                _add_quad(col, pts, cw_winding ^ invert_next)
                invert_next = False
            elif ltype == "1" and len(toks) >= 15:
                try:
                    ref_col = int(toks[1])
                    vals = [float(x) for x in toks[2:14]]
                except ValueError:
                    invert_next = False
                    continue
                target = " ".join(toks[14:])
                mat = np.array(
                    [
                        [vals[3], vals[4], vals[5], vals[0]],
                        [vals[6], vals[7], vals[8], vals[1]],
                        [vals[9], vals[10], vals[11], vals[2]],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
                sub_fp = self.resolve_path(target)
                sub_chunks = self._load_dat_raw_chunks(sub_fp, _depth=_depth + 1) if sub_fp else None
                if sub_chunks:
                    det = float(np.linalg.det(mat[:3, :3]))
                    flip = (det < 0.0) ^ invert_next
                    rot = mat[:3, :3]
                    trans = mat[:3, 3]
                    for sc, sv, sf in sub_chunks:
                        eff_col = ref_col if sc in (16, 24) else sc
                        tv = (rot @ sv.T).T + trans
                        tf = sf[:, [0, 2, 1]] if flip else sf
                        off = by_col_n.get(eff_col, 0)
                        by_col_v.setdefault(eff_col, []).append(tv)
                        by_col_f.setdefault(eff_col, []).append(tf + off)
                        by_col_n[eff_col] = off + len(tv)
                invert_next = False
            else:
                invert_next = False

        chunks: list[tuple[int, np.ndarray, np.ndarray]] = []
        for col, vlist in by_col_v.items():
            chunks.append((col, np.vstack(vlist), np.vstack(by_col_f[col])))
        self._color_cache[fp] = chunks or None
        return self._color_cache[fp]


def _euler_xyz_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _ldu_to_mj_verts(verts_ldu: np.ndarray) -> np.ndarray:
    # LDRAW_TO_MUJOCO_4X4 already incorporates LDU_TO_METERS (0.0004 m/LDU)!
    return (LDRAW_TO_MUJOCO_4X4[:3, :3] @ verts_ldu.T).T


def _export_colored_assembly(
    cache_key: str,
    placements: list[tuple[str, int, tuple[float, float, float], tuple[float, float, float], float]],
    cache_dir: Path = LDRAW_CACHE_DIR,
    ldraw_dir: Path | None = None,
    use_cache: bool = True,
    write_manifest: bool = True,
) -> list[ColoredMeshPart]:
    """Exports a multi-part, multi-color LDraw LEGO assembly to cached per-color `.obj` files.

    Each placement tuple is:
      `(dat_name, color_code, pos_m_xyz, euler_rad_xyz, scale)`
    Positions and Euler rotations are applied in MuJoCo robot/part frame (meters, +X fwd, +Y left, +Z up)
    after converting each `.dat` part from LDU to MuJoCo coordinates.
    """
    manifest_path = cache_dir / f"{cache_key}_manifest.json"
    if use_cache and manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        parts: list[ColoredMeshPart] = []
        all_exist = True
        for item in data:
            op = (cache_dir / item["file"]).resolve()
            if not op.is_file():
                all_exist = False
                break
            parts.append(
                ColoredMeshPart(
                    mesh_name=item["mesh_name"],
                    obj_path=op,
                    color_code=int(item["color_code"]),
                    rgba=tuple(float(v) for v in item["rgba"]),
                )
            )
        if all_exist and parts:
            return parts

    ldir = find_ldraw_dir(ldraw_dir)
    if ldir is None:
        return []

    cache_dir.mkdir(parents=True, exist_ok=True)
    resolver = _ColoredLDrawResolver(ldir)
    palette = load_ldraw_colors(ldir)

    merged_v: dict[int, list[np.ndarray]] = {}
    merged_f: dict[int, list[np.ndarray]] = {}
    merged_n: dict[int, int] = {}

    for dat_name, col_code, pos_m, euler_rad, scale in placements:
        colored = resolver.load_dat_colored_ldu(dat_name, parent_color=col_code)
        rot_m = _euler_xyz_mat(*euler_rad)
        pos_vec = np.array(pos_m, dtype=np.float64)
        for col, (vlist, flist) in colored.items():
            # Combine within this part
            v_raw = np.vstack(vlist)
            f_parts: list[np.ndarray] = []
            local_off = 0
            for va, fa in zip(vlist, flist):
                f_parts.append(fa + local_off)
                local_off += len(va)
            f_raw = np.vstack(f_parts)

            v_mj = _ldu_to_mj_verts(v_raw) * scale
            v_mj = (rot_m @ v_mj.T).T + pos_vec

            off = merged_n.get(col, 0)
            merged_v.setdefault(col, []).append(v_mj)
            merged_f.setdefault(col, []).append(f_raw + off)
            merged_n[col] = off + len(v_mj)

    out_parts: list[ColoredMeshPart] = []
    manifest_entries: list[dict] = []
    for col in sorted(merged_v.keys()):
        v_all = np.vstack(merged_v[col])
        f_all = np.vstack(merged_f[col])
        tm = trimesh.Trimesh(vertices=v_all, faces=f_all, process=True)
        if len(tm.faces) == 0:
            continue
        fname = f"{cache_key}_c{col}.obj"
        obj_path = (cache_dir / fname).resolve()
        tm.export(obj_path)
        rgba = palette.get(col, DEFAULT_LEGO_COLORS[16])
        mname = f"ld_{cache_key}_c{col}"
        out_parts.append(ColoredMeshPart(mesh_name=mname, obj_path=obj_path, color_code=col, rgba=rgba))
        manifest_entries.append({"mesh_name": mname, "file": fname, "color_code": col, "rgba": list(rgba)})

    if write_manifest:
        manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    return out_parts


def export_colored_assembly(
    cache_key: str,
    placements: list[tuple[str, int, tuple[float, float, float], tuple[float, float, float], float]],
    out_dir: Path = LDRAW_CACHE_DIR,
    ldraw_dir: Path | None = None,
    use_cache: bool = False,
    write_manifest: bool = False,
) -> list[ColoredMeshPart]:
    """Public wrapper to export any multi-color LDraw Technic assembly into `out_dir`."""
    return _export_colored_assembly(
        cache_key=cache_key,
        placements=placements,
        cache_dir=out_dir,
        ldraw_dir=ldraw_dir,
        use_cache=use_cache,
        write_manifest=write_manifest,
    )


def ensure_adb_45681_visuals(
    cache_dir: Path = LDRAW_CACHE_DIR,
    ldraw_dir: Path | None = None,
) -> dict[str, list[ColoredMeshPart]]:
    """Builds/loads stud-accurate brick-level LDraw visuals for the SPIKE Prime Expansion (45681) ADB."""
    pi = float(np.pi)
    pi2 = float(np.pi / 2.0)

    # 1. Stud-Accurate ADB 45681 Chassis on an exact 8 mm LEGO Technic grid:
    #    Coordinate reference (robot body frame; z=0 is mat surface, drive axle at x=+0.018 m, z=+0.044 m):
    #    - Lower frame deck (z = 0.020 m, Z in [16, 24] mm — exactly 3 studs below drive axle):
    #        * 39790.dat (15x11 purple frame, rotZ 90): X in [-82, +38], Y in [-44, +44], Z in [16, 24]
    #        * 39794.dat (11x7 purple front frame):     X in [+38, +94], Y in [-44, +44], Z in [16, 24]
    #        * 64179.dat (7x5 purple rear brace):       X in [-74, -34], Y in [-28, +28], Z in [16, 24]
    #    - Mid reinforcement & Hub structural cradle (z = 0.028 m [24, 32] & z = 0.036 m [32, 40]):
    #        * 40490.dat side Medium Azure 9L beams bridging the X=+38 seam (Y in [±28.4, ±35.6], Z in [24, 32])
    #        * 32524.dat outer Medium Azure 7L motor-bed rails under front Medium Motors (Y in [±36.4, ±43.6], Z in [24, 32])
    #        * 32524.dat + 32525.dat structural Hub cradle beams seating Hub bottom flush at Z = 40.0 mm
    #    - 45601c01.dat (SPIKE Prime Large Hub, rotZ 90):
    #        * Seated flush at Z = 0.040 m -> X in [-58, +30], Y in [-28, +28], Z in [40, 72] mm
    #        * Flat white 5x5 LED matrix top at ADB_HUB_TOP_Z_M = 0.072 m, center ADB_HUB_CENTER_XY = (-0.014, 0.0)
    #    - 54675.dat (2x Large Angular Drive Motors, Ports E & A):
    #        * Drive shaft hubs centered directly on axle (x=+0.018, z=+0.044) with azure rotors facing outward (±Y)
    #        * Left euler=(-pi/2, +pi/2, 0), Right euler=(+pi/2, -pi/2, 0) -> X in [-42, +30], Y in [±36, ±68], Z in [24, 64]
    #        * Bottom Z=24 mm rests 0.0 mm flush on top of 39790 purple frame; connected to 88 mm wheels by black 2L axles
    #    - 54696p01.dat (2x Medium Angular Attachment Motors, Ports C & D):
    #        * Mounted cleanly at front-left/front-right (center y=±0.052 m, origin y=±0.048 m, x=+0.090 m, z=+0.044 m)
    #        * Outward azure output rotors aligned with attachment hinges (x=+0.090, z=+0.044); body X in [+30, +101.6]
    #          abuts 0.0 mm flush against front of Large Motors (X=+30.0) and rests flush on Z=32 mm azure rails
    #    - 3002.dat (2x Yellow 2x3 quick-mount bricks): bottom Z=56.0 mm seated flush atop Medium Motors (Z in [56.0, 67.2])
    #    - 37308.dat (2x Colour Sensors, Ports B & F): euler=(+pi/2, 0, 0) -> lenses face straight DOWN (-Z) at Z=8.4 mm,
    #        hanging cleanly inside the open bay of 39794 at (0.072, ±0.024, 0.028)
    #    - 37316.dat (1x Distance Sensor): euler=(0, 0, +pi/2) -> twin ultrasonic eyes face straight FORWARD (+X) at
    #        X=+89.6 mm, Z=44.0 mm, backed by a 7L Technic support beam between the front motors
    #    - 3648.dat (24T Technic Gear): tucked in the left bay Y in [+28.2, +35.9] between Distance Sensor & Left Medium Motor
    #    - 32054.dat (4x Red Quick-Release Pins): front (x=+0.094) & rear (x=-0.082) at y=±0.024, z=0.020
    hub_x, hub_y = ADB_HUB_CENTER_XY
    chassis_placements = [
        # --- Lower interlocking Dark Purple Technic frame deck (exact Z = 0.020 m, Z in [16, 24] mm) ---
        ("39790.dat", 85, (-0.022, 0.0, 0.020), (0.0, 0.0, pi2), 1.0),
        ("39794.dat", 85, ( 0.066, 0.0, 0.020), (0.0, 0.0, 0.0), 1.0),
        ("64179.dat", 85, (-0.054, 0.0, 0.020), (0.0, 0.0, 0.0), 1.0),
        # --- Side Medium Azure Technic reinforcement beams (Z = 0.028 m, Z in [24, 32] mm, flush on frame) ---
        ("40490.dat", 322, (0.026,  0.032, 0.028), (0.0, 0.0, pi2), 1.0),
        ("40490.dat", 322, (0.026, -0.032, 0.028), (0.0, 0.0, pi2), 1.0),
        # Outer Medium Azure 7L support rails directly beneath front Medium Motors (Z in [24, 32] mm)
        ("32524.dat", 322, (0.062,  0.040, 0.028), (0.0, 0.0, pi2), 1.0),
        ("32524.dat", 322, (0.062, -0.040, 0.028), (0.0, 0.0, pi2), 1.0),
        # --- Structural Hub cradle (Z in [24, 40] mm, seating Hub bottom 0.0 mm flush at Z = 0.040 m) ---
        ("32524.dat", 85, ( 0.018, 0.0, 0.028), (0.0, 0.0, 0.0), 1.0),
        ("32524.dat", 85, (-0.046, 0.0, 0.028), (0.0, 0.0, 0.0), 1.0),
        ("32524.dat", 72, ( 0.018, 0.0, 0.036), (0.0, 0.0, 0.0), 1.0),
        ("32524.dat", 72, (-0.046, 0.0, 0.036), (0.0, 0.0, 0.0), 1.0),
        ("32525.dat", 72, (hub_x,  0.024, 0.036), (0.0, 0.0, pi2), 1.0),
        ("32525.dat", 72, (hub_x, -0.024, 0.036), (0.0, 0.0, pi2), 1.0),
        # --- Official SPIKE Prime Large Hub (white top + yellow battery bottom, flat top at Z = 0.072 m) ---
        ("45601c01.dat", 15, (hub_x, hub_y, ADB_HUB_BOTTOM_Z_M), (0.0, 0.0, pi2), 1.0),
        # --- Left & Right Large Angular Drive Motors (Ports E & A, rotors outward ±Y on axle x=+0.018, z=0.044) ---
        ("54675.dat", 71, (0.018,  0.048, 0.044), (-pi2,  pi2, 0.0), 1.0),
        ("54675.dat", 71, (0.018, -0.048, 0.044), ( pi2, -pi2, 0.0), 1.0),
        # Black 2L Technic drive axles linking Large Motor hubs (y=±0.068) directly into 88 mm wheel hubs (y=±0.078)
        ("32062.dat", 0, (0.018,  0.072, 0.044), (0.0, 0.0, pi2), 1.0),
        ("32062.dat", 0, (0.018, -0.072, 0.044), (0.0, 0.0, pi2), 1.0),
        # --- Front-Left & Front-Right Medium Angular Attachment Motors (Ports C & D, rotors outward ±Y) ---
        ("54696p01.dat", 71, (0.090,  0.048, 0.044), (-pi2,  pi2, 0.0), 1.0),
        ("54696p01.dat", 71, (0.090, -0.048, 0.044), ( pi2, -pi2, 0.0), 1.0),
        # --- Yellow 2x3 quick-mount accent bricks seated 0.0 mm flush atop Medium Motors (bottom Z = 56.0 mm) ---
        ("3002.dat", 14, (0.066,  0.048, 0.0656), (0.0, 0.0, 0.0), 1.0),
        ("3002.dat", 14, (0.066, -0.048, 0.0656), (0.0, 0.0, 0.0), 1.0),
        # --- Dual Front Downward Colour Sensors (Ports B & F, optical lenses pointing straight down -Z) ---
        ("37308.dat", 0, (0.072,  0.024, 0.028), (pi2, 0.0, 0.0), 1.0),
        ("37308.dat", 0, (0.072, -0.024, 0.028), (pi2, 0.0, 0.0), 1.0),
        # --- Front Ultrasonic Distance Sensor (eyes facing straight forward +X at Z = 0.044 m) + mounting brace ---
        ("37316.dat", 0, (0.062, 0.0, 0.044), (0.0, 0.0, pi2), 1.0),
        ("32524.dat", 72, (0.054, 0.0, 0.044), (0.0, 0.0, 0.0), 1.0),
        # --- Front 24-tooth Technic Gear detail (left bay between Distance Sensor & Left Medium Motor) ---
        ("3648.dat", 72, (0.062, 0.032, 0.044), (0.0, 0.0, 0.0), 1.0),
        # --- 4 Red Quick-Release Attachment Pins (front & rear frame locks) ---
        ("32054.dat", 4, ( 0.094,  0.024, 0.020), (0.0, 0.0, 0.0), 1.0),
        ("32054.dat", 4, ( 0.094, -0.024, 0.020), (0.0, 0.0, 0.0), 1.0),
        ("32054.dat", 4, (-0.082,  0.024, 0.020), (0.0, 0.0, pi),  1.0),
        ("32054.dat", 4, (-0.082, -0.024, 0.020), (0.0, 0.0, pi),  1.0),
    ]

    # 2. Official 88 x 14 mm Expansion Wheel (49295p01.dat — dark gray spoked rim + medium azure integral rubber tire!)
    #    Native size_mm=(87.8, 14.0, 87.8) => axle is ALREADY along Y axis! Zero rotation needed!
    wheel_placements = [
        ("49295p01.dat", 72, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0),
    ]

    return {
        "chassis": _export_colored_assembly("adb45681_chassis", chassis_placements, cache_dir=cache_dir, ldraw_dir=ldraw_dir),
        "wheel": _export_colored_assembly("adb45681_wheel88", wheel_placements, cache_dir=cache_dir, ldraw_dir=ldraw_dir),
    }


def ensure_bioglow_lego_visuals(
    cache_dir: Path = LDRAW_CACHE_DIR,
    ldraw_dir: Path | None = None,
) -> dict[str, list[ColoredMeshPart]]:
    """Builds/loads reusable real LDraw LEGO part meshes for BIOGLOW mission model visuals."""
    pi2 = float(np.pi / 2.0)
    catalog: dict[str, list[tuple[str, int, tuple[float, float, float], tuple[float, float, float], float]]] = {
        # Reusable real LEGO frames & beams & decorative elements for mission models
        "frame_11x7_white": [("39794.dat", 15, (0.0, 0.0, 0.0), (pi2, 0.0, 0.0), 1.0)],
        "frame_11x7_black": [("39794.dat", 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)],
        "frame_7x5_gray": [("64179.dat", 71, (0.0, 0.0, 0.0), (0.0, pi2, 0.0), 1.0)],
        "frame_7x5_lime": [("64179.dat", 27, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)],
        "beam_11_red": [("32525.dat", 4, (0.0, 0.0, 0.0), (pi2, 0.0, 0.0), 1.0)],
        "beam_11_white": [("32525.dat", 15, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)],
        "beam_9_brown": [("40490.dat", 70, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)],
        "beam_7_lime": [("32524.dat", 27, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)],
        "gear_24_gray": [("3648.dat", 71, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)],
        "spider_black": [("30238.dat", 0, (0.0, 0.0, 0.0), (pi2, 0.0, 0.0), 1.4)],
        "leaves_green": [("2423.dat", 2, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.3)],
        "leaves_lime": [("2423.dat", 27, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.3)],
        "banana_gear_green": [("24121.dat", 2, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)],
    }
    return {
        key: _export_colored_assembly(f"bio_{key}", placements, cache_dir=cache_dir, ldraw_dir=ldraw_dir)
        for key, placements in catalog.items()
    }


def is_rubber_color(color_code: int) -> bool:
    """Returns True if an LDraw color code corresponds to matte LEGO rubber (e.g. c10322 tire)."""
    return color_code >= 10000 or color_code in RUBBER_COLOR_CODES


def colored_material_name(part: ColoredMeshPart) -> str:
    """Returns the unique MuJoCo material name corresponding to a ColoredMeshPart."""
    return f"mat_{part.mesh_name}"


def colored_material_properties(
    color_code: int,
    rgba: tuple[float, float, float, float],
) -> dict[str, float]:
    """Returns MuJoCo material optical parameters for LEGO ABS plastic, rubber, metal, or clear lens."""
    if is_rubber_color(color_code):
        return {"specular": 0.04, "shininess": 0.08, "reflectance": 0.00}
    if rgba[3] < 0.99:
        return {"specular": 0.72, "shininess": 0.85, "reflectance": 0.08}
    if color_code in METALLIC_COLOR_CODES:
        return {"specular": 0.78, "shininess": 0.82, "reflectance": 0.12}
    # Official glossy LEGO ABS plastic finish
    return {"specular": 0.55, "shininess": 0.65, "reflectance": 0.04}


def format_colored_material_xml(parts: list[ColoredMeshPart]) -> str:
    """Generates MuJoCo `<material>` definitions with glossy LEGO ABS / matte rubber shading."""
    lines: list[str] = []
    for p in parts:
        r, g, b, a = p.rgba
        props = colored_material_properties(p.color_code, p.rgba)
        mname = colored_material_name(p)
        if props["reflectance"] > 0.0:
            lines.append(
                f'    <material name="{mname}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.2f}" '
                f'specular="{props["specular"]:.2f}" shininess="{props["shininess"]:.2f}" '
                f'reflectance="{props["reflectance"]:.2f}"/>'
            )
        else:
            lines.append(
                f'    <material name="{mname}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.2f}" '
                f'specular="{props["specular"]:.2f}" shininess="{props["shininess"]:.2f}"/>'
            )
    return "\n".join(lines)


def format_colored_asset_xml(parts: list[ColoredMeshPart], include_materials: bool = True) -> str:
    """Generates MuJoCo `<mesh>` (and by default `<material>`) XML for a list of ColoredMeshParts."""
    mesh_lines = [
        f'    <mesh name="{p.mesh_name}" file="{p.obj_path.as_posix()}" inertia="shell"/>'
        for p in parts
    ]
    if include_materials and parts:
        mesh_lines.append(format_colored_material_xml(parts))
    return "\n".join(mesh_lines)


def format_colored_geom_xml(
    parts: list[ColoredMeshPart],
    prefix: str,
    pos: str = "0 0 0",
    euler: str | None = None,
    indent: str = "      ",
    use_material: bool = True,
) -> str:
    eu = f' euler="{euler}"' if euler else ""
    lines = []
    for p in parts:
        if use_material:
            shade = f'material="{colored_material_name(p)}"'
        else:
            r, g, b, a = p.rgba
            shade = f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.2f}"'
        lines.append(
            f'{indent}<geom name="{prefix}_{p.mesh_name}" type="mesh" mesh="{p.mesh_name}" '
            f'pos="{pos}"{eu} {shade} contype="0" conaffinity="0" mass="0"/>'
        )
    return "\n".join(lines)
