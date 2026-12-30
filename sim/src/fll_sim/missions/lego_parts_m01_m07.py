"""High-fidelity LDraw LEGO visual assemblies for BIOGLOW (2026-27) Missions M01–M07.

Faithfully matches the official LEGO isometric builds in `Prepack.pdf` (Pages 1–6) and aligns
every local body origin, joint axis, and clearance envelope with `fll_sim.missions.bioglow`.

Placement tuple format (matching `fll_sim.cad.visuals._export_colored_assembly`):
    `(dat_name, ldraw_color_code, pos_m_xyz, euler_rad_xyz, scale)`
"""

from __future__ import annotations

import math

import numpy as np

Placement = tuple[str, int, tuple[float, float, float], tuple[float, float, float], float]

_PI = float(np.pi)
_PI2 = float(np.pi / 2.0)

# Official LEGO LDraw color codes (verified against ~/ldraw/LDConfig.ldr)
_BLACK = 0
_BLUE = 1
_GREEN = 2
_RED = 4
_YELLOW = 14
_WHITE = 15
_TAN = 19
_ORANGE = 25
_MAGENTA = 26
_LIME = 27
_DARK_TAN = 28
_TRANS_LIGHT_BLUE = 41
_BROWN = 70
_LIGHT_GRAY = 71
_DARK_GRAY = 72
_MEDIUM_NOUGAT = 84
_DARK_PURPLE = 85
_DARK_BROWN = 308
_AZURE = 322


def _euler_align_z(tangent: tuple[float, float, float]) -> tuple[float, float, float]:
    """Returns XYZ Euler angles `(rx, ry, rz)` so `Rz @ Ry @ Rx` maps local `+Z` onto `tangent`."""
    tx, ty, tz = tangent
    norm = math.sqrt(tx * tx + ty * ty + tz * tz)
    if norm < 1e-9:
        return (0.0, 0.0, 0.0)
    ux, uy, uz = tx / norm, ty / norm, tz / norm
    ry = math.acos(max(-1.0, min(1.0, uz)))
    rz = math.atan2(uy, ux)
    return (0.0, ry, rz)


def _euler_align_y(tangent: tuple[float, float, float]) -> tuple[float, float, float]:
    """Returns XYZ Euler angles `(rx, ry, rz)` so `Rz @ Ry @ Rx` maps local `+Y` onto `tangent`."""
    tx, ty, tz = tangent
    norm = math.sqrt(tx * tx + ty * ty + tz * tz)
    if norm < 1e-9:
        return (0.0, 0.0, 0.0)
    ux, uy, uz = tx / norm, ty / norm, tz / norm
    ry = math.acos(max(-1.0, min(1.0, uz)))
    rz = math.atan2(uy, ux)
    return (_PI2, ry, rz)


def _sample_polyline_placements(
    pts: list[tuple[float, float, float]],
    dat_name: str,
    color_code: int,
    scale: float,
    part_axis: str = "y",
    step_m: float = 0.0042,
) -> list[Placement]:
    """Places evenly spaced tangent-aligned LDraw segments along a 3D curve."""
    arr = np.asarray(pts, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-6:
        return []

    n_seg = max(2, int(round(total / step_m)))
    s_samples = np.linspace(0.5 * total / n_seg, total - 0.5 * total / n_seg, n_seg)

    out: list[Placement] = []
    align_fn = _euler_align_y if part_axis == "y" else _euler_align_z
    for s in s_samples:
        idx = int(np.searchsorted(cum, s, side="right")) - 1
        idx = max(0, min(idx, len(arr) - 2))
        seg_l = seg_lens[idx]
        frac = (s - cum[idx]) / seg_l if seg_l > 1e-9 else 0.0
        pos = arr[idx] + frac * diffs[idx]
        tang = diffs[idx]
        euler = align_fn((float(tang[0]), float(tang[1]), float(tang[2])))
        out.append((dat_name, color_code, (float(pos[0]), float(pos[1]), float(pos[2])), euler, scale))
    return out


def _minifig_operator_placements(
    offset: tuple[float, float, float],
    yaw: float = -_PI2,
    scale: float = 0.92,
) -> list[Placement]:
    """M01 Drone Operator Minifigure with white helmet (`2446.dat`) & radio antenna (Prepack p. 1).

    Local origin is at the bottom center of the minifigure's feet (`z = 0`).
    """
    ox, oy, oz = offset
    c, s = math.cos(yaw), math.sin(yaw)

    def _xform(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        lx *= scale
        ly *= scale
        lz *= scale
        return (ox + c * lx - s * ly, oy + s * lx + c * ly, oz + lz)

    placements: list[Placement] = [
        # Hips & legs (teal/azure pants matching Prepack p. 1)
        ("970c00.dat", _AZURE, _xform(0.0, 0.0, 0.0160), (0.0, 0.0, yaw), scale),
        # Red/yellow jacket torso + arms
        ("973.dat", _RED, _xform(0.0, 0.0, 0.0322), (0.0, 0.0, yaw), scale),
        ("3818.dat", _YELLOW, _xform(-0.0068, 0.0, 0.0295), (0.0, 0.0, yaw), scale),
        ("3819.dat", _YELLOW, _xform(0.0068, 0.0, 0.0295), (0.0, 0.0, yaw), scale),
        # Classic printed smiley head
        ("3626cp01.dat", _YELLOW, _xform(0.0, 0.0, 0.0432), (0.0, 0.0, yaw), scale),
        # White full LEGO helmet (2446.dat) matching Prepack p. 1
        ("2446.dat", _WHITE, _xform(0.0, 0.0, 0.0450), (0.0, 0.0, yaw), scale),
        # White/light-gray radio antenna rising beside the operator's helmet
        ("3957a.dat", _LIGHT_GRAY, _xform(0.0085, 0.0030, 0.0330), (0.12, 0.0, yaw), scale * 0.78),
        # Handheld dark-tan/gold drone controller bar in front of torso
        ("3713.dat", _DARK_TAN, _xform(0.0, -0.0085, 0.0250), (0.0, _PI2, yaw), scale * 0.85),
    ]
    return placements


def _m02_ribbed_hoop_placements(side_sign: float) -> list[Placement]:
    """Builds one large curved lime ribbed hose hoop (Prepack p. 2) in `m02_trigger` frame.

    Sweeps from the yellow upper mast apex (`x=-0.020, y=0, z=0.116`) wide outward in `±Y`
    (`|y| ~ 0.088 m`, curving up to `z = 0.128 m`) and returns cleanly around to the front
    brown/lime stalk collar (`x=+0.022, y=±0.014, z=0.048`), keeping the center seed perch
    (`|x| < 0.020, |y| < 0.042, z in [0.082, 0.108]`) completely unobstructed.
    """
    n_ctrl = 48
    pts: list[tuple[float, float, float]] = []
    # Smooth parametric heart/circular loop from top yellow junction to front brown collar
    for i in range(n_ctrl + 1):
        u = i / n_ctrl  # 0 at top yellow junction -> 1 at front-lower brown socket
        # Angle sweeps from top-inner (+0.48*pi) around outer rim to bottom-front (-0.68*pi)
        theta = (0.48 * _PI) * (1.0 - u) + (-0.68 * _PI) * u
        # Radial envelope ~38 mm radius in YZ plane -> ~164 mm total width matching Prepack p. 2!
        r_y = 0.039 + 0.006 * math.sin(_PI * u)
        r_z = 0.036 + 0.005 * math.sin(_PI * u)
        cy = side_sign * 0.038
        cz = 0.084
        y = cy + side_sign * r_y * math.cos(theta)
        z = cz + r_z * math.sin(theta)
        # Smoothly blend X from behind-top (-0.024) through outer sweep (0.004) to front-bottom (+0.022)
        x = -0.024 * ((1.0 - u) ** 1.6) + 0.022 * (u ** 1.4) + 0.005 * math.sin(_PI * u)
        # Taper start & end right into the connectors
        if u < 0.08:
            t = u / 0.08
            x = -0.024 * (1.0 - t) + x * t
            y = side_sign * 0.008 * (1.0 - t) + y * t
            z = 0.116 * (1.0 - t) + z * t
        elif u > 0.90:
            t = (u - 0.90) / 0.10
            x = x * (1.0 - t) + 0.022 * t
            y = y * (1.0 - t) + (side_sign * 0.015) * t
            z = z * (1.0 - t) + 0.048 * t
        pts.append((x, y, z))

    # 32123a.dat (Technic Bush 1/2 Smooth, centered at origin, axis=Y, 7.2x4.0 mm)
    # At scale=0.92 (dia=6.6 mm, thick=3.7 mm) spaced at 4.1 mm, every rib shows a crisp LEGO hose groove!
    ribs = _sample_polyline_placements(
        pts,
        dat_name="32123a.dat",
        color_code=_LIME,
        scale=0.92,
        part_axis="y",
        step_m=0.0042,
    )
    return ribs


def _m04_medium_nougat_loop_placements(x_anchor: float = -0.006) -> list[Placement]:
    """Thin, graceful ~60 mm tall curved Medium-Nougat (`84`) oval loop (Prepack p. 4).

    Centered in the YZ plane at `x = x_anchor`, spanning `z = 0.012..0.074 m` (within
    `bioglow.py`'s loop collision envelope) with slender ~4.8 mm cylindrical beads.
    """
    n_ctrl = 44
    pts: list[tuple[float, float, float]] = []
    # Smooth teardrop/oval loop starting at (x_anchor, -0.005, 0.013), arching up to z=0.073,
    # swelling smoothly to y=±0.0175 at z=0.052, and returning to (x_anchor, +0.005, 0.013).
    for i in range(n_ctrl + 1):
        u = i / n_ctrl
        phi = -0.92 * _PI + u * (1.84 * _PI)  # -165 deg (bottom-right) -> 0 (top) -> +165 deg (bottom-left)
        # Teardrop width modulation: narrower near base clip, rounded oval crown on top
        height_frac = 0.5 * (1.0 + math.cos(phi))  # 0 at bottom, 1 at top
        width = 0.0175 * (0.36 + 0.64 * (height_frac ** 0.55))
        y = width * math.sin(phi)
        z = 0.043 + 0.030 * math.cos(phi)
        pts.append((x_anchor, y, z))

    # Slender Medium Nougat (84) cylindrical beads (18654.dat centered at origin, axis=Z, dia=7.2, len=8.0)
    # At scale=0.66 -> dia=4.75 mm, len=5.3 mm, spaced every 5.0 mm for an authentic beaded flexible loop!
    beads = _sample_polyline_placements(
        pts,
        dat_name="18654.dat",
        color_code=_MEDIUM_NOUGAT,
        scale=0.66,
        part_axis="z",
        step_m=0.0051,
    )
    # Slender accent collar beads at 10 mm intervals (32123a.dat dia=5.4 mm) matching Page 4's beaded string!
    collars = _sample_polyline_placements(
        pts,
        dat_name="32123a.dat",
        color_code=_MEDIUM_NOUGAT,
        scale=0.76,
        part_axis="y",
        step_m=0.0102,
    )
    return beads + collars


def _m02_seed_pod_placements() -> list[Placement]:
    """Realistic reddish-brown spiky/studded LEGO seed pod (~22 mm dia, centered at origin)."""
    return [
        # Reddish-brown fluted round core (6143.dat)
        ("6143.dat", _BROWN, (0.0, 0.0, 0.0038), (0.0, 0.0, 0.0), 0.88),
        # Upper & lower dish caps (4740.dat)
        ("4740.dat", _BROWN, (0.0, 0.0, 0.0074), (0.0, 0.0, 0.0), 0.94),
        ("4740.dat", _DARK_BROWN, (0.0, 0.0, -0.0074), (_PI, 0.0, 0.0), 0.94),
        # Medium-nougat & reddish-brown 5-petal spiky seed crowns (24866.dat)
        ("24866.dat", _BROWN, (0.0, 0.0, 0.0098), (0.0, 0.0, 0.0), 1.05),
        ("24866.dat", _MEDIUM_NOUGAT, (0.0086, 0.0, 0.0), (0.0, _PI2, 0.0), 0.92),
        ("24866.dat", _MEDIUM_NOUGAT, (-0.0086, 0.0, 0.0), (0.0, -_PI2, 0.0), 0.92),
        ("24866.dat", _BROWN, (0.0, 0.0086, 0.0), (-_PI2, 0.0, 0.0), 0.92),
        ("24866.dat", _BROWN, (0.0, -0.0086, 0.0), (_PI2, 0.0, 0.0), 0.92),
        # Studded top & bottom tips (6141.dat)
        ("6141.dat", _MEDIUM_NOUGAT, (0.0, 0.0, 0.0112), (0.0, 0.0, 0.0), 0.78),
        ("6141.dat", _BROWN, (0.0, 0.0, -0.0108), (_PI, 0.0, 0.0), 0.78),
    ]


def _m04_pointed_leaf_base(leaf_col: int, accent_col: int) -> list[Placement]:
    """Pointed green/lime wedge leaf atop a green-gray-green studded base (Prepack p. 4).

    Leaf points forward along `+X` (tip near `x=+0.040`, rear clip at `x=-0.012`), sitting cleanly
    at `z = -0.012..+0.013` in the `m04_leaf` / `m04_katydid` body frame.
    """
    return [
        # Layered green / light-gray / green studded base sandwich (Prepack p. 4!)
        ("3020.dat", _GREEN, (0.0, 0.0, -0.0088), (0.0, 0.0, 0.0), 1.0),
        ("3020.dat", _LIGHT_GRAY, (0.0, 0.0, -0.0056), (0.0, 0.0, 0.0), 1.0),
        ("3020.dat", _GREEN, (0.0, 0.0, -0.0024), (0.0, 0.0, 0.0), 1.0),
        # Rear stabilizer bar plate
        ("3023.dat", _DARK_GRAY, (-0.012, 0.0, -0.0024), (0.0, 0.0, _PI2), 1.0),
        # Sleek pointed left + right wedge leaf plates (65426.dat + 65429.dat rotated so -Y tip -> +X!)
        # 65426 has straight edge at +X=+8 mm, 65429 at -X=-8 mm; rotating rz=+pi/2 maps -Y -> +X and +X -> +Y.
        ("65426.dat", leaf_col, (0.022, -0.0080, 0.0024), (0.0, 0.0, _PI2), 1.0),
        ("65429.dat", leaf_col, (0.022, 0.0080, 0.0024), (0.0, 0.0, _PI2), 1.0),
        # Rear wider wedge wing plates (41769a.dat + 41770a.dat) blending seamlessly into the pointed tip
        ("41769a.dat", leaf_col, (-0.002, -0.0080, 0.0008), (0.0, 0.0, _PI2), 1.0),
        ("41770a.dat", leaf_col, (-0.002, 0.0080, 0.0008), (0.0, 0.0, _PI2), 1.0),
        # Central studded leaf vein spine (1x6 plate 3666.dat + sloped nose tip 54200.dat)
        ("3666.dat", accent_col, (0.010, 0.0, 0.0056), (0.0, 0.0, 0.0), 1.0),
        ("54200.dat", leaf_col, (0.036, 0.0, 0.0040), (0.0, 0.0, -_PI2), 0.90),
        # Green clip bracket at rear holding the medium-nougat oval loop
        ("60470b.dat", _GREEN, (-0.006, 0.0, 0.0088), (0.0, 0.0, _PI2), 1.0),
        ("3023.dat", _GREEN, (-0.006, 0.0, 0.0112), (0.0, 0.0, _PI2), 1.0),
    ]


def get_m01_m07_catalog() -> dict[str, list[Placement]]:
    """Returns high-fidelity LDraw assembly placements for BIOGLOW Missions M01–M07.

    Keys match the exact assembly names referenced by `fll_sim.missions.bioglow` and
    `fll_sim.missions.lego_parts.MISSION_ASSEMBLY_KEYS`.
    """
    catalog: dict[str, list[Placement]] = {}

    # =========================================================================
    # M01: Drone Survey (Prepack.pdf Page 1)
    # =========================================================================
    catalog["m01_west_anchor"] = [
        # Red sloped brick anchor block on West end of twin zip-line rails
        ("3032.dat", _RED, (0.0, 0.0, 0.0032), (0.0, 0.0, 0.0), 1.0),
        # Sloped West front (3037.dat 2x4 45-deg slope sloping down toward -X)
        ("3037.dat", _RED, (-0.012, 0.0, 0.0128), (0.0, 0.0, -_PI2), 1.0),
        # Stacked East red brick wall (3001.dat)
        ("3001.dat", _RED, (0.008, 0.0, 0.0128), (0.0, 0.0, _PI2), 1.0),
        ("3001.dat", _RED, (0.008, 0.0, 0.0224), (0.0, 0.0, _PI2), 1.0),
        ("3039.dat", _RED, (-0.004, -0.008, 0.0224), (0.0, 0.0, -_PI2), 1.0),
        ("3039.dat", _RED, (-0.004, 0.008, 0.0224), (0.0, 0.0, -_PI2), 1.0),
        ("3020.dat", _RED, (0.008, 0.0, 0.0256), (0.0, 0.0, _PI2), 1.0),
        # Dark-gray Technic rail clamps + black pins holding the twin rails at y=±20 mm, z=24 mm
        ("3700.dat", _DARK_GRAY, (0.012, -0.020, 0.0240), (0.0, 0.0, 0.0), 1.0),
        ("3700.dat", _DARK_GRAY, (0.012, 0.020, 0.0240), (0.0, 0.0, 0.0), 1.0),
        ("2780.dat", _BLACK, (0.020, -0.020, 0.0240), (0.0, 0.0, 0.0), 0.90),
        ("2780.dat", _BLACK, (0.020, 0.020, 0.0240), (0.0, 0.0, 0.0), 0.90),
    ]

    # Circular gray turntable + full LEGO minifig operator with white helmet & antenna
    east_radar_ring: list[Placement] = []
    # Small circular white/gray radar antenna ring behind the minifig operator (Prepack p. 1 top-right!)
    ring_pts = [
        (0.022, 0.009 * math.cos(a), 0.048 + 0.009 * math.sin(a))
        for a in np.linspace(0.0, 2.0 * _PI, 17)
    ]
    east_radar_ring.extend(
        _sample_polyline_placements(
            ring_pts,
            dat_name="18654.dat",
            color_code=_LIGHT_GRAY,
            scale=0.38,
            part_axis="z",
            step_m=0.0038,
        )
    )
    catalog["m01_east_turntable"] = [
        # Circular light/dark bluish gray turntable platform (11213.dat 6x6 + 60474.dat 4x4 + 3680c01.dat)
        ("11213.dat", _DARK_GRAY, (0.0, 0.0, 0.0046), (0.0, 0.0, 0.0), 1.40),
        ("3680c01.dat", _DARK_GRAY, (0.0, 0.0, 0.0094), (0.0, 0.0, 0.0), 1.65),
        ("60474.dat", _LIGHT_GRAY, (0.0, 0.0, 0.0156), (0.0, 0.0, 0.0), 1.85),
        ("11213.dat", _LIGHT_GRAY, (0.0, 0.0, 0.0214), (0.0, 0.0, 0.0), 1.35),
        ("60474.dat", _DARK_GRAY, (0.0, 0.0, 0.0246), (0.0, 0.0, 0.0), 1.20),
        # Twin rail-anchor Technic connectors on West edge (y=±20 mm, z=24 mm)
        ("32013.dat", _DARK_GRAY, (-0.024, -0.020, 0.0240), (0.0, 0.0, _PI2), 1.0),
        ("32013.dat", _DARK_GRAY, (-0.024, 0.020, 0.0240), (0.0, 0.0, _PI2), 1.0),
        # Green/lime control deck tile under operator
        ("3020.dat", _GREEN, (0.004, 0.0, 0.0256), (0.0, 0.0, _PI2), 0.90),
        ("3023.dat", _LIME, (-0.008, 0.0, 0.0272), (0.0, 0.0, _PI2), 0.95),
        # Operator minifigure with white helmet & antenna
        *_minifig_operator_placements(offset=(0.005, 0.0, 0.0256), yaw=-_PI2, scale=0.92),
        # Radar antenna support post & ring behind operator
        ("30374.dat", _DARK_GRAY, (0.022, 0.0, 0.0440), (0.0, 0.0, 0.0), 0.72),
        *east_radar_ring,
    ]

    catalog["m01_drone"] = [
        # White 4-circle LEGO Drone body (Prepack p. 1 center)
        ("3031.dat", _WHITE, (0.0, 0.0, 0.0064), (0.0, 0.0, 0.0), 1.0),
        ("3022.dat", _LIGHT_GRAY, (0.0, 0.0, 0.0096), (0.0, 0.0, 0.0), 1.0),
        ("3068b.dat", _WHITE, (0.0, 0.0, 0.0128), (0.0, 0.0, 0.0), 0.95),
        # 4 white circular rotor shrouds (4740.dat 2x2 white round dishes) at all 4 corners!
        ("4740.dat", _WHITE, (0.017, 0.017, 0.0104), (0.0, 0.0, 0.0), 1.05),
        ("4740.dat", _WHITE, (-0.017, 0.017, 0.0104), (0.0, 0.0, 0.0), 1.05),
        ("4740.dat", _WHITE, (0.017, -0.017, 0.0104), (0.0, 0.0, 0.0), 1.05),
        ("4740.dat", _WHITE, (-0.017, -0.017, 0.0104), (0.0, 0.0, 0.0), 1.05),
        # 4 dark-gray rotor hubs + 4 black propellers (6041.dat laid flat in XY)
        ("6141.dat", _DARK_GRAY, (0.017, 0.017, 0.0128), (0.0, 0.0, 0.0), 0.95),
        ("6141.dat", _DARK_GRAY, (-0.017, 0.017, 0.0128), (0.0, 0.0, 0.0), 0.95),
        ("6141.dat", _DARK_GRAY, (0.017, -0.017, 0.0128), (0.0, 0.0, 0.0), 0.95),
        ("6141.dat", _DARK_GRAY, (-0.017, -0.017, 0.0128), (0.0, 0.0, 0.0), 0.95),
        ("6041.dat", _BLACK, (0.017, 0.017, 0.0156), (_PI2, 0.0, 0.35), 0.68),
        ("6041.dat", _BLACK, (-0.017, 0.017, 0.0156), (_PI2, 0.0, 1.15), 0.68),
        ("6041.dat", _BLACK, (0.017, -0.017, 0.0156), (_PI2, 0.0, 2.05), 0.68),
        ("6041.dat", _BLACK, (-0.017, -0.017, 0.0156), (_PI2, 0.0, 2.75), 0.68),
        # Rail guide sleeves riding symmetrically on the twin black rails at y=±20 mm, z=0
        ("6536.dat", _DARK_GRAY, (0.0, 0.018, 0.0000), (-_PI2, 0.0, 0.0), 0.95),
        ("6536.dat", _DARK_GRAY, (0.0, -0.018, 0.0000), (_PI2, 0.0, 0.0), 0.95),
        ("32062.dat", _LIGHT_GRAY, (0.0, 0.0, 0.0000), (0.0, 0.0, _PI2), 2.2),
        # Translucent Light-Blue (41) 2x2 brick hanging underneath the drone (Prepack p. 1!)
        # Local Z in [-15.6, -4.4] mm -> world Z in [8.4, 19.6] mm (clearly visible & above mat)
        ("3022.dat", _LIGHT_GRAY, (0.0, 0.0, 0.0016), (0.0, 0.0, 0.0), 0.95),
        ("3003.dat", _TRANS_LIGHT_BLUE, (0.0, 0.0, -0.0060), (0.0, 0.0, 0.0), 1.0),
        ("3022.dat", _TRANS_LIGHT_BLUE, (0.0, 0.0, -0.0148), (0.0, 0.0, 0.0), 1.0),
    ]

    catalog["m01_lidar_base"] = [
        # Angled dark-gray LiDAR stand base with two gray Technic side brackets (Prepack p. 1 bottom-right!)
        # Central dark-gray Technic cross-bridge
        ("32524.dat", _DARK_GRAY, (0.0, 0.004, 0.0080), (0.0, 0.0, _PI2), 1.05),
        ("32524.dat", _LIGHT_GRAY, (0.0, 0.020, 0.0140), (0.0, 0.0, _PI2), 1.05),
        ("3009.dat", _DARK_GRAY, (0.0, -0.006, 0.0128), (0.0, 0.0, 0.0), 1.0),
        # Left (-X) & Right (+X) dark-gray Technic side foot brackets & vertical hinge cheeks (flush on mat z>=0)
        ("32526.dat", _DARK_GRAY, (-0.036, -0.016, 0.0040), (0.0, -_PI2, 0.0), 1.0),
        ("32526.dat", _DARK_GRAY, (0.036, -0.016, 0.0040), (0.0, -_PI2, 0.0), 1.0),
        ("32316.dat", _DARK_GRAY, (-0.034, 0.018, 0.0220), (_PI2, 0.0, 0.0), 0.95),
        ("32316.dat", _DARK_GRAY, (0.034, 0.018, 0.0220), (_PI2, 0.0, 0.0), 0.95),
        # Front stabilization pads matching the two gray feet on Prepack p. 1
        ("3701.dat", _DARK_GRAY, (-0.038, -0.018, 0.0112), (0.0, 0.0, _PI2), 0.90),
        ("3701.dat", _DARK_GRAY, (0.038, -0.018, 0.0112), (0.0, 0.0, _PI2), 0.90),
        ("2780.dat", _BLACK, (-0.034, 0.024, 0.0230), (0.0, 0.0, 0.0), 1.0),
        ("2780.dat", _BLACK, (0.034, 0.024, 0.0230), (0.0, 0.0, 0.0), 1.0),
        # Rear angled dark-gray support wedge behind the 45-deg map
        ("32140.dat", _LIGHT_GRAY, (-0.026, 0.022, 0.0200), (_PI2, 0.0, 0.0), 1.0),
        ("32140.dat", _LIGHT_GRAY, (0.026, 0.022, 0.0200), (_PI2, 0.0, 0.0), 1.0),
    ]

    # 45-degree tilted LiDAR survey map plate with green/red studded survey dots & protruding tan flip axle!
    # Local origin is at hinge (0, +0.024, +0.023) in m01_lidar_base; center of plate is around (0, -0.022, 0.014).
    # Tilt by rx = +0.72 rad (~41 deg) so top face slopes cleanly toward -Y (South) and +Z (Up).
    _tilt = 0.72
    _ct, _st = math.cos(_tilt), math.sin(_tilt)

    def _lidar_surf(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        """Transforms a point `(lx, ly, lz)` on the tilted LiDAR plate frame into `m01_lidar_map` frame."""
        cy, cz = -0.020, 0.014
        return (lx, cy + _ct * ly - _st * lz, cz + _st * ly + _ct * lz)

    catalog["m01_lidar_map"] = [
        # Angled light-gray & dark-gray base plate backing (3035.dat 4x8 + 3032.dat 4x6)
        ("3032.dat", _DARK_GRAY, _lidar_surf(0.0, 0.0, 0.0000), (_tilt, 0.0, 0.0), 1.05),
        ("3032.dat", _LIGHT_GRAY, _lidar_surf(0.0, 0.0, 0.0032), (_tilt, 0.0, 0.0), 1.05),
        # Twin gray Technic side brackets framing the tilted map
        ("32316.dat", _LIGHT_GRAY, _lidar_surf(-0.028, 0.0, 0.0020), (_tilt, 0.0, 0.0), 1.0),
        ("32316.dat", _LIGHT_GRAY, _lidar_surf(0.028, 0.0, 0.0020), (_tilt, 0.0, 0.0), 1.0),
        # Green & lime elevation contour plates on upper/right map region
        ("3020.dat", _GREEN, _lidar_surf(0.006, 0.008, 0.0064), (_tilt, 0.0, 0.0), 1.0),
        ("3022.dat", _GREEN, _lidar_surf(-0.012, 0.008, 0.0064), (_tilt, 0.0, 0.0), 0.95),
        ("3023.dat", _LIME, _lidar_surf(0.014, -0.004, 0.0064), (_tilt, 0.0, 0.0), 1.0),
        # Central reddish-brown terrain patch (matching Prepack p. 1 bottom-right!)
        ("3022.dat", _BROWN, _lidar_surf(0.000, -0.008, 0.0064), (_tilt, 0.0, 0.0), 1.0),
        # Green, Lime & RED round survey dots (6141.dat) studded across the tilted LiDAR map!
        ("6141.dat", _RED, _lidar_surf(-0.010, 0.004, 0.0096), (_tilt, 0.0, 0.0), 0.95),
        ("6141.dat", _RED, _lidar_surf(-0.018, 0.004, 0.0096), (_tilt, 0.0, 0.0), 0.95),
        ("6141.dat", _RED, _lidar_surf(-0.010, -0.004, 0.0096), (_tilt, 0.0, 0.0), 0.95),
        ("6141.dat", _GREEN, _lidar_surf(0.004, 0.010, 0.0096), (_tilt, 0.0, 0.0), 0.95),
        ("6141.dat", _GREEN, _lidar_surf(0.014, 0.010, 0.0096), (_tilt, 0.0, 0.0), 0.95),
        ("6141.dat", _LIME, _lidar_surf(0.016, 0.000, 0.0096), (_tilt, 0.0, 0.0), 0.95),
        ("6141.dat", _LIME, _lidar_surf(-0.002, 0.012, 0.0096), (_tilt, 0.0, 0.0), 0.95),
        # Protruding TAN cross-axle flip pin (`3705.dat` + `3713.dat` bush + collar) on West (-X) side!
        ("32013.dat", _DARK_GRAY, (-0.032, -0.024, 0.0120), (0.0, 0.0, 0.0), 1.0),
        ("3705.dat", _TAN, (-0.046, -0.024, 0.0120), (0.0, 0.0, 0.0), 1.0),
        ("3713.dat", _TAN, (-0.058, -0.024, 0.0120), (0.0, 0.0, _PI2), 1.0),
        ("32123a.dat", _DARK_TAN, (-0.042, -0.024, 0.0120), (0.0, 0.0, _PI2), 1.0),
    ]

    # =========================================================================
    # M02: Exploding Seeds (Prepack.pdf Page 2)
    # =========================================================================
    catalog["m02_base"] = [
        # Light bluish gray 7x5 Technic frame base (64179.dat) lying flat on mat
        ("64179.dat", _LIGHT_GRAY, (0.0, 0.0, 0.0040), (0.0, 0.0, _PI2), 1.15),
        # Side dark-gray & blue Technic locking pins (visible on Prepack p. 2)
        ("2780.dat", _DARK_GRAY, (0.026, 0.020, 0.0040), (0.0, 0.0, _PI2), 1.0),
        ("2780.dat", _DARK_GRAY, (-0.026, -0.020, 0.0040), (0.0, 0.0, _PI2), 1.0),
        ("43093.dat", _BLUE, (0.028, -0.012, 0.0040), (0.0, 0.0, 0.0), 1.0),
        # Vertical LIME Technic stalk rising straight up from center of frame (32524 + 32316)
        ("32524.dat", _LIME, (0.0, 0.006, 0.0300), (_PI2, 0.0, 0.0), 1.0),
        ("32316.dat", _LIME, (0.0, -0.006, 0.0260), (_PI2, 0.0, 0.0), 1.0),
        # Reddish-brown seed-pod cup detail mounted on lower stalk (Prepack p. 2)
        ("6143.dat", _BROWN, (0.010, 0.0, 0.0440), (0.0, 0.0, 0.0), 0.90),
        ("4740.dat", _BROWN, (0.010, 0.0, 0.0360), (_PI, 0.0, 0.0), 0.95),
        ("32034.dat", _DARK_GRAY, (0.0, 0.0, 0.0540), (0.0, 0.0, 0.0), 1.0),
    ]

    catalog["m02_trigger"] = [
        # Central lime lower/mid Technic stalk beams (32524.dat 7L + 32316.dat 5L)
        ("32524.dat", _LIME, (-0.004, 0.010, 0.0320), (_PI2, -0.18, 0.0), 1.0),
        ("32524.dat", _LIME, (-0.004, -0.010, 0.0320), (_PI2, -0.18, 0.0), 1.0),
        ("32316.dat", _LIME, (0.008, 0.0, 0.0280), (_PI2, 0.0, 0.0), 1.0),
        # Yellow upper central mast curving cleanly behind the seed perch up to the hoop junction (z=0.116)
        ("32524.dat", _YELLOW, (-0.024, 0.0, 0.0880), (_PI2, -0.10, 0.0), 1.02),
        ("32034.dat", _YELLOW, (-0.024, 0.0, 0.1160), (0.0, 0.0, _PI2), 1.15),
        ("32016.dat", _YELLOW, (-0.024, 0.008, 0.1140), (0.0, 0.0, 0.0), 1.0),
        ("32016.dat", _YELLOW, (-0.024, -0.008, 0.1140), (0.0, 0.0, _PI), 1.0),
        # Small magenta & lime floral accents on the stalk (visible on Prepack p. 2!)
        ("24866.dat", _DARK_PURPLE, (0.006, -0.016, 0.0260), (0.0, _PI2, 0.0), 1.15),
        ("24866.dat", _MAGENTA, (-0.022, 0.010, 0.0980), (0.0, _PI2, 0.0), 0.95),
        ("2423.dat", _LIME, (0.002, 0.022, 0.0560), (0.5, 0.0, 0.2), 0.72),
        ("2423.dat", _LIME, (0.002, -0.022, 0.0560), (-0.5, 0.0, _PI - 0.2), 0.72),
        # Front brown/medium-nougat seed-cup collars where both lime ribbed hoops plug in (z=0.048)
        ("6143.dat", _BROWN, (0.018, 0.015, 0.0480), (0.0, _PI2, 0.25), 0.85),
        ("6143.dat", _BROWN, (0.018, -0.015, 0.0480), (0.0, _PI2, -0.25), 0.85),
        ("4740.dat", _MEDIUM_NOUGAT, (0.022, 0.0, 0.0500), (0.0, _PI2, 0.0), 0.95),
        # Clean yellow seed perch tray (top at z=0.080 < 0.082 so the 3 physical seeds sit cleanly on top!)
        ("3034.dat", _YELLOW, (0.0, 0.0, 0.0772), (0.0, 0.0, _PI2), 1.25),
        ("32316.dat", _YELLOW, (0.0, 0.0, 0.0710), (0.0, 0.0, 0.0), 1.4),
        # TWO LARGE CURVED LIME RIBBED HOOPS arching wide left (+Y) and right (-Y)!
        *_m02_ribbed_hoop_placements(+1.0),
        *_m02_ribbed_hoop_placements(-1.0),
    ]

    catalog["m02_seed"] = _m02_seed_pod_placements()

    # =========================================================================
    # M03: Flip the Rock (Prepack.pdf Page 3)
    # =========================================================================
    catalog["m03_base"] = [
        # Lime 11x7 Technic frame (39794.dat) + twin lime side rails
        ("39794.dat", _LIME, (0.0, 0.0, 0.0080), (0.0, 0.0, _PI2), 1.0),
        ("32278.dat", _LIME, (0.0, 0.032, 0.0080), (0.0, 0.0, _PI2), 1.12),
        ("32278.dat", _LIME, (0.0, -0.032, 0.0080), (0.0, 0.0, _PI2), 1.12),
        # Dark bluish gray vertical end stanchions on BOTH West (-X) and East (+X) ends (Prepack p. 3!)
        ("32316.dat", _DARK_GRAY, (-0.064, 0.032, 0.0260), (_PI2, 0.0, 0.0), 1.05),
        ("32316.dat", _DARK_GRAY, (-0.064, -0.032, 0.0260), (_PI2, 0.0, 0.0), 1.05),
        ("32316.dat", _DARK_GRAY, (0.064, 0.032, 0.0240), (_PI2, 0.0, 0.0), 0.95),
        ("32316.dat", _DARK_GRAY, (0.064, -0.032, 0.0240), (_PI2, 0.0, 0.0), 0.95),
        # Dark-gray corner feet & hinge blocks
        ("32140.dat", _DARK_GRAY, (-0.064, 0.018, 0.0180), (_PI2, 0.0, _PI2), 1.0),
        ("32140.dat", _DARK_GRAY, (-0.064, -0.018, 0.0180), (_PI2, 0.0, -_PI2), 1.0),
        ("32523.dat", _DARK_GRAY, (0.064, 0.020, 0.0140), (0.0, 0.0, 0.0), 1.0),
        ("32523.dat", _DARK_GRAY, (0.064, -0.020, 0.0140), (0.0, 0.0, 0.0), 1.0),
        ("2780.dat", _BLACK, (-0.064, 0.036, 0.0140), (0.0, 0.0, _PI2), 1.0),
        ("2780.dat", _BLACK, (-0.064, -0.036, 0.0140), (0.0, 0.0, _PI2), 1.0),
        ("2780.dat", _BLACK, (0.064, 0.036, 0.0140), (0.0, 0.0, _PI2), 1.0),
        ("2780.dat", _BLACK, (0.064, -0.036, 0.0140), (0.0, 0.0, _PI2), 1.0),
    ]

    catalog["m03_rock"] = [
        # REDDISH-BROWN (70) sloped LEGO rock (NOT gray!) matching Prepack.pdf Page 3!
        ("3036.dat", _BROWN, (0.044, 0.0, 0.0040), (0.0, 0.0, 0.0), 1.25),
        ("3001.dat", _BROWN, (0.030, -0.008, 0.0136), (0.0, 0.0, 0.0), 1.15),
        ("3001.dat", _BROWN, (0.058, -0.008, 0.0136), (0.0, 0.0, 0.0), 1.15),
        ("3001.dat", _BROWN, (0.030, 0.010, 0.0136), (0.0, 0.0, 0.0), 1.15),
        ("3001.dat", _BROWN, (0.058, 0.010, 0.0136), (0.0, 0.0, 0.0), 1.15),
        # Upper reddish-brown stepped rock ledges & 45-deg slopes (3039 / 3038 / 3037)
        ("3037.dat", _BROWN, (0.044, -0.018, 0.0240), (0.0, 0.0, 0.0), 1.20),
        ("3038.dat", _BROWN, (0.020, 0.002, 0.0240), (0.0, 0.0, -_PI2), 1.15),
        ("3038.dat", _BROWN, (0.068, 0.002, 0.0240), (0.0, 0.0, _PI2), 1.15),
        ("3039.dat", _BROWN, (0.024, 0.016, 0.0240), (0.0, 0.0, _PI), 1.15),
        ("3039.dat", _BROWN, (0.064, 0.016, 0.0240), (0.0, 0.0, _PI), 1.15),
        ("3001.dat", _BROWN, (0.026, -0.006, 0.0336), (0.0, 0.0, 0.0), 1.05),
        ("3001.dat", _BROWN, (0.062, -0.006, 0.0336), (0.0, 0.0, 0.0), 1.05),
        ("3039.dat", _BROWN, (0.044, -0.014, 0.0368), (0.0, 0.0, 0.0), 1.15),
        # Subtle recessed dark-brown/dark-tan center hollow under the spider so it pops visually!
        ("3022.dat", _DARK_TAN, (0.044, 0.004, 0.0320), (0.0, 0.0, 0.0), 1.10),
        ("3020.dat", _BROWN, (0.044, -0.016, 0.0368), (0.0, 0.0, 0.0), 1.10),
        # Tiny brown LEGO Spider (30238.dat, color 70) perched right on top of the brown rock!
        ("30238.dat", _BROWN, (0.044, 0.004, 0.0338), (0.0, 0.0, 0.35), 1.15),
        # Green (2) vertical Technic beam front detail along the +Y face (Prepack p. 3!)
        ("32523.dat", _GREEN, (0.022, 0.030, 0.0160), (_PI2, 0.0, 0.0), 1.0),
        ("32523.dat", _GREEN, (0.030, 0.030, 0.0160), (_PI2, 0.0, 0.0), 1.0),
        ("32523.dat", _GREEN, (0.058, 0.030, 0.0160), (_PI2, 0.0, 0.0), 1.0),
        ("32523.dat", _GREEN, (0.066, 0.030, 0.0160), (_PI2, 0.0, 0.0), 1.0),
        # Green leaf/foliage accent tucked between the vertical green Technic beams on front
        ("2423.dat", _GREEN, (0.044, 0.032, 0.0160), (_PI2, 0.0, _PI), 0.78),
        ("3023.dat", _LIME, (0.044, 0.028, 0.0080), (0.0, 0.0, 0.0), 1.0),
        # Lime front flip lip on East edge (+X)
        ("3020.dat", _LIME, (0.092, 0.0, 0.0090), (0.0, 0.0, _PI2), 1.05),
    ]

    # Note: bioglow.py places TWO instances of `m03_flag_beam` inside `m03_flag` at z=+0.046 m
    # relative to the hinge at z=0.022 m! Offsetting the 5L red lever down to z=-0.026 m roots it
    # directly on the hinge pivot and makes each red lever a crisp ~40 mm tall angled lever (Prepack p. 3)
    # instead of a giant 90 mm pole.
    catalog["m03_flag_beam"] = [
        # Short angled RED 5L Technic liftarm (32316.dat, 39.2 mm tall, cleanly angled by ~18 deg)
        ("32316.dat", _RED, (0.005, 0.0, -0.0260), (_PI2, 0.30, 0.0), 1.0),
        # Pivot bush & axle cap rooted cleanly at the hinge (z = -0.044 -> +0.002 in m03_flag)
        ("3713.dat", _DARK_GRAY, (0.0, 0.0, -0.0440), (0.0, 0.0, 0.0), 1.0),
        ("32062.dat", _YELLOW, (0.0, 0.0, -0.0440), (0.0, 0.0, _PI2), 0.75),
    ]

    # =========================================================================
    # M04: Lucky Leaves (Prepack.pdf Page 4)
    # =========================================================================
    catalog["m04_leaf"] = [
        # Pointed GREEN (2) wedge leaf on gray/green studded base
        *_m04_pointed_leaf_base(leaf_col=_GREEN, accent_col=_GREEN),
        # Thin curved Medium-Nougat (84) oval loop (~60 mm tall, ~5 mm thin beads)
        *_m04_medium_nougat_loop_placements(x_anchor=-0.006),
    ]

    catalog["m04_katydid"] = [
        # Pointed LIME (27) wedge leaf Katydid disguise on matching gray/green studded base
        *_m04_pointed_leaf_base(leaf_col=_LIME, accent_col=_GREEN),
        # Subtle Katydid eyes & slender lime antennae peeking near the front tip
        ("6141.dat", _BLACK, (0.018, 0.0055, 0.0086), (0.0, 0.0, 0.0), 0.55),
        ("6141.dat", _BLACK, (0.018, -0.0055, 0.0086), (0.0, 0.0, 0.0), 0.55),
        ("3957a.dat", _LIME, (0.024, 0.0050, 0.0078), (0.18, 0.95, 0.0), 0.55),
        ("3957a.dat", _LIME, (0.024, -0.0050, 0.0078), (-0.18, 0.95, 0.0), 0.55),
        # Matching thin curved Medium-Nougat (84) oval loop
        *_m04_medium_nougat_loop_placements(x_anchor=-0.006),
    ]

    # =========================================================================
    # M05: Reaching Roots (Prepack.pdf Page 5)
    # =========================================================================
    catalog["m05_base"] = [
        # Light bluish gray 7x5 Technic frame (64179.dat standing upright on West side, x=-0.024)
        ("64179.dat", _LIGHT_GRAY, (-0.024, 0.0, 0.0320), (0.0, _PI2, 0.0), 1.12),
        ("43093.dat", _BLUE, (-0.024, 0.016, 0.0140), (0.0, 0.0, 0.0), 1.0),
        ("2780.dat", _BLACK, (-0.024, -0.016, 0.0480), (0.0, 0.0, 0.0), 1.0),
        ("3705.dat", _DARK_GRAY, (-0.010, 0.004, 0.0680), (0.0, 0.0, 0.0), 1.0),
        # Reddish-brown sloped root mound base (3032 / 3001 / 3039 / 3038)
        ("3032.dat", _BROWN, (0.010, -0.004, 0.0032), (0.0, 0.0, _PI2), 1.15),
        ("3001.dat", _BROWN, (0.010, 0.002, 0.0128), (0.0, 0.0, _PI2), 1.15),
        ("3001.dat", _BROWN, (0.010, 0.006, 0.0224), (0.0, 0.0, _PI2), 1.10),
        ("3039.dat", _BROWN, (0.010, -0.020, 0.0128), (0.0, 0.0, 0.0), 1.15),
        ("3038.dat", _BROWN, (0.010, -0.012, 0.0256), (0.0, 0.0, 0.0), 1.10),
        ("3039.dat", _BROWN, (0.010, 0.016, 0.0320), (0.0, 0.0, _PI), 1.05),
        # Bright GREEN (2) accent bricks/slopes embedded in the reddish-brown base (Prepack p. 5!)
        ("3040b.dat", _GREEN, (0.018, -0.016, 0.0200), (0.0, 0.0, 0.0), 1.05),
        ("3004.dat", _GREEN, (0.018, -0.004, 0.0296), (0.0, 0.0, _PI2), 1.0),
        ("3023.dat", _GREEN, (0.016, 0.016, 0.0400), (0.0, 0.0, 0.0), 1.0),
        # Vertical reddish-brown Technic uprights carrying the hinge at (0.006, 0.004, 0.068)
        ("32316.dat", _BROWN, (0.000, 0.004, 0.0500), (_PI2, 0.0, 0.0), 1.0),
        ("32316.dat", _BROWN, (0.012, 0.004, 0.0500), (_PI2, 0.0, 0.0), 1.0),
        # Bright green horizontal hinge cross-bar pin (Prepack p. 5!)
        ("32523.dat", _GREEN, (0.006, 0.004, 0.0680), (0.0, 0.0, _PI2), 1.15),
    ]

    catalog["m05_root_arm"] = [
        # Bent 135-deg reddish-brown Technic root arm (32009.dat + 32140.dat + 32348.dat)
        # Local origin is at hinge (0.006, 0.004, 0.068) in m05_base.
        # 32009.dat rotated by (0, -pi/2, 0) lies in YZ plane, sweeping upward (+Z) & South (-Y)!
        ("32009.dat", _BROWN, (-0.004, 0.004, 0.0000), (0.35, -_PI2, 0.0), 1.0),
        ("32009.dat", _BROWN, (0.004, 0.004, 0.0000), (0.35, -_PI2, 0.0), 1.0),
        ("32140.dat", _BROWN, (0.0, -0.028, 0.0180), (_PI2, 0.0, 0.0), 1.0),
        # Bright green Technic collar right below the curved dark-brown horn tip (Prepack p. 5!)
        ("32013.dat", _GREEN, (0.0, -0.048, 0.0460), (_PI2, 0.0, 0.0), 1.0),
        ("32062.dat", _RED, (0.0, -0.048, 0.0460), (0.0, 0.0, 0.0), 0.90),
        # Curved dark-brown horn tip (87747.dat) curling upward from top of root arm!
        ("87747.dat", _DARK_BROWN, (0.0, -0.050, 0.0520), (0.20, 0.0, _PI), 1.35),
        # Bright GREEN (2) 7L cross beam (32524.dat) running horizontally along X across the arm
        ("32524.dat", _GREEN, (0.0, -0.038, -0.0180), (0.0, 0.0, _PI2), 1.0),
        ("32316.dat", _GREEN, (0.0, -0.024, -0.0060), (0.65, 0.0, 0.0), 1.0),
        ("43093.dat", _BLUE, (0.0, -0.038, -0.0180), (_PI2, 0.0, 0.0), 1.0),
        # TWO PARALLEL RED (4) PUSH-BALL RODS extending South (-Y) to y=-0.078 at x=±0.020!
        # Left (-X) red push rod + red ball (32054 + 62462 + 32474)
        ("32054.dat", _RED, (-0.020, -0.050, -0.0180), (0.0, 0.0, _PI2), 1.05),
        ("62462.dat", _RED, (-0.020, -0.062, -0.0180), (0.0, 0.0, _PI2), 1.15),
        ("32474.dat", _RED, (-0.020, -0.078, -0.0180), (0.0, 0.0, 0.0), 1.65),
        # Right (+X) red push rod + red ball (32054 + 62462 + 32474)
        ("32054.dat", _RED, (0.020, -0.050, -0.0180), (0.0, 0.0, _PI2), 1.05),
        ("62462.dat", _RED, (0.020, -0.062, -0.0180), (0.0, 0.0, _PI2), 1.15),
        ("32474.dat", _RED, (0.020, -0.078, -0.0180), (0.0, 0.0, 0.0), 1.65),
    ]

    # =========================================================================
    # M06 & M07 Combined: Leafcutter Frenzy & Humongous Fungus (Prepack.pdf Page 6)
    # =========================================================================
    catalog["m06_m07_base_plate"] = [
        # White & light-gray baseplates (Prepack p. 6 explicitly shows white 6x10 & 2x10 plates!)
        ("3036.dat", _WHITE, (-0.044, 0.0, 0.0044), (0.0, 0.0, 0.0), 1.35),
        ("3036.dat", _WHITE, (0.044, 0.0, 0.0044), (0.0, 0.0, 0.0), 1.35),
        ("39794.dat", _DARK_GRAY, (0.0, 0.0, 0.0092), (0.0, 0.0, _PI2), 1.20),
    ]

    catalog["m06_nest"] = [
        # Tan & dark-tan brick walls of the arched leafcutter tunnel (West half at x=-0.048, y=-0.006)
        ("3009.dat", _TAN, (-0.078, -0.006, 0.0176), (0.0, 0.0, _PI2), 1.35),
        ("3009.dat", _DARK_TAN, (-0.078, -0.006, 0.0304), (0.0, 0.0, _PI2), 1.35),
        ("3009.dat", _TAN, (-0.078, -0.006, 0.0432), (0.0, 0.0, _PI2), 1.35),
        ("3009.dat", _TAN, (-0.018, -0.006, 0.0176), (0.0, 0.0, _PI2), 1.35),
        ("3009.dat", _DARK_TAN, (-0.018, -0.006, 0.0304), (0.0, 0.0, _PI2), 1.35),
        ("3009.dat", _TAN, (-0.018, -0.006, 0.0432), (0.0, 0.0, _PI2), 1.35),
        # Green grass/foliage accent strips on tunnel outer base walls (visible on Prepack p. 6!)
        ("3020.dat", _GREEN, (-0.082, -0.022, 0.0128), (0.0, 0.0, _PI2), 1.0),
        ("3020.dat", _GREEN, (-0.014, -0.022, 0.0128), (0.0, 0.0, _PI2), 1.0),
        # Tan 1x6x2 tunnel entrance arches front & back (3307.dat)
        ("3307.dat", _TAN, (-0.048, -0.038, 0.0560), (0.0, 0.0, 0.0), 1.35),
        ("3307.dat", _TAN, (-0.048, 0.026, 0.0560), (0.0, 0.0, 0.0), 1.35),
        # Tan & white layered tunnel roof (3036.dat + white mycelium roof highlights on East side of roof!)
        ("3036.dat", _TAN, (-0.048, -0.006, 0.0608), (0.0, 0.0, 0.0), 1.25),
        ("3035.dat", _DARK_TAN, (-0.058, -0.006, 0.0648), (0.0, 0.0, _PI2), 0.95),
        ("3020.dat", _WHITE, (-0.024, 0.002, 0.0656), (0.0, 0.0, _PI2), 1.15),
        ("3022.dat", _WHITE, (-0.026, -0.020, 0.0656), (0.0, 0.0, 0.0), 1.0),
        # Meshing dark-gray 12T bevel gear inside tunnel beside the rotating 24T gear
        ("32270.dat", _DARK_GRAY, (-0.028, -0.042, 0.0360), (0.0, 0.0, 0.0), 1.05),
        ("3713.dat", _TAN, (-0.028, -0.047, 0.0360), (0.0, 0.0, 0.0), 1.0),
        # 3 TALL POINTED SURFBOARD LEAF BLADES (`90397.dat` in Green 2, Orange 25, Yellow 14)!
        # Native 90397.dat has pointed nose at -Y (-32 mm); rx=-pi/2 points nose STRAIGHT UP (+Z)!
        ("90397.dat", _GREEN, (-0.056, -0.020, 0.0880), (-_PI2, 0.0, 0.15), 1.05),
        ("90397.dat", _ORANGE, (-0.048, -0.002, 0.0920), (-_PI2, 0.0, -0.08), 1.08),
        ("90397.dat", _YELLOW, (-0.040, 0.016, 0.0900), (-_PI2, 0.0, 0.10), 1.05),
        # White LEGO Gear Rack (3743.dat x3) on white 1x8 base plate along SW ant track
        ("3460.dat", _WHITE, (-0.065, -0.074, 0.0072), (0.0, 0.0, 1.10), 1.50),
        ("3743.dat", _WHITE, (-0.051, -0.046, 0.0112), (0.0, 0.0, 1.10), 1.0),
        ("3743.dat", _WHITE, (-0.065, -0.074, 0.0112), (0.0, 0.0, 1.10), 1.0),
        ("3743.dat", _WHITE, (-0.079, -0.102, 0.0112), (0.0, 0.0, 1.10), 1.0),
    ]

    catalog["m06_gear_wheel"] = [
        # Visible DARK-GRAY (72) spoked 24T LEGO gear (3648.dat, native XZ plane, axle along Y)
        ("3648.dat", _DARK_GRAY, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.08),
        ("3713.dat", _LIGHT_GRAY, (0.0, -0.005, 0.0), (0.0, 0.0, 0.0), 1.0),
        ("6141.dat", _TAN, (0.0085, -0.0045, 0.0), (_PI2, 0.0, 0.0), 0.72),
        ("6141.dat", _BLACK, (-0.0085, -0.0045, 0.0), (_PI2, 0.0, 0.0), 0.72),
    ]

    catalog["m06_ant"] = [
        # Brick-built RED Leafcutter Ant (Prepack p. 6 bottom-front!)
        ("3022.dat", _RED, (0.0, 0.0, 0.0016), (0.0, 0.0, 0.0), 1.05),
        ("3003.dat", _RED, (0.0, -0.008, 0.0096), (0.0, 0.0, 0.0), 0.95),
        ("15068.dat", _RED, (0.0, -0.010, 0.0112), (0.0, 0.0, 0.0), 0.95),
        ("3004.dat", _RED, (0.0, 0.008, 0.0096), (0.0, 0.0, _PI2), 0.95),
        ("11477.dat", _RED, (0.0, 0.010, 0.0112), (0.0, 0.0, 0.0), 0.95),
        # Black eyes & antennae
        ("6141.dat", _BLACK, (0.005, 0.016, 0.0135), (0.0, 0.0, 0.0), 0.55),
        ("6141.dat", _BLACK, (-0.005, 0.016, 0.0135), (0.0, 0.0, 0.0), 0.55),
        ("3957a.dat", _DARK_GRAY, (0.004, 0.018, 0.0120), (0.9, 0.25, 0.0), 0.40),
        ("3957a.dat", _DARK_GRAY, (-0.004, 0.018, 0.0120), (0.9, -0.25, 0.0), 0.40),
        # 6 splayed BLACK legs (3 on left, 3 on right — unmistakable on Prepack p. 6!)
        ("30374.dat", _BLACK, (0.012, -0.008, 0.0030), (0.20, 1.35, -0.30), 0.50),
        ("30374.dat", _BLACK, (0.012, 0.000, 0.0030), (0.00, 1.35, 0.00), 0.50),
        ("30374.dat", _BLACK, (0.012, 0.008, 0.0030), (-0.20, 1.35, 0.30), 0.50),
        ("30374.dat", _BLACK, (-0.012, -0.008, 0.0030), (0.20, -1.35, 0.30), 0.50),
        ("30374.dat", _BLACK, (-0.012, 0.000, 0.0030), (0.00, -1.35, 0.00), 0.50),
        ("30374.dat", _BLACK, (-0.012, 0.008, 0.0030), (-0.20, -1.35, -0.30), 0.50),
        # Bright GREEN LEGO leaf (2423.dat) carried on the ant's right side!
        ("2423.dat", _GREEN, (0.018, 0.006, 0.0140), (0.20, 0.45, 0.35), 1.0),
    ]

    catalog["m07_tower"] = [
        # Dark-gray & white Technic tower base on the East half (Prepack p. 6 right side!)
        ("3032.dat", _WHITE, (0.053, 0.012, 0.0112), (0.0, 0.0, 0.0), 1.25),
        ("3020.dat", _LIGHT_GRAY, (0.053, -0.012, 0.0144), (0.0, 0.0, 0.0), 1.15),
        # Dark-gray vertical Technic tower columns (32524.dat 7L)
        ("32524.dat", _DARK_GRAY, (0.022, 0.026, 0.0360), (_PI2, 0.0, 0.0), 1.05),
        ("32524.dat", _DARK_GRAY, (0.084, 0.026, 0.0360), (_PI2, 0.0, 0.0), 1.05),
        ("32524.dat", _LIGHT_GRAY, (0.030, 0.026, 0.0360), (_PI2, 0.0, 0.0), 1.05),
        ("32524.dat", _LIGHT_GRAY, (0.076, 0.026, 0.0360), (_PI2, 0.0, 0.0), 1.05),
        # Base Technic brick anchors & upper crossbar
        ("3701.dat", _DARK_GRAY, (0.022, 0.026, 0.0160), (0.0, 0.0, _PI2), 1.0),
        ("3701.dat", _DARK_GRAY, (0.084, 0.026, 0.0160), (0.0, 0.0, _PI2), 1.0),
        ("32525.dat", _DARK_GRAY, (0.053, 0.026, 0.0620), (0.0, 0.0, _PI2), 0.85),
        ("2780.dat", _BLACK, (0.022, 0.026, 0.0620), (0.0, 0.0, 0.0), 1.0),
        ("2780.dat", _BLACK, (0.084, 0.026, 0.0620), (0.0, 0.0, 0.0), 1.0),
    ]

    catalog["m07_mycelium"] = [
        # Tall WHITE (15) Technic scissor/lever slider assembly (Prepack p. 6 top-right!)
        # Twin upper 15L white Technic beams (32278.dat) extending North (+Y) over the wall
        ("32278.dat", _WHITE, (-0.016, 0.036, 0.0320), (0.0, 0.0, 0.0), 1.10),
        ("32278.dat", _WHITE, (0.016, 0.036, 0.0320), (0.0, 0.0, 0.0), 1.10),
        # Upper white structural cross-spacers & top scissor frame rails
        ("32316.dat", _WHITE, (0.0, 0.088, 0.0320), (0.0, 0.0, _PI2), 1.0),
        ("32316.dat", _WHITE, (0.0, 0.016, 0.0320), (0.0, 0.0, _PI2), 1.0),
        ("32524.dat", _WHITE, (-0.016, 0.048, 0.0520), (_PI2, 0.0, 0.0), 0.80),
        ("32524.dat", _WHITE, (0.016, 0.048, 0.0520), (_PI2, 0.0, 0.0), 0.80),
        # Red indicator block nestled inside upper white tower frame (visible on Prepack p. 6!)
        ("3003.dat", _RED, (0.0, 0.048, 0.0480), (0.0, 0.0, 0.0), 0.95),
        # Angled WHITE (15) diagonal lever arms (32525.dat 11L) descending forward to the red T-bar!
        ("32525.dat", _WHITE, (-0.014, -0.008, 0.0120), (0.62, 0.0, 0.0), 1.0),
        ("32525.dat", _WHITE, (0.014, -0.008, 0.0120), (0.62, 0.0, 0.0), 1.0),
        ("32013.dat", _WHITE, (-0.014, -0.040, -0.0100), (0.0, 0.0, 0.0), 1.0),
        ("32013.dat", _WHITE, (0.014, -0.040, -0.0100), (0.0, 0.0, 0.0), 1.0),
        # RED (4) T-bar crossbar (`40490.dat` 9L red beam + TWO RED BALLS `32474.dat` on both ends!)
        ("40490.dat", _RED, (0.0, -0.042, -0.0100), (0.0, 0.0, _PI2), 1.05),
        ("3713.dat", _RED, (-0.030, -0.042, -0.0100), (0.0, 0.0, _PI2), 1.0),
        ("3713.dat", _RED, (0.030, -0.042, -0.0100), (0.0, 0.0, _PI2), 1.0),
        ("32474.dat", _RED, (-0.040, -0.042, -0.0100), (0.0, 0.0, 0.0), 1.70),
        ("32474.dat", _RED, (0.040, -0.042, -0.0100), (0.0, 0.0, 0.0), 1.70),
    ]

    catalog["m07_scissor_arm"] = [
        # Tall WHITE (15) Technic scissor linkage arms (32524.dat + 32525.dat) articulated on East tower
        ("32524.dat", _WHITE, (-0.026, 0.0, 0.0120), (_PI2, 0.0, 0.0), 1.10),
        ("32524.dat", _WHITE, (0.026, 0.0, 0.0120), (_PI2, 0.0, 0.0), 1.10),
        ("32525.dat", _WHITE, (-0.018, 0.008, 0.0240), (_PI2 - 0.35, 0.0, 0.0), 0.90),
        ("32525.dat", _WHITE, (0.018, 0.008, 0.0240), (_PI2 - 0.35, 0.0, 0.0), 0.90),
        ("32316.dat", _WHITE, (0.0, 0.0, 0.0380), (0.0, 0.0, _PI2), 1.25),
        ("3706.dat", _DARK_GRAY, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.20),
        ("3713.dat", _LIGHT_GRAY, (-0.026, 0.0, 0.0), (0.0, 0.0, _PI2), 1.0),
        ("3713.dat", _LIGHT_GRAY, (0.026, 0.0, 0.0), (0.0, 0.0, _PI2), 1.0),
    ]

    return catalog
