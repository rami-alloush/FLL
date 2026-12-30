"""High-fidelity LDraw LEGO visual assemblies for BIOGLOW Missions M08–M15.

Faithfully matches the official LEGO isometric builds in
`reference/building-instructions/English-US/Prepack.pdf` (Pages 7–13) while aligning
exact local body origins and joint frames with `fll_sim.missions.bioglow`.

Exports `get_m08_m15_catalog() -> dict[str, list[Placement]]`.
"""

from __future__ import annotations

import numpy as np

# Placement tuple matching `_export_colored_assembly`:
# (dat_name, ldraw_color_code, pos_m_xyz, euler_rad_xyz, scale)
Placement = tuple[str, int, tuple[float, float, float], tuple[float, float, float], float]

_PI = float(np.pi)
_PI2 = float(np.pi / 2.0)

# LEGO standard LDraw color codes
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
_BROWN = 70
_LIGHT_GRAY = 71
_DARK_GRAY = 72
_DARK_PURPLE = 85
_BRIGHT_PINK = 29
_AZURE = 322
_AQUA = 323
_SAND_GREEN = 378


def _minifig_placements(
    offset: tuple[float, float, float],
    yaw: float = 0.0,
    legs_col: int = _BLUE,
    torso_col: int = _AZURE,
    head_col: int = _YELLOW,
    hat_col: int = _RED,
    hat_dat: str = "3624.dat",
    hat_z_offset: float = 0.0458,
    scale: float = 1.0,
) -> list[Placement]:
    """Builds a multi-part LEGO Minifigure (legs, torso, arms, smiley head, hat/hood).

    Local origin is at the bottom center of the minifigure's feet (z = 0).
    """
    ox, oy, oz = offset
    c, s = float(np.cos(yaw)), float(np.sin(yaw))

    def _xform(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        lx *= scale
        ly *= scale
        lz *= scale
        return (ox + c * lx - s * ly, oy + s * lx + c * ly, oz + lz)

    return [
        # Hips + legs (970c00.dat: min_z = -16.0 mm -> feet sit flush at z=0)
        ("970c00.dat", legs_col, _xform(0.0, 0.0, 0.0160), (0.0, 0.0, yaw), scale),
        # Torso (973.dat: min_z = -12.8 mm)
        ("973.dat", torso_col, _xform(0.0, 0.0, 0.0322), (0.0, 0.0, yaw), scale),
        # Left & right arms
        ("3818.dat", torso_col, _xform(-0.0068, 0.0, 0.0295), (0.0, 0.0, yaw), scale),
        ("3819.dat", torso_col, _xform(0.0068, 0.0, 0.0295), (0.0, 0.0, yaw), scale),
        # Printed classic smiley head (3626cp01.dat)
        ("3626cp01.dat", head_col, _xform(0.0, 0.0, 0.0432), (0.0, 0.0, yaw), scale),
        # Headgear (cap 3624.dat, hood 30381.dat, fedora 61506.dat)
        (hat_dat, hat_col, _xform(0.0, 0.0, hat_z_offset), (0.0, 0.0, yaw), scale),
    ]


def _dock_cradle_placements(
    side_frame_col: int = _BLACK,
    base_scale: float = 1.08,
    include_top_yellow_locks: bool = True,
) -> list[Placement]:
    """Authentic M13/M14/M15 interchangeable dock cradle (Prepack.pdf Pages 11–13).

    Includes dark-gray 15x11 open-center base frame (`39790.dat`, color 72),
    vertical 11x7 side frames (`39794.dat`), and bright yellow/lime corner bumper locks.
    """
    parts: list[Placement] = [
        # Dark bluish gray 15x11 base cradle (120 mm along X x 88 mm along Y, flat on mat)
        ("39790.dat", _DARK_GRAY, (0.0, 0.0, 0.0044), (0.0, 0.0, _PI2), base_scale),
        # Upright 11x7 side frames (88 mm along X x 56 mm tall along Z, at y = +/-0.046)
        ("39794.dat", side_frame_col, (0.0, 0.046, 0.0360), (_PI2, _PI2, 0.0), 1.15),
        ("39794.dat", side_frame_col, (0.0, -0.046, 0.0360), (_PI2, _PI2, 0.0), 1.15),
        # Upright black end loop frames at x = +/-0.058 (56 mm wide along Y x 56 mm tall)
        ("64179.dat", _BLACK, (-0.058, 0.0, 0.0360), (_PI2, 0.0, _PI2), 1.15),
        ("64179.dat", _BLACK, (0.058, 0.0, 0.0360), (_PI2, 0.0, _PI2), 1.15),
        # Corner Technic pins (blue/black/red locking pins)
        ("6558.dat", _BLUE, (-0.052, 0.046, 0.0120), (0.0, 0.0, _PI2), 0.9),
        ("6558.dat", _BLUE, (0.052, -0.046, 0.0120), (0.0, 0.0, _PI2), 0.9),
        ("2780.dat", _BLACK, (0.052, 0.046, 0.0120), (0.0, 0.0, _PI2), 0.9),
        ("2780.dat", _BLACK, (-0.052, -0.046, 0.0120), (0.0, 0.0, _PI2), 0.9),
    ]
    if include_top_yellow_locks:
        # Signature bright yellow (3023b) & lime (32523) corner bumper locks (Pages 11–13)
        parts.extend([
            # Front-left (+Y, -X) and Back-right (-Y, +X) lime vertical bumper posts + yellow caps
            ("32523.dat", _LIME, (-0.046, 0.049, 0.0520), (_PI2, 0.0, 0.0), 1.05),
            ("32523.dat", _LIME, (0.046, -0.049, 0.0520), (_PI2, 0.0, 0.0), 1.05),
            ("3023b.dat", _YELLOW, (-0.046, 0.049, 0.0680), (0.0, 0.0, 0.0), 1.05),
            ("3023b.dat", _YELLOW, (0.046, -0.049, 0.0680), (0.0, 0.0, 0.0), 1.05),
            # Opposite lower lime bumper guards
            ("32523.dat", _LIME, (-0.046, -0.049, 0.0180), (_PI2, 0.0, 0.0), 1.0),
            ("32523.dat", _LIME, (0.046, 0.049, 0.0180), (_PI2, 0.0, 0.0), 1.0),
        ])
    return parts


def _build_m08_m09() -> dict[str, list[Placement]]:
    """M08 Tangled & M09 Research Platform — Official Prepack.pdf Page 7."""
    # -----------------------------------------------------------------------
    # m08_m09_tree: Tall stacked brown tree trunk + wide multi-tier green/lime canopy
    #               + diagonal gray/brown 15L parallelogram lift beams + red/yellow scissor bars
    # -----------------------------------------------------------------------
    tree: list[Placement] = [
        # Root base plates & radiating brown Technic root beams (z = 0..16 mm)
        ("3036.dat", _BROWN, (-0.028, 0.004, 0.0040), (0.0, 0.0, 0.0), 1.15),
        ("3036.dat", _BROWN, (0.028, 0.004, 0.0040), (0.0, 0.0, 0.0), 1.15),
        ("32524.dat", _BROWN, (-0.042, -0.018, 0.0040), (0.0, 0.0, 0.95), 1.0),
        ("32524.dat", _BROWN, (0.044, -0.022, 0.0040), (0.0, 0.0, -0.85), 1.0),
        ("32524.dat", _BROWN, (0.004, 0.036, 0.0040), (0.0, 0.0, _PI2), 1.0),
        # Lush green & lime moss mound on front-left root base (Page 7 bottom-left)
        ("3039.dat", _GREEN, (-0.048, -0.020, 0.0160), (0.0, 0.0, -_PI2), 1.15),
        ("3003.dat", _GREEN, (-0.034, -0.018, 0.0140), (0.0, 0.0, 0.0), 1.0),
        ("3022.dat", _LIME, (-0.046, -0.012, 0.0200), (0.0, 0.0, 0.0), 1.0),
        ("3020.dat", _GREEN, (-0.020, -0.032, 0.0080), (0.0, 0.0, 0.0), 1.0),
    ]

    # Tall stacked reddish-brown Technic & brick tree trunk (z = 0.018 .. 0.228 m)
    for idx in range(11):
        z_lvl = 0.022 + idx * 0.0185
        col = _BROWN if idx % 4 != 3 else _DARK_TAN
        tree.append(
            ("3001.dat", col, (0.0, 0.014, z_lvl), (0.0, 0.0, _PI2 if idx % 2 else 0.0), 1.42)
        )
        tree.append(("6143.dat", _BROWN, (-0.018, 0.014, z_lvl), (0.0, 0.0, 0.0), 1.08))
        tree.append(("6143.dat", _BROWN, (0.018, 0.014, z_lvl), (0.0, 0.0, 0.0), 1.08))

    # Vertical reddish-brown 15L Technic trunk rails + dark-gray front lift guide track (Page 7)
    tree.extend([
        ("32278.dat", _BROWN, (-0.022, -0.006, 0.1400), (_PI2, 0.0, 0.0), 1.0),
        ("32278.dat", _BROWN, (0.022, -0.006, 0.1400), (_PI2, 0.0, 0.0), 1.0),
        ("32278.dat", _BROWN, (-0.022, 0.028, 0.1400), (_PI2, 0.0, 0.0), 1.0),
        ("32278.dat", _BROWN, (0.022, 0.028, 0.1400), (_PI2, 0.0, 0.0), 1.0),
        # Dark-gray vertical center guide channel with visible blue/red/yellow pins (Page 7)
        ("32278.dat", _DARK_GRAY, (0.004, -0.014, 0.1320), (_PI2, 0.0, 0.0), 1.0),
        ("32523.dat", _YELLOW, (0.014, -0.014, 0.1860), (_PI2, 0.0, 0.0), 1.0),
        ("32523.dat", _RED, (0.032, -0.010, 0.1380), (0.0, 0.0, _PI2), 1.0),
        ("6558.dat", _BLUE, (0.022, -0.012, 0.1720), (0.0, 0.0, _PI2), 0.9),
        ("6558.dat", _BLUE, (0.022, -0.012, 0.1560), (0.0, 0.0, _PI2), 0.9),
        # Upper left brown branch holding the red seed-pod drop hanger right down to m09_seed (z=0.128)
        ("32525.dat", _BROWN, (-0.044, -0.004, 0.2140), (0.0, 0.35, _PI2), 0.95),
        ("32140.dat", _RED, (-0.068, -0.018, 0.2000), (_PI2, 0.0, _PI2), 1.0),
        ("40490.dat", _RED, (-0.072, -0.022, 0.1640), (_PI2, 0.0, 0.0), 1.05),
        ("32013.dat", _RED, (-0.072, -0.022, 0.1260), (0.0, 0.0, 0.0), 1.0),
    ])

    # Diagonal gray (32278) & reddish-brown (32278) 15L parallelogram lift beams
    # + red & yellow lower scissor bars directly beneath the Research Platform (Page 7!)
    # Note: Rx(pi/2) puts beam along Z; then Ry(theta) tilts it in the XZ plane!
    tree.extend([
        # Front-left sloping light-gray 15L parallelogram lift beam (bottom-left to top-right)
        ("32278.dat", _LIGHT_GRAY, (-0.014, -0.068, 0.0560), (_PI2, 1.05, 0.0), 1.0),
        # Parallel rear-left light-gray 15L parallelogram lift beam
        ("32278.dat", _LIGHT_GRAY, (-0.014, -0.036, 0.0560), (_PI2, 1.05, 0.0), 1.0),
        # Cross-bracing reddish-brown 15L parallelogram lift beams
        ("32278.dat", _BROWN, (-0.010, -0.058, 0.0520), (_PI2, -1.02, 0.0), 1.0),
        ("32278.dat", _BROWN, (-0.010, -0.042, 0.0520), (_PI2, -1.02, 0.0), 1.0),
        # Left angled light-gray 9L side strut (Page 7 left diagonal bar)
        ("40490.dat", _LIGHT_GRAY, (-0.050, -0.044, 0.0560), (_PI2, -0.55, 0.0), 1.0),
        ("32524.dat", _LIGHT_GRAY, (-0.036, -0.060, 0.0620), (_PI2, -0.45, 0.0), 1.0),
        # Red & bright yellow lower scissor bars under the platform (Page 7 bottom!)
        ("32524.dat", _YELLOW, (0.006, -0.066, 0.0280), (_PI2, 1.18, 0.0), 1.0),
        ("32524.dat", _RED, (-0.024, -0.064, 0.0220), (_PI2, 1.32, 0.0), 1.0),
        ("32316.dat", _RED, (0.002, -0.052, 0.0180), (_PI2, -0.65, 0.0), 1.0),
        ("32316.dat", _RED, (0.020, -0.044, 0.0180), (_PI2, -0.65, 0.0), 1.0),
        ("32524.dat", _RED, (0.036, -0.048, 0.0300), (_PI2, 1.15, 0.0), 1.0),
        ("32054.dat", _RED, (-0.052, -0.052, 0.0200), (0.0, 0.0, 0.0), 1.0),
        ("32523.dat", _LIME, (-0.058, -0.032, 0.0540), (_PI2, -0.55, 0.0), 0.9),
    ])

    # Lush wide multi-tier green & lime canopy (2417/2423) spanning ~260 mm wide (Page 7 top!)
    tree.extend([
        # Structural brown canopy boughs
        ("32278.dat", _BROWN, (-0.054, 0.014, 0.2280), (_PI2, 1.48, 0.0), 1.0),
        ("32278.dat", _BROWN, (0.060, 0.014, 0.2360), (_PI2, -1.42, 0.0), 1.0),
        ("32524.dat", _BROWN, (0.004, 0.014, 0.2380), (_PI2, -0.45, 0.0), 0.95),
        # Tier 1: Wide spreading green & lime 6x5 leaves (2417.dat)
        ("2417.dat", _GREEN, (-0.098, 0.006, 0.2240), (0.0, 0.14, 0.45), 1.35),
        ("2417.dat", _GREEN, (-0.054, 0.016, 0.2320), (0.0, 0.08, 0.18), 1.38),
        ("2417.dat", _LIME, (-0.016, -0.006, 0.2400), (-0.08, 0.0, _PI), 1.32),
        ("2417.dat", _GREEN, (0.022, 0.028, 0.2440), (0.08, -0.06, -0.15), 1.35),
        ("2417.dat", _LIME, (0.068, 0.016, 0.2480), (0.0, -0.10, -0.35), 1.35),
        ("2417.dat", _GREEN, (0.108, 0.010, 0.2420), (0.0, -0.14, -0.55), 1.30),
        # Tier 2: Upper layered 4x3 leaves (2423.dat)
        ("2423.dat", _LIME, (-0.078, -0.008, 0.2380), (0.0, 0.08, 0.75), 1.25),
        ("2423.dat", _GREEN, (-0.036, 0.026, 0.2460), (0.0, 0.0, -0.5), 1.28),
        ("2423.dat", _LIME, (0.008, 0.008, 0.2520), (0.0, 0.0, 0.3), 1.25),
        ("2423.dat", _GREEN, (0.052, -0.008, 0.2560), (0.0, -0.05, -0.8), 1.25),
        ("2423.dat", _LIME, (0.092, 0.020, 0.2500), (0.0, -0.10, 0.9), 1.20),
        # Small yellow/red/orange/white forest canopy details (Page 7 top accents!)
        ("1747.dat", _LIME, (0.032, 0.018, 0.2540), (0.0, 0.0, 0.2), 0.95),
        ("1747.dat", _LIME, (-0.062, 0.012, 0.2400), (0.0, 0.0, -0.5), 0.95),
        # Little red-and-white forest mushroom/birdhouse cluster at center crown
        ("3062b.dat", _WHITE, (0.014, 0.012, 0.2600), (0.0, 0.0, 0.0), 1.0),
        ("4740.dat", _RED, (0.014, 0.012, 0.2640), (0.0, 0.0, 0.0), 0.95),
        # Yellow/orange/red canopy blossoms & tan nest/bird on left bough
        ("24866.dat", _YELLOW, (-0.066, 0.016, 0.2480), (0.0, 0.0, 0.0), 1.15),
        ("24866.dat", _ORANGE, (0.074, 0.014, 0.2600), (0.0, 0.0, 0.4), 1.15),
        ("24866.dat", _RED, (0.106, 0.010, 0.2520), (0.0, 0.0, 0.8), 1.10),
        ("24866.dat", _YELLOW, (-0.028, -0.010, 0.2480), (0.0, 0.0, 0.3), 1.10),
        ("41835.dat", _TAN, (-0.056, 0.014, 0.2440), (0.0, 0.0, 0.6), 0.95),
    ])

    # -----------------------------------------------------------------------
    # m08_vine: Continuous segmented winding S-curve vine built from snug
    #           25214.dat 2x2 elbow cylinders + 3062b.dat round bridges
    #           (alternating dark-tan 28 and green 2 / lime 27) + leaves + lime frog!
    # Local origin in bioglow.py: (0.044, -0.010, 0.088), hinge axis="0 1 0"
    # -----------------------------------------------------------------------
    vine: list[Placement] = [
        # Continuous solid S-curve spine of snug alternating dark-tan & green round/elbow blocks
        ("3062b.dat", _DARK_TAN, (0.006, -0.002, 0.0460), (0.0, _PI2, 0.0), 1.15),
        ("25214.dat", _DARK_TAN, (0.014, -0.004, 0.0380), (_PI2, _PI, 0.0), 1.08),
        ("3062b.dat", _DARK_TAN, (0.020, -0.006, 0.0300), (0.0, 0.25, 0.0), 1.12),
        ("25214.dat", _GREEN, (0.024, -0.008, 0.0200), (_PI2, 0.0, 0.0), 1.08),
        ("3062b.dat", _GREEN, (0.028, -0.010, 0.0100), (0.0, -0.20, 0.0), 1.12),
        ("25214.dat", _DARK_TAN, (0.024, -0.012, 0.0000), (_PI2, _PI, 0.0), 1.08),
        ("3062b.dat", _DARK_TAN, (0.022, -0.014, -0.0100), (0.0, 0.20, 0.0), 1.12),
        ("25214.dat", _DARK_TAN, (0.026, -0.016, -0.0200), (_PI2, 0.0, 0.0), 1.08),
        ("3062b.dat", _LIME, (0.032, -0.018, -0.0280), (0.0, 0.35, 0.0), 1.12),
        ("25214.dat", _LIME, (0.036, -0.020, -0.0360), (_PI2, _PI, 0.0), 1.08),
        ("3062b.dat", _GREEN, (0.042, -0.022, -0.0440), (0.0, 0.25, 0.0), 1.10),
        # Cute tiny lime LEGO Frog perched right atop the vine crown (Page 7 detail!)
        ("33320.dat", _LIME, (0.014, -0.004, 0.0500), (0.0, 0.0, -0.5), 0.95),
        # Small green & lime leaves sprouting cleanly off the vine
        ("2423.dat", _GREEN, (0.028, -0.012, 0.0200), (0.45, 0.25, 0.35), 0.92),
        ("2423.dat", _LIME, (0.036, -0.022, -0.0260), (0.35, -0.25, -0.65), 0.92),
        ("1747.dat", _GREEN, (0.020, -0.014, -0.0040), (0.2, 0.4, 0.5), 0.85),
    ]

    # -----------------------------------------------------------------------
    # m09_platform: Tan 3036 6x8 studded deck + tan 3633 lattice railings
    #               + 3 full LEGO minifigure researchers + red lower push bar!
    # Local origin in bioglow.py: (-0.012, -0.052, 0.062), slide axis="0 0 1"
    # Collision geoms: deck at (0,0,0.036) size (0.046,0.032,0.008);
    #                  push_bar at (0,-0.032,-0.024)
    # -----------------------------------------------------------------------
    platform: list[Placement] = [
        # Tan 6x8 studded deck (3036.dat) + side tan 2x8 extension plates (3034.dat)
        ("3036.dat", _TAN, (0.0, 0.0, 0.0360), (0.0, 0.0, 0.0), 1.38),
        ("3034.dat", _TAN, (0.0, -0.028, 0.0392), (0.0, 0.0, 0.0), 1.35),
        ("3032.dat", _DARK_TAN, (0.0, 0.004, 0.0392), (0.0, 0.0, 0.0), 1.15),
        # Gray Technic beam trim running right below the front deck edge (Page 7)
        ("32525.dat", _LIGHT_GRAY, (0.0, -0.032, 0.0290), (0.0, 0.0, _PI2), 1.05),
        ("32525.dat", _DARK_GRAY, (0.0, 0.028, 0.0290), (0.0, 0.0, _PI2), 1.02),
        # Tan 3633 lattice railings along front, left, and right edges of the deck!
        ("3633.dat", _TAN, (-0.022, -0.030, 0.0500), (0.0, 0.0, 0.0), 1.05),
        ("3633.dat", _TAN, (0.022, -0.030, 0.0500), (0.0, 0.0, 0.0), 1.05),
        ("3633.dat", _TAN, (-0.044, -0.006, 0.0500), (0.0, 0.0, _PI2), 1.05),
        ("3633.dat", _TAN, (0.044, -0.006, 0.0500), (0.0, 0.0, _PI2), 1.05),
        # Small research supply crate & cyan/white water samples on deck (Page 7)
        ("3003.dat", _BROWN, (0.002, -0.016, 0.0500), (0.0, 0.0, 0.25), 0.72),
        ("3023b.dat", _AQUA, (-0.010, -0.020, 0.0430), (0.0, 0.0, 0.0), 0.75),
        # 3 FULL LEGO MINIFIGURE RESEARCHERS (Page 7!):
        # 1) Left researcher: green cap (3624.dat), sand-green/dark-gray outfit
        *_minifig_placements(
            offset=(-0.028, 0.002, 0.0405),
            yaw=-0.35,
            legs_col=_DARK_GRAY,
            torso_col=_SAND_GREEN,
            head_col=_YELLOW,
            hat_col=_GREEN,
            hat_dat="3624.dat",
            hat_z_offset=0.0458,
            scale=0.86,
        ),
        # 2) Center researcher: brown explorer hood (30381.dat) & brown torso
        *_minifig_placements(
            offset=(-0.001, 0.006, 0.0405),
            yaw=-0.10,
            legs_col=_BROWN,
            torso_col=_BROWN,
            head_col=_YELLOW,
            hat_col=_BROWN,
            hat_dat="30381.dat",
            hat_z_offset=0.0462,
            scale=0.86,
        ),
        # 3) Right researcher: brown explorer fedora hat (61506.dat) + magnifying glass!
        *_minifig_placements(
            offset=(0.027, 0.002, 0.0405),
            yaw=0.28,
            legs_col=_GREEN,
            torso_col=_GREEN,
            head_col=_YELLOW,
            hat_col=_BROWN,
            hat_dat="61506.dat",
            hat_z_offset=0.0462,
            scale=0.86,
        ),
        # Magnifying glass held by right researcher (10830.dat)
        ("10830.dat", _DARK_GRAY, (0.030, -0.012, 0.0680), (0.2, 0.0, 0.25), 0.78),
        # Red lower push bar + gray vertical support struts matching collision geom at (0,-0.032,-0.024)
        ("40490.dat", _RED, (0.0, -0.032, -0.0240), (0.0, 0.0, _PI2), 1.05),
        ("32054.dat", _RED, (-0.038, -0.032, -0.0240), (0.0, 0.0, 0.0), 0.9),
        ("32054.dat", _RED, (0.038, -0.032, -0.0240), (0.0, 0.0, 0.0), 0.9),
        ("32524.dat", _DARK_GRAY, (-0.024, -0.028, 0.0050), (_PI2, 0.0, 0.0), 1.0),
        ("32524.dat", _DARK_GRAY, (0.024, -0.028, 0.0050), (_PI2, 0.0, 0.0), 1.0),
    ]

    # -----------------------------------------------------------------------
    # m09_camera: Red camera trap lever + authentic black LEGO Camera (30148.dat)
    # Local origin in bioglow.py: (0.034, -0.032, 0.036), hinge axis="0 0 1"
    # -----------------------------------------------------------------------
    camera: list[Placement] = [
        ("32316.dat", _RED, (0.020, 0.0, 0.0), (0.0, 0.0, _PI2), 1.05),
        ("32013.dat", _DARK_GRAY, (0.002, 0.0, 0.0), (0.0, 0.0, 0.0), 0.95),
        ("30148.dat", _BLACK, (0.036, -0.004, 0.0020), (0.0, 0.0, _PI2), 0.85),
        ("6141.dat", _AZURE, (0.042, -0.012, 0.0060), (_PI2, 0.0, 0.0), 0.78),
    ]

    # -----------------------------------------------------------------------
    # m09_seed: Brown hanging seed pod with red clip (Page 7 top-left)
    # Local origin in bioglow.py: (-0.072, -0.022, 0.116), sphere r=11 mm
    # -----------------------------------------------------------------------
    seed: list[Placement] = [
        # Spiky brown seed core (6143 + 4740 caps + 24866 spiky petals)
        ("6143.dat", _BROWN, (0.0, 0.0, 0.0030), (0.0, 0.0, 0.0), 0.88),
        ("4740.dat", _BROWN, (0.0, 0.0, -0.0070), (_PI, 0.0, 0.0), 0.95),
        ("24866.dat", _BROWN, (0.0085, 0.0, -0.0010), (0.0, _PI2, 0.0), 0.90),
        ("24866.dat", _BROWN, (-0.0085, 0.0, -0.0010), (0.0, -_PI2, 0.0), 0.90),
        ("24866.dat", _DARK_TAN, (0.0, 0.0085, -0.0010), (-_PI2, 0.0, 0.0), 0.90),
        ("24866.dat", _DARK_TAN, (0.0, -0.0085, -0.0010), (_PI2, 0.0, 0.0), 0.90),
        # Red Technic top hanger clip (Page 7!)
        ("32013.dat", _RED, (0.0, 0.0, 0.0110), (_PI2, 0.0, 0.0), 0.90),
        ("6141.dat", _RED, (0.0, 0.0, 0.0080), (0.0, 0.0, 0.0), 0.85),
    ]

    return {
        "m08_m09_tree": tree,
        "m08_vine": vine,
        "m09_platform": platform,
        "m09_camera": camera,
        "m09_seed": seed,
    }


def _build_m10() -> dict[str, list[Placement]]:
    """M10 Fragile Microhabitats (Spider & Snail) — Official Prepack.pdf Page 8."""
    # -----------------------------------------------------------------------
    # m10_spider: Tall vertical WHITE 11x7 Technic frame (39794.dat, color 15)
    #   + reddish-brown top-left bent L-beam (32140/32524, color 70)
    #   + green/lime bottom-left L-brace (32316/32523, colors 2/27)
    #   + centered BLACK LEGO Spider (30238.dat, color 0) hanging in open window!
    # Local origin in bioglow.py: z = 0.048 m (bottom rests at z = -0.048 m)
    # -----------------------------------------------------------------------
    spider: list[Placement] = [
        # Tall vertical white 11x7 Technic frame (56 mm wide along X x 88 mm tall along Z)
        ("39794.dat", _WHITE, (0.006, 0.0, 0.0000), (_PI2, 0.0, 0.0), 1.02),
        # Internal white vertical & horizontal web struts inside the open window (Page 8)
        ("32524.dat", _WHITE, (0.006, 0.0, 0.0000), (_PI2, 0.0, 0.0), 1.0),
        ("32316.dat", _WHITE, (0.006, 0.0, 0.0040), (0.0, 0.0, _PI2), 1.0),
        # Reddish-brown top-left bent L-beam & angled corner wrap (Page 8!)
        # Vertical left leg of brown L-beam along -X edge
        ("32316.dat", _BROWN, (-0.026, -0.008, 0.0240), (_PI2, 0.0, 0.0), 1.0),
        # Angled brown 7L upper-left crossbar sloping down-right across top-left of frame
        ("32524.dat", _BROWN, (-0.006, -0.008, 0.0360), (_PI2, 1.08, 0.0), 1.0),
        # Brown 2x4 90-deg bent L-beam crowning top-left corner
        ("32140.dat", _BROWN, (-0.026, -0.001, 0.0440), (_PI2, _PI2, 0.0), 1.0),
        ("6558.dat", _BLUE, (-0.026, -0.006, 0.0420), (0.0, 0.0, _PI2), 0.85),
        # Green & lime bottom-left L-brace stabilizer foot (Page 8!)
        ("32316.dat", _GREEN, (-0.028, -0.009, -0.0220), (_PI2, 0.0, 0.0), 1.0),
        ("32523.dat", _LIME, (-0.020, -0.009, -0.0420), (0.0, 0.0, _PI2), 1.05),
        ("32523.dat", _LIME, (-0.028, 0.004, -0.0420), (0.0, 0.0, 0.0), 1.0),
        ("32054.dat", _YELLOW, (-0.032, -0.009, -0.0420), (0.0, 0.0, 0.0), 0.7),
        # Centered BLACK LEGO Spider (30238.dat) hanging in the open window!
        ("30238.dat", _BLACK, (0.006, -0.007, 0.0040), (_PI2, 0.0, 0.0), 1.40),
    ]

    # -----------------------------------------------------------------------
    # m10_snail: Angled 45-deg dark-gray (72) + reddish-brown (70) + lime (27)
    #   Technic beam assembly (32524/32316) with bright YELLOW 4x4 inverted
    #   satellite dish (3960.dat, color 14) + small ORANGE (25) snail head!
    # Local origin in bioglow.py: z = 0.032 m (base at z=-0.024, stalk -0.45 rad, shell (-0.022,0,0.038))
    # -----------------------------------------------------------------------
    snail: list[Placement] = [
        # Lower angled dark-gray (72) Technic base foot & connector block
        ("32316.dat", _DARK_GRAY, (0.012, 0.008, -0.0160), (_PI2, -0.78, 0.0), 1.0),
        ("32523.dat", _DARK_GRAY, (0.018, -0.006, -0.0240), (0.0, 0.0, 0.0), 1.0),
        ("32034.dat", _DARK_GRAY, (0.006, 0.0, -0.0200), (0.0, 0.0, _PI2), 1.0),
        # Blue & yellow Technic pin accents on lower dark-gray foot (Page 8)
        ("6558.dat", _BLUE, (0.012, -0.012, -0.0220), (0.0, 0.0, _PI2), 0.8),
        ("32054.dat", _YELLOW, (0.024, 0.006, -0.0240), (0.0, 0.0, 0.0), 0.7),
        # Angled 45-deg reddish-brown (70) 7L Technic beam running parallel underneath
        ("32524.dat", _BROWN, (-0.006, -0.008, 0.0040), (_PI2, -0.78, 0.0), 1.05),
        # Angled 45-deg lime (27) 5L/7L Technic beam forming upper snail stalk
        ("32524.dat", _LIME, (-0.006, 0.006, 0.0120), (_PI2, -0.78, 0.0), 1.0),
        ("32523.dat", _BROWN, (-0.026, -0.008, 0.0200), (0.0, 0.0, _PI2), 0.95),
        # Bright YELLOW 4x4 inverted satellite dish snail shell (pair back-to-back like Page 8!)
        ("3960.dat", _YELLOW, (-0.022, -0.009, 0.0360), (_PI2, 0.0, 0.0), 0.92),
        ("3960.dat", _YELLOW, (-0.022, 0.006, 0.0360), (-_PI2, 0.0, 0.0), 0.92),
        ("3713.dat", _BLACK, (-0.022, -0.014, 0.0360), (0.0, 0.0, 0.0), 0.75),
        # Small ORANGE (25) snail head + tan eyestalk antennae peeking out front (Page 8!)
        ("32523.dat", _ORANGE, (-0.034, 0.002, 0.0320), (0.0, 0.45, _PI2), 0.72),
        ("6141.dat", _ORANGE, (-0.038, 0.002, 0.0340), (0.0, 0.0, 0.0), 0.95),
        ("4519.dat", _TAN, (-0.038, 0.005, 0.0410), (0.0, -0.45, 0.0), 0.65),
    ]

    return {
        "m10_spider": spider,
        "m10_snail": snail,
    }


def _build_m11() -> dict[str, list[Placement]]:
    """M11 Window to the Past — Official Prepack.pdf Page 9."""
    # -----------------------------------------------------------------------
    # m11_base: 4x reddish-brown Rock Panels (47847.dat, color 70) forming steep rocky mound
    #   + green studded top (3036, color 2) + tall colorful pink/magenta/yellow/purple flowers
    #   + light-blue mushroom cap (4740, color 322)
    #   + curved brown vine with dangling tan pinecone pod on the left!
    # Local origin in bioglow.py: (x, y, 0.0), euler=(0,0,0.785)
    # -----------------------------------------------------------------------
    base: list[Placement] = [
        # Reddish-brown base plates (2x 3036.dat) + lime corner accent (Page 9 bottom)
        ("3036.dat", _BROWN, (-0.010, -0.016, 0.0044), (0.0, 0.0, 0.0), 1.32),
        ("3036.dat", _BROWN, (-0.010, 0.016, 0.0044), (0.0, 0.0, 0.0), 1.32),
        ("3001.dat", _BROWN, (-0.010, -0.026, 0.0128), (0.0, 0.0, 0.0), 1.45),
        ("3001.dat", _BROWN, (-0.010, 0.026, 0.0128), (0.0, 0.0, 0.0), 1.45),
        ("3022.dat", _LIME, (0.028, -0.036, 0.0096), (0.0, 0.0, 0.0), 1.05),
        # Internal structural brick core (with white window peek slot like Page 9)
        ("3001.dat", _BROWN, (-0.012, 0.0, 0.0320), (0.0, 0.0, _PI2), 1.65),
        ("3001.dat", _BROWN, (-0.012, 0.0, 0.0560), (0.0, 0.0, _PI2), 1.65),
        ("3004.dat", _WHITE, (-0.024, -0.032, 0.0720), (0.0, 0.0, 0.0), 1.0),
        ("3004.dat", _WHITE, (0.006, -0.032, 0.0720), (0.0, 0.0, 0.0), 1.0),
        # 4x OFFICIAL REDDISH-BROWN ROCK PANELS (47847.dat, color 70, rocky face on +Y)!
        # Front-left pair (-Y side, rotated PI so +Y rocky face points toward -Y)
        ("47847.dat", _BROWN, (-0.026, -0.036, 0.0730), (0.0, 0.0, _PI), 1.05),
        ("47847.dat", _BROWN, (0.008, -0.036, 0.0730), (0.0, 0.0, _PI), 1.05),
        # Back pair (+Y side, rocky face pointing toward +Y)
        ("47847.dat", _BROWN, (-0.026, 0.036, 0.0730), (0.0, 0.0, 0.0), 1.05),
        ("47847.dat", _BROWN, (0.008, 0.036, 0.0730), (0.0, 0.0, 0.0), 1.05),
        # Left rocky flank slope fill (-X side)
        ("3037.dat", _BROWN, (-0.044, -0.016, 0.0440), (0.0, 0.0, -_PI2), 1.45),
        ("3037.dat", _BROWN, (-0.044, 0.016, 0.0440), (0.0, 0.0, -_PI2), 1.45),
        # Green studded top garden deck (3036.dat, color 2) + lime accent plates
        ("3036.dat", _GREEN, (-0.010, 0.0, 0.0840), (0.0, 0.0, _PI2), 1.32),
        ("3020.dat", _LIME, (-0.024, 0.014, 0.0880), (0.0, 0.0, 0.0), 1.0),
        ("3022.dat", _GREEN, (0.006, -0.020, 0.0880), (0.0, 0.0, 0.0), 1.0),
        ("2423.dat", _GREEN, (0.002, 0.016, 0.0940), (0.35, 0.0, 0.4), 1.15),
        ("15279.dat", _GREEN, (0.010, 0.014, 0.0880), (0.0, 0.0, 0.6), 1.1),
        # Light-blue / medium-azure MUSHROOM CAP (4740.dat, color 322) on white stem (Page 9 left!)
        ("3062b.dat", _WHITE, (-0.034, -0.024, 0.0960), (0.0, 0.0, 0.0), 1.0),
        ("4740.dat", _AZURE, (-0.034, -0.024, 0.1000), (0.0, 0.0, 0.0), 1.12),
        # Tall colorful exotic pink/magenta/yellow/purple flowers (Page 9 top!)
        # 1) Curved bright-pink/magenta vine stem with lavender/pink multi-stem flower (19119.dat)
        ("25214.dat", _MAGENTA, (-0.024, 0.004, 0.1020), (_PI2, 0.0, 0.4), 1.0),
        ("3062b.dat", _BRIGHT_PINK, (-0.016, 0.010, 0.1180), (0.0, 0.0, 0.0), 1.0),
        ("19119.dat", _BRIGHT_PINK, (-0.016, 0.012, 0.1240), (0.0, 0.0, 0.2), 1.25),
        ("24866.dat", _MAGENTA, (-0.022, 0.018, 0.1360), (0.0, 0.0, 0.0), 1.15),
        ("24866.dat", _DARK_PURPLE, (-0.008, 0.016, 0.1340), (0.0, 0.0, 0.5), 1.10),
        # 2) Tall lime/green stalk topped with large yellow & purple exotic flower cup!
        ("3062b.dat", _GREEN, (0.002, -0.004, 0.0980), (0.0, 0.0, 0.0), 1.1),
        ("3062b.dat", _LIME, (0.002, -0.004, 0.1100), (0.0, 0.0, 0.0), 1.0),
        ("3741.dat", _GREEN, (0.002, -0.004, 0.1220), (0.0, 0.0, 0.0), 1.15),
        ("3062b.dat", _YELLOW, (0.004, 0.002, 0.1320), (0.0, 0.0, 0.0), 0.95),
        ("4740.dat", _YELLOW, (0.004, 0.002, 0.1380), (_PI, 0.0, 0.0), 1.15),
        ("4740.dat", _DARK_PURPLE, (0.004, 0.002, 0.1420), (0.0, 0.0, 0.0), 1.05),
        ("24866.dat", _ORANGE, (0.004, 0.002, 0.1460), (0.0, 0.0, 0.2), 1.15),
        # 3) Secondary lime/magenta blossom + small red rose on right edge (Page 9)
        ("3062b.dat", _LIME, (-0.006, -0.018, 0.1060), (0.0, 0.0, 0.0), 0.95),
        ("24866.dat", _MAGENTA, (-0.006, -0.018, 0.1140), (0.0, 0.0, 0.4), 1.15),
        ("24866.dat", _RED, (0.014, -0.022, 0.0940), (0.0, 0.0, 0.0), 1.10),
        # Curved brown vine + red clip + dangling TAN PINECONE POD on the left (-X, Page 9!)
        ("28870.dat", _BROWN, (-0.042, -0.022, 0.0880), (0.0, 0.0, _PI2), 1.05),
        ("32013.dat", _RED, (-0.062, -0.022, 0.0860), (_PI2, 0.45, 0.0), 1.0),
        ("6143.dat", _TAN, (-0.072, -0.022, 0.0680), (0.0, 0.35, 0.0), 0.95),
        ("3942c.dat", _TAN, (-0.076, -0.022, 0.0620), (_PI, 0.35, 0.0), 0.85),
        ("4740.dat", _DARK_TAN, (-0.070, -0.022, 0.0720), (0.0, 0.35, 0.0), 0.90),
    ]

    # -----------------------------------------------------------------------
    # m11_cover: Sloped reddish-brown 6x8 studded plate (3036.dat, color 70, leaning ~65 deg)
    #   + RED 11L Technic release beam (32525.dat, color 4) across top-right
    #   + dark-gray 2x3 smooth tile (26603.dat, color 72)!
    # Local origin in bioglow.py: (0.034, 0, 0.017), hinge axis="0 1 0", range="0.0 1.54"
    # -----------------------------------------------------------------------
    cover: list[Placement] = [
        # Sloped reddish-brown 6x8 studded plate leaning ~66 deg from horizontal (studs face +X!)
        # Rx(-1.15) then Rz(-PI2) places 64 mm along Y, 48 mm along the 66-deg slope, studs facing +X!
        ("3036.dat", _BROWN, (0.004, 0.0, 0.0340), (-1.15, 0.0, -_PI2), 1.20),
        # Supporting brown backing plate / hinge bar near bottom
        ("3034.dat", _BROWN, (0.012, 0.0, 0.0080), (-1.15, 0.0, -_PI2), 1.05),
        # Red 11L Technic release beam (32525.dat, color 4) across top-right (Page 9!)
        ("32525.dat", _RED, (0.000, 0.028, 0.0660), (0.0, 0.0, 0.0), 1.00),
        ("32054.dat", _RED, (0.004, 0.066, 0.0660), (0.0, 0.0, 0.0), 0.85),
        # Dark-gray 2x3 smooth tile (26603.dat) + brown vertical clip strip on front face (Page 9!)
        ("26603.dat", _DARK_GRAY, (0.004, 0.014, 0.0560), (-1.15, 0.0, -_PI2), 1.15),
        ("3069b.dat", _DARK_TAN, (0.014, 0.026, 0.0360), (-1.15, 0.0, -_PI2), 1.15),
    ]

    return {
        "m11_base": base,
        "m11_cover": cover,
    }


def _build_m12() -> dict[str, list[Placement]]:
    """M12 Forest Elder — Official Prepack.pdf Page 10."""
    # -----------------------------------------------------------------------
    # m12_tree: Round green base (60474, color 2) + curved tan trunk using
    #   65473.dat 45-deg curved round bricks + 6143 tan fluted round bricks
    #   splitting into TWO green leafy canopy clusters (2417/2423)
    #   with yellow butterfly (80674) + dangling tan/mint pod on brown vine!
    # -----------------------------------------------------------------------
    tree: list[Placement] = [
        # Round green base (60474.dat x2, color 2 & 27) + purple flower stud (flush at z=0)
        ("60474.dat", _GREEN, (0.0, 0.0, 0.0070), (0.0, 0.0, 0.0), 2.15),
        ("60474.dat", _GREEN, (0.0, 0.0, 0.0128), (0.0, 0.0, 0.0), 1.85),
        ("3022.dat", _LIME, (-0.016, 0.012, 0.0120), (0.0, 0.0, 0.4), 1.0),
        ("24866.dat", _MAGENTA, (0.018, 0.014, 0.0140), (0.0, 0.0, 0.0), 1.0),
        # Lower stacked tan fluted 2x2 round bricks (6143.dat, z = 0.018 .. 0.095 m)
        ("6143.dat", _TAN, (0.0, 0.0, 0.0220), (0.0, 0.0, 0.0), 1.65),
        ("6143.dat", _TAN, (0.0, 0.0, 0.0365), (0.0, 0.0, 0.3), 1.60),
        ("6143.dat", _DARK_TAN, (0.0, 0.0, 0.0510), (0.0, 0.0, 0.6), 1.55),
        ("6143.dat", _TAN, (0.0, 0.0, 0.0655), (0.0, 0.0, 0.9), 1.50),
        ("6143.dat", _TAN, (0.0, 0.0, 0.0800), (0.0, 0.0, 1.2), 1.45),
        # Upper curved tan trunk using 65473.dat 45-deg curved round bricks!
        # Gently curving toward (-X, +Y) up to the fork at z ~ 0.140 m
        ("65473.dat", _TAN, (0.000, 0.000, 0.0860), (0.0, 0.0, 2.55), 1.38),
        ("65473.dat", _TAN, (-0.012, 0.007, 0.1140), (0.0, 0.0, 2.80), 1.28),
        # Sand-green & brown bark collars at the fork (Page 10!)
        ("3023b.dat", _SAND_GREEN, (-0.020, 0.012, 0.1360), (0.0, 0.0, 0.5), 1.15),
        ("3023b.dat", _BROWN, (-0.012, 0.018, 0.1200), (0.0, 0.0, -0.4), 1.05),
        # Fork splitting into TWO curved tan upper branches (65473.dat left & right!)
        # Left branch curving further (-X, +Y)
        ("65473.dat", _TAN, (-0.022, 0.012, 0.1380), (0.0, 0.0, 2.75), 1.18),
        # Right branch curving toward (+X, +Y)
        ("65473.dat", _TAN, (-0.018, 0.010, 0.1380), (0.0, 0.0, 0.45), 1.15),
        # TWO distinct green leafy canopy clusters (2417/2423) crowning the split branches!
        # Left larger cluster (centered around -0.044, 0.022, 0.172)
        ("2417.dat", _GREEN, (-0.044, 0.022, 0.1700), (0.0, 0.12, 0.35), 1.18),
        ("2423.dat", _LIME, (-0.050, 0.026, 0.1750), (0.0, 0.0, 1.8), 1.15),
        ("2423.dat", _GREEN, (-0.036, 0.018, 0.1760), (0.0, 0.0, -0.9), 1.10),
        # Yellow Butterfly (80674.dat) perched right on top of the left canopy cluster (Page 10!)
        ("80674.dat", _YELLOW, (-0.044, 0.022, 0.1790), (0.0, 0.0, 0.45), 1.15),
        # Right smaller cluster (centered around +0.002, 0.016, 0.168)
        ("2417.dat", _GREEN, (0.004, 0.018, 0.1660), (0.0, -0.10, -0.45), 0.98),
        ("2423.dat", _LIME, (0.008, 0.014, 0.1710), (0.0, 0.0, 1.1), 1.02),
        # Curved brown vine + red clip + dangling TAN/MINT POD hanging cleanly off the left curved trunk!
        ("28870.dat", _BROWN, (-0.016, 0.004, 0.1160), (0.2, 0.3, 1.4), 1.05),
        ("32013.dat", _RED, (-0.032, 0.004, 0.1040), (_PI2, 0.35, 0.2), 0.95),
        ("6143.dat", _TAN, (-0.036, 0.004, 0.0920), (0.0, 0.15, 0.2), 0.85),
        ("3942c.dat", _TAN, (-0.036, 0.004, 0.0820), (_PI, 0.15, 0.2), 0.82),
        ("24866.dat", _SAND_GREEN, (-0.036, 0.004, 0.0740), (0.0, 0.15, 0.2), 0.95),
        ("3741.dat", _AQUA, (-0.036, 0.004, 0.0720), (0.0, 0.25, 0.2), 0.60),
    ]

    # -----------------------------------------------------------------------
    # m12_tie: FULL 360-DEGREE CIRCULAR RED SUPPORT TIE RING!
    # Built from 4x 80286.dat red quarter-ellipse liftarms (color 4) forming a
    # true closed 360-deg ring in the YZ plane + dark-gray connectors + gray chain (30104)!
    # Local origin in bioglow.py: (0, -0.034, 0.042), hinge axis="1 0 0", range="-0.05 1.55"
    # Collision geom m12_tie_arch at (0, -0.045, 0), size=(0.010, 0.046, 0.010)
    # -----------------------------------------------------------------------
    # Native 80286.dat: X in [-3.6, 11.6], Y in [-3.6, 35.6], Z in [-4, 4]
    # Curve bows around (-X, -Y) corner (0,0), with hole ends at (x=8, y=0) and (x=0, y=32).
    # Rotate into YZ plane around ring center (x=0, y_c=-0.042, z_c=0.0):
    #   Q1 (top-front, +Z, -Y): Ry(-PI2) -> X[-4,4], Y[-3.6,35.6], Z[-3.6,11.6]
    #     Wait: to make the long 39.2 mm arc span Z and short 15.2 mm span Y?
    #     Even better: use 4x 80286.dat + 4x 71708.dat or orient 80286.dat so 4 quadrants meet cleanly!
    # Let's place 4x 80286.dat with center at (0, -0.042, 0.0) in the YZ plane:
    #   e=(0,  PI2, 0): native (x,y,z) -> ( z,  y, -x) => Y in [-3.6, 35.6], Z in [-11.6,  3.6] (bottom-back arc)
    #   e=(PI, PI2, 0): native (x,y,z) -> (-z, -y, -x) => Y in [-35.6, 3.6], Z in [-11.6,  3.6] (bottom-front arc)
    #   e=(0, -PI2, 0): native (x,y,z) -> (-z,  y,  x) => Y in [-3.6, 35.6], Z in [ -3.6, 11.6] (top-back arc)
    #   e=(PI,-PI2, 0): native (x,y,z) -> ( z, -y,  x) => Y in [-35.6, 3.6], Z in [ -3.6, 11.6] (top-front arc)
    # Wait: in (0, PI2, 0), native (0,0) -> (0,0) and (8,0)->(0,-8) and (0,32)->(32,0)!
    # So the curve bows OUTWARD toward (y=0, z=0) when shifted to the outer corners:
    #   - Bottom-front corner at (y=-0.078, z=-0.026): e=(0, -PI2, 0) curves from y=-0.078.. -0.042, z=-0.026.. -0.018?
    #   No! Better yet: let's place the 4 arcs so their convex bows face OUTWARD from (0, -0.042, 0.0)!
    #   In native 80286.dat, convex bow is at (x=0, y=0) and endpoints at (8,0) and (0,32):
    #     - Under e=(0, -PI2, 0): bow=(0,0), end1=(y=0, z=+8), end2=(y=+32, z=0).
    #       Put bow at (y=-0.078, z=-0.020) -> sweeps from (y=-0.078, z=-0.012) to (y=-0.046, z=-0.020) — bottom-front!
    #     - Under e=(PI, -PI2, 0): bow=(0,0), end1=(y=0, z=+8), end2=(y=-32, z=0).
    #       Put bow at (y=-0.006, z=-0.020) -> sweeps from (y=-0.006, z=-0.012) to (y=-0.038, z=-0.020) — bottom-back!
    #     - Under e=(0,  PI2, 0): bow=(0,0), end1=(y=0, z=-8), end2=(y=+32, z=0).
    #       Put bow at (y=-0.078, z=+0.020) -> sweeps from (y=-0.078, z=+0.012) to (y=-0.046, z=+0.020) — top-front!
    #     - Under e=(PI, PI2, 0): bow=(0,0), end1=(y=0, z=-8), end2=(y=-32, z=0).
    #       Put bow at (y=-0.006, z=+0.020) -> sweeps from (y=-0.006, z=+0.012) to (y=-0.038, z=+0.020) — top-back!
    #   AND add a second vertical pair of 71708.dat / vertical connectors at y=-0.078 and y=-0.006
    #   spanning z=-0.012..+0.012 -> PERFECT CLOSED 360° RED RING!
    #   Let's also tilt the long axis vertical (tall circular ring ~72 mm tall x 76 mm wide in YZ)
    #   using scale=1.08 on 80286 + vertical dark-gray/red 32523 side bridges + top dark-gray bridge!
    tie: list[Placement] = [
        # 4x RED quarter-ellipse liftarms (80286.dat, color 4) forming a TRUE closed 360-deg ring!
        # Bottom-front quadrant (bows outward to -Y, -Z)
        ("80286.dat", _RED, (0.0, -0.075, -0.0220), (0.0, -_PI2, 0.0), 1.02),
        # Bottom-back quadrant (bows outward to +Y, -Z)
        ("80286.dat", _RED, (0.0, -0.009, -0.0220), (_PI, -_PI2, 0.0), 1.02),
        # Top-front quadrant (bows outward to -Y, +Z)
        ("80286.dat", _RED, (0.0, -0.075, 0.0220), (0.0, _PI2, 0.0), 1.02),
        # Top-back quadrant (bows outward to +Y, +Z)
        ("80286.dat", _RED, (0.0, -0.009, 0.0220), (_PI, _PI2, 0.0), 1.02),
        # Dark-gray side & top connector bridges joining all 4 quadrants seamlessly (Page 10!)
        ("32523.dat", _DARK_GRAY, (0.0, -0.076, 0.0000), (_PI2, 0.0, 0.0), 1.15),
        ("32523.dat", _DARK_GRAY, (0.0, -0.008, 0.0000), (_PI2, 0.0, 0.0), 1.15),
        ("32316.dat", _DARK_GRAY, (0.0, -0.042, 0.0240), (0.0, 0.0, 0.0), 0.95),
        # Bottom red Technic beam joiner closing the lower rim cleanly
        ("32316.dat", _RED, (0.0, -0.042, -0.0240), (0.0, 0.0, 0.0), 1.0),
        # Light bluish gray LEGO Chain (30104.dat, color 71) hanging inside the red ring (Page 10!)
        # Native 30104.dat extends along +Y (0..134 mm); Rx(-PI2) points it straight down along -Z!
        ("30104.dat", _LIGHT_GRAY, (0.0, -0.042, 0.0200), (-_PI2, 0.0, 0.0), 0.32),
    ]

    # -----------------------------------------------------------------------
    # m12_cane: Hinged reddish-brown Technic cane (32278 + 32523)
    # Local origin in bioglow.py: (-0.038, 0.016, 0.020), euler=(0,0,0.40), hinge axis="0 1 0"
    # -----------------------------------------------------------------------
    cane: list[Placement] = [
        ("32278.dat", _BROWN, (-0.064, 0.0, 0.0), (0.0, 0.0, _PI2), 1.04),
        ("32523.dat", _BROWN, (-0.124, 0.0, 0.0), (0.0, 0.0, 0.0), 1.45),
        ("32013.dat", _DARK_TAN, (-0.118, 0.0, 0.0), (0.0, 0.0, _PI2), 1.0),
        ("32054.dat", _DARK_GRAY, (-0.008, 0.0, 0.0), (0.0, 0.0, 0.0), 0.85),
    ]

    # -----------------------------------------------------------------------
    # m12_post: Curved dark-gray/red anchor post (32009/32348, color 72 with red 32523/32054 tip)
    # Local origin in bioglow.py: (xp, yp, 0.0)
    # Collision geoms: base (0,0,0.008) size (0.022,0.034,0.008); peg (0,0.018,0.028) size (0.010,0.010,0.020)
    # -----------------------------------------------------------------------
    post: list[Placement] = [
        # Curved dark-gray Technic bent beam base lying along Y on mat (Page 10 bottom-right!)
        ("32009.dat", _DARK_GRAY, (-0.004, 0.028, 0.0060), (0.0, 0.0, 0.0), 0.92),
        ("32348.dat", _DARK_GRAY, (-0.004, -0.022, 0.0100), (0.0, 0.0, 0.0), 0.92),
        # Lower dark-gray/light-gray pin connectors & blue pin details (Page 10)
        ("32523.dat", _LIGHT_GRAY, (0.000, -0.024, 0.0080), (0.0, 0.0, _PI2), 1.0),
        ("6558.dat", _BLUE, (0.000, -0.018, 0.0080), (0.0, 0.0, _PI2), 0.85),
        ("6558.dat", _BLUE, (0.000, -0.002, 0.0080), (0.0, 0.0, _PI2), 0.85),
        # Curved upright dark-gray neck rising to red anchor tip at (0, 0.018, 0.024..0.044)
        ("32348.dat", _DARK_GRAY, (0.000, 0.010, 0.0120), (_PI2, 0.0, _PI2), 0.78),
        # Bright RED curved anchor hook tip (32523 + 32140 + 32054 + yellow axle pin, Page 10!)
        ("32523.dat", _RED, (0.000, 0.018, 0.0320), (_PI2, 0.0, 0.0), 1.00),
        ("32140.dat", _RED, (0.000, 0.022, 0.0420), (0.0, _PI2, 0.0), 0.80),
        ("32054.dat", _RED, (0.000, 0.018, 0.0400), (0.0, 0.0, 0.0), 0.85),
        ("32062.dat", _YELLOW, (0.000, 0.018, 0.0360), (0.0, 0.0, 0.0), 0.85),
    ]

    return {
        "m12_tree": tree,
        "m12_cane": cane,
        "m12_tie": tie,
        "m12_post": post,
    }


def _build_m13_m14_m15() -> dict[str, list[Placement]]:
    """M13 Keystone Species, M14 Seeds of Renewal, M15 Biocentric Architecture — Pages 11–13."""
    # -----------------------------------------------------------------------
    # M13: Keystone Species (Page 11)
    # -----------------------------------------------------------------------
    m13_dock: list[Placement] = [
        # Authentic dark-gray 15x11 + black 11x7 dock cradle + yellow/lime corner locks
        *_dock_cradle_placements(side_frame_col=_BLACK, base_scale=1.08, include_top_yellow_locks=True),
        # 2x GREEN 15L side beams (32278.dat, color 2) along outer top rails (Page 11!)
        ("32278.dat", _GREEN, (0.0, 0.052, 0.0680), (0.0, 0.0, _PI2), 1.12),
        ("32278.dat", _GREEN, (0.0, -0.052, 0.0680), (0.0, 0.0, _PI2), 1.12),
        # Secondary lower black 15L side rails & green inner bumper beams
        ("32278.dat", _BLACK, (0.0, 0.050, 0.0220), (0.0, 0.0, _PI2), 1.08),
        ("32278.dat", _BLACK, (0.0, -0.050, 0.0220), (0.0, 0.0, _PI2), 1.08),
        ("32524.dat", _GREEN, (-0.054, 0.000, 0.0520), (0.0, 0.0, 0.0), 1.05),
        # Internal red & brown linkage pins/mechanism visible inside cage (Page 11)
        ("32523.dat", _RED, (-0.028, -0.044, 0.0360), (_PI2, 0.0, 0.0), 1.0),
        ("32523.dat", _BROWN, (-0.028, -0.040, 0.0200), (_PI2, 0.0, 0.0), 1.0),
        ("3706.dat", _LIGHT_GRAY, (0.000, 0.000, 0.0280), (0.0, 0.0, _PI2), 1.3),
    ]

    # m13_trees: 4 hinged reddish-brown + green LEGO young trees (2 per side, Page 11!)
    # Local origin in bioglow.py: (0.012, 0, 0.048), hinge axis="0 1 0"
    m13_trees: list[Placement] = [
        # Central dark-gray Technic axle & crossbar connecting all 4 trees
        ("3707.dat", _DARK_GRAY, (-0.024, 0.0, 0.0000), (0.0, 0.0, _PI2), 1.35),
        ("3707.dat", _DARK_GRAY, (0.024, 0.0, 0.0000), (0.0, 0.0, _PI2), 1.35),
        ("32524.dat", _DARK_GRAY, (-0.026, 0.0, -0.0160), (0.0, 0.0, _PI2), 1.05),
        # Light-gray restoration trigger plate at (-0.052, 0, -0.022)
        ("3031.dat", _LIGHT_GRAY, (-0.052, 0.0, -0.0220), (0.0, 0.0, 0.0), 1.35),
    ]
    # 4 hinged young trees: 2 on +Y side, 2 on -Y side (Page 11!)
    for tx, ty, yaw in [
        (-0.026, 0.030, 0.25),
        (0.026, 0.030, -0.30),
        (-0.026, -0.030, 2.85),
        (0.026, -0.030, -2.80),
    ]:
        m13_trees.extend([
            # Reddish-brown Technic trunk + round brick stem
            ("32523.dat", _BROWN, (tx, ty, 0.0180), (_PI2, 0.0, 0.0), 1.05),
            ("3062b.dat", _BROWN, (tx, ty, 0.0340), (0.0, 0.0, 0.0), 1.05),
            # Green & lime leaf blades fanning outward
            ("2423.dat", _GREEN, (tx, ty, 0.0380), (_PI2, 0.0, yaw), 1.05),
            ("2423.dat", _LIME, (tx, ty, 0.0440), (_PI2, 0.0, yaw + 1.1), 0.95),
            # Tiny red forest accent blossom nestled in each tree (Page 11!)
            ("24866.dat", _RED, (tx, ty, 0.0340), (_PI2, 0.0, yaw), 0.85),
        ])

    # -----------------------------------------------------------------------
    # M14: Seeds of Renewal — Replantation Station (Page 12)
    # Black/green cage topped with 2 reddish-brown 15L top rails (32278, color 70)
    # and 4 parallel reddish-brown cross axles (3707, color 70) with dark-green center collars!
    # -----------------------------------------------------------------------
    m14_station: list[Placement] = [
        # Authentic dark-gray 15x11 + black 11x7 dock cradle + yellow/lime corner locks
        *_dock_cradle_placements(side_frame_col=_BLACK, base_scale=1.08, include_top_yellow_locks=True),
        # Lower green & lime Technic guard beams along lower outer rim (Page 12 front-left!)
        ("32278.dat", _GREEN, (0.0, -0.052, 0.0160), (0.0, 0.0, _PI2), 1.10),
        ("32278.dat", _GREEN, (0.0, 0.052, 0.0160), (0.0, 0.0, _PI2), 1.10),
        ("32524.dat", _LIME, (-0.034, -0.052, 0.0240), (0.0, 0.0, _PI2), 1.05),
        # Reddish-brown back wall (x = +0.060)
        ("3702.dat", _BROWN, (0.060, 0.0, 0.0180), (0.0, 0.0, _PI2), 1.45),
        ("3702.dat", _BROWN, (0.060, 0.0, 0.0420), (0.0, 0.0, _PI2), 1.45),
        ("3702.dat", _BROWN, (0.060, 0.0, 0.0640), (0.0, 0.0, _PI2), 1.45),
        # 2x REDDISH-BROWN 15L TOP RAILS (32278.dat, color 70) along y = +/-0.046 (Page 12!)
        ("32278.dat", _BROWN, (0.0, 0.046, 0.0760), (0.0, 0.0, _PI2), 1.12),
        ("32278.dat", _BROWN, (0.0, -0.046, 0.0760), (0.0, 0.0, _PI2), 1.12),
        # Inner brown top spacer beams & vertical comb dividers (Page 12!)
        ("32278.dat", _BROWN, (0.0, 0.036, 0.0700), (0.0, 0.0, _PI2), 1.05),
        ("32278.dat", _BROWN, (0.0, -0.036, 0.0700), (0.0, 0.0, _PI2), 1.05),
        # Dark-gray side Technic mechanism & red internal push pin (Page 12 right side)
        ("32523.dat", _DARK_GRAY, (0.022, -0.052, 0.0320), (_PI2, 0.0, 0.0), 1.05),
        ("32054.dat", _RED, (-0.010, -0.048, 0.0560), (0.0, 0.0, 0.0), 0.9),
    ]
    # 4 PARALLEL REDDISH-BROWN CROSS AXLES (3707.dat, color 70) across Y
    # with DARK-GREEN center collars & tan bushes (Page 12!)
    for ax_x in (-0.038, -0.013, 0.013, 0.038):
        m14_station.extend([
            # Reddish-brown 8L cross axle spanning y = -0.046 .. +0.046
            ("3707.dat", _BROWN, (ax_x, 0.0, 0.0680), (0.0, 0.0, _PI2), 1.45),
            # Dark-green center collars & bushes along the middle of each cross axle!
            ("32039.dat", _GREEN, (ax_x, 0.0, 0.0680), (0.0, 0.0, 0.0), 1.05),
            ("3713.dat", _GREEN, (ax_x, -0.012, 0.0680), (0.0, 0.0, 0.0), 1.05),
            ("3713.dat", _GREEN, (ax_x, 0.012, 0.0680), (0.0, 0.0, 0.0), 1.05),
            # Tan inner spacer collars flanking the green center (Page 12 detail!)
            ("3713.dat", _TAN, (ax_x, -0.024, 0.0680), (0.0, 0.0, 0.0), 0.95),
            ("3713.dat", _TAN, (ax_x, 0.024, 0.0680), (0.0, 0.0, 0.0), 0.95),
            # Upright brown fork dividers gripping each axle at the side rails
            ("32523.dat", _BROWN, (ax_x, -0.040, 0.0640), (_PI2, 0.0, 0.0), 0.95),
            ("32523.dat", _BROWN, (ax_x, 0.040, 0.0640), (_PI2, 0.0, 0.0), 0.95),
        ])

    # -----------------------------------------------------------------------
    # M15: Biocentric Architecture (Page 13)
    # Tan (19) & dark-green (2) brick building + LIME 11x7 front Technic frame (39794, color 27)
    # + black studded hinged Nesting Canopy (3032, color 0) with cute light-blue bird (41835)
    # + lime studded garden roof with yellow flowers + red sliding skylight (64179, color 4)
    # + red ball levers (32474)!
    # -----------------------------------------------------------------------
    m15_building: list[Placement] = [
        # Authentic dark-gray 15x11 dock cradle base + white interior floor plate (Page 13 callout!)
        ("39790.dat", _DARK_GRAY, (0.0, 0.0, 0.0044), (0.0, 0.0, _PI2), 1.08),
        ("3036.dat", _WHITE, (0.0, 0.0, 0.0096), (0.0, 0.0, _PI2), 1.32),
        # LIME 11x7 FRONT TECHNIC FRAME (39794.dat, color 27) standing upright on front/west face!
        # euler=(PI2, PI2, PI2) -> 8 mm thick X, 88 mm wide Y, 56 mm tall Z
        ("39794.dat", _LIME, (-0.058, 0.0, 0.0360), (_PI2, _PI2, _PI2), 1.12),
        # Second LIME 11x7 frame forming the upper-left structural perimeter (Page 13 callout: 2x Lime!)
        ("39794.dat", _LIME, (0.0, 0.048, 0.0360), (_PI2, _PI2, 0.0), 1.12),
        # Tan (19) & dark-green (2) architectural brick walls on South, North, East sides (Page 13!)
        # Lower tan wall courses
        ("3008.dat", _TAN, (0.004, -0.046, 0.0180), (0.0, 0.0, 0.0), 1.75),
        ("3008.dat", _TAN, (0.004, 0.044, 0.0180), (0.0, 0.0, 0.0), 1.75),
        ("3009.dat", _TAN, (0.056, 0.0, 0.0180), (0.0, 0.0, _PI2), 1.85),
        # Mid wall courses alternating tan & dark-green / sand-green architectural panels
        ("3008.dat", _TAN, (0.004, -0.046, 0.0360), (0.0, 0.0, 0.0), 1.75),
        ("3008.dat", _TAN, (0.004, 0.044, 0.0360), (0.0, 0.0, 0.0), 1.75),
        ("3009.dat", _GREEN, (0.056, 0.0, 0.0360), (0.0, 0.0, _PI2), 1.85),
        # Upper tan & dark-green wall courses + dark-tan timber trim + light-gray window frames
        ("3008.dat", _GREEN, (0.004, -0.046, 0.0540), (0.0, 0.0, 0.0), 1.75),
        ("3008.dat", _GREEN, (0.004, 0.044, 0.0540), (0.0, 0.0, 0.0), 1.75),
        ("3009.dat", _TAN, (0.056, 0.0, 0.0540), (0.0, 0.0, _PI2), 1.85),
        # Dark-green & tan architectural vertical accent strips on outer walls (Page 13!)
        ("3004.dat", _GREEN, (-0.022, -0.050, 0.0340), (0.0, 0.0, 0.0), 1.1),
        ("3004.dat", _SAND_GREEN, (0.034, -0.050, 0.0340), (0.0, 0.0, 0.0), 1.1),
        ("3069b.dat", _DARK_TAN, (0.006, -0.050, 0.0480), (_PI2, 0.0, 0.0), 1.2),
        # Bright YELLOW & LIME corner bumper locks (Page 13 top of front lime frame & back corner!)
        ("3023b.dat", _YELLOW, (-0.058, 0.004, 0.0680), (0.0, 0.0, _PI2), 1.15),
        ("3023b.dat", _YELLOW, (0.052, 0.046, 0.0680), (0.0, 0.0, 0.0), 1.10),
        ("32523.dat", _LIME, (0.052, -0.048, 0.0520), (_PI2, 0.0, 0.0), 1.05),
        # LIME studded garden roof on East half (x = +0.030, z = 0.072) + leaves & yellow flowers!
        ("3036.dat", _LIME, (0.030, 0.0, 0.0720), (0.0, 0.0, _PI2), 1.22),
        ("3032.dat", _LIME, (0.030, 0.0, 0.0760), (0.0, 0.0, _PI2), 1.10),
        ("2423.dat", _GREEN, (0.028, -0.016, 0.0810), (0.0, 0.0, 0.25), 1.15),
        ("2423.dat", _GREEN, (0.032, 0.018, 0.0810), (0.0, 0.0, -2.4), 1.15),
        ("15279.dat", _GREEN, (0.034, 0.000, 0.0770), (0.0, 0.0, 0.4), 0.85),
        ("24866.dat", _YELLOW, (0.022, 0.020, 0.0830), (0.0, 0.0, 0.0), 1.15),
        ("24866.dat", _YELLOW, (0.042, -0.016, 0.0830), (0.0, 0.0, 0.5), 1.15),
        ("24866.dat", _YELLOW, (0.038, 0.010, 0.0840), (0.0, 0.0, 1.0), 1.10),
        # Lower secondary red ball lever protruding from front-right side (Page 13 twin red levers!)
        ("3705.dat", _RED, (-0.012, -0.062, 0.0520), (0.0, 0.0, _PI2), 1.05),
        ("32474.dat", _RED, (-0.012, -0.078, 0.0520), (0.0, 0.0, 0.0), 1.25),
    ]

    # m15_canopy: Black studded hinged Nesting Canopy (3032, color 0) + cute light-blue bird
    #             + red lever with red ball (32474)!
    # Local origin in bioglow.py: (-0.006, 0, 0.082), hinge axis="0 1 0"
    m15_canopy: list[Placement] = [
        # Black 4x6 studded nesting canopy panel (3032.dat + 3036.dat, color 0)
        ("3032.dat", _BLACK, (-0.028, 0.0, 0.0050), (0.0, 0.0, _PI2), 1.45),
        ("3034.dat", _BLACK, (-0.028, 0.0, 0.0085), (0.0, 0.0, _PI2), 1.22),
        # Light-gray rear hinge bar trim (Page 13)
        ("3069b.dat", _LIGHT_GRAY, (-0.002, -0.018, 0.0090), (0.0, 0.0, _PI2), 1.15),
        ("3069b.dat", _LIGHT_GRAY, (-0.002, 0.018, 0.0090), (0.0, 0.0, _PI2), 1.15),
        # Cute light-blue / medium-azure Songbird (41835.dat, color 322) perched on canopy (Page 13!)
        ("41835.dat", _AZURE, (-0.036, -0.026, 0.0100), (0.0, 0.0, 0.55), 1.05),
        # Red actuation lever + RED BALL TIP (32474.dat, color 4) matching collision geom!
        ("32524.dat", _RED, (-0.012, -0.058, -0.0080), (_PI2, 1.18, 0.0), 0.95),
        ("32474.dat", _RED, (-0.012, -0.072, -0.0120), (0.0, 0.0, 0.0), 1.30),
    ]

    # m15_skylight: Red sliding skylight frame (64179.dat, color 4) + aqua/white glass tiles
    # Local origin in bioglow.py: (-0.072, 0.012, 0.072), slide axis="1 0 0"
    m15_skylight: list[Placement] = [
        ("64179.dat", _RED, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.18),
        ("3069b.dat", _RED, (-0.022, 0.0, 0.0050), (0.0, 0.0, _PI2), 1.15),
        ("3069b.dat", _RED, (0.022, 0.0, 0.0050), (0.0, 0.0, _PI2), 1.15),
        ("3068b.dat", _AQUA, (0.0, -0.010, 0.0020), (0.0, 0.0, 0.0), 1.25),
        ("3068b.dat", _AQUA, (0.0, 0.010, 0.0020), (0.0, 0.0, 0.0), 1.25),
    ]

    # m15_compost: Lime studded compost hatch door + red release lever & red ball knob (32474)
    # Local origin in bioglow.py: (0.016, -0.056, 0.012), hinge axis="1 0 0"
    m15_compost: list[Placement] = [
        ("3032.dat", _LIME, (0.0, -0.004, 0.0160), (_PI2, 0.0, 0.0), 1.05),
        ("3023b.dat", _TAN, (0.0, -0.007, 0.0060), (_PI2, 0.0, 0.0), 1.10),
        ("32523.dat", _RED, (0.0, -0.014, 0.0240), (0.0, 0.0, _PI2), 1.05),
        ("32474.dat", _RED, (0.0, -0.020, 0.0240), (0.0, 0.0, 0.0), 1.15),
    ]

    return {
        "m13_dock": m13_dock,
        "m13_trees": m13_trees,
        "m14_station": m14_station,
        "m15_building": m15_building,
        "m15_canopy": m15_canopy,
        "m15_skylight": m15_skylight,
        "m15_compost": m15_compost,
    }


def get_m08_m15_catalog() -> dict[str, list[Placement]]:
    """Returns the complete high-fidelity LDraw assembly catalog for BIOGLOW Missions M08–M15."""
    catalog: dict[str, list[Placement]] = {}
    catalog.update(_build_m08_m09())
    catalog.update(_build_m10())
    catalog.update(_build_m11())
    catalog.update(_build_m12())
    catalog.update(_build_m13_m14_m15())
    return catalog
