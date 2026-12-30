"""BrickLink Studio (.io) and LDraw (.mpd/.ldr) direct 3D mesh & CoACD attachment pipeline.

Supports two automatic mesh resolution modes:
1. Local LDraw parts library (via ``ldraw_dir``, ``$LDRAW_DIR``, ``~/ldraw``, or
   ``/usr/share/ldraw``): recursively triangulates real ``.dat`` triangles (type 3)
   and quads (type 4) with full 4x4 affine transform composition.
2. Zero-dependency fallback: built-in LEGO Technic & SPIKE Prime part-dimension
   catalog that synthesizes dimensionally accurate 3D ``trimesh`` geometry and
   real-world LEGO gram weights at each part's exact LDraw transform.
"""

from __future__ import annotations

import os
import re
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import yaml

from fll_sim.assets import ATTACHMENTS_DIR
from fll_sim.cad.importer import decompose_mesh_coacd

# LDraw unit conversion: 1 LDU = 0.4 mm = 0.0004 m (1 LEGO stud pitch = 20 LDU = 8.0 mm)
LDU_TO_METERS = 0.0004

# Proper rotation R_x(-90 deg) scaled by LDU_TO_METERS:
# LDraw right-handed (+X right, -Y up, +Z forward) -> MuJoCo right-handed (+X, +Y, +Z up)
# (x_m, y_m, z_m) = (x_ldu, z_ldu, -y_ldu) * 0.0004; det = +0.0004^3 > 0 (preserves winding)
LDRAW_TO_MUJOCO_4X4 = np.array(
    [
        [LDU_TO_METERS, 0.0, 0.0, 0.0],
        [0.0, 0.0, LDU_TO_METERS, 0.0],
        [0.0, -LDU_TO_METERS, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Typical average LEGO Technic part weight fallback (grams) when part is not in catalog
DEFAULT_PART_GRAMS = 1.6

# Standard SPIKE Prime RGBA palette for imported submodels
_DEFAULT_PORT_RGBA: dict[str | None, tuple[float, float, float, float]] = {
    "C": (0.86, 0.18, 0.50, 1.0),    # SPIKE Magenta
    "D": (0.96, 0.78, 0.08, 1.0),    # SPIKE Yellow
    None: (0.00, 0.66, 0.85, 1.0),   # SPIKE Azure
}


@dataclass(frozen=True)
class PartCatalogEntry:
    """Dimensional & mass specification for a built-in LEGO Technic / SPIKE Prime part."""

    part_id: str
    description: str
    grams: float
    kind: str  # "box" | "cyl_x" | "cyl_y" | "cyl_z" | "frame" | "l_beam" | "bent_beam" | "t_beam" | "h_beam" | "sphere"
    params: tuple[float, ...]


@dataclass
class LDrawPartRef:
    """Parsed LDraw type-1 subfile/part reference."""

    color: str
    matrix: np.ndarray  # 4x4 float64 LDU transform
    target: str
    invert: bool = False


@dataclass
class LDrawModel:
    """Parsed LDraw model or MPD submodel."""

    name: str
    refs: list[LDrawPartRef] = field(default_factory=list)
    triangles: list[tuple[np.ndarray, bool]] = field(default_factory=list)  # (3x3 verts, invert)
    quads: list[tuple[np.ndarray, bool]] = field(default_factory=list)      # (4x3 verts, invert)


# ---------------------------------------------------------------------------
# Built-in LEGO Technic & SPIKE Prime Part-Dimension Catalog (in LDU & grams)
# 1 stud = 20 LDU = 8.0 mm; 1 brick height = 24 LDU; 1 plate height = 8 LDU
# ---------------------------------------------------------------------------

def _build_part_catalog() -> dict[str, PartCatalogEntry]:
    entries: list[PartCatalogEntry] = [
        # --- Technic Straight Beams (Thick, 20x20 LDU cross-section along X) ---
        PartCatalogEntry("43857", "Technic Beam 1x2 Thick", 0.70, "box", (40.0, 20.0, 20.0)),
        PartCatalogEntry("32523", "Technic Beam 1x3 Thick", 1.10, "box", (60.0, 20.0, 20.0)),
        PartCatalogEntry("32316", "Technic Beam 1x5 Thick", 1.85, "box", (100.0, 20.0, 20.0)),
        PartCatalogEntry("32524", "Technic Beam 1x7 Thick", 2.60, "box", (140.0, 20.0, 20.0)),
        PartCatalogEntry("40490", "Technic Beam 1x9 Thick", 3.40, "box", (180.0, 20.0, 20.0)),
        PartCatalogEntry("32525", "Technic Beam 1x11 Thick", 4.20, "box", (220.0, 20.0, 20.0)),
        PartCatalogEntry("41239", "Technic Beam 1x13 Thick", 5.00, "box", (260.0, 20.0, 20.0)),
        PartCatalogEntry("32278", "Technic Beam 1x15 Thick", 5.80, "box", (300.0, 20.0, 20.0)),
        PartCatalogEntry("64871", "Technic Beam 1x15 Thick (Alt)", 5.80, "box", (300.0, 20.0, 20.0)),
        # --- Technic Thin Beams (10x20 LDU cross-section along X) ---
        PartCatalogEntry("41677", "Technic Beam 1x2 Thin", 0.35, "box", (40.0, 10.0, 20.0)),
        PartCatalogEntry("6632", "Technic Beam 1x3 Thin", 0.55, "box", (60.0, 10.0, 20.0)),
        PartCatalogEntry("32449", "Technic Beam 1x4 Thin", 0.80, "box", (80.0, 10.0, 20.0)),
        PartCatalogEntry("32017", "Technic Beam 1x5 Thin", 0.95, "box", (100.0, 10.0, 20.0)),
        PartCatalogEntry("32063", "Technic Beam 1x6 Thin", 1.15, "box", (120.0, 10.0, 20.0)),
        PartCatalogEntry("32065", "Technic Beam 1x7 Thin", 1.35, "box", (140.0, 10.0, 20.0)),
        # --- Technic Open-Center Frames (outer_x_ldu, thickness_y_ldu, outer_z_ldu, bar_w_ldu) ---
        PartCatalogEntry("64179", "Technic Beam Frame 5x7 Open Center", 5.40, "frame", (100.0, 20.0, 140.0, 20.0)),
        PartCatalogEntry("64178", "Technic Beam Frame 5x11 Open Center", 7.40, "frame", (100.0, 20.0, 220.0, 20.0)),
        PartCatalogEntry("39794", "Technic Beam Frame 7x11 Open Center", 9.60, "frame", (140.0, 20.0, 220.0, 20.0)),
        PartCatalogEntry("39790", "Technic Beam Frame 11x15 Open Center", 14.20, "frame", (220.0, 20.0, 300.0, 20.0)),
        PartCatalogEntry("71709", "Technic Beam Frame 3x19 Open Center", 10.80, "frame", (60.0, 20.0, 380.0, 20.0)),
        PartCatalogEntry("39793", "Technic Pin Connector Block 3x3 (Biscuit)", 3.40, "box", (60.0, 20.0, 60.0)),
        # --- Technic Angular / Bent / T / H Beams ---
        PartCatalogEntry("32140", "Technic Beam 2x4 Bent 90", 1.60, "l_beam", (40.0, 80.0, 20.0)),
        PartCatalogEntry("32526", "Technic Beam 3x5 Bent 90", 2.40, "l_beam", (60.0, 100.0, 20.0)),
        PartCatalogEntry("32056", "Technic Beam 3x3 Thin Bent 90", 0.90, "l_beam", (60.0, 60.0, 10.0)),
        PartCatalogEntry("32348", "Technic Beam 4x4 Bent 53.5", 2.50, "bent_beam", (80.0, 80.0, 20.0, 53.5)),
        PartCatalogEntry("6629", "Technic Beam 4x6 Bent 53.5", 3.20, "bent_beam", (80.0, 120.0, 20.0, 53.5)),
        PartCatalogEntry("32271", "Technic Beam 3x7 Bent 53.5", 3.10, "bent_beam", (60.0, 140.0, 20.0, 53.5)),
        PartCatalogEntry("32009", "Technic Beam 3x3.8x7 Double Bent 45", 4.00, "bent_beam", (80.0, 140.0, 20.0, 45.0)),
        PartCatalogEntry("60484", "Technic Beam 3x3 T-Shape", 1.65, "t_beam", (60.0, 60.0, 20.0)),
        PartCatalogEntry("71708", "Technic Beam 2x3 T-Shape", 1.35, "t_beam", (60.0, 40.0, 20.0)),
        PartCatalogEntry("14720", "Technic Beam 3x5 H-Shape", 3.20, "h_beam", (60.0, 100.0, 20.0)),
        # --- LEGO System Bricks (height = 24 LDU) ---
        PartCatalogEntry("3005", "Brick 1x1", 0.43, "box", (20.0, 24.0, 20.0)),
        PartCatalogEntry("3004", "Brick 1x2", 0.82, "box", (40.0, 24.0, 20.0)),
        PartCatalogEntry("3622", "Brick 1x3", 1.20, "box", (60.0, 24.0, 20.0)),
        PartCatalogEntry("3010", "Brick 1x4", 1.60, "box", (80.0, 24.0, 20.0)),
        PartCatalogEntry("3009", "Brick 1x6", 2.35, "box", (120.0, 24.0, 20.0)),
        PartCatalogEntry("3008", "Brick 1x8", 3.10, "box", (160.0, 24.0, 20.0)),
        PartCatalogEntry("6111", "Brick 1x10", 3.90, "box", (200.0, 24.0, 20.0)),
        PartCatalogEntry("6112", "Brick 1x12", 4.70, "box", (240.0, 24.0, 20.0)),
        PartCatalogEntry("3003", "Brick 2x2", 1.15, "box", (40.0, 24.0, 40.0)),
        PartCatalogEntry("3002", "Brick 2x3", 1.70, "box", (60.0, 24.0, 40.0)),
        PartCatalogEntry("3001", "Brick 2x4", 2.30, "box", (80.0, 24.0, 40.0)),
        PartCatalogEntry("2456", "Brick 2x6", 3.40, "box", (120.0, 24.0, 40.0)),
        PartCatalogEntry("3007", "Brick 2x8", 4.50, "box", (160.0, 24.0, 40.0)),
        # --- Technic Bricks with Holes (height = 24 LDU) ---
        PartCatalogEntry("6541", "Technic Brick 1x1", 0.45, "box", (20.0, 24.0, 20.0)),
        PartCatalogEntry("3700", "Technic Brick 1x2", 0.85, "box", (40.0, 24.0, 20.0)),
        PartCatalogEntry("3701", "Technic Brick 1x4", 1.65, "box", (80.0, 24.0, 20.0)),
        PartCatalogEntry("3894", "Technic Brick 1x6", 2.40, "box", (120.0, 24.0, 20.0)),
        PartCatalogEntry("3702", "Technic Brick 1x8", 3.20, "box", (160.0, 24.0, 20.0)),
        PartCatalogEntry("2730", "Technic Brick 1x10", 4.00, "box", (200.0, 24.0, 20.0)),
        PartCatalogEntry("3895", "Technic Brick 1x12", 4.80, "box", (240.0, 24.0, 20.0)),
        PartCatalogEntry("3703", "Technic Brick 1x16", 6.40, "box", (320.0, 24.0, 20.0)),
        # --- LEGO Plates & Tiles (height = 8 LDU) ---
        PartCatalogEntry("3024", "Plate 1x1", 0.18, "box", (20.0, 8.0, 20.0)),
        PartCatalogEntry("3023", "Plate 1x2", 0.35, "box", (40.0, 8.0, 20.0)),
        PartCatalogEntry("3623", "Plate 1x3", 0.52, "box", (60.0, 8.0, 20.0)),
        PartCatalogEntry("3710", "Plate 1x4", 0.68, "box", (80.0, 8.0, 20.0)),
        PartCatalogEntry("3666", "Plate 1x6", 1.00, "box", (120.0, 8.0, 20.0)),
        PartCatalogEntry("3460", "Plate 1x8", 1.35, "box", (160.0, 8.0, 20.0)),
        PartCatalogEntry("3022", "Plate 2x2", 0.58, "box", (40.0, 8.0, 40.0)),
        PartCatalogEntry("3021", "Plate 2x3", 0.86, "box", (60.0, 8.0, 40.0)),
        PartCatalogEntry("3020", "Plate 2x4", 1.15, "box", (80.0, 8.0, 40.0)),
        PartCatalogEntry("3795", "Plate 2x6", 1.70, "box", (120.0, 8.0, 40.0)),
        PartCatalogEntry("3034", "Plate 2x8", 2.30, "box", (160.0, 8.0, 40.0)),
        PartCatalogEntry("3031", "Plate 4x4", 2.20, "box", (80.0, 8.0, 80.0)),
        PartCatalogEntry("3032", "Plate 4x6", 3.30, "box", (120.0, 8.0, 80.0)),
        PartCatalogEntry("3035", "Plate 4x8", 4.40, "box", (160.0, 8.0, 80.0)),
        PartCatalogEntry("3709", "Technic Plate 2x4 with Holes", 1.10, "box", (80.0, 8.0, 40.0)),
        PartCatalogEntry("32001", "Technic Plate 2x6 with Holes", 1.60, "box", (120.0, 8.0, 40.0)),
        PartCatalogEntry("3738", "Technic Plate 2x8 with Holes", 2.10, "box", (160.0, 8.0, 40.0)),
        PartCatalogEntry("3070", "Tile 1x1", 0.16, "box", (20.0, 8.0, 20.0)),
        PartCatalogEntry("3069", "Tile 1x2", 0.30, "box", (40.0, 8.0, 20.0)),
        PartCatalogEntry("2431", "Tile 1x4", 0.60, "box", (80.0, 8.0, 20.0)),
        PartCatalogEntry("3068", "Tile 2x2", 0.52, "box", (40.0, 8.0, 40.0)),
        # --- Technic Axles (cylinder along LDraw Y: radius_ldu, length_ldu) ---
        PartCatalogEntry("32062", "Technic Axle 2 Notched", 0.25, "cyl_y", (6.0, 40.0)),
        PartCatalogEntry("4519", "Technic Axle 3", 0.40, "cyl_y", (6.0, 60.0)),
        PartCatalogEntry("6587", "Technic Axle 3 with Stud", 0.45, "cyl_y", (6.0, 60.0)),
        PartCatalogEntry("3705", "Technic Axle 4", 0.52, "cyl_y", (6.0, 80.0)),
        PartCatalogEntry("87083", "Technic Axle 4 with Stop", 0.58, "cyl_y", (6.0, 80.0)),
        PartCatalogEntry("32073", "Technic Axle 5", 0.65, "cyl_y", (6.0, 100.0)),
        PartCatalogEntry("3706", "Technic Axle 6", 0.78, "cyl_y", (6.0, 120.0)),
        PartCatalogEntry("44294", "Technic Axle 7", 0.91, "cyl_y", (6.0, 140.0)),
        PartCatalogEntry("3707", "Technic Axle 8", 1.05, "cyl_y", (6.0, 160.0)),
        PartCatalogEntry("55013", "Technic Axle 8 with Stop", 1.10, "cyl_y", (6.0, 160.0)),
        PartCatalogEntry("60485", "Technic Axle 9", 1.18, "cyl_y", (6.0, 180.0)),
        PartCatalogEntry("3737", "Technic Axle 10", 1.32, "cyl_y", (6.0, 200.0)),
        PartCatalogEntry("3708", "Technic Axle 12", 1.58, "cyl_y", (6.0, 240.0)),
        PartCatalogEntry("50451", "Technic Axle 16", 2.10, "cyl_y", (6.0, 320.0)),
        # --- Technic Pins, Bushes & Connectors ---
        PartCatalogEntry("2780", "Technic Pin with Friction", 0.22, "cyl_x", (6.0, 40.0)),
        PartCatalogEntry("3673", "Technic Pin without Friction", 0.20, "cyl_x", (6.0, 40.0)),
        PartCatalogEntry("6558", "Technic Pin 3L with Friction", 0.34, "cyl_x", (6.0, 60.0)),
        PartCatalogEntry("32556", "Technic Pin 3L without Friction", 0.32, "cyl_x", (6.0, 60.0)),
        PartCatalogEntry("43093", "Technic Axle Pin with Friction", 0.24, "cyl_x", (6.0, 40.0)),
        PartCatalogEntry("3749", "Technic Axle Pin without Friction", 0.22, "cyl_x", (6.0, 40.0)),
        PartCatalogEntry("11214", "Technic Axle Pin 3L", 0.36, "cyl_x", (6.0, 60.0)),
        PartCatalogEntry("3713", "Technic Bush", 0.32, "cyl_y", (9.0, 20.0)),
        PartCatalogEntry("4265", "Technic Bush 1/2", 0.16, "cyl_y", (9.0, 10.0)),
        PartCatalogEntry("6536", "Technic Axle & Pin Connector Perp", 0.65, "box", (40.0, 20.0, 20.0)),
        PartCatalogEntry("32013", "Technic Angle Connector #1", 0.65, "box", (40.0, 20.0, 20.0)),
        PartCatalogEntry("32034", "Technic Angle Connector #2", 0.65, "box", (40.0, 20.0, 20.0)),
        PartCatalogEntry("32014", "Technic Angle Connector #6 (90)", 0.70, "box", (40.0, 20.0, 40.0)),
        PartCatalogEntry("32184", "Technic Axle & Pin Connector Perp 3L", 1.10, "box", (60.0, 20.0, 20.0)),
        PartCatalogEntry("48989", "Technic Pin Connector Perp 3L 4-Pin", 1.20, "box", (60.0, 20.0, 40.0)),
        PartCatalogEntry("63869", "Technic Axle & Pin Connector Triple", 1.20, "box", (60.0, 20.0, 40.0)),
        PartCatalogEntry("6538", "Technic Axle Joiner 2L", 0.65, "cyl_y", (9.0, 40.0)),
        PartCatalogEntry("32039", "Technic Axle Connector with Axle Hole", 0.60, "box", (40.0, 20.0, 20.0)),
        # --- Technic Gears (outer tip dia ~ (Z + 2) * 2.5 LDU) ---
        PartCatalogEntry("3647", "Technic Gear 8 Tooth", 0.35, "cyl_z", (12.5, 20.0)),
        PartCatalogEntry("10928", "Technic Gear 8 Tooth Reinforced", 0.38, "cyl_z", (12.5, 20.0)),
        PartCatalogEntry("32270", "Technic Gear 12 Tooth Double Bevel", 0.75, "cyl_y", (17.5, 18.0)),
        PartCatalogEntry("6589", "Technic Gear 12 Tooth Bevel", 0.45, "cyl_y", (17.5, 10.0)),
        PartCatalogEntry("94925", "Technic Gear 16 Tooth", 0.90, "cyl_z", (22.5, 12.0)),
        PartCatalogEntry("4019", "Technic Gear 16 Tooth (Classic)", 0.90, "cyl_z", (22.5, 12.0)),
        PartCatalogEntry("32269", "Technic Gear 20 Tooth Double Bevel", 1.85, "cyl_y", (27.5, 18.0)),
        PartCatalogEntry("32198", "Technic Gear 20 Tooth Bevel", 1.30, "cyl_y", (27.5, 12.0)),
        PartCatalogEntry("87407", "Technic Gear 20 Tooth Bevel (Pin)", 1.30, "cyl_y", (27.5, 12.0)),
        PartCatalogEntry("3648", "Technic Gear 24 Tooth", 2.20, "cyl_z", (32.5, 16.0)),
        PartCatalogEntry("60c01", "Technic Gear 24 Tooth Clutch", 3.20, "cyl_z", (32.5, 20.0)),
        PartCatalogEntry("69778", "Technic Gear 28 Tooth Double Bevel", 3.40, "cyl_y", (37.5, 18.0)),
        PartCatalogEntry("32498", "Technic Gear 36 Tooth Double Bevel", 5.20, "cyl_y", (47.5, 18.0)),
        PartCatalogEntry("3649", "Technic Gear 40 Tooth", 5.40, "cyl_z", (52.5, 14.0)),
        PartCatalogEntry("4716", "Technic Worm Gear", 1.20, "cyl_y", (12.5, 40.0)),
        PartCatalogEntry("3743", "Technic Gear Rack 1x4", 1.00, "box", (80.0, 16.0, 20.0)),
        # --- Wheels (56 mm & 88 mm SPIKE Prime + Standard Technic + Caster Ball) ---
        # 56 mm x 14 mm SPIKE Prime Small Wheel: radius = 28 mm = 70 LDU, width = 14 mm = 35 LDU
        PartCatalogEntry("39367", "SPIKE Prime Wheel 56mm x 14mm", 18.50, "cyl_x", (70.0, 35.0)),
        PartCatalogEntry("49295", "SPIKE Prime Wheel 56mm x 14mm Complete", 18.50, "cyl_x", (70.0, 35.0)),
        PartCatalogEntry("56908", "Technic Wheel 43.2x26 / 56mm Rim", 11.00, "cyl_x", (54.0, 65.0)),
        PartCatalogEntry("55976", "Technic Tire 56mm x 26mm", 22.00, "cyl_x", (70.0, 65.0)),
        PartCatalogEntry("41897", "Technic Tire 56mm x 28mm", 24.00, "cyl_x", (70.0, 70.0)),
        PartCatalogEntry("56145", "Technic Wheel 30.4x20 (56mm Tire)", 6.50, "cyl_x", (70.0, 50.0)),
        # 88 mm x 14 mm SPIKE Prime Large Wheel: radius = 44 mm = 110 LDU, width = 14 mm = 35 LDU
        PartCatalogEntry("49294", "SPIKE Prime Wheel 88mm x 14mm", 36.00, "cyl_x", (110.0, 35.0)),
        PartCatalogEntry("69909", "SPIKE Prime Wheel 88mm x 14mm (Alt)", 36.00, "cyl_x", (110.0, 35.0)),
        # 62.4 mm Technic / EV3 wheel & caster ball
        PartCatalogEntry("86652", "Technic Wheel 62.4mm x 20mm", 26.00, "cyl_x", (78.0, 50.0)),
        PartCatalogEntry("32019", "Technic Tire 62.4mm x 20mm", 20.00, "cyl_x", (78.0, 50.0)),
        PartCatalogEntry("39370", "SPIKE Prime Steel Caster Ball Holder", 27.00, "sphere", (22.5,)),
        PartCatalogEntry("99948", "Steel Caster Ball 18mm", 27.00, "sphere", (22.5,)),
        # --- SPIKE Prime Electronics (Hub, Motors, Sensors) ---
        # Large Hub: 11x7x4 studs = 88x56x32 mm = 220x80x140 LDU
        PartCatalogEntry("67718", "SPIKE Prime Large Hub (with Battery)", 210.00, "box", (220.0, 80.0, 140.0)),
        PartCatalogEntry("45601", "SPIKE Prime Large Hub (Set ID)", 210.00, "box", (220.0, 80.0, 140.0)),
        PartCatalogEntry("54695", "SPIKE Prime Large Hub (Alt)", 210.00, "box", (220.0, 80.0, 140.0)),
        PartCatalogEntry("51490", "SPIKE Prime Hub Housing", 110.00, "box", (220.0, 56.0, 140.0)),
        PartCatalogEntry("51491", "SPIKE Prime Rechargeable Battery", 100.00, "box", (200.0, 36.0, 120.0)),
        # Medium Angular Motor: 7x3x4 studs = 56x24x32 mm = 140x80x60 LDU
        PartCatalogEntry("54696", "SPIKE Prime Medium Angular Motor", 58.00, "box", (140.0, 80.0, 60.0)),
        PartCatalogEntry("45603", "SPIKE Prime Medium Angular Motor (Set ID)", 58.00, "box", (140.0, 80.0, 60.0)),
        # Large Angular Motor: 9x4x4 studs = 72x32x32 mm = 180x80x80 LDU
        PartCatalogEntry("54675", "SPIKE Prime Large Angular Motor", 82.00, "box", (180.0, 80.0, 80.0)),
        PartCatalogEntry("45602", "SPIKE Prime Large Angular Motor (Set ID)", 82.00, "box", (180.0, 80.0, 80.0)),
        PartCatalogEntry("68489", "SPIKE Prime Large Angular Motor (Alt)", 82.00, "box", (180.0, 80.0, 80.0)),
        # Small Angular Motor: 5x3x3 studs = 40x24x24 mm = 100x60x60 LDU
        PartCatalogEntry("68488", "SPIKE Small Angular Motor", 36.00, "box", (100.0, 60.0, 60.0)),
        PartCatalogEntry("45607", "SPIKE Small Angular Motor (Set ID)", 36.00, "box", (100.0, 60.0, 60.0)),
        # Color Sensor: 4x3x3 studs = 32x24x24 mm = 80x60x60 LDU
        PartCatalogEntry("37308", "SPIKE Prime Color Sensor", 26.00, "box", (80.0, 60.0, 60.0)),
        PartCatalogEntry("45605", "SPIKE Prime Color Sensor (Set ID)", 26.00, "box", (80.0, 60.0, 60.0)),
        # Distance Sensor: 5x4x3 studs = 40x32x24 mm = 100x60x80 LDU
        PartCatalogEntry("37316", "SPIKE Prime Distance Sensor", 32.00, "box", (100.0, 60.0, 80.0)),
        PartCatalogEntry("45604", "SPIKE Prime Distance Sensor (Set ID)", 32.00, "box", (100.0, 60.0, 80.0)),
        # Force Sensor: 4x3x3 studs = 32x24x24 mm = 80x60x60 LDU
        PartCatalogEntry("37312", "SPIKE Prime Force Sensor", 28.00, "box", (80.0, 60.0, 60.0)),
        PartCatalogEntry("45606", "SPIKE Prime Force Sensor (Set ID)", 28.00, "box", (80.0, 60.0, 60.0)),
    ]
    return {e.part_id.lower(): e for e in entries}


PART_CATALOG: dict[str, PartCatalogEntry] = _build_part_catalog()

_SUFFIX_STRIP_RE = re.compile(r"(?:[a-z]\d{1,3}|[a-z])$")


def _normalize_ref_key(name: str) -> str:
    return name.strip().replace("\\", "/").lower()


def _part_stem(part_ref: str) -> str:
    norm = _normalize_ref_key(part_ref)
    base = norm.rsplit("/", 1)[-1]
    for ext in (".dat", ".ldr", ".mpd"):
        if base.endswith(ext):
            base = base[: -len(ext)]
            break
    return base


def lookup_part_catalog(part_ref: str) -> PartCatalogEntry | None:
    """Looks up an LDraw part ID (e.g. ``'32524.dat'`` or ``'54696c01.dat'``) in the built-in catalog."""
    stem = _part_stem(part_ref)
    if stem in PART_CATALOG:
        return PART_CATALOG[stem]
    # Strip variant suffixes like c01, p01, b, a (e.g., 3709b -> 3709, 54696c01 -> 54696)
    trimmed = _SUFFIX_STRIP_RE.sub("", stem)
    if trimmed and trimmed in PART_CATALOG:
        return PART_CATALOG[trimmed]
    return None


@lru_cache(maxsize=256)
def _build_catalog_mesh_ldu(entry: PartCatalogEntry) -> trimesh.Trimesh:
    """Synthesizes a watertight 3D ``trimesh.Trimesh`` in LDU coordinates for a catalog entry."""
    kind = entry.kind
    p = entry.params

    if kind == "box":
        sx, sy, sz = p
        return trimesh.creation.box(extents=[sx, sy, sz])

    if kind == "cyl_z":
        radius, height = p
        return trimesh.creation.cylinder(radius=radius, height=height, sections=16)

    if kind == "cyl_x":
        radius, height = p
        cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=16)
        cyl.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0.0, 1.0, 0.0]))
        return cyl

    if kind == "cyl_y":
        radius, height = p
        cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=16)
        cyl.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
        return cyl

    if kind == "sphere":
        (radius,) = p
        return trimesh.creation.icosphere(subdivisions=2, radius=radius)

    if kind == "frame":
        # Open-center rectangular frame (4 non-overlapping perimeter bars in XZ plane)
        w, t, length, b = p
        left = trimesh.creation.box(extents=[b, t, length])
        left.apply_translation([-w / 2.0 + b / 2.0, 0.0, 0.0])
        right = trimesh.creation.box(extents=[b, t, length])
        right.apply_translation([w / 2.0 - b / 2.0, 0.0, 0.0])
        inner_w = max(4.0, w - 2.0 * b)
        front = trimesh.creation.box(extents=[inner_w, t, b])
        front.apply_translation([0.0, 0.0, length / 2.0 - b / 2.0])
        back = trimesh.creation.box(extents=[inner_w, t, b])
        back.apply_translation([0.0, 0.0, -length / 2.0 + b / 2.0])
        return trimesh.util.concatenate([left, right, front, back])

    if kind == "l_beam":
        # Concave 90-degree L-beam in XZ plane (leg1 along +X, leg2 along +Z)
        leg1, leg2, t = p
        b = 20.0
        bar1 = trimesh.creation.box(extents=[leg1, t, b])
        bar1.apply_translation([(leg1 - b) / 2.0, 0.0, 0.0])
        leg2_rem = max(4.0, leg2 - b)
        bar2 = trimesh.creation.box(extents=[b, t, leg2_rem])
        bar2.apply_translation([0.0, 0.0, b / 2.0 + leg2_rem / 2.0])
        return trimesh.util.concatenate([bar1, bar2])

    if kind == "bent_beam":
        # Angled Technic beam (leg1 along -X, leg2 rotated by angle_deg around Y)
        leg1, leg2, t, angle_deg = p
        b = 20.0
        bar1 = trimesh.creation.box(extents=[leg1, t, b])
        bar1.apply_translation([-leg1 / 2.0 + b / 2.0, 0.0, 0.0])
        bar2 = trimesh.creation.box(extents=[leg2, t, b])
        bar2.apply_translation([leg2 / 2.0 - b / 2.0, 0.0, 0.0])
        rot = trimesh.transformations.rotation_matrix(np.deg2rad(angle_deg), [0.0, 1.0, 0.0])
        bar2.apply_transform(rot)
        return trimesh.util.concatenate([bar1, bar2])

    if kind == "t_beam":
        top_w, total_z, t = p
        b = 20.0
        top = trimesh.creation.box(extents=[top_w, t, b])
        stem_z = max(4.0, total_z - b)
        stem = trimesh.creation.box(extents=[b, t, stem_z])
        stem.apply_translation([0.0, 0.0, b / 2.0 + stem_z / 2.0])
        return trimesh.util.concatenate([top, stem])

    if kind == "h_beam":
        w, length, t = p
        b = 20.0
        left = trimesh.creation.box(extents=[b, t, length])
        left.apply_translation([-w / 2.0 + b / 2.0, 0.0, 0.0])
        right = trimesh.creation.box(extents=[b, t, length])
        right.apply_translation([w / 2.0 - b / 2.0, 0.0, 0.0])
        cross = trimesh.creation.box(extents=[max(4.0, w - 2.0 * b), t, b])
        return trimesh.util.concatenate([left, right, cross])

    return trimesh.creation.box(extents=[20.0, 20.0, 20.0])


def synthesize_part_mesh_ldu(part_ref: str) -> tuple[trimesh.Trimesh, float]:
    """Returns a copy of the synthesized LDU mesh and real LEGO gram weight for a part."""
    entry = lookup_part_catalog(part_ref)
    if entry is not None:
        return _build_catalog_mesh_ldu(entry).copy(), entry.grams
    # Generic 1x1 Technic cube fallback for unrecognized decorative parts
    return trimesh.creation.box(extents=[20.0, 20.0, 20.0]), DEFAULT_PART_GRAMS


# ---------------------------------------------------------------------------
# Local LDraw Parts Library Discovery & Recursive .dat Triangulation (Mode 1)
# ---------------------------------------------------------------------------

def find_ldraw_dir(ldraw_dir: Path | str | None = None) -> Path | None:
    """Locates an LDraw parts library directory if available."""
    if ldraw_dir is not None:
        p = Path(ldraw_dir).expanduser().resolve()
        return p if p.is_dir() else None

    env_val = os.environ.get("LDRAW_DIR")
    candidates: list[Path] = []
    if env_val:
        candidates.append(Path(env_val).expanduser())
    candidates.append(Path.home() / "ldraw")
    candidates.append(Path("/usr/share/ldraw"))

    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()
    return None


class _LDrawLibraryResolver:
    """Resolves and caches triangulated LDraw ``.dat`` files from a local library."""

    def __init__(self, ldraw_dir: Path) -> None:
        self.ldraw_dir = ldraw_dir
        self._search_roots = [
            d
            for d in (
                ldraw_dir / "parts",
                ldraw_dir / "p",
                ldraw_dir / "unofficial" / "parts",
                ldraw_dir / "unofficial" / "p",
                ldraw_dir,
            )
            if d.is_dir()
        ]
        self._path_cache: dict[str, Path | None] = {}
        self._mesh_cache: dict[Path, tuple[np.ndarray, np.ndarray] | None] = {}
        self._case_index: dict[str, Path] | None = None

    def _ensure_case_index(self) -> dict[str, Path]:
        if self._case_index is not None:
            return self._case_index
        index: dict[str, Path] = {}
        for root in self._search_roots:
            for fp in root.rglob("*.dat"):
                rel = fp.relative_to(root).as_posix().lower()
                index.setdefault(rel, fp)
        self._case_index = index
        return index

    def resolve_path(self, ref_name: str) -> Path | None:
        norm = _normalize_ref_key(ref_name)
        if norm in self._path_cache:
            return self._path_cache[norm]

        # Fast direct path lookup first
        for root in self._search_roots:
            direct = root / norm
            if direct.is_file():
                self._path_cache[norm] = direct
                return direct

        # Case-insensitive index fallback (handles Windows-style casing on Linux)
        idx = self._ensure_case_index()
        found = idx.get(norm)
        if found is None and not norm.endswith(".dat"):
            found = idx.get(f"{norm}.dat")
        self._path_cache[norm] = found
        return found

    def load_dat_geometry_ldu(
        self,
        ref_name: str,
        _depth: int = 0,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Recursively triangulates a ``.dat`` file into ``(vertices_ldu, faces)``."""
        if _depth > 64:
            return None
        fp = self.resolve_path(ref_name)
        if fp is None:
            return None
        if fp in self._mesh_cache:
            return self._mesh_cache[fp]

        text = fp.read_text(encoding="utf-8-sig", errors="replace")
        _, models = _parse_ldraw_text(text, default_name=fp.name)
        if not models:
            self._mesh_cache[fp] = None
            return None
        model = next(iter(models.values()))

        all_verts: list[np.ndarray] = []
        all_faces: list[np.ndarray] = []
        vert_offset = 0

        # Direct triangles (type 3)
        for tri_verts, invert in model.triangles:
            all_verts.append(tri_verts)
            face = np.array([[0, 2, 1]] if invert else [[0, 1, 2]], dtype=np.int64) + vert_offset
            all_faces.append(face)
            vert_offset += 3

        # Direct quads (type 4 -> two triangles)
        for quad_verts, invert in model.quads:
            all_verts.append(quad_verts)
            if invert:
                faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64) + vert_offset
            else:
                faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64) + vert_offset
            all_faces.append(faces)
            vert_offset += 4

        # Recursive type-1 subfile references (primitives / s\ subparts)
        for ref in model.refs:
            sub = self.load_dat_geometry_ldu(ref.target, _depth=_depth + 1)
            if sub is None:
                continue
            sub_v, sub_f = sub
            if len(sub_v) == 0 or len(sub_f) == 0:
                continue
            tv = (ref.matrix[:3, :3] @ sub_v.T).T + ref.matrix[:3, 3]
            det = float(np.linalg.det(ref.matrix[:3, :3]))
            flip = (det < 0.0) ^ ref.invert
            tf = sub_f[:, [0, 2, 1]] if flip else sub_f.copy()
            all_verts.append(tv)
            all_faces.append(tf + vert_offset)
            vert_offset += len(tv)

        if not all_verts or not all_faces:
            self._mesh_cache[fp] = None
            return None

        result = (np.vstack(all_verts), np.vstack(all_faces))
        self._mesh_cache[fp] = result
        return result


# ---------------------------------------------------------------------------
# Pure-Python LDraw (.ldr / .mpd) & BrickLink Studio (.io) Parser
# ---------------------------------------------------------------------------

def _parse_ldraw_text(text: str, default_name: str) -> tuple[str, dict[str, LDrawModel]]:
    """Parses LDraw/MPD text into an ordered mapping of ``{normalized_key: LDrawModel}``."""
    models: dict[str, LDrawModel] = {}
    root_key: str | None = None
    current: LDrawModel | None = None
    invert_next = False

    def _ensure_current() -> LDrawModel:
        nonlocal current, root_key
        if current is None:
            k = _normalize_ref_key(default_name)
            current = LDrawModel(name=default_name)
            models[k] = current
            if root_key is None:
                root_key = k
        return current

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        tokens = line.split(None, 1)
        code = tokens[0]

        if code == "0":
            rest = tokens[1].strip() if len(tokens) > 1 else ""
            upper = rest.upper()
            if upper.startswith("FILE "):
                sub_name = rest[5:].strip()
                if not sub_name:
                    sub_name = default_name
                k = _normalize_ref_key(sub_name)
                if k not in models:
                    models[k] = LDrawModel(name=sub_name)
                current = models[k]
                if root_key is None:
                    root_key = k
                invert_next = False
            elif upper == "NOFILE":
                current = None
                invert_next = False
            elif upper.startswith("BFC ") and "INVERTNEXT" in upper.split():
                invert_next = True
            continue

        if code == "1":
            parts = line.split(None, 14)
            if len(parts) < 15:
                invert_next = False
                continue
            try:
                x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                a, b, c = float(parts[5]), float(parts[6]), float(parts[7])
                d, e, f = float(parts[8]), float(parts[9]), float(parts[10])
                g, h, i = float(parts[11]), float(parts[12]), float(parts[13])
            except ValueError:
                invert_next = False
                continue
            mat = np.array(
                [
                    [a, b, c, x],
                    [d, e, f, y],
                    [g, h, i, z],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            target = parts[14].strip()
            mdl = _ensure_current()
            mdl.refs.append(LDrawPartRef(color=parts[1], matrix=mat, target=target, invert=invert_next))
            invert_next = False
            continue

        if code == "3":
            parts = line.split()
            if len(parts) >= 11:
                try:
                    verts = np.array(
                        [
                            [float(parts[2]), float(parts[3]), float(parts[4])],
                            [float(parts[5]), float(parts[6]), float(parts[7])],
                            [float(parts[8]), float(parts[9]), float(parts[10])],
                        ],
                        dtype=np.float64,
                    )
                    mdl = _ensure_current()
                    mdl.triangles.append((verts, invert_next))
                except ValueError:
                    pass
            invert_next = False
            continue

        if code == "4":
            parts = line.split()
            if len(parts) >= 14:
                try:
                    verts = np.array(
                        [
                            [float(parts[2]), float(parts[3]), float(parts[4])],
                            [float(parts[5]), float(parts[6]), float(parts[7])],
                            [float(parts[8]), float(parts[9]), float(parts[10])],
                            [float(parts[11]), float(parts[12]), float(parts[13])],
                        ],
                        dtype=np.float64,
                    )
                    mdl = _ensure_current()
                    mdl.quads.append((verts, invert_next))
                except ValueError:
                    pass
            invert_next = False
            continue

        # Ignore type 2 (lines), type 5 (optional lines), etc.
        invert_next = False

    if root_key is None:
        root_key = _normalize_ref_key(default_name)
        models[root_key] = LDrawModel(name=default_name)
    return root_key, models


def _select_studio_zip_entry(ldr_entries: list[str]) -> str:
    """Chooses the primary LDraw/MPD entry inside a BrickLink Studio ``.io`` archive."""
    by_lower = {Path(n).name.lower(): n for n in ldr_entries}
    for preferred in ("model.ldr", "model2.ldr"):
        if preferred in by_lower:
            return by_lower[preferred]
    mpds = sorted(n for n in ldr_entries if n.lower().endswith(".mpd"))
    if mpds:
        return mpds[0]
    return sorted(ldr_entries)[0]


def parse_ldraw_document(path: Path | str) -> tuple[str, dict[str, LDrawModel]]:
    """Loads a BrickLink Studio (``.io``) or LDraw (``.mpd``/``.ldr``) file into parsed models."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"LDraw/Studio file not found: {p}")

    if p.suffix.lower() == ".io":
        with zipfile.ZipFile(p, "r") as zf:
            ldr_entries = [
                n
                for n in zf.namelist()
                if not n.startswith("__MACOSX/")
                and not Path(n).name.startswith(".")
                and n.lower().endswith((".ldr", ".mpd"))
            ]
            if not ldr_entries:
                raise ValueError(f"No .ldr/.mpd model found inside Studio file {p.name}")

            primary = _select_studio_zip_entry(ldr_entries)
            primary_text = zf.read(primary).decode("utf-8-sig", errors="replace")
            root_key, models = _parse_ldraw_text(primary_text, default_name=p.stem)

            # Register any auxiliary .ldr/.mpd submodels packed alongside the primary file
            skip_names = {primary, "model.ldr", "model2.ldr"}
            for entry in ldr_entries:
                if entry in skip_names or Path(entry).name.lower() in {"model.ldr", "model2.ldr"}:
                    continue
                aux_text = zf.read(entry).decode("utf-8-sig", errors="replace")
                _, aux_models = _parse_ldraw_text(aux_text, default_name=Path(entry).name)
                for k, m in aux_models.items():
                    models.setdefault(k, m)
            return root_key, models

    text = p.read_text(encoding="utf-8-sig", errors="replace")
    return _parse_ldraw_text(text, default_name=p.stem)


# ---------------------------------------------------------------------------
# Recursive World-Transform Assembly & Submodel Mesh Extraction
# ---------------------------------------------------------------------------

def _transform_mesh_to_mujoco(mesh_ldu: trimesh.Trimesh, world_ldu_4x4: np.ndarray) -> trimesh.Trimesh:
    """Transforms an LDU-space mesh by ``world_ldu_4x4`` and converts to MuJoCo meters (+Z up)."""
    total = LDRAW_TO_MUJOCO_4X4 @ world_ldu_4x4
    verts = np.asarray(mesh_ldu.vertices, dtype=np.float64)
    faces = np.asarray(mesh_ldu.faces, dtype=np.int64)
    tv = (total[:3, :3] @ verts.T).T + total[:3, 3]
    det = float(np.linalg.det(total[:3, :3]))
    tf = faces[:, [0, 2, 1]] if det < 0.0 else faces.copy()
    return trimesh.Trimesh(vertices=tv, faces=tf, process=False)


def _append_direct_primitives(
    model: LDrawModel,
    world_ldu_4x4: np.ndarray,
    meshes_out: list[trimesh.Trimesh],
) -> None:
    """Appends any direct type-3 triangles and type-4 quads in ``model`` as a MuJoCo-space mesh."""
    if not model.triangles and not model.quads:
        return
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    offset = 0
    for tri, inv in model.triangles:
        verts_list.append(tri)
        faces_list.append((np.array([[0, 2, 1]] if inv else [[0, 1, 2]], dtype=np.int64)) + offset)
        offset += 3
    for quad, inv in model.quads:
        verts_list.append(quad)
        f = np.array([[0, 2, 1], [0, 3, 2]] if inv else [[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        faces_list.append(f + offset)
        offset += 4
    tm_ldu = trimesh.Trimesh(vertices=np.vstack(verts_list), faces=np.vstack(faces_list), process=False)
    meshes_out.append(_transform_mesh_to_mujoco(tm_ldu, world_ldu_4x4))


def _resolve_local_submodel_key(target: str, models: dict[str, LDrawModel]) -> str | None:
    norm = _normalize_ref_key(target)
    if norm in models:
        return norm
    base = norm.rsplit("/", 1)[-1]
    if base in models:
        return base
    return None


def _clean_submodel_label(raw_name: str, fallback_stem: str, is_single_model: bool) -> str:
    """Produces a clean, human-readable submodel name (stripping .ldr/.mpd suffix)."""
    name = raw_name.strip().replace("\\", "/").rsplit("/", 1)[-1]
    lower = name.lower()
    if is_single_model and lower in {"model.ldr", "model2.ldr", "main.ldr", ""}:
        return fallback_stem
    for ext in (".ldr", ".mpd"):
        if lower.endswith(ext):
            name = name[: -len(ext)]
            break
    return name or fallback_stem


def ldraw_to_submodel_meshes(
    path: Path | str,
    ldraw_dir: Path | str | None = None,
) -> dict[str, tuple[trimesh.Trimesh, float, int]]:
    """Converts a BrickLink Studio ``.io`` or LDraw ``.mpd``/``.ldr`` file into 3D submodel meshes.

    Resolves nested submodel references with full 4x4 affine transforms into MuJoCo
    world coordinates (meters, +Z up). Uses a local LDraw parts library when available,
    falling back automatically to the built-in LEGO Technic & SPIKE Prime catalog.

    Returns:
        Mapping ``{submodel_name: (mesh_in_meters, est_mass_kg, part_count)}``.
    """
    src = Path(path).resolve()
    root_key, models = parse_ldraw_document(src)
    lib_dir = find_ldraw_dir(ldraw_dir)
    resolver = _LDrawLibraryResolver(lib_dir) if lib_dir is not None else None

    # Cache sibling .ldr files on disk if referenced from a standalone .ldr file
    sibling_dir = src.parent if src.suffix.lower() != ".io" else None

    def _maybe_load_sibling(target: str) -> str | None:
        if sibling_dir is None:
            return None
        norm = _normalize_ref_key(target)
        if not norm.endswith((".ldr", ".mpd")):
            return None
        cand = sibling_dir / norm
        if not cand.is_file():
            # Case-insensitive match in sibling directory
            for fp in sibling_dir.iterdir():
                if fp.is_file() and fp.name.lower() == Path(norm).name.lower():
                    cand = fp
                    break
        if cand.is_file():
            _, loaded = _parse_ldraw_text(cand.read_text(encoding="utf-8-sig", errors="replace"), cand.name)
            for k, m in loaded.items():
                models.setdefault(k, m)
            return _resolve_local_submodel_key(target, models)
        return None

    def _collect_recursive(
        model_key: str,
        world_ldu: np.ndarray,
        meshes_out: list[trimesh.Trimesh],
        depth: int = 0,
        visited_stack: frozenset[str] = frozenset(),
    ) -> tuple[float, int]:
        """Recursively collects meshes, total grams, and leaf part count for ``model_key``."""
        if depth > 64 or model_key in visited_stack:
            return 0.0, 0
        mdl = models[model_key]
        stack = visited_stack | {model_key}
        total_grams = 0.0
        part_count = 0

        _append_direct_primitives(mdl, world_ldu, meshes_out)

        for ref in mdl.refs:
            child_world = world_ldu @ ref.matrix
            sub_key = _resolve_local_submodel_key(ref.target, models)
            if sub_key is None:
                sub_key = _maybe_load_sibling(ref.target)

            if sub_key is not None:
                g, cnt = _collect_recursive(sub_key, child_world, meshes_out, depth + 1, stack)
                total_grams += g
                part_count += cnt
                continue

            # Leaf LEGO part (.dat): Mode 1 (local LDraw library) -> Mode 2 (built-in catalog)
            part_mesh_ldu: trimesh.Trimesh | None = None
            catalog_entry = lookup_part_catalog(ref.target)
            grams = catalog_entry.grams if catalog_entry is not None else DEFAULT_PART_GRAMS

            if resolver is not None:
                geom = resolver.load_dat_geometry_ldu(ref.target)
                if geom is not None:
                    v_ldu, f_ldu = geom
                    part_mesh_ldu = trimesh.Trimesh(vertices=v_ldu, faces=f_ldu, process=False)

            if part_mesh_ldu is None:
                part_mesh_ldu, grams = synthesize_part_mesh_ldu(ref.target)

            if ref.invert:
                part_mesh_ldu = trimesh.Trimesh(
                    vertices=part_mesh_ldu.vertices,
                    faces=part_mesh_ldu.faces[:, [0, 2, 1]],
                    process=False,
                )

            meshes_out.append(_transform_mesh_to_mujoco(part_mesh_ldu, child_world))
            total_grams += grams
            part_count += 1

        return total_grams, part_count

    def _finalize_submodel(
        meshes: list[trimesh.Trimesh],
        total_grams: float,
        part_count: int,
    ) -> tuple[trimesh.Trimesh, float, int] | None:
        if not meshes:
            return None
        combined = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
        combined = trimesh.Trimesh(
            vertices=np.asarray(combined.vertices, dtype=np.float64),
            faces=np.asarray(combined.faces, dtype=np.int64),
            process=True,
        )
        if len(combined.vertices) == 0 or len(combined.faces) == 0:
            return None
        mass_kg = total_grams / 1000.0
        return (combined, mass_kg, part_count)

    # Determine submodel decomposition structure:
    # - Single model -> emit whole assembly under one key
    # - Multi-submodel MPD where root references child submodels -> emit each direct child
    #   submodel (with its nested submodels resolved in root's world coordinates), plus any
    #   direct leaf parts on root, plus any unreferenced sibling submodels.
    identity = np.eye(4, dtype=np.float64)
    results: dict[str, tuple[trimesh.Trimesh, float, int]] = {}

    root_model = models[root_key]
    root_child_refs: list[tuple[str, LDrawPartRef]] = []
    root_leaf_refs: list[LDrawPartRef] = []
    for ref in root_model.refs:
        sub_key = _resolve_local_submodel_key(ref.target, models)
        if sub_key is None:
            sub_key = _maybe_load_sibling(ref.target)
        if sub_key is not None and sub_key != root_key:
            root_child_refs.append((sub_key, ref))
        else:
            root_leaf_refs.append(ref)

    is_single = len(models) == 1 and not root_child_refs
    consumed_keys: set[str] = {root_key}

    def _mark_transitive(start_key: str) -> None:
        stack = [start_key]
        while stack:
            k = stack.pop()
            if k in consumed_keys:
                continue
            consumed_keys.add(k)
            for r in models[k].refs:
                sk = _resolve_local_submodel_key(r.target, models)
                if sk is not None and sk not in consumed_keys:
                    stack.append(sk)

    def _store_result(raw_label: str, item: tuple[trimesh.Trimesh, float, int] | None) -> None:
        if item is None:
            return
        label = _clean_submodel_label(raw_label, src.stem, is_single_model=is_single)
        if label in results:
            idx = 2
            while f"{label}_{idx}" in results:
                idx += 1
            label = f"{label}_{idx}"
        results[label] = item

    # 1. Root direct leaf geometry (either the entire single model, or loose parts on an MPD root)
    if root_leaf_refs or root_model.triangles or root_model.quads:
        root_only = LDrawModel(
            name=root_model.name,
            refs=root_leaf_refs,
            triangles=root_model.triangles,
            quads=root_model.quads,
        )
        saved_root = models[root_key]
        models[root_key] = root_only
        try:
            r_meshes: list[trimesh.Trimesh] = []
            r_grams, r_cnt = _collect_recursive(root_key, identity, r_meshes)
        finally:
            models[root_key] = saved_root
        _store_result(root_model.name, _finalize_submodel(r_meshes, r_grams, r_cnt))

    # 2. Direct child submodels referenced by root (grouped by child key in first-seen order)
    if root_child_refs:
        grouped_refs: dict[str, list[LDrawPartRef]] = {}
        for sub_key, ref in root_child_refs:
            grouped_refs.setdefault(sub_key, []).append(ref)

        for sub_key, ref_list in grouped_refs.items():
            c_meshes: list[trimesh.Trimesh] = []
            c_grams = 0.0
            c_cnt = 0
            for ref in ref_list:
                g, cnt = _collect_recursive(sub_key, ref.matrix, c_meshes)
                c_grams += g
                c_cnt += cnt
            _mark_transitive(sub_key)
            _store_result(models[sub_key].name, _finalize_submodel(c_meshes, c_grams, c_cnt))

    # 3. Any remaining unreferenced top-level sibling submodels in the MPD
    remaining = [k for k in models if k not in consumed_keys]
    if remaining:
        referenced_among_remaining: set[str] = set()
        for k in remaining:
            for r in models[k].refs:
                sk = _resolve_local_submodel_key(r.target, models)
                if sk is not None and sk != k:
                    referenced_among_remaining.add(sk)
        for k in remaining:
            if k in referenced_among_remaining:
                continue
            s_meshes: list[trimesh.Trimesh] = []
            s_grams, s_cnt = _collect_recursive(k, identity, s_meshes)
            _mark_transitive(k)
            _store_result(models[k].name, _finalize_submodel(s_meshes, s_grams, s_cnt))

    return results


# ---------------------------------------------------------------------------
# Studio / LDraw -> CoACD -> MuJoCo Swappable Attachment Importer
# ---------------------------------------------------------------------------

def _sanitize_identifier(text: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", text).strip("_")
    return cleaned or fallback


def _resolve_port_for_submodel(
    sub_name: str,
    port_map: dict[str, str | None] | None,
    used_ports: set[str],
    total_submodels: int,
) -> str | None:
    if port_map is not None:
        # 1. Exact key match
        if sub_name in port_map:
            val = port_map[sub_name]
            return val.upper() if isinstance(val, str) else None
        # 2. Case-insensitive / stem-insensitive match
        sub_norm = _part_stem(sub_name)
        for k, val in port_map.items():
            if k.lower() == sub_name.lower() or _part_stem(k) == sub_norm:
                return val.upper() if isinstance(val, str) else None
        return None

    # Smart automatic assignment when no port_map is given
    if total_submodels == 1:
        return "C"

    lower = sub_name.lower()
    rigid_hints = ("bumper", "plow", "frame", "base", "chassis", "mount", "static", "rigid")
    if any(h in lower for h in rigid_hints):
        return None
    if ("port_d" in lower or "right" in lower or "pusher" in lower) and "D" not in used_ports:
        return "D"
    if ("port_c" in lower or "left" in lower or "fork" in lower or "lifter" in lower) and "C" not in used_ports:
        return "C"
    for candidate in ("C", "D"):
        if candidate not in used_ports:
            return candidate
    return None


def import_studio_attachment(
    io_or_mpd_path: Path | str,
    name: str,
    port_map: dict[str, str | None] | None = None,
    out_root: Path = ATTACHMENTS_DIR,
    ldraw_dir: Path | str | None = None,
) -> Path:
    """Imports a BrickLink Studio (``.io``) or LDraw (``.mpd``/``.ldr``) file as a CoACD attachment.

    Each resolved submodel (or the entire assembly if single-model) is decomposed via
    ``decompose_mesh_coacd`` into convex collision hulls and written into a ready-to-run
    ``attachment.yaml`` loadable by ``build_scene(attachment=yaml_path)``.

    Args:
        io_or_mpd_path: Path to ``.io``, ``.mpd``, or ``.ldr`` file.
        name: Attachment identifier (folder name under ``out_root`` and MJCF prefix).
        port_map: Optional mapping ``{submodel_name: "C" | "D" | None}``. ``None`` mounts
            the submodel rigidly onto the robot chassis; ``"C"`` or ``"D"`` binds it to
            the corresponding SPIKE Prime attachment motor hinge.
        out_root: Output directory root for attachments (defaults to ``ATTACHMENTS_DIR``).
        ldraw_dir: Optional path to a local LDraw parts library directory.

    Returns:
        Path to the generated ``attachment.yaml`` manifest.
    """
    src = Path(io_or_mpd_path).resolve()
    submodels = ldraw_to_submodel_meshes(src, ldraw_dir=ldraw_dir)
    if not submodels:
        raise ValueError(f"No 3D submodel geometry could be extracted from {src.name}")

    safe_att_name = _sanitize_identifier(name, fallback=src.stem)
    att_dir = Path(out_root) / name
    meshes_dir = att_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    parts_spec: list[dict[str, Any]] = []
    used_ports: set[str] = set()
    total_parts_count = 0
    total_hulls = 0

    for idx, (sub_name, (mesh, est_mass_kg, part_count)) in enumerate(submodels.items()):
        port = _resolve_port_for_submodel(sub_name, port_map, used_ports, len(submodels))
        if port in ("C", "D"):
            used_ports.add(port)

        prefix = _sanitize_identifier(sub_name, fallback=f"sub_{idx}")
        vis_path, hull_paths = decompose_mesh_coacd(
            mesh=mesh,
            out_dir=meshes_dir,
            prefix=prefix,
            threshold=0.04,
            max_convex_hull=20,
        )
        total_parts_count += part_count
        total_hulls += len(hull_paths)

        if port == "C":
            mount_pos = [0.094, 0.0, 0.052]
            joint_range: list[float] | None = [-110.0, 110.0]
        elif port == "D":
            mount_pos = [0.094, -0.052, 0.058]
            joint_range = [-110.0, 110.0]
        else:
            mount_pos = [0.092, 0.0, 0.036]
            joint_range = None

        rgba = list(_DEFAULT_PORT_RGBA.get(port, _DEFAULT_PORT_RGBA[None]))
        mass_kg = round(max(0.005, float(est_mass_kg)), 5)

        parts_spec.append(
            {
                "name": prefix,
                "port": port,
                "mount_pos_m": mount_pos,
                "joint_axis": [0.0, 1.0, 0.0],
                "joint_range_deg": joint_range,
                "mass_kg": mass_kg,
                "visual_mesh": str(vis_path.relative_to(att_dir)),
                "collision_meshes": [str(hp.relative_to(att_dir)) for hp in hull_paths],
                "rgba": rgba,
                "friction": [0.65, 0.005, 0.0005],
            }
        )

    spec_dict: dict[str, Any] = {
        "name": safe_att_name,
        "description": (
            f"Imported from {src.name} "
            f"(submodels={len(parts_spec)}, lego_parts={total_parts_count}, hulls={total_hulls})"
        ),
        "parts": parts_spec,
    }
    yaml_path = att_dir / "attachment.yaml"
    yaml_path.write_text(yaml.safe_dump(spec_dict, sort_keys=False), encoding="utf-8")
    return yaml_path
