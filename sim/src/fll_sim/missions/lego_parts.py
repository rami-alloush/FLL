"""Brick-accurate multi-part LDraw LEGO visual assemblies for all 15 BIOGLOW (2026-27) missions.

Faithfully matches the official LEGO isometric builds in `Prepack.pdf` (Pages 1–13) via
`lego_parts_m01_m07.py` and `lego_parts_m08_m15.py`. Uses `_export_colored_assembly` from
`fll_sim.cad.visuals` and the official `~/ldraw` library to triangulate, color-split
(using `LDConfig.ldr`), and cache crisp per-color `.obj` meshes under
`assets/ldraw_cache/missions/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from fll_sim.cad.visuals import (
    LDRAW_CACHE_DIR,
    ColoredMeshPart,
    _export_colored_assembly,
)
from fll_sim.missions.lego_parts_m01_m07 import get_m01_m07_catalog
from fll_sim.missions.lego_parts_m08_m15 import get_m08_m15_catalog

MISSIONS_LDRAW_CACHE_DIR = LDRAW_CACHE_DIR / "missions"

# Type alias matching `_export_colored_assembly` placement tuples:
# (dat_name, ldraw_color_code, pos_m_xyz, euler_rad_xyz, scale)
Placement = tuple[str, int, tuple[float, float, float], tuple[float, float, float], float]


def _build_mission_assembly_catalog() -> dict[str, list[Placement]]:
    """Merges the official Prepack-accurate LDraw assemblies for M01–M07 and M08–M15."""
    catalog: dict[str, list[Placement]] = {}
    catalog.update(get_m01_m07_catalog())
    catalog.update(get_m08_m15_catalog())
    return catalog


# Mapping from mission ID to assembly keys needed by that mission
MISSION_ASSEMBLY_KEYS: dict[str, tuple[str, ...]] = {
    "M01": ("m01_west_anchor", "m01_east_turntable", "m01_drone", "m01_lidar_base", "m01_lidar_map"),
    "M02": ("m02_base", "m02_trigger", "m02_seed"),
    "M03": ("m03_base", "m03_rock", "m03_flag_beam"),
    "M04": ("m04_leaf", "m04_katydid"),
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

_MISSION_CATALOG_CACHE: dict[str, list[Placement]] | None = None


def get_mission_assembly_catalog() -> dict[str, list[Placement]]:
    """Returns the full BIOGLOW LDraw assembly placement catalog."""
    global _MISSION_CATALOG_CACHE
    if _MISSION_CATALOG_CACHE is None:
        _MISSION_CATALOG_CACHE = _build_mission_assembly_catalog()
    return _MISSION_CATALOG_CACHE


def ensure_bioglow_mission_assemblies(
    missions: Iterable[str] | None = None,
    cache_dir: Path = MISSIONS_LDRAW_CACHE_DIR,
    ldraw_dir: Path | None = None,
) -> dict[str, list[ColoredMeshPart]]:
    """Builds/loads cached per-color `.obj` LEGO visual assemblies for the requested BIOGLOW missions.

    All generated `.obj` files and manifests are cached under `assets/ldraw_cache/missions/`.
    Returns `{assembly_key: [ColoredMeshPart, ...]}`. Gracefully returns empty lists if `~/ldraw`
    is unavailable.
    """
    catalog = get_mission_assembly_catalog()
    if missions is None:
        keys: list[str] = list(catalog.keys())
    else:
        seen: set[str] = set()
        keys = []
        for mid in missions:
            for k in MISSION_ASSEMBLY_KEYS.get(mid.upper(), ()):
                if k not in seen:
                    seen.add(k)
                    keys.append(k)

    out: dict[str, list[ColoredMeshPart]] = {}
    for key in keys:
        placements = catalog.get(key)
        if not placements:
            continue
        out[key] = _export_colored_assembly(
            cache_key=f"bio_{key}",
            placements=placements,
            cache_dir=cache_dir,
            ldraw_dir=ldraw_dir,
        )
    return out
