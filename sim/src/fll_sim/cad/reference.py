"""Loader for the part-by-part reconstructed LDraw reference meshes.

``tools/build_reference_models.py`` bakes the official SPIKE Prime 45681 Advanced
Driving Base and all 15 BIOGLOW mission models into per-body/per-color MuJoCo ``.msh``
files under ``assets/ldraw_cache/builds/`` plus an ``index.json`` manifest. This module
exposes them as ``ColoredMeshPart`` lists so the existing colored-mesh XML helpers can
consume them exactly like the legacy OBJ exports.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from fll_sim.assets import ASSETS_DIR
from fll_sim.cad.visuals import ColoredMeshPart

BUILDS_DIR = ASSETS_DIR / "ldraw_cache" / "builds"

# Assembly keys produced by tools/build_reference_models.py for the robot.
ADB_REFERENCE_KEYS: tuple[str, ...] = (
    "adb_chassis",
    "adb_frame_c",
    "adb_frame_d",
    "adb_gear_c",
    "adb_gear_d",
    "adb_wheel",
)


@lru_cache(maxsize=1)
def _manifest() -> dict:
    path = BUILDS_DIR / "index.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def reference_available() -> bool:
    """True when the baked .msh reference assets have been generated."""
    return bool(_manifest().get("assemblies"))


@lru_cache(maxsize=1)
def reference_assemblies() -> dict[str, list[ColoredMeshPart]]:
    """Returns ``{assembly_key: [ColoredMeshPart, ...]}`` for every baked assembly."""
    manifest = _manifest()
    out: dict[str, list[ColoredMeshPart]] = {}
    for key, parts in manifest.get("assemblies", {}).items():
        out[key] = [
            ColoredMeshPart(
                mesh_name=p["mesh"],
                obj_path=BUILDS_DIR / p["file"],
                color_code=int(p["color"]),
                rgba=tuple(float(c) for c in p["rgba"]),
            )
            for p in parts
        ]
    return out
