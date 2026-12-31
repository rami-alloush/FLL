#!/usr/bin/env python3
"""Offline converter: community LDraw MPD/DAT reconstructions -> MuJoCo .msh assets.

Reconstructs the FLL Sim robot (SPIKE Prime 45681 Advanced Driving Base) and all 15
BIOGLOW mission models part-by-part from pinned community LDraw sources, bakes each part into the
simulator body-local frame described in ``missions/bioglow.py`` / ``engine/scene.py``,
and writes little-endian MuJoCo ``.msh`` files plus ``index.json`` and ``ATTRIBUTION.md``
under ``assets/ldraw_cache/builds/``.

Sources (downloaded only at regeneration time, never at runtime):
  * https://github.com/mrubens/fll-practice  @ 1bd23a5  (mission + ADB model reconstructions, CC BY)
  * https://github.com/martijas/fll-sim      @ e8504e0  (advanced-driving-base.ldr robot, original mission authors)

Usage:
    .venv/bin/python tools/build_reference_models.py [--src-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BUILD_DIR = REPO / "assets" / "ldraw_cache" / "builds"

FLL_PRACTICE_REV = "1bd23a5ccf3ae62c38030c755d6456e2d918bdcb"
FLL_SIM_REV = "e8504e052d3757e4892622f60bdd63a3eeb6590b"
FLL_PRACTICE_BASE = (
    "https://raw.githubusercontent.com/mrubens/fll-practice/"
    f"{FLL_PRACTICE_REV}/models/"
)
ROBOT_URL = (
    "https://raw.githubusercontent.com/martijas/fll-sim/"
    f"{FLL_SIM_REV}/apps/desktop/resources/robots/advanced-driving-base.ldr"
)

MODEL_FILES = [
    "LDConfig.ldr",
    "advanced-driving-base.mpd",
    "lego/parts.mpd",
    "m01-stand.mpd",
    "m01.mpd",
    "m02.mpd",
    "m03.mpd",
    "m04.mpd",
    "m05.mpd",
    "m06-07.mpd",
    "m08-09.mpd",
    "m10a.mpd",
    "m10b.mpd",
    "m11.mpd",
    "m12-post.mpd",
    "m12.mpd",
    "m13.mpd",
    "m14.mpd",
    "m15.mpd",
    "keystone-parrot.mpd",
]

LDU_TO_MM = 0.4  # 1 LDU = 0.4 mm
INHERIT_COLORS = (16, 24)  # LDraw "main colour" / edge-colour inherit codes


# ---------------------------------------------------------------------------
# Source loading
# ---------------------------------------------------------------------------

def fetch_sources(src_dir: Path | None) -> dict[str, str]:
    """Returns {local_file_name: text} for every pinned source file."""
    if src_dir is not None:
        out = {}
        for name in MODEL_FILES:
            p = src_dir / "models" / name
            if p.exists():
                out[name] = p.read_text(encoding="utf-8", errors="replace")
            else:
                p2 = src_dir / name
                out[name] = p2.read_text(encoding="utf-8", errors="replace") if p2.exists() else ""
        rob = src_dir / "robot" / "advanced-driving-base.ldr"
        if not rob.exists():
            rob = src_dir / "advanced-driving-base.ldr"
        rtext = rob.read_text(encoding="utf-8", errors="replace")
        if "0 FILE" not in rtext:
            rtext = "0 FILE advanced-driving-base.ldr\n" + rtext
        out["robot/advanced-driving-base.ldr"] = rtext
        return out

    out = {}
    for name in MODEL_FILES:
        out[name] = _download(FLL_PRACTICE_BASE + name)
    rtext = _download(ROBOT_URL)
    if "0 FILE" not in rtext:
        rtext = "0 FILE advanced-driving-base.ldr\n" + rtext
    out["robot/advanced-driving-base.ldr"] = rtext
    return out


def _download(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# LDraw parsing (self-contained; tracks BFC winding, INVERTNEXT, per-item color)
# ---------------------------------------------------------------------------

@dataclass
class LDrawItem:
    kind: str  # "ref" | "tri" | "quad"
    color: int
    matrix: np.ndarray | None = None      # ref only, 4x4 LDU
    target: str = ""
    invert: bool = False
    verts: np.ndarray | None = None       # tri: 3x3, quad: 4x3 (LDU, section-local)


@dataclass
class LDrawSection:
    name: str
    bfc_cw: bool = False
    items: list[LDrawItem] = field(default_factory=list)


def split_mpd(text: str) -> list[tuple[str, str]]:
    """Splits an MPD/LDR text into (section_name, section_body) pairs."""
    parts = re.split(r"(?m)^(?=0 FILE )", text)
    out: list[tuple[str, str]] = []
    for chunk in parts:
        chunk = chunk.strip("\n")
        if not chunk.strip():
            continue
        m = re.match(r"0 FILE\s+(\S+)", chunk)
        if m:
            out.append((m.group(1), chunk))
        elif chunk.lstrip().startswith("1 ") or "\n1 " in chunk:
            out.append(("model.ldr", chunk))
    if not out:
        out.append(("model.ldr", text))
    return out


def parse_section(name: str, body: str) -> LDrawSection:
    sec = LDrawSection(name=name)
    invert_next = False
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        toks = line.split()
        t = toks[0]
        if t == "0":
            up = line.upper()
            if "BFC" in up:
                if "INVERTNEXT" in up:
                    invert_next = True
                if "CERTIFY" in up:
                    if re.search(r"\bCW\b", up) and "CCW" not in up:
                        sec.bfc_cw = True
                    elif "CCW" in up:
                        sec.bfc_cw = False
            continue
        if t == "1" and len(toks) >= 15:
            try:
                col = int(toks[1])
                vals = [float(x) for x in toks[2:14]]
            except ValueError:
                invert_next = False
                continue
            mat = np.array(
                [
                    [vals[3], vals[4], vals[5], vals[0]],
                    [vals[6], vals[7], vals[8], vals[1]],
                    [vals[9], vals[10], vals[11], vals[2]],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            target = " ".join(toks[14:]).strip()
            sec.items.append(LDrawItem("ref", col, matrix=mat, target=target, invert=invert_next))
            invert_next = False
        elif t == "3" and len(toks) >= 11:
            try:
                col = int(toks[1])
                verts = np.array([float(x) for x in toks[2:11]], dtype=np.float64).reshape(3, 3)
            except ValueError:
                invert_next = False
                continue
            sec.items.append(LDrawItem("tri", col, verts=verts, invert=invert_next))
            invert_next = False
        elif t == "4" and len(toks) >= 14:
            try:
                col = int(toks[1])
                verts = np.array([float(x) for x in toks[2:14]], dtype=np.float64).reshape(4, 3)
            except ValueError:
                invert_next = False
                continue
            sec.items.append(LDrawItem("quad", col, verts=verts, invert=invert_next))
            invert_next = False
        else:
            invert_next = False
    return sec


def norm_key(name: str) -> str:
    n = name.strip().lower().replace("\\", "/")
    while n.startswith("./"):
        n = n[2:]
    return n


class LDrawLibrary:
    """Resolves LDraw subfile references across all loaded MPD/DAT sections."""

    def __init__(self, sources: dict[str, str]) -> None:
        self.text_index: dict[str, str] = {}
        for fname, text in sources.items():
            for sname, sbody in split_mpd(text):
                key = norm_key(sname)
                if key not in self.text_index:
                    self.text_index[key] = sbody
        # Index aliases: "parts/s/x.dat" / "p/48/x.dat" also answer "s/x.dat" / "48/x.dat".
        for key in list(self.text_index):
            for pre in ("parts/", "p/"):
                if key.startswith(pre):
                    self.text_index.setdefault(key[len(pre):], self.text_index[key])
        self._parse_cache: dict[str, LDrawSection] = {}
        self.missing: set[str] = set()
        self.used_authors: set[str] = set()

    def resolve(self, target: str) -> str | None:
        t = norm_key(target)
        for cand in (t, "parts/" + t, "p/" + t):
            if cand in self.text_index:
                return cand
        for pre in ("parts/", "p/"):
            if t.startswith(pre) and t[len(pre):] in self.text_index:
                return t[len(pre):]
        return None

    def section(self, key: str) -> LDrawSection | None:
        if key in self._parse_cache:
            return self._parse_cache[key]
        body = self.text_index.get(key)
        if body is None:
            return None
        for m in re.finditer(r"(?m)^0\s+Author:\s*(.+?)\s*$", body):
            self.used_authors.add(m.group(1))
        sec = parse_section(key, body)
        self._parse_cache[key] = sec
        return sec


# Sections shared by every model as resolution fallback (parts.mpd first-wins is
# avoided by giving each mission MPD precedence — MPDs are self-contained).
SHARED_SOURCES = ("advanced-driving-base.mpd", "lego/parts.mpd", "LDConfig.ldr")


def scoped_library(sources: dict[str, str], primary: str) -> LDrawLibrary:
    """Library where ``primary``'s own sections win; shared part dictionary is fallback."""
    ordered = {primary: sources[primary]}
    for k in SHARED_SOURCES:
        if k in sources:
            ordered[k] = sources[k]
    return LDrawLibrary(ordered)


# ---------------------------------------------------------------------------
# Geometry accumulation
# ---------------------------------------------------------------------------

class ColorMesh:
    __slots__ = ("v", "f", "n")

    def __init__(self) -> None:
        self.v: list[np.ndarray] = []
        self.f: list[np.ndarray] = []
        self.n = 0

    def add(self, verts: np.ndarray, faces: np.ndarray) -> None:
        self.v.append(np.asarray(verts, dtype=np.float64))
        self.f.append(np.asarray(faces, dtype=np.int64) + self.n)
        self.n += len(verts)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.v:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
        return np.vstack(self.v), np.vstack(self.f)


def gather(
    lib: LDrawLibrary,
    key: str,
    mat: np.ndarray,
    parent_color: int,
    flip: bool,
    out: dict[int, ColorMesh],
    depth: int = 0,
) -> None:
    """Appends world-space (LDU) triangles of ``key`` placed by ``mat`` into ``out``."""
    if depth > 64:
        return
    sec = lib.section(key)
    if sec is None:
        lib.missing.add(key)
        return
    bfc_flip = sec.bfc_cw
    for item in sec.items:
        if item.kind == "ref":
            assert item.matrix is not None
            child_color = parent_color if item.color in INHERIT_COLORS else item.color
            det = float(np.linalg.det(item.matrix[:3, :3]))
            child_flip = flip ^ (det < 0.0) ^ item.invert
            tgt = lib.resolve(item.target)
            if tgt is None:
                lib.missing.add(item.target)
                continue
            gather(lib, tgt, mat @ item.matrix, child_color, child_flip, out, depth + 1)
            continue
        eff = parent_color if item.color in INHERIT_COLORS else item.color
        cm = out.setdefault(eff, ColorMesh())
        prim_flip = flip ^ item.invert ^ bfc_flip
        if item.kind == "tri":
            assert item.verts is not None and item.verts.shape == (3, 3)
            w = (mat[:3, :3] @ item.verts.T).T + mat[:3, 3]
            f = np.array([[0, 1, 2]], dtype=np.int64)
            if prim_flip:
                f = f[:, [0, 2, 1]]
            cm.add(w, f)
        else:  # quad
            assert item.verts is not None and item.verts.shape == (4, 3)
            w = (mat[:3, :3] @ item.verts.T).T + mat[:3, 3]
            f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
            if prim_flip:
                f = f[:, [0, 2, 1]]
            cm.add(w, f)


def root_refs(lib: LDrawLibrary, root_key: str) -> list[LDrawItem]:
    sec = lib.section(root_key)
    if sec is None:
        raise KeyError(f"missing root section {root_key}")
    return [it for it in sec.items if it.kind == "ref"]


def gather_instance(
    lib: LDrawLibrary,
    item: LDrawItem,
    out: dict[int, ColorMesh],
) -> None:
    """Gathers one root type-1 instance (its matrix places it in model space)."""
    assert item.matrix is not None
    child_color = 16 if item.color in INHERIT_COLORS else item.color
    tgt = lib.resolve(item.target)
    if tgt is None:
        lib.missing.add(item.target)
        return
    det = float(np.linalg.det(item.matrix[:3, :3]))
    gather(lib, tgt, item.matrix, child_color, (det < 0.0) ^ item.invert, out)


# ---------------------------------------------------------------------------
# Mesh finishing + .msh writing
# ---------------------------------------------------------------------------

def finish_mesh(verts_m: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Welds vertices, drops degenerate faces. verts in meters."""
    if len(verts_m) == 0:
        return verts_m, faces
    key = np.round(verts_m, 7)
    uniq, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    # keep first-occurrence order: order[k] = unique-row id of k-th kept vertex
    order = np.argsort(idx)
    rank = np.empty(len(idx), dtype=np.int64)
    rank[order] = np.arange(len(idx))
    v = verts_m[idx[order]]
    f = rank[inv][faces]
    # drop degenerate faces
    if len(f):
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        va, vb, vc = v[a], v[b], v[c]
        area2 = np.cross(vb - va, vc - va)
        keep = np.einsum("ij,ij->i", area2, area2) > 1e-18
        f = f[keep]
    return v, f


def write_msh(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    """Writes a minimal MuJoCo binary .msh (no normals/texcoords)."""
    nv, nf = len(verts), len(faces)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4i", nv, 0, 0, nf))
        fh.write(np.asarray(verts, dtype=np.float32).tobytes())
        fh.write(np.asarray(faces, dtype=np.int32).tobytes())


# ---------------------------------------------------------------------------
# Color table (LDConfig.ldr)
# ---------------------------------------------------------------------------

def parse_ldconfig(text: str) -> dict[int, tuple[tuple[int, int, int], float]]:
    """Returns {code: ((r,g,b) 0-255, alpha 0-1)}."""
    colors: dict[int, tuple[tuple[int, int, int], float]] = {}
    for m in re.finditer(r"!COLOUR\s+\S+\s+CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})(.*)", text):
        code = int(m.group(1))
        rgb = tuple(int(m.group(2)[i : i + 2], 16) for i in (0, 2, 4))
        rest = m.group(3)
        am = re.search(r"ALPHA\s+(\d+)", rest)
        alpha = int(am.group(1)) / 255.0 if am else 1.0
        colors[code] = (rgb, alpha)
    return colors


def rgba_for(code: int, table: dict[int, tuple[tuple[int, int, int], float]]) -> tuple[float, float, float, float]:
    rgb, a = table.get(code, ((128, 128, 128), 1.0))
    if code in INHERIT_COLORS:
        rgb, a = (255, 255, 128), 1.0  # unresolved "main colour" placeholder
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, a)


# ---------------------------------------------------------------------------
# Transform helpers (all in mm unless noted)
# ---------------------------------------------------------------------------

def Rz(deg: float) -> np.ndarray:
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def Rx(deg: float) -> np.ndarray:
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def T3(t: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = t
    return m


def RT(R: np.ndarray, t: np.ndarray | None = None) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = R
    if t is not None:
        m[:3, 3] = t
    return m


def apply4(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """pts Nx3 -> Nx3 transformed by 4x4 (rotation+translation, mm)."""
    return pts @ M[:3, :3].T + M[:3, 3]


# LDU -> mission mm permutation: P = [x, z, -y] * 0.4
PERM_MISSION = np.array(
    [[LDU_TO_MM, 0.0, 0.0], [0.0, 0.0, LDU_TO_MM], [0.0, -LDU_TO_MM, 0.0]]
)


def ldu_to_mm(verts_ldu: np.ndarray) -> np.ndarray:
    return verts_ldu @ PERM_MISSION.T


def ldu_to_robot_m(verts_ldu: np.ndarray) -> np.ndarray:
    """Robot frame: (z, -x, -y) * 0.0004 + (-0.014, 0, 0) -> meters."""
    x, y, z = verts_ldu[:, 0], verts_ldu[:, 1], verts_ldu[:, 2]
    return np.stack([z * 0.0004 - 0.014, -x * 0.0004, -y * 0.0004], axis=1)


# ---------------------------------------------------------------------------
# Assembly accumulation helpers
# ---------------------------------------------------------------------------

class AssemblyBuilder:
    """Collects {body_key: {color: ColorMesh}} for one mission/robot."""

    def __init__(self, lib: LDrawLibrary) -> None:
        self.lib = lib
        self.bodies: dict[str, dict[int, ColorMesh]] = {}

    def add_instance(self, item: LDrawItem, mat_mm: np.ndarray, body: str) -> None:
        """Gathers one root instance and stores verts transformed by mat_mm (mm->mm affine)."""
        assert item.matrix is not None
        tmp: dict[int, ColorMesh] = {}
        gather_instance(self.lib, item, tmp)
        for color, cm in tmp.items():
            v, f = cm.arrays()
            if len(v) == 0:
                continue
            v_mm = ldu_to_mm(v)
            v_local = apply4(mat_mm, v_mm) * 0.001  # -> meters
            bmesh = self.bodies.setdefault(body, {}).setdefault(color, ColorMesh())
            bmesh.add(v_local, f)

    def result(self) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
        out: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        for body, cols in self.bodies.items():
            out[body] = {}
            for color, cm in cols.items():
                v, f = cm.arrays()
                if len(v) == 0:
                    continue
                vv, ff = finish_mesh(v, f)
                if len(ff) == 0:
                    continue
                out[body][color] = (vv, ff)
        return out


def mm_pt(*vals: float) -> np.ndarray:
    return np.array(vals, dtype=np.float64)


# ---------------------------------------------------------------------------
# Per-mission builders (recipes from the reconstruction spec; units mm)
# ---------------------------------------------------------------------------

def build_m01(
    lib_main: LDrawLibrary, lib_stand: LDrawLibrary
) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib_main)
    refs = root_refs(lib_main, "m01.ldr")
    west = set(range(1, 17))
    bar_a = {17, 18, 19, 45, 46, 47}
    drone = set(range(20, 45))
    bar_b = {48, 49, 50, 82, 83, 84}
    turntable_base = {68, 69}
    chair = set(range(51, 68)) | set(range(70, 82))
    track_off = mm_pt(4.126, 87.978, 0.0)
    for i, it in enumerate(refs, start=1):
        if i in west:
            # m01_scan_marker sits at (-263.048, 0, 12.0) tan axle-pin in m01_track_base at qpos=0
            body, off = "m01_west_anchor", track_off - mm_pt(-263.048, 0.0, 12.0)
        elif i in bar_a:
            # m01_bar_a pivot sits at exact apex pin (0, 0, 34.4) in m01_track_base at qpos=0
            body, off = "m01_bar_a", track_off - mm_pt(0.0, 0.0, 34.4)
        elif i in drone:
            # m01_drone hangs from exact apex pin (0, 0, 34.4) in m01_track_base at qpos=0
            body, off = "m01_drone", track_off - mm_pt(0.0, 0.0, 34.4)
        elif i in bar_b:
            # m01_bar_b East pivot sits at (+263.300, 0, 15.2) in m01_track_base at qpos=0
            body, off = "m01_bar_b", track_off - mm_pt(263.300, 0.0, 15.2)
        elif i in chair:
            # m01_chair turntable top sits at (+263.300, 0, 8.0) in m01_track_base at qpos=0
            body, off = "m01_chair", track_off - mm_pt(263.300, 0.0, 8.0)
        elif i in turntable_base:
            body, off = "m01_east_turntable", track_off
        else:
            body, off = "m01_east_turntable", track_off
        ab.add_instance(it, RT(np.eye(3), off), body)

    # m01-stand -> lidar_base / lidar_map
    srefs = root_refs(lib_stand, "m01-stand.ldr")
    R = Rz(-12.0)
    pivot = mm_pt(152.0, 88.3, 12.0)
    target = mm_pt(0.0, 24.0, 12.0)
    trans = target - R @ pivot
    M_lb = RT(R, trans)
    for i, it in enumerate(srefs, start=1):
        if i <= 21 or i == 44:
            # lidar_map body sits at (0,24,23) inside lidar_base -> subtract it
            body, M = "m01_lidar_map", RT(np.eye(3), -mm_pt(0, 24, 23)) @ M_lb
        else:
            body, M = "m01_lidar_base", M_lb
        # gather with the stand library (its own part sections)
        tmp: dict[int, ColorMesh] = {}
        gather_instance(lib_stand, it, tmp)
        Mmm = M
        for color, cm in tmp.items():
            v, f = cm.arrays()
            if len(v) == 0:
                continue
            v_local = apply4(Mmm, ldu_to_mm(v)) * 0.001
            cm2 = ab.bodies.setdefault(body, {}).setdefault(color, ColorMesh())
            cm2.add(v_local, f)
    return ab.result()


def build_m02(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    refs = root_refs(lib, "m02.ldr")
    # v_stalkrel = Rz(-45.5) @ Pmm  (world-rel-to-stalk, approx world axes)
    Rm = Rz(-45.5)
    R_inv = Rz(math.degrees(-0.785))  # inverse of stalk_base euler z=+0.785 rad
    seed_ranges = {
        "m02_seed_1": (set(range(43, 53)), mm_pt(-4.13, -30.11, 91.74)),
        "m02_seed_2": (set(range(53, 60)), mm_pt(-29.34, -15.37, 117.28)),
        "m02_seed_3": (set(range(117, 124)), mm_pt(-10.51, -46.21, 122.17)),
    }
    seed_of = {i: (k, off) for k, (idx, off) in seed_ranges.items() for i in idx}
    hose_slices = [(0, 9), (10, 19), (20, 28), (29, 38), (39, 47), (48, 56)]
    hose_of: dict[int, tuple[str, np.ndarray]] = {}
    for prefix, base_idx in (("m02_hose2", 60), ("m02_hose3", 124)):
        for link_idx, (s, e) in enumerate(hose_slices, start=1):
            anchor_mm = Rm @ ldu_to_mm(refs[base_idx + s - 1].matrix[:3, 3][None, :])[0]
            body_name = f"{prefix}_{link_idx}"
            for off_i in range(s, e + 1):
                hose_of[base_idx + off_i] = (body_name, anchor_mm)
    for i, it in enumerate(refs, start=1):
        if i in seed_of:
            body, off = seed_of[i]
            M = RT(np.eye(3), -off) @ RT(Rm, np.zeros(3))
            ab.add_instance(it, M, body)
            continue
        if i in hose_of:
            body, anchor_mm = hose_of[i]
            M = RT(np.eye(3), -anchor_mm) @ RT(Rm, np.zeros(3))
            ab.add_instance(it, M, body)
            continue
        if 1 <= i <= 11:
            body = "m02_base"
        elif 12 <= i <= 42:
            body = "m02_trigger"
        else:
            body = "m02_base"  # shouldn't happen
        # local = Rz(-0.785) @ Rz(-45.5) @ Pmm [- (0,0,58) for trigger]
        M = RT(R_inv @ Rm, np.zeros(3))
        if body == "m02_trigger":
            M = RT(np.eye(3), mm_pt(0, 0, -58)) @ M
        ab.add_instance(it, M, body)
    return ab.result()


def build_m03(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    refs = root_refs(lib, "m03.ldr")
    Rm = Rz(181.0)
    piv_flag = mm_pt(48.0, -16.0, 6.0)
    R_flag = Rx(-50.0)
    M_flag_pre = RT(Rm) @ RT(R_flag, piv_flag - R_flag @ piv_flag)
    body_pos = {
        "m03_base": np.zeros(3),
        "m03_link": mm_pt(0.0, 0.0, 12.0),
        "m03_rock": mm_pt(0.0, -27.1, 29.0),
        "m03_levers": mm_pt(0.4, -24.0, 44.0),
        "m03_flag": mm_pt(-48.3, 15.2, 6.0),
    }

    for i, it in enumerate(refs, start=1):
        if 11 <= i <= 14:
            body = "m03_flag"
            M = RT(np.eye(3), -body_pos[body]) @ M_flag_pre
        elif i in (46, 47, 48, 59, 60, 61):
            body = "m03_levers"
            M = RT(Rm, -body_pos[body])
        elif i in (45, 56):
            body = "m03_link"
            M = RT(Rm, -body_pos[body])
        elif 21 <= i <= 44 or i >= 66:
            body = "m03_rock"
            M = RT(Rm, -body_pos[body])
        else:
            body = "m03_base"
            M = RT(Rm, -body_pos[body])
        ab.add_instance(it, M, body)
    return ab.result()


def _gather_range_mm(lib: LDrawLibrary, refs: list[LDrawItem], idxs) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Gathers root instances -> {color: (verts in mission-mm, faces)}."""
    out: dict[int, ColorMesh] = {}
    for i in idxs:
        gather_instance(lib, refs[i - 1], out)
    conv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for color, cm in out.items():
        v, f = cm.arrays()
        if len(v):
            conv[color] = (ldu_to_mm(v), f)
    return conv


def build_m04(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Lucky Leaves: nest + 2 leaf variants x3 slots + katydid x3 slots.

    Source anchors (P_mm): A=(-57.94,26.23), B=(0,2.23), C=(57.94,26.23); after the
    -134.5 deg model rotation C lands West, B Center, A East.  Leaf reuses group B,
    katydid reuses group C pre-rotated -45 deg about the C anchor into B orientation.
    Per slot: rotate (slot_adj - 134.5) deg about the variant anchor, translate the
    anchor onto R(-134.5)*[C,B,A][slot] + (-32,31,0), then into leaf/kat body-local
    (inverse slot yaw, minus slot offset and 14 mm hover).
    """
    ab = AssemblyBuilder(lib)
    refs = root_refs(lib, "m04.ldr")

    A = mm_pt(-57.94, 26.23, 0.0)
    B = mm_pt(0.0, 2.23, 0.0)
    C = mm_pt(57.94, 26.23, 0.0)
    slot_anchor = [C, B, A]                      # west, center, east (P_mm)
    slot_offset = [mm_pt(-48, -10, 14), mm_pt(-4, 32, 14), mm_pt(46, 48, 14)]
    slot_adj = [45.0, 0.0, -45.0]                 # deg, added to -134.5 per slot
    slot_yaw = [-1.18, -0.785, -0.38]
    slot_names = ["west", "center", "east"]
    Rz_m134 = Rz(-134.5)

    def emit_variant(
        variant: dict[int, tuple[np.ndarray, np.ndarray]],
        anchor_var: np.ndarray,
        prefix: str,
    ) -> None:
        for slot in range(3):
            total = slot_adj[slot] - 134.5
            Rtot = Rz(total)
            slot_center = Rz_m134 @ slot_anchor[slot] + mm_pt(-32, 31, 0)
            # v_worldrel = Rz(total) @ (v - anchor_var) + slot_center
            M1 = RT(Rtot, slot_center - Rtot @ anchor_var)
            M2 = RT(Rz(math.degrees(-slot_yaw[slot]))) @ T3(-slot_offset[slot])
            M = M2 @ M1
            body = f"{prefix}_{slot_names[slot]}"
            for color, (v_mm, f) in variant.items():
                v_local = apply4(M, v_mm) * 0.001
                cm = ab.bodies.setdefault(body, {}).setdefault(color, ColorMesh())
                cm.add(v_local, f)

    leaf_mm = _gather_range_mm(lib, refs, range(68, 88))    # source group B
    kat_mm = _gather_range_mm(lib, refs, range(88, 111))    # source group C

    # katydid canonicalization: rotate -45 deg about Z through the C anchor
    kat_canon: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    Rc = Rz(-45.0)
    t_c = C - Rc @ C
    for color, (v_mm, f) in kat_mm.items():
        kat_canon[color] = (apply4(RT(Rc, t_c), v_mm), f)

    emit_variant(leaf_mm, B, "m04_leaf")
    emit_variant(kat_canon, C, "m04_katydid")

    # nest base parts 1..47 -> m04_nest_marker local (euler z=-0.785 rad -> inverse +0.785 rad)
    M_nest = RT(Rz(math.degrees(0.785))) @ RT(Rz(-134.5), mm_pt(-32, 31, 0))
    for i, it in enumerate(refs[:47], start=1):
        ab.add_instance(it, M_nest, "m04_nest")
    return ab.result()


def build_m05(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    refs = root_refs(lib, "m05.ldr")
    arm_idx = set(range(18, 25)) | set(range(54, 78))
    arm_off = mm_pt(6, 4, 68)
    for i, it in enumerate(refs, start=1):
        if i in arm_idx:
            ab.add_instance(it, RT(np.eye(3), -arm_off), "m05_root_arm")
        else:
            ab.add_instance(it, RT(np.eye(3), np.zeros(3)), "m05_base")
    return ab.result()


def build_m06m07(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    refs = root_refs(lib, "m06-07.ldr")
    Rm = RT(Rz(45.0), mm_pt(20, -40, 0))
    # m06_ant body pos in m06_m07_base frame: (xa-x, ya-y, 0.020) = (-105,-108,20) mm
    ant_pos = mm_pt(-105, -108, 20)
    for i, it in enumerate(refs, start=1):
        if 23 <= i <= 30:
            ab.add_instance(it, Rm, "m06_m07_base_plate")
        elif 39 <= i <= 53 or 89 <= i <= 107:
            # ant rack parts: shift -65 mm along source X, then recipe transform,
            # then into ant body-local (subtract ant pos)
            M = RT(np.eye(3), -ant_pos) @ Rm @ RT(np.eye(3), mm_pt(-65, 0, 0))
            ab.add_instance(it, M, "m06_ant")
        elif 63 <= i <= 76:
            ab.add_instance(it, RT(np.eye(3), -mm_pt(-15.7, 17.4, 24.8)) @ Rm, "m06_camshaft")
        elif 84 <= i <= 87:
            ab.add_instance(it, RT(np.eye(3), mm_pt(48, 42, -36)) @ Rm, "m06_gear_wheel")
        elif 154 <= i <= 157:
            ab.add_instance(it, RT(np.eye(3), -mm_pt(-36.1, -3.0, 62.0)) @ Rm, "m06_frag_1")
        elif 158 <= i <= 161:
            ab.add_instance(it, RT(np.eye(3), -mm_pt(-24.8, 8.35, 62.0)) @ Rm, "m06_frag_2")
        elif 162 <= i <= 165:
            ab.add_instance(it, RT(np.eye(3), -mm_pt(-7.8, 25.3, 74.0)) @ Rm, "m06_frag_3")
        elif 166 <= i <= 169:
            ab.add_instance(it, RT(np.eye(3), -mm_pt(3.5, 36.6, 58.0)) @ Rm, "m06_frag_4")
        elif i <= 169:
            ab.add_instance(it, Rm, "m06_nest")
        elif i <= 193:
            ab.add_instance(it, Rm, "m07_tower")
        elif i == 194:
            # 194 = m07-handle.ldr (release handle bar on m07_scissor body)
            ab.add_instance(it, RT(np.eye(3), -mm_pt(61.6, -19.2, 57.6)) @ Rm, "m07_scissor_arm")
        elif i == 195:
            # 195 = m07-trap.ldr (white mycelium web trap on m07_mycelium body)
            ab.add_instance(it, RT(np.eye(3), -mm_pt(61.6, 2.5, 110.3)) @ Rm, "m07_mycelium")
        else:
            ab.add_instance(it, Rm, "m06_nest")
    return ab.result()


def build_m08m09(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    refs = root_refs(lib, "m08-09.ldr")
    body_off = {
        "m08_m09_tree": np.zeros(3),
        "m08_vine": mm_pt(44, -10, 88),
        "m09_platform": mm_pt(-12, -52, 62),
        "m09_camera": mm_pt(34, -32, 36),
        "m09_seed": mm_pt(-69.13, 26.80, 207.49),
    }

    def assign(i: int) -> str:
        if 362 <= i <= 402:
            return "m08_vine"
        if 225 <= i <= 360:
            return "m09_platform"
        if 11 <= i <= 19:
            return "m09_camera"
        if 456 <= i <= 464:
            return "m09_seed"
        return "m08_m09_tree"

    for i, it in enumerate(refs, start=1):
        body = assign(i)
        ab.add_instance(it, RT(np.eye(3), -body_off[body]), body)
    return ab.result()


def build_m10(lib: LDrawLibrary, which: str) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    if which == "m10a":
        root = "m10a.ldr"
        body = "m10_snail"
        M = RT(np.eye(3), -mm_pt(-30.0, -54.5, 32.0)) @ RT(Rz(240.0))
    else:
        root = "m10b.ldr"
        body = "m10_spider"
        M = RT(np.eye(3), -mm_pt(-49.4, -40.9, 40.0)) @ RT(Rz(45.0))
    for it in root_refs(lib, root):
        ab.add_instance(it, M, body)
    return ab.result()


def build_m11(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    refs = root_refs(lib, "m11.ldr")
    Rm11 = Rz(-44.5)
    seed_off = mm_pt(-59.46, -40.95, 99.67)
    for i, it in enumerate(refs, start=1):
        if i <= 14:
            ab.add_instance(it, T3(-mm_pt(42.3, 23.8, 8.8)), "m11_cover")
        elif 101 <= i <= 110:
            ab.add_instance(it, RT(np.eye(3), -seed_off) @ RT(Rm11), "m11_seed")
        else:
            ab.add_instance(it, RT(np.eye(3), np.zeros(3)), "m11_base")
    return ab.result()


def build_m12(
    lib_main: LDrawLibrary, lib_post: LDrawLibrary
) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib_main)
    refs = root_refs(lib_main, "m12.ldr")
    # cane pre-rotation: -111.6 deg about source X axis through (12,40,8.8) in P_mm
    pivot = mm_pt(12.0, 40.0, 8.8)
    cane_R = Rx(-111.6)
    cane_T = pivot - cane_R @ pivot  # v' = cane_R @ v + cane_T
    Rm = Rz(6.0)
    cane_M = RT(np.eye(3), -mm_pt(7.8, 41.0, 8.8)) @ RT(Rm) @ RT(cane_R, cane_T)
    tie_M = RT(np.eye(3), -mm_pt(2.3, -23.0, 49.2)) @ RT(Rm)
    seed_M = RT(np.eye(3), -mm_pt(-91.3, -15.2, 22.2)) @ RT(Rm)
    for i, it in enumerate(refs, start=1):
        if 59 <= i <= 70:
            ab.add_instance(it, cane_M, "m12_cane")
        elif 71 <= i <= 86:
            ab.add_instance(it, tie_M, "m12_tie")
        elif 87 <= i <= 109:
            # Static chain omitted; replaced with live MuJoCo spatial tendon tether
            continue
        elif 110 <= i <= 116:
            ab.add_instance(it, seed_M, "m12_seed")
        else:
            ab.add_instance(it, RT(Rm), "m12_tree")
    # m12-post (separate MPD, aligned North-South via Rz(90.0))
    post_refs = root_refs(lib_post, "m12-post.ldr")
    M_post = RT(np.eye(3), -mm_pt(88.0, 60.0, 0.0)) @ RT(Rz(90.0))
    for it in post_refs:
        tmp: dict[int, ColorMesh] = {}
        gather_instance(lib_post, it, tmp)
        for color, cm in tmp.items():
            v, f = cm.arrays()
            if len(v) == 0:
                continue
            v_local = apply4(M_post, ldu_to_mm(v)) * 0.001
            cm2 = ab.bodies.setdefault("m12_post", {}).setdefault(color, ColorMesh())
            cm2.add(v_local, f)
    return ab.result()


def build_keystone(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    M = RT(np.eye(3), -mm_pt(0.0, 0.0, 23.2))
    for it in root_refs(lib, "keystone-parrot.ldr"):
        ab.add_instance(it, M, "m13_keystone")
    return ab.result()


def build_m13(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    refs = root_refs(lib, "m13.ldr")
    for i, it in enumerate(refs, start=1):
        if 77 <= i <= 130:
            ab.add_instance(it, RT(np.eye(3), -mm_pt(0.0, 0.0, 48.0)), "m13_trees")
        else:
            ab.add_instance(it, RT(np.eye(3), np.zeros(3)), "m13_dock")
    return ab.result()


def build_m14(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    refs = root_refs(lib, "m14.ldr")
    # centre on the 39790.dat ground plate (instance 121): bbox centre X,Y = 0
    plate = refs[120]
    tmp: dict[int, ColorMesh] = {}
    gather_instance(lib, plate, tmp)
    pts = []
    for cm in tmp.values():
        v, _ = cm.arrays()
        if len(v):
            pts.append(ldu_to_mm(v))
    allv = np.vstack(pts)
    c = (allv.min(axis=0) + allv.max(axis=0)) / 2.0
    c[2] = 0.0
    M = RT(np.eye(3), -c)
    for it in refs:
        ab.add_instance(it, M, "m14_station")
    return ab.result()


def build_m15(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    ab = AssemblyBuilder(lib)
    refs = root_refs(lib, "m15.ldr")
    # Canonical native P_mm dock frame (matches M13 & M14; front=-Y, back=+Y)
    base_off = mm_pt(13.362, 6.418, 0.0)
    M_base = RT(np.eye(3), -base_off)
    body_pos = {
        "m15_building": np.zeros(3),
        "m15_canopy": mm_pt(-36.0, 48.0, 69.6),
        "m15_skylight": mm_pt(20.0, 40.0, 57.6),
        "m15_compost": mm_pt(-23.4, -44.0, 18.4),
    }

    for i, it in enumerate(refs, start=1):
        if 52 <= i <= 77:
            body = "m15_compost"
            M = RT(np.eye(3), -body_pos[body]) @ M_base
        elif 118 <= i <= 132:
            body = "m15_skylight"
            # Pre-shift +40 mm along +Y (pulled out behind back wall)
            M = RT(np.eye(3), -body_pos[body]) @ M_base @ RT(np.eye(3), mm_pt(0.0, 40.0, 0.0))
        elif 177 <= i <= 194 and i != 179:
            body = "m15_canopy"
            M = RT(np.eye(3), -body_pos[body]) @ M_base
        else:
            body = "m15_building"
            M = RT(np.eye(3), -body_pos[body]) @ M_base
        ab.add_instance(it, M, body)
    return ab.result()


# ---------------------------------------------------------------------------
# Robot builder
# ---------------------------------------------------------------------------

ROBOT_HUB_CORRECT = (15, np.array(
    [
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, -161.7646],
        [1.0, 0.0, 0.0, 20.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
))
GEAR_C_CENTER = np.array([0.062, 0.024, 0.05990584])
GEAR_D_CENTER = np.array([-0.062, -0.024, 0.05950584])


def _robot_emit(
    lib: LDrawLibrary,
    item: LDrawItem,
    bodies: dict[str, dict[int, ColorMesh]],
    body: str,
    subtract: np.ndarray | None = None,
) -> None:
    tmp: dict[int, ColorMesh] = {}
    gather_instance(lib, item, tmp)
    for color, cm in tmp.items():
        v, f = cm.arrays()
        if len(v) == 0:
            continue
        v_m = ldu_to_robot_m(v)
        if subtract is not None:
            v_m = v_m - subtract
        cm2 = bodies.setdefault(body, {}).setdefault(color, ColorMesh())
        cm2.add(v_m, f)


def build_robot(lib: LDrawLibrary) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    bodies: dict[str, dict[int, ColorMesh]] = {}
    sec = lib.section("advanced-driving-base.ldr")
    if sec is None:
        raise KeyError("advanced-driving-base.ldr section missing")
    refs = [it for it in sec.items if it.kind == "ref"]

    def classify(item: LDrawItem) -> str | None:
        tgt = item.target.lower()
        if "fllsim-mount" in tgt:
            return None  # non-physical marker
        m = item.matrix
        assert m is not None
        x, y, z = m[0, 3], m[1, 3], m[2, 3]
        if tgt.endswith("39794.dat"):
            return "adb_frame_c" if z > 0 else "adb_frame_d"   # z=190 front, z=-120 rear
        if tgt.endswith("49295p01.dat"):
            return "adb_wheel_src"
        if tgt.endswith("46372.dat"):
            return "adb_gear_c" if x < 0 else "adb_gear_d"     # 28T gear, source x=-60 -> C
        if tgt.endswith("61332.dat"):
            # gear pin pairs: x=-60,y=-139.7646 z in {170,210} -> C ;
            #                x=+60,y=-138.7646 z in {-140,-100} -> D
            if abs(x + 60.0) < 1.0 and abs(y + 139.7646) < 1.0 and z in (170.0, 210.0):
                return "adb_gear_c"
            if abs(x - 60.0) < 1.0 and abs(y + 138.7646) < 1.0 and z in (-140.0, -100.0):
                return "adb_gear_d"
            return "adb_chassis"
        return "adb_chassis"

    wheel_done = False
    for item in refs:
        body = classify(item)
        if body is None:
            continue
        # corrected hub placement from advanced-driving-base.mpd (white top, z=20)
        if item.target.lower().endswith("45601c01.dat"):
            _, hmat = ROBOT_HUB_CORRECT
            item = LDrawItem("ref", ROBOT_HUB_CORRECT[0], matrix=hmat,
                             target=item.target, invert=item.invert)
        if body == "adb_wheel_src":
            if wheel_done:
                continue  # one canonical wheel mesh, shared by both wheel bodies
            wheel_done = True
            item.color = 72  # dark-gray parent: spokes inherit 72, 10322 tire keeps blue
            axle = ldu_to_robot_m(item.matrix[:3, 3][None, :])[0]
            tmp: dict[int, ColorMesh] = {}
            gather_instance(lib, item, tmp)
            for color, cm in tmp.items():
                v, f = cm.arrays()
                if len(v) == 0:
                    continue
                cm2 = bodies.setdefault("adb_wheel", {}).setdefault(color, ColorMesh())
                cm2.add(ldu_to_robot_m(v) - axle, f)
            continue
        subtract = GEAR_C_CENTER if body == "adb_gear_c" else (
            GEAR_D_CENTER if body == "adb_gear_d" else None)
        _robot_emit(lib, item, bodies, body, subtract)

    out: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for body, cols in bodies.items():
        out[body] = {}
        for color, cm in cols.items():
            v, f = cm.arrays()
            vv, ff = finish_mesh(v, f)
            if len(ff):
                out[body][color] = (vv, ff)
    return out


# ---------------------------------------------------------------------------
# Output: .msh files + index.json + ATTRIBUTION.md
# ---------------------------------------------------------------------------

def mesh_name(asm: str, color: int) -> str:
    return f"build_{asm}_c{color}"


def write_outputs(
    assemblies: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]],
    color_table: dict[int, tuple[tuple[int, int, int], float]],
) -> dict:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    for old_msh in BUILD_DIR.glob("build_*.msh"):
        old_msh.unlink()
    index: dict[str, list[dict]] = {}
    stats = {"meshes": 0, "verts": 0, "faces": 0}
    for asm, colors in sorted(assemblies.items()):
        parts = []
        for color, (verts, faces) in sorted(colors.items()):
            name = mesh_name(asm, color)
            path = BUILD_DIR / f"{name}.msh"
            write_msh(path, verts, faces)
            rgba = rgba_for(color, color_table)
            parts.append(
                {
                    "mesh": name,
                    "file": f"{name}.msh",
                    "color": color,
                    "rgba": [round(c, 4) for c in rgba],
                    "verts": int(len(verts)),
                    "faces": int(len(faces)),
                }
            )
            stats["meshes"] += 1
            stats["verts"] += len(verts)
            stats["faces"] += len(faces)
        if parts:
            index[asm] = parts
    manifest = {"version": 1, "source": "build_reference_models.py", "assemblies": index}
    (BUILD_DIR / "index.json").write_text(json.dumps(manifest, indent=1))
    return {"index": index, "stats": stats}


def write_attribution(authors: set[str] | None = None) -> None:
    author_block = ""
    if authors:
        author_block = (
            "\n## Contributing authors\n\n"
            "Part geometry is © LDraw contributors, licensed CC BY 4.0 / CC BY 2.0. "
            "The following authors are credited via `0 Author:` lines in the DAT files "
            "actually instantiated by this build:\n\n"
            + "\n".join(f"* {a}" for a in sorted(authors, key=str.lower))
            + "\n"
        )
    text = f"""# Attribution — reconstructed LDraw reference models

The meshes in this directory are part-by-part reconstructions generated offline by
`tools/build_reference_models.py` from community LDraw reconstructions of the
official FIRST LEGO models. They are **model data for simulation use** inside this
simulator — they are not official LDraw files or official model data, and neither
FIRST nor LEGO endorses them.

## Sources

* **BIOGLOW mission models + Advanced Driving Base geometry dictionary** —
  community reconstructions by the FLL Sim project, repacked by
  <https://github.com/mrubens/fll-practice> @ commit
  `1bd23a5ccf3ae62c38030c755d6456e2d918bdcb` (`models/*.mpd`, `models/LDConfig.ldr`).
  Geometry © LDraw contributors, licensed
  <https://creativecommons.org/licenses/by/4.0/> and
  <https://creativecommons.org/licenses/by/2.0/> (see `models/ATTRIBUTION.md` in
  that repository for the per-part author list).
* **Robot root placement** —
  <https://github.com/martijas/fll-sim> @ commit
  `e8504e052d3757e4892622f60bdd63a3eeb6590b`
  (`apps/desktop/resources/robots/advanced-driving-base.ldr`), the original source
  of these mission model reconstructions, which adds the wheels, sensors and 28T
  gear instances missing from the MPD. `!FLLSIM PORT` comment markers and
  `fllsim-mount.dat` placeholders are non-physical and are skipped.
* **LDraw part geometry** — LDraw.org part library as bundled inside the sources
  above; license: <https://www.ldraw.org/article/218.html> (LDraw License / CCAL).

## Conversion notes / limitations

* Type-1 references are resolved recursively; BFC CERTIFY CW/CCW winding,
  INVERTNEXT flags and negative-determinant (mirrored) matrices are honoured; LDraw
  colour code 16/24 inheritance is resolved per instance. Colours and alpha come from
  `LDConfig.ldr`.
* Geometry is baked into each simulator body-local frame (metres); per-mission offsets,
  rotations and body assignments follow the poses in `missions/bioglow.py`. The hub
  (`45601c01.dat`) uses the corrected white-top placement from
  `advanced-driving-base.mpd` rather than the older `.ldr` line.
* The two 88 mm wheels share one canonical mesh recentered on its axle; the physics
  track width is unchanged.
* These are visual meshes only (massless, non-colliding). They are not official CAD
  and are not endorsed by FIRST or LEGO. Simulation contact, joints and scoring
  still run on the simulator's own approximated mission proxies and axes, and the
  distance/colour/force/gyro sensors remain the simulator's virtual sensor models —
  the meshes do not reproduce real-world contact or sensing behaviour.
{author_block}"""
    (BUILD_DIR / "ATTRIBUTION.md").write_text(text)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", type=Path, default=None,
                    help="Offline source dir containing models/ and robot/ (skips download).")
    args = ap.parse_args()

    sources = fetch_sources(args.src_dir)
    color_table = parse_ldconfig(sources.get("LDConfig.ldr", ""))

    assemblies: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    libs: dict[str, LDrawLibrary] = {}

    def lib_for(mpd: str) -> LDrawLibrary:
        if mpd not in libs:
            libs[mpd] = scoped_library(sources, mpd)
        return libs[mpd]

    print("[build] m01 + m01-stand ...", flush=True)
    assemblies.update(build_m01(lib_for("m01.mpd"), lib_for("m01-stand.mpd")))
    print("[build] m02 ...", flush=True)
    assemblies.update(build_m02(lib_for("m02.mpd")))
    print("[build] m03 ...", flush=True)
    assemblies.update(build_m03(lib_for("m03.mpd")))
    print("[build] m04 ...", flush=True)
    assemblies.update(build_m04(lib_for("m04.mpd")))
    print("[build] m05 ...", flush=True)
    assemblies.update(build_m05(lib_for("m05.mpd")))
    print("[build] m06-07 ...", flush=True)
    assemblies.update(build_m06m07(lib_for("m06-07.mpd")))
    print("[build] m08-09 ...", flush=True)
    assemblies.update(build_m08m09(lib_for("m08-09.mpd")))
    print("[build] m10a ...", flush=True)
    assemblies.update(build_m10(lib_for("m10a.mpd"), "m10a"))
    print("[build] m10b ...", flush=True)
    assemblies.update(build_m10(lib_for("m10b.mpd"), "m10b"))
    print("[build] m11 ...", flush=True)
    assemblies.update(build_m11(lib_for("m11.mpd")))
    print("[build] m12 ...", flush=True)
    assemblies.update(build_m12(lib_for("m12.mpd"), lib_for("m12-post.mpd")))
    print("[build] m13 ...", flush=True)
    assemblies.update(build_m13(lib_for("m13.mpd")))
    print("[build] keystone-parrot ...", flush=True)
    assemblies.update(build_keystone(lib_for("keystone-parrot.mpd")))
    print("[build] m14 ...", flush=True)
    assemblies.update(build_m14(lib_for("m14.mpd")))
    print("[build] m15 ...", flush=True)
    assemblies.update(build_m15(lib_for("m15.mpd")))
    print("[build] robot ...", flush=True)
    assemblies.update(build_robot(lib_for("robot/advanced-driving-base.ldr")))

    all_missing = sorted({k for l in libs.values() for k in l.missing})
    if all_missing:
        raise RuntimeError(
            f"{len(all_missing)} unresolved LDraw references: {all_missing[:20]}"
        )

    result = write_outputs(assemblies, color_table)
    authors = set().union(*(lib.used_authors for lib in libs.values())) if libs else set()
    write_attribution(authors)
    s = result["stats"]
    print(f"[done] {s['meshes']} meshes, {s['verts']} verts, {s['faces']} faces -> {BUILD_DIR}")
    for asm, parts in result["index"].items():
        cols = ", ".join(f"c{p['color']}({p['verts']}v)" for p in parts)
        print(f"  {asm}: {cols}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
