"""CAD-to-CoACD-to-MuJoCo attachment pipeline (STL/OBJ/GLB + BrickLink Studio .io/.mpd inspector)."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import coacd
import numpy as np
import trimesh
import yaml

from fll_sim.assets import ATTACHMENTS_DIR

# Typical average LEGO Technic part weight fallback (grams) when part isn't in weight table
_DEFAULT_PART_GRAMS = 1.6

# Bump whenever built-in attachment LDraw visuals are upgraded so outdated YAMLs rebuild cleanly
BUILTIN_ATTACHMENT_VERSION = 2

BUILTIN_ATTACHMENT_NAMES: tuple[str, ...] = (
    "adb_dozer_blade",
    "dual_fork_lifter",
    "wide_plow_sweeper",
    "loop_hook_spear",
    "seed_collector_tray",
)


@dataclass
class StudioSummary:
    path: Path
    submodels: dict[str, int]
    total_parts: int
    estimated_mass_kg: float


@dataclass
class AttachmentPart:
    name: str
    port: str | None  # None => rigid bumper mounted to chassis; "C" or "D" => motorized hinge
    mount_pos_m: tuple[float, float, float]
    joint_axis: tuple[float, float, float]
    joint_range_deg: tuple[float, float] | None
    mass_kg: float
    visual_mesh: Path | None
    collision_meshes: list[Path]
    rgba: tuple[float, float, float, float] = (0.88, 0.22, 0.48, 1.0)
    friction: tuple[float, float, float] = (0.65, 0.005, 0.0005)
    extra_visuals: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AttachmentSpec:
    name: str
    description: str
    parts: list[AttachmentPart] = field(default_factory=list)


def inspect_studio_io(path: str | Path) -> StudioSummary:
    """Reads a BrickLink Studio (.io) or LDraw (.mpd/.ldr) file to summarize submodels & mass."""
    p = Path(path).resolve()
    if p.suffix.lower() == ".io":
        with zipfile.ZipFile(p, "r") as zf:
            ldr_names = [n for n in zf.namelist() if n.lower().endswith((".ldr", ".mpd"))]
            if not ldr_names:
                raise ValueError(f"No .ldr/.mpd model found inside Studio file {p.name}")
            text = zf.read(ldr_names[0]).decode("utf-8", errors="replace")
    else:
        text = p.read_text(encoding="utf-8", errors="replace")

    submodels: dict[str, int] = {}
    current = p.stem
    submodels[current] = 0
    total = 0
    for raw in text.splitlines():
        line = raw.strip()
        if line.upper().startswith("0 FILE "):
            current = line[7:].strip()
            submodels.setdefault(current, 0)
        elif line.startswith("1 "):
            submodels[current] = submodels.get(current, 0) + 1
            total += 1

    est_kg = max(0.015, (total * _DEFAULT_PART_GRAMS) / 1000.0)
    return StudioSummary(path=p, submodels=submodels, total_parts=total, estimated_mass_kg=est_kg)


def decompose_mesh_coacd(
    mesh: trimesh.Trimesh,
    out_dir: Path,
    prefix: str,
    threshold: float = 0.04,
    max_convex_hull: int = 24,
) -> tuple[Path, list[Path]]:
    """Exports visual .obj and runs CoACD to produce concave-accurate convex collision .obj hulls."""
    out_dir.mkdir(parents=True, exist_ok=True)
    visual_path = out_dir / f"{prefix}_visual.obj"
    mesh.export(visual_path)

    coacd.set_log_level("error")
    c_mesh = coacd.Mesh(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int32),
    )
    parts = coacd.run_coacd(
        c_mesh,
        threshold=threshold,
        max_convex_hull=max_convex_hull,
        preprocess_mode="auto",
        resolution=2000,
    )

    hull_paths: list[Path] = []
    for idx, (verts, faces) in enumerate(parts):
        if len(verts) < 4 or len(faces) < 4:
            continue
        hp = out_dir / f"{prefix}_hull_{idx:02d}.obj"
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        tm.export(hp)
        hull_paths.append(hp)

    if not hull_paths:
        hull_paths.append(visual_path)
    return visual_path, hull_paths


def import_cad_attachment(
    mesh_path: str | Path,
    name: str,
    port: str | None = "C",
    scale: float = 0.001,  # Default mm -> m (standard Studio/CAD STL/OBJ export)
    mass_kg: float = 0.065,
    mount_pos_m: tuple[float, float, float] = (0.094, 0.0, 0.052),
    joint_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    joint_range_deg: tuple[float, float] | None = (-110.0, 110.0),
    detail: str = "high",
    rgba: tuple[float, float, float, float] = (0.88, 0.22, 0.48, 1.0),
    out_root: Path = ATTACHMENTS_DIR,
) -> Path:
    """Converts a 3D mesh (STL/OBJ/PLY/GLB) into a CoACD-decomposed swappable MuJoCo attachment."""
    src = Path(mesh_path).resolve()
    loaded = trimesh.load(src, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    if scale != 1.0:
        mesh.apply_scale(scale)

    att_dir = out_root / name
    threshold = 0.03 if detail == "high" else 0.07
    max_hulls = 24 if detail == "high" else 12
    vis_path, hull_paths = decompose_mesh_coacd(
        mesh=mesh,
        out_dir=att_dir / "meshes",
        prefix=name,
        threshold=threshold,
        max_convex_hull=max_hulls,
    )

    spec_dict: dict[str, Any] = {
        "name": name,
        "description": f"Imported from {src.name} (scale={scale}, detail={detail}, hulls={len(hull_paths)})",
        "parts": [
            {
                "name": f"{name}_body",
                "port": port.upper() if port else None,
                "mount_pos_m": [float(v) for v in mount_pos_m],
                "joint_axis": [float(v) for v in joint_axis],
                "joint_range_deg": [float(v) for v in joint_range_deg] if joint_range_deg else None,
                "mass_kg": float(mass_kg),
                "visual_mesh": str(vis_path.relative_to(att_dir)),
                "collision_meshes": [str(hp.relative_to(att_dir)) for hp in hull_paths],
                "rgba": [float(v) for v in rgba],
                "friction": [0.65, 0.005, 0.0005],
            }
        ],
    }
    yaml_path = att_dir / "attachment.yaml"
    yaml_path.write_text(yaml.safe_dump(spec_dict, sort_keys=False), encoding="utf-8")
    return yaml_path


def load_attachment_spec(name_or_path: str | Path) -> AttachmentSpec:
    p = Path(name_or_path)
    if not p.exists():
        candidate = ATTACHMENTS_DIR / str(name_or_path) / "attachment.yaml"
        if candidate.exists():
            p = candidate
        else:
            candidate2 = ATTACHMENTS_DIR / f"{name_or_path}.yaml"
            if candidate2.exists():
                p = candidate2
            else:
                raise FileNotFoundError(f"Attachment {name_or_path!r} not found in {ATTACHMENTS_DIR}")
    att_dir = p.parent
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    parts: list[AttachmentPart] = []
    for item in raw.get("parts", []):
        vis = (att_dir / item["visual_mesh"]).resolve() if item.get("visual_mesh") else None
        cols = [(att_dir / cp).resolve() for cp in item.get("collision_meshes", [])]
        jr = item.get("joint_range_deg")
        extra_vis: list[dict[str, Any]] = []
        for ev in item.get("extra_visuals") or []:
            ev_entry = dict(ev)
            if ev_entry.get("mesh"):
                mp = Path(str(ev_entry["mesh"]))
                ev_entry["mesh"] = (att_dir / mp).resolve() if not mp.is_absolute() else mp.resolve()
            extra_vis.append(ev_entry)
        parts.append(
            AttachmentPart(
                name=str(item["name"]),
                port=str(item["port"]).upper() if item.get("port") else None,
                mount_pos_m=tuple(float(v) for v in item["mount_pos_m"]),
                joint_axis=tuple(float(v) for v in item.get("joint_axis", [0, 1, 0])),
                joint_range_deg=(float(jr[0]), float(jr[1])) if jr else None,
                mass_kg=float(item.get("mass_kg", 0.05)),
                visual_mesh=vis,
                collision_meshes=cols,
                rgba=tuple(float(v) for v in item.get("rgba", [0.88, 0.22, 0.48, 1.0])),
                friction=tuple(float(v) for v in item.get("friction", [0.65, 0.005, 0.0005])),
                extra_visuals=extra_vis,
            )
        )
    return AttachmentSpec(
        name=str(raw.get("name", p.stem)),
        description=str(raw.get("description", "")),
        parts=parts,
    )


def build_attachment_mjcf(spec: AttachmentSpec) -> tuple[str, str, str]:
    """Returns (asset_xml, body_xml, actuator_xml) to inject a swappable attachment into the robot."""
    asset_lines: list[str] = []
    body_lines: list[str] = []
    actuator_lines: list[str] = []

    port_to_joint_names = {
        "C": ("joint_arm_left", "act_arm_left"),
        "D": ("joint_arm_right", "act_arm_right"),
    }
    used_ports: set[str] = set()

    for idx, part in enumerate(spec.parts):
        prefix = f"att_{spec.name}_{idx}"
        use_extra_vis = bool(part.extra_visuals)
        if use_extra_vis:
            for vi, ev in enumerate(part.extra_visuals):
                mpath = Path(ev["mesh"])
                mname = f"{prefix}_evis_{vi}"
                mat_name = f"mat_{mname}"
                er, eg, eb, ea = (float(v) for v in ev.get("rgba", part.rgba))
                spec_v = float(ev.get("specular", 0.55))
                shin_v = float(ev.get("shininess", 0.65))
                refl_v = float(ev.get("reflectance", 0.04))
                asset_lines.append(f'    <mesh name="{mname}" file="{mpath.as_posix()}" inertia="shell"/>')
                if refl_v > 0.0:
                    asset_lines.append(
                        f'    <material name="{mat_name}" rgba="{er:.3f} {eg:.3f} {eb:.3f} {ea:.2f}" '
                        f'specular="{spec_v:.2f}" shininess="{shin_v:.2f}" reflectance="{refl_v:.2f}"/>'
                    )
                else:
                    asset_lines.append(
                        f'    <material name="{mat_name}" rgba="{er:.3f} {eg:.3f} {eb:.3f} {ea:.2f}" '
                        f'specular="{spec_v:.2f}" shininess="{shin_v:.2f}"/>'
                    )
        elif part.visual_mesh is not None:
            r, g, b, a = part.rgba
            asset_lines.append(f'    <mesh name="{prefix}_vis" file="{part.visual_mesh.as_posix()}" inertia="shell"/>')
            asset_lines.append(
                f'    <material name="mat_{prefix}_vis" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.2f}" '
                f'specular="0.55" shininess="0.65" reflectance="0.04"/>'
            )

        for hi, hp in enumerate(part.collision_meshes):
            asset_lines.append(f'    <mesh name="{prefix}_col_{hi}" file="{hp.as_posix()}"/>')

        px, py, pz = part.mount_pos_m
        r, g, b, a = part.rgba
        fx, fy, fz = part.friction

        joint_xml = ""
        if part.port in port_to_joint_names and part.port not in used_ports:
            used_ports.add(part.port)
            jname, aname = port_to_joint_names[part.port]
            ax, ay, az = part.joint_axis
            rng_attr = ""
            if part.joint_range_deg is not None:
                lo_r, hi_r = np.deg2rad(part.joint_range_deg[0]), np.deg2rad(part.joint_range_deg[1])
                rng_attr = f' range="{lo_r:.4f} {hi_r:.4f}"'
            joint_xml = (
                f'        <joint name="{jname}" type="hinge" axis="{ax} {ay} {az}"'
                f'{rng_attr} damping="0.004" armature="0.0005"/>'
            )
            actuator_lines.append(
                f'    <motor name="{aname}" joint="{jname}" gear="1" ctrllimited="true" ctrlrange="-0.22 0.22"/>'
            )

        geom_lines: list[str] = []
        if use_extra_vis:
            for vi in range(len(part.extra_visuals)):
                mname = f"{prefix}_evis_{vi}"
                geom_lines.append(
                    f'        <geom name="{mname}_geom" type="mesh" mesh="{mname}" '
                    f'material="mat_{mname}" contype="0" conaffinity="0" mass="0"/>'
                )
        elif part.visual_mesh is not None:
            geom_lines.append(
                f'        <geom name="{prefix}_vis_geom" type="mesh" mesh="{prefix}_vis" '
                f'material="mat_{prefix}_vis" contype="0" conaffinity="0" mass="0"/>'
            )
        per_hull_mass = part.mass_kg / max(1, len(part.collision_meshes))
        for hi in range(len(part.collision_meshes)):
            geom_lines.append(
                f'        <geom name="{prefix}_col_geom_{hi}" type="mesh" mesh="{prefix}_col_{hi}" '
                f'rgba="{r:.2f} {g:.2f} {b:.2f} 0.0" friction="{fx:.3f} {fy:.4f} {fz:.4f}" '
                f'mass="{per_hull_mass:.5f}"/>'
            )

        body_lines.append(
            f'      <body name="{prefix}_body" pos="{px:.4f} {py:.4f} {pz:.4f}">\n'
            + (joint_xml + "\n" if joint_xml else "")
            + "\n".join(geom_lines)
            + "\n      </body>"
        )

    # Keep unused arm ports (C or D) as lightweight dummy bodies/actuators so HAL bindings never break
    for port, (jname, aname) in port_to_joint_names.items():
        if port not in used_ports:
            y_off = 0.038 if port == "C" else -0.038
            body_lines.append(
                f'      <body name="dummy_{jname}" pos="0.090 {y_off:.4f} 0.056">\n'
                f'        <joint name="{jname}" type="hinge" axis="0 1 0" damping="0.003" armature="0.0004"/>\n'
                f'        <inertial pos="0 0 0" mass="0.01" diaginertia="0.00001 0.00001 0.00001"/>\n'
                f'        <geom name="dummy_{jname}_geom" type="sphere" size="0.006" contype="0" conaffinity="0" rgba="0.5 0.5 0.5 0.4"/>\n'
                f'      </body>'
            )
            actuator_lines.append(
                f'    <motor name="{aname}" joint="{jname}" gear="1" ctrllimited="true" ctrlrange="-0.22 0.22"/>'
            )

    return ("\n".join(asset_lines), "\n".join(body_lines), "\n".join(actuator_lines))


def _export_extra_visuals(
    prefix: str,
    placements: list[tuple[str, int, tuple[float, float, float], tuple[float, float, float], float]],
    att_dir: Path,
) -> list[dict[str, Any]]:
    """Exports multi-color LDraw LEGO Technic visual meshes into `att_dir/meshes` for `extra_visuals`."""
    from fll_sim.cad.visuals import colored_material_properties, export_colored_assembly

    colored_parts = export_colored_assembly(
        cache_key=prefix,
        placements=placements,
        out_dir=att_dir / "meshes",
        use_cache=False,
        write_manifest=False,
    )
    entries: list[dict[str, Any]] = []
    for cp in colored_parts:
        props = colored_material_properties(cp.color_code, cp.rgba)
        entries.append(
            {
                "mesh": str(cp.obj_path.relative_to(att_dir.resolve())),
                "rgba": [round(float(v), 4) for v in cp.rgba],
                "specular": float(props["specular"]),
                "shininess": float(props["shininess"]),
                "reflectance": float(props["reflectance"]),
            }
        )
    return entries


def _needs_builtin_rebuild(yaml_path: Path) -> bool:
    """Returns True if a built-in attachment YAML is missing, outdated, or missing visual/collision files."""
    if not yaml_path.is_file():
        return True
    try:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return True
    if int(raw.get("visual_version", 1)) < BUILTIN_ATTACHMENT_VERSION:
        return True
    att_dir = yaml_path.parent
    for part in raw.get("parts", []):
        vm = part.get("visual_mesh")
        if vm and not (att_dir / vm).is_file():
            return True
        for cp in part.get("collision_meshes", []):
            if not (att_dir / cp).is_file():
                return True
        for ev in part.get("extra_visuals", []):
            em = ev.get("mesh")
            if em and not (att_dir / em).is_file():
                return True
    return False


def create_builtin_attachments(out_root: Path = ATTACHMENTS_DIR) -> list[Path]:
    """Builds all 5 real CoACD-decomposed, LDraw LEGO Technic 3D FLL attachments."""
    created: list[Path] = []
    pi = float(np.pi)
    pi2 = float(np.pi / 2.0)

    # 1. Dual Fork Lifter (Magenta & Dark-Gray Technic Forklift Tines on Port C + Yellow Technic Side Pusher on Port D)
    att1_dir = out_root / "dual_fork_lifter"
    yp1 = att1_dir / "attachment.yaml"
    if _needs_builtin_rebuild(yp1):
        # Construct exact concave 3D forklift collision mesh (unchanged physical geometry!)
        crossbar = trimesh.creation.box(extents=[0.014, 0.092, 0.014])
        crossbar.apply_translation([0.010, 0.0, 0.0])
        tine_l = trimesh.creation.box(extents=[0.072, 0.012, 0.008])
        tine_l.apply_translation([0.048, 0.036, -0.022])
        tine_r = trimesh.creation.box(extents=[0.072, 0.012, 0.008])
        tine_r.apply_translation([0.048, -0.036, -0.022])
        strut_l = trimesh.creation.box(extents=[0.012, 0.012, 0.026])
        strut_l.apply_translation([0.016, 0.036, -0.010])
        strut_r = trimesh.creation.box(extents=[0.012, 0.012, 0.026])
        strut_r.apply_translation([0.016, -0.036, -0.010])
        fork_mesh = trimesh.util.concatenate([crossbar, tine_l, tine_r, strut_l, strut_r])
        vis1, hulls1 = decompose_mesh_coacd(fork_mesh, att1_dir / "meshes", "fork", threshold=0.03, max_convex_hull=16)

        # Port D angled sweeper finger collision mesh (unchanged physical geometry!)
        arm_d = trimesh.creation.box(extents=[0.078, 0.012, 0.012])
        arm_d.apply_translation([0.039, 0.0, 0.0])
        tip_d = trimesh.creation.box(extents=[0.012, 0.028, 0.022])
        tip_d.apply_translation([0.074, 0.0, -0.010])
        pusher_mesh = trimesh.util.concatenate([arm_d, tip_d])
        vis2, hulls2 = decompose_mesh_coacd(pusher_mesh, att1_dir / "meshes", "pusher", threshold=0.03, max_convex_hull=8)

        # Real LDraw LEGO Technic multi-color visual assemblies
        fork_ldraw = [
            # Pivot axle crossbar (2x 8L black axles -> Y[-56, +56]) + motor-hub coupling links
            ("3707.dat",  0,  (0.004,  0.024, 0.0), (0.0, 0.0, pi2), 1.0),
            ("3707.dat",  0,  (0.004, -0.024, 0.0), (0.0, 0.0, pi2), 1.0),
            ("3713.dat",  71, (0.004,  0.044, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("3713.dat",  71, (0.004, -0.044, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("32523.dat", 72, (0.002,  0.052, 0.0), (0.0, 0.0, pi2), 1.0),
            ("32523.dat", 72, (0.002, -0.052, 0.0), (0.0, 0.0, pi2), 1.0),
            # Magenta (124) 11L crossbar + Dark Bluish Gray (72) 11L stiffening bar (Y in [-44, +44])
            ("32525.dat", 124, (0.010, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("32525.dat", 72,  (0.018, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0),
            # Dark Bluish Gray 2x4 L-beam vertical drop struts at Y=+-36 (X[12, 28], Z[-28, +4])
            ("32140.dat", 72, (0.016,  0.036, 0.0), (-pi2, 0.0, 0.0), 1.0),
            ("32140.dat", 72, (0.016, -0.036, 0.0), (-pi2, 0.0, 0.0), 1.0),
            # Magenta 9L long forklift tines at Y=+-36, Z=-22 (X[12, 84])
            ("40490.dat", 124, (0.048,  0.036, -0.022), (0.0, 0.0, pi2), 1.0),
            ("40490.dat", 124, (0.048, -0.036, -0.022), (0.0, 0.0, pi2), 1.0),
            # Dark Bluish Gray 7L inner tine reinforcements
            ("32524.dat", 72, (0.044,  0.028, -0.022), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 72, (0.044, -0.028, -0.022), (0.0, 0.0, pi2), 1.0),
            # Black Technic friction pins & yellow end bushes
            ("2780.dat", 0, (0.016,  0.036, -0.022), (0.0, 0.0, pi2), 1.0),
            ("2780.dat", 0, (0.016, -0.036, -0.022), (0.0, 0.0, pi2), 1.0),
            ("2780.dat", 0, (0.068,  0.032, -0.022), (0.0, 0.0, pi2), 1.0),
            ("2780.dat", 0, (0.068, -0.032, -0.022), (0.0, 0.0, pi2), 1.0),
            ("3713.dat", 14, (0.080,  0.036, -0.022), (0.0, 0.0, 0.0), 1.0),
            ("3713.dat", 14, (0.080, -0.036, -0.022), (0.0, 0.0, 0.0), 1.0),
        ]
        pusher_ldraw = [
            # Pivot axle & gray bush
            ("32062.dat", 0, (0.0, 0.0, 0.0), (0.0, 0.0, pi2), 1.0),
            ("3713.dat", 71, (0.0, 0.008, 0.0), (0.0, 0.0, 0.0), 1.0),
            # Yellow 9L boom + Dark Gray 7L side stiffener
            ("40490.dat", 14, (0.040, 0.0,   0.0), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 72, (0.032, 0.008, 0.0), (0.0, 0.0, pi2), 1.0),
            # Black 2x4 L-beam drop + stacked Yellow 3L tip paddle (Y[-12, +12], Z[-20, 0])
            ("32140.dat", 0,  (0.072, 0.0,  0.000), (0.0, pi2, pi2), 1.0),
            ("32523.dat", 14, (0.074, 0.0, -0.016), (0.0, 0.0, 0.0), 1.0),
            ("32523.dat", 14, (0.074, 0.0, -0.008), (0.0, 0.0, 0.0), 1.0),
            # Black friction pins
            ("2780.dat", 0, (0.072, 0.0, -0.012), (0.0, 0.0, 0.0), 1.0),
            ("2780.dat", 0, (0.016, 0.0,  0.000), (0.0, 0.0, pi2), 1.0),
        ]
        ev_fork = _export_extra_visuals("fork_ldraw", fork_ldraw, att1_dir)
        ev_pusher = _export_extra_visuals("pusher_ldraw", pusher_ldraw, att1_dir)

        spec = {
            "name": "dual_fork_lifter",
            "visual_version": BUILTIN_ATTACHMENT_VERSION,
            "description": "LEGO Technic Magenta & Dark-Gray Forklift on Port C + Yellow Side Pusher on Port D",
            "parts": [
                {
                    "name": "fork_port_c",
                    "port": "C",
                    "mount_pos_m": [0.094, 0.0, 0.048],
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range_deg": [-75.0, 40.0],
                    "mass_kg": 0.068,
                    "visual_mesh": str(vis1.relative_to(att1_dir)),
                    "extra_visuals": ev_fork,
                    "collision_meshes": [str(h.relative_to(att1_dir)) for h in hulls1],
                    "rgba": [0.86, 0.18, 0.50, 1.0],
                    "friction": [0.70, 0.005, 0.0005],
                },
                {
                    "name": "pusher_port_d",
                    "port": "D",
                    "mount_pos_m": [0.094, -0.056, 0.062],
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range_deg": [-90.0, 60.0],
                    "mass_kg": 0.036,
                    "visual_mesh": str(vis2.relative_to(att1_dir)),
                    "extra_visuals": ev_pusher,
                    "collision_meshes": [str(h.relative_to(att1_dir)) for h in hulls2],
                    "rgba": [0.96, 0.78, 0.08, 1.0],
                    "friction": [0.65, 0.005, 0.0005],
                },
            ],
        }
        yp1.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        created.append(yp1)

    # 2. Wide Plow + Overhead Sweeper (Azure & Black Technic C-Plow Bumper + Orange/Yellow Overhead T-Bar Sweeper)
    att2_dir = out_root / "wide_plow_sweeper"
    yp2 = att2_dir / "attachment.yaml"
    if _needs_builtin_rebuild(yp2):
        # Exact concave C-shaped cargo plow collision mesh (unchanged physical geometry!)
        back = trimesh.creation.box(extents=[0.012, 0.156, 0.028])
        back.apply_translation([0.008, 0.0, 0.0])
        wing_l = trimesh.creation.box(extents=[0.052, 0.012, 0.028])
        wing_l.apply_translation([0.034, 0.072, 0.0])
        wing_r = trimesh.creation.box(extents=[0.052, 0.012, 0.028])
        wing_r.apply_translation([0.034, -0.072, 0.0])
        plow_mesh = trimesh.util.concatenate([back, wing_l, wing_r])
        vis_p, hulls_p = decompose_mesh_coacd(plow_mesh, att2_dir / "meshes", "plow", threshold=0.03, max_convex_hull=12)

        # Overhead T-bar sweeper collision mesh (unchanged physical geometry!)
        shaft = trimesh.creation.box(extents=[0.085, 0.012, 0.012])
        shaft.apply_translation([0.042, 0.0, 0.0])
        bar = trimesh.creation.box(extents=[0.012, 0.120, 0.014])
        bar.apply_translation([0.084, 0.0, 0.0])
        sweep_mesh = trimesh.util.concatenate([shaft, bar])
        vis_s, hulls_s = decompose_mesh_coacd(sweep_mesh, att2_dir / "meshes", "sweeper", threshold=0.03, max_convex_hull=10)

        plow_ldraw = [
            # Stacked 15L Medium Azure & Black Technic bumper beams (Y in [-60, +60], Z = -8, 0, +8)
            ("32278.dat", 322, (0.008, 0.0,  0.008), (0.0, 0.0, 0.0), 1.0),
            ("32278.dat", 0,   (0.008, 0.0,  0.000), (0.0, 0.0, 0.0), 1.0),
            ("32278.dat", 322, (0.008, 0.0, -0.008), (0.0, 0.0, 0.0), 1.0),
            # Smooth Black Technic Panel 11x2x3 (62531) centered across back face
            ("62531.dat", 0, (0.012, 0.0, -0.008), (0.0, 0.0, pi), 1.0),
            # Mirror-symmetric corner 2x4 Black L-beams wrapping Y=+-72 into forward wings
            ("32140.dat", 0, (0.008,  0.072,  0.008), (pi,  0.0, 0.0), 1.0),
            ("32140.dat", 0, (0.008, -0.072,  0.008), (0.0, 0.0, 0.0), 1.0),
            ("32140.dat", 0, (0.008,  0.072, -0.008), (pi,  0.0, 0.0), 1.0),
            ("32140.dat", 0, (0.008, -0.072, -0.008), (0.0, 0.0, 0.0), 1.0),
            # Left & Right forward wings (7L Medium Azure & Black Technic liftarms at Y=+-72, X[6, 62])
            ("32524.dat", 322, (0.034,  0.072,  0.008), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 0,   (0.034,  0.072,  0.000), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 322, (0.034,  0.072, -0.008), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 322, (0.034, -0.072,  0.008), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 0,   (0.034, -0.072,  0.000), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 322, (0.034, -0.072, -0.008), (0.0, 0.0, pi2), 1.0),
            # Vertical Dark Bluish Gray 7L stanchion tower rising to support the overhead sweeper pivot (Z=+48 mm)
            ("32524.dat", 72, (-0.004,  0.012, 0.024), (pi2, 0.0, pi2), 1.0),
            ("32524.dat", 72, (-0.004, -0.012, 0.024), (pi2, 0.0, pi2), 1.0),
            ("3713.dat",  71, (-0.004,  0.016, 0.048), (0.0, 0.0, 0.0), 1.0),
            ("3713.dat",  71, (-0.004, -0.016, 0.048), (0.0, 0.0, 0.0), 1.0),
            # Red quick-lock mounting pins & black wing-tip locking pins
            ("32054.dat", 4, (0.002,  0.024, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("32054.dat", 4, (0.002, -0.024, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("2780.dat",  0, (0.056,  0.072, 0.0), (0.0, pi2, 0.0), 1.0),
            ("2780.dat",  0, (0.056, -0.072, 0.0), (0.0, pi2, 0.0), 1.0),
        ]
        sweeper_ldraw = [
            # Pivot axle & 12T bevel gear hub
            ("32062.dat", 0, (0.0, 0.0,   0.0), (0.0, 0.0, pi2), 1.0),
            ("32270.dat", 0, (0.0, 0.008, 0.0), (0.0, 0.0, 0.0), 1.0),
            # Main boom: Orange 11L liftarm (X[-4, +84]) + Yellow 9L parallel stiffener
            ("32525.dat", 25, (0.040,  0.000, 0.0), (0.0, 0.0, pi2), 1.0),
            ("40490.dat", 14, (0.044, -0.008, 0.0), (0.0, 0.0, pi2), 1.0),
            # Wide T-Bar: Orange 15L Technic beam (Y in [-60, +60])
            ("32278.dat", 25, (0.084, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0),
            # Mirror-symmetric Yellow 2x4 L-beam gussets locking boom to T-bar
            ("32140.dat", 14, (0.080,  0.004, 0.008), (0.0, pi,  0.0), 1.0),
            ("32140.dat", 14, (0.080, -0.004, 0.008), (0.0, 0.0, pi),  1.0),
            # Black locking pins & light-gray end bushes
            ("2780.dat", 0,  (0.084,  0.024, 0.004), (0.0, pi2, 0.0), 1.0),
            ("2780.dat", 0,  (0.084, -0.024, 0.004), (0.0, pi2, 0.0), 1.0),
            ("3713.dat", 71, (0.084,  0.056, 0.000), (0.0, 0.0, 0.0), 1.0),
            ("3713.dat", 71, (0.084, -0.056, 0.000), (0.0, 0.0, 0.0), 1.0),
        ]
        ev_plow = _export_extra_visuals("plow_ldraw", plow_ldraw, att2_dir)
        ev_sweeper = _export_extra_visuals("sweeper_ldraw", sweeper_ldraw, att2_dir)

        spec2 = {
            "name": "wide_plow_sweeper",
            "visual_version": BUILTIN_ATTACHMENT_VERSION,
            "description": "LEGO Technic Azure & Black C-Plow Bumper + Orange/Yellow Overhead T-Bar Sweeper (Port C)",
            "parts": [
                {
                    "name": "front_plow",
                    "port": None,
                    "mount_pos_m": [0.092, 0.0, 0.024],
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range_deg": None,
                    "mass_kg": 0.055,
                    "visual_mesh": str(vis_p.relative_to(att2_dir)),
                    "extra_visuals": ev_plow,
                    "collision_meshes": [str(h.relative_to(att2_dir)) for h in hulls_p],
                    "rgba": [0.00, 0.66, 0.85, 1.0],
                    "friction": [0.55, 0.005, 0.0005],
                },
                {
                    "name": "overhead_sweeper_c",
                    "port": "C",
                    "mount_pos_m": [0.088, 0.0, 0.072],
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range_deg": [-100.0, 65.0],
                    "mass_kg": 0.042,
                    "visual_mesh": str(vis_s.relative_to(att2_dir)),
                    "extra_visuals": ev_sweeper,
                    "collision_meshes": [str(h.relative_to(att2_dir)) for h in hulls_s],
                    "rgba": [0.95, 0.55, 0.10, 1.0],
                    "friction": [0.65, 0.005, 0.0005],
                },
            ],
        }
        yp2.write_text(yaml.safe_dump(spec2, sort_keys=False), encoding="utf-8")
        created.append(yp2)

    # 3. Official SPIKE Prime Expansion (45681) Competition Ready ADB Dozer Blade & Lift Arm
    att3_dir = out_root / "adb_dozer_blade"
    yp3 = att3_dir / "attachment.yaml"
    if _needs_builtin_rebuild(yp3):
        # Exact wide dozer blade collision mesh (unchanged physical geometry!)
        arm_l = trimesh.creation.box(extents=[0.068, 0.010, 0.010])
        arm_l.apply_translation([0.034, 0.044, 0.0])
        arm_r = trimesh.creation.box(extents=[0.068, 0.010, 0.010])
        arm_r.apply_translation([0.034, -0.044, 0.0])
        blade_mid = trimesh.creation.box(extents=[0.010, 0.140, 0.036])
        blade_mid.apply_translation([0.070, 0.0, -0.014])
        cheek_l = trimesh.creation.box(extents=[0.028, 0.010, 0.036])
        cheek_l.apply_translation([0.082, 0.068, -0.014])
        cheek_r = trimesh.creation.box(extents=[0.028, 0.010, 0.036])
        cheek_r.apply_translation([0.082, -0.068, -0.014])
        dozer_mesh = trimesh.util.concatenate([arm_l, arm_r, blade_mid, cheek_l, cheek_r])
        vis_d, hulls_d = decompose_mesh_coacd(dozer_mesh, att3_dir / "meshes", "dozer", threshold=0.03, max_convex_hull=12)

        # Official ADB side lift arm collision mesh (unchanged physical geometry!)
        lift_bar = trimesh.creation.box(extents=[0.082, 0.012, 0.010])
        lift_bar.apply_translation([0.041, 0.0, 0.0])
        lift_hook = trimesh.creation.box(extents=[0.010, 0.024, 0.028])
        lift_hook.apply_translation([0.080, 0.0, -0.014])
        lift_mesh = trimesh.util.concatenate([lift_bar, lift_hook])
        vis_l, hulls_l = decompose_mesh_coacd(lift_mesh, att3_dir / "meshes", "lift", threshold=0.03, max_convex_hull=8)

        dozer_ldraw = [
            # Pivot axle crossbar (2x 8L black axles -> Y[-60, +60]) + gray bushes + 12T bevel gears
            ("3707.dat",  0,  (0.004,  0.028, 0.0), (0.0, 0.0, pi2), 1.0),
            ("3707.dat",  0,  (0.004, -0.028, 0.0), (0.0, 0.0, pi2), 1.0),
            ("3713.dat",  71, (0.004,  0.052, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("3713.dat",  71, (0.004, -0.052, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("32270.dat", 0,  (0.004,  0.036, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("32270.dat", 0,  (0.004, -0.036, 0.0), (0.0, 0.0, 0.0), 1.0),
            # Left & Right 9L Medium Azure push liftarms (X[-2, +70], Y=+-44) + Dark Gray 7L inner braces
            ("40490.dat", 322, (0.034,  0.044, 0.0), (0.0, 0.0, pi2), 1.0),
            ("40490.dat", 322, (0.034, -0.044, 0.0), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 72,  (0.034,  0.036, 0.0), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 72,  (0.034, -0.036, 0.0), (0.0, 0.0, pi2), 1.0),
            # Black 3x5 L-beam drop struts connecting push arms (Z=0) down to bottom blade rail (Z=-24)
            ("32526.dat", 0, (0.066,  0.044, 0.0), (0.0, pi2, pi2), 1.0),
            ("32526.dat", 0, (0.066, -0.044, 0.0), (0.0, pi2, pi2), 1.0),
            # Wide smooth Medium Azure Technic Panels 7x2x3 (24119) forming the curved dozer scoop (Y[-56, +56])
            ("24119.dat", 322, (0.074,  0.028, -0.020), (0.0, 0.0, pi), 1.0),
            ("24119.dat", 322, (0.074, -0.028, -0.020), (0.0, 0.0, pi), 1.0),
            # Top & Bottom Black 15L scraper / header backing beams (Y[-60, +60])
            ("32278.dat", 0, (0.066, 0.0,  0.000), (0.0, 0.0, 0.0), 1.0),
            ("32278.dat", 0, (0.066, 0.0, -0.028), (0.0, 0.0, 0.0), 1.0),
            # Forward side cheeks at Y=+-64..72: Black 2x4 L-beams + Medium Azure 2x4 L-beams (Z[-28, +4])
            ("32140.dat", 0,   (0.070,  0.064, -0.024), (pi2, 0.0, 0.0), 1.0),
            ("32140.dat", 0,   (0.070, -0.064, -0.024), (pi2, 0.0, 0.0), 1.0),
            ("32140.dat", 322, (0.078,  0.072, -0.024), (pi2, 0.0, 0.0), 1.0),
            ("32140.dat", 322, (0.078, -0.072, -0.024), (pi2, 0.0, 0.0), 1.0),
            # Black Technic friction pins & red accent lock pins
            ("2780.dat",  0, (0.066,  0.044, -0.008), (0.0, 0.0, pi2), 1.0),
            ("2780.dat",  0, (0.066, -0.044, -0.008), (0.0, 0.0, pi2), 1.0),
            ("32054.dat", 4, (0.078,  0.068, -0.012), (0.0, 0.0, 0.0), 1.0),
            ("32054.dat", 4, (0.078, -0.068, -0.012), (0.0, 0.0, 0.0), 1.0),
        ]
        lift_ldraw = [
            # Pivot axle & light-gray bush
            ("32062.dat", 0,  (0.0, 0.0,   0.0), (0.0, 0.0, pi2), 1.0),
            ("3713.dat",  71, (0.0, 0.008, 0.0), (0.0, 0.0, 0.0), 1.0),
            # Yellow 11L main boom + Dark Gray 7L side stiffener
            ("32525.dat", 14, (0.040, 0.0,   0.0), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 72, (0.032, 0.008, 0.0), (0.0, 0.0, pi2), 1.0),
            # Yellow 3x5 L-beam hook dropping down at X=80 to Z=-28
            ("32526.dat", 14, (0.080, 0.0, 0.0), (0.0, pi2, pi2), 1.0),
            # Black 3L crossbar finger at hook tip (Y[-12, +12], Z=-24)
            ("32523.dat", 0, (0.080, 0.0, -0.024), (0.0, 0.0, 0.0), 1.0),
            # Red stop half-bush & black friction pins
            ("4265c.dat", 4, (0.080, 0.008, -0.024), (0.0, 0.0, 0.0), 1.0),
            ("2780.dat",  0, (0.072, 0.0,   0.000), (0.0, 0.0, pi2), 1.0),
            ("2780.dat",  0, (0.016, 0.0,   0.000), (0.0, 0.0, pi2), 1.0),
        ]
        ev_dozer = _export_extra_visuals("dozer_ldraw", dozer_ldraw, att3_dir)
        ev_lift = _export_extra_visuals("lift_ldraw", lift_ldraw, att3_dir)

        spec3 = {
            "name": "adb_dozer_blade",
            "visual_version": BUILTIN_ATTACHMENT_VERSION,
            "description": "Official SPIKE Prime Expansion (45681) ADB Competition Ready Technic Dozer Blade (Port C) + Yellow Lift Arm (Port D)",
            "parts": [
                {
                    "name": "adb_dozer_c",
                    "port": "C",
                    "mount_pos_m": [0.086, 0.0, 0.046],
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range_deg": [-70.0, 35.0],
                    "mass_kg": 0.072,
                    "visual_mesh": str(vis_d.relative_to(att3_dir)),
                    "extra_visuals": ev_dozer,
                    "collision_meshes": [str(h.relative_to(att3_dir)) for h in hulls_d],
                    "rgba": [0.00, 0.68, 0.86, 1.0],
                    "friction": [0.60, 0.005, 0.0005],
                },
                {
                    "name": "adb_lift_d",
                    "port": "D",
                    "mount_pos_m": [0.086, -0.056, 0.056],
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range_deg": [-95.0, 55.0],
                    "mass_kg": 0.038,
                    "visual_mesh": str(vis_l.relative_to(att3_dir)),
                    "extra_visuals": ev_lift,
                    "collision_meshes": [str(h.relative_to(att3_dir)) for h in hulls_l],
                    "rgba": [0.96, 0.80, 0.08, 1.0],
                    "friction": [0.65, 0.005, 0.0005],
                },
            ],
        }
        yp3.write_text(yaml.safe_dump(spec3, sort_keys=False), encoding="utf-8")
        created.append(yp3)

    # 4. Precision Loop Hook Spear (M04 hollow loops & M12 support tie) on Port C + Side Finger on Port D
    att4_dir = out_root / "loop_hook_spear"
    yp4 = att4_dir / "attachment.yaml"
    if _needs_builtin_rebuild(yp4):
        collar = trimesh.creation.box(extents=[0.012, 0.040, 0.012])
        collar.apply_translation([0.006, 0.0, 0.0])
        shaft = trimesh.creation.box(extents=[0.092, 0.010, 0.010])
        shaft.apply_translation([0.046, 0.0, 0.0])
        barb = trimesh.creation.box(extents=[0.010, 0.010, 0.018])
        barb.apply_translation([0.090, 0.0, 0.008])
        spear_mesh = trimesh.util.concatenate([collar, shaft, barb])
        vis_sp, hulls_sp = decompose_mesh_coacd(spear_mesh, att4_dir / "meshes", "spear", threshold=0.025, max_convex_hull=10)

        f_arm = trimesh.creation.box(extents=[0.068, 0.010, 0.010])
        f_arm.apply_translation([0.034, 0.0, 0.0])
        f_tip = trimesh.creation.box(extents=[0.010, 0.020, 0.020])
        f_tip.apply_translation([0.068, 0.0, -0.008])
        finger_mesh = trimesh.util.concatenate([f_arm, f_tip])
        vis_fg, hulls_fg = decompose_mesh_coacd(finger_mesh, att4_dir / "meshes", "finger", threshold=0.025, max_convex_hull=8)

        spear_ldraw = [
            # Pivot axle & bushes
            ("32062.dat", 0, (0.004, 0.0, 0.0), (0.0, 0.0, pi2), 1.0),
            ("3713.dat", 71, (0.004, 0.016, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("3713.dat", 71, (0.004, -0.016, 0.0), (0.0, 0.0, 0.0), 1.0),
            # Compact Dark Bluish Gray base collar (5L)
            ("32523.dat", 72, (0.006, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0),
            # Narrow Lime 11L spear shaft + Black 3L upturned tip barb
            ("32525.dat", 27, (0.044, 0.0, 0.0), (0.0, 0.0, pi2), 1.0),
            ("32523.dat", 0, (0.088, 0.0, 0.008), (pi2, 0.0, 0.0), 1.0),
            ("2780.dat", 0, (0.016, 0.0, 0.0), (0.0, 0.0, pi2), 1.0),
            ("2780.dat", 0, (0.086, 0.0, 0.0), (0.0, 0.0, pi2), 1.0),
        ]
        finger_ldraw = [
            ("32062.dat", 0, (0.0, 0.0, 0.0), (0.0, 0.0, pi2), 1.0),
            ("3713.dat", 71, (0.0, 0.008, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("32524.dat", 14, (0.032, 0.0, 0.0), (0.0, 0.0, pi2), 1.0),
            ("32140.dat", 0, (0.064, 0.0, 0.0), (0.0, pi2, pi2), 1.0),
            ("32523.dat", 14, (0.068, 0.0, -0.010), (0.0, 0.0, 0.0), 1.0),
            ("2780.dat", 0, (0.064, 0.0, -0.008), (0.0, 0.0, pi2), 1.0),
        ]
        ev_spear = _export_extra_visuals("spear_ldraw", spear_ldraw, att4_dir)
        ev_finger = _export_extra_visuals("finger_ldraw", finger_ldraw, att4_dir)

        spec4 = {
            "name": "loop_hook_spear",
            "visual_version": BUILTIN_ATTACHMENT_VERSION,
            "description": "Precision LEGO Technic Narrow Loop Spear (Port C) for M04/M12 + Side Lever Finger (Port D)",
            "parts": [
                {
                    "name": "spear_port_c",
                    "port": "C",
                    "mount_pos_m": [0.094, 0.0, 0.052],
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range_deg": [-75.0, 45.0],
                    "mass_kg": 0.044,
                    "visual_mesh": str(vis_sp.relative_to(att4_dir)),
                    "extra_visuals": ev_spear,
                    "collision_meshes": [str(h.relative_to(att4_dir)) for h in hulls_sp],
                    "rgba": [0.58, 0.85, 0.16, 1.0],
                    "friction": [0.72, 0.005, 0.0005],
                },
                {
                    "name": "finger_port_d",
                    "port": "D",
                    "mount_pos_m": [0.090, -0.056, 0.058],
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range_deg": [-90.0, 55.0],
                    "mass_kg": 0.030,
                    "visual_mesh": str(vis_fg.relative_to(att4_dir)),
                    "extra_visuals": ev_finger,
                    "collision_meshes": [str(h.relative_to(att4_dir)) for h in hulls_fg],
                    "rgba": [0.96, 0.80, 0.08, 1.0],
                    "friction": [0.65, 0.005, 0.0005],
                },
            ],
        }
        yp4.write_text(yaml.safe_dump(spec4, sort_keys=False), encoding="utf-8")
        created.append(yp4)

    # 5. Seed Collector Tray (M14-doorway-sized open-floor U-corral + motorized Port C retention gate)
    att5_dir = out_root / "seed_collector_tray"
    yp5 = att5_dir / "attachment.yaml"
    if _needs_builtin_rebuild(yp5):
        c_back = trimesh.creation.box(extents=[0.010, 0.074, 0.026])
        c_back.apply_translation([0.006, 0.0, 0.0])
        c_l = trimesh.creation.box(extents=[0.066, 0.008, 0.026])
        c_l.apply_translation([0.038, 0.033, 0.0])
        c_r = trimesh.creation.box(extents=[0.066, 0.008, 0.026])
        c_r.apply_translation([0.038, -0.033, 0.0])
        corral_mesh = trimesh.util.concatenate([c_back, c_l, c_r])
        vis_cr, hulls_cr = decompose_mesh_coacd(corral_mesh, att5_dir / "meshes", "corral", threshold=0.025, max_convex_hull=12)

        g_arm_l = trimesh.creation.box(extents=[0.076, 0.008, 0.010])
        g_arm_l.apply_translation([0.038, 0.034, 0.0])
        g_arm_r = trimesh.creation.box(extents=[0.076, 0.008, 0.010])
        g_arm_r.apply_translation([0.038, -0.034, 0.0])
        g_str_l = trimesh.creation.box(extents=[0.008, 0.008, 0.034])
        g_str_l.apply_translation([0.074, 0.034, -0.014])
        g_str_r = trimesh.creation.box(extents=[0.008, 0.008, 0.034])
        g_str_r.apply_translation([0.074, -0.034, -0.014])
        g_bar = trimesh.creation.box(extents=[0.008, 0.074, 0.014])
        g_bar.apply_translation([0.074, 0.0, -0.028])
        gate_mesh = trimesh.util.concatenate([g_arm_l, g_arm_r, g_str_l, g_str_r, g_bar])
        vis_gt, hulls_gt = decompose_mesh_coacd(gate_mesh, att5_dir / "meshes", "gate", threshold=0.025, max_convex_hull=14)

        corral_ldraw = [
            # Rear 9L Azure/Black bumper wall (Y in [-36, +36])
            ("40490.dat", 322, (0.006, 0.0, 0.008), (0.0, 0.0, 0.0), 1.0),
            ("40490.dat", 0, (0.006, 0.0, 0.000), (0.0, 0.0, 0.0), 1.0),
            ("40490.dat", 322, (0.006, 0.0, -0.008), (0.0, 0.0, 0.0), 1.0),
            # Twin 7L side corral walls (Y=+-33, X in [6, 70] -> 74 mm outer width slides into M14's 82 mm doorway)
            ("32524.dat", 322, (0.038, 0.033, 0.008), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 0, (0.038, 0.033, 0.000), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 322, (0.038, 0.033, -0.008), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 322, (0.038, -0.033, 0.008), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 0, (0.038, -0.033, 0.000), (0.0, 0.0, pi2), 1.0),
            ("32524.dat", 322, (0.038, -0.033, -0.008), (0.0, 0.0, pi2), 1.0),
            # Quick-lock red pins & black locking pins
            ("32054.dat", 4, (0.002, 0.020, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("32054.dat", 4, (0.002, -0.020, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("2780.dat", 0, (0.062, 0.033, 0.0), (0.0, pi2, 0.0), 1.0),
            ("2780.dat", 0, (0.062, -0.033, 0.0), (0.0, pi2, 0.0), 1.0),
        ]
        gate_ldraw = [
            # Pivot axle crossbar
            ("3707.dat", 0, (0.002, 0.0, 0.0), (0.0, 0.0, pi2), 1.0),
            ("3713.dat", 71, (0.002, 0.024, 0.0), (0.0, 0.0, 0.0), 1.0),
            ("3713.dat", 71, (0.002, -0.024, 0.0), (0.0, 0.0, 0.0), 1.0),
            # Twin Orange 9L overhead gate arms at Y=+-34
            ("40490.dat", 25, (0.038, 0.034, 0.0), (0.0, 0.0, pi2), 1.0),
            ("40490.dat", 25, (0.038, -0.034, 0.0), (0.0, 0.0, pi2), 1.0),
            # Twin Yellow 3x5 L-beam front drop struts
            ("32526.dat", 14, (0.074, 0.034, 0.0), (0.0, pi2, pi2), 1.0),
            ("32526.dat", 14, (0.074, -0.034, 0.0), (0.0, pi2, pi2), 1.0),
            # Orange 9L front retention bar (closes U-corral mouth at 0 deg)
            ("40490.dat", 25, (0.074, 0.0, -0.028), (0.0, 0.0, 0.0), 1.0),
            ("2780.dat", 0, (0.074, 0.034, -0.028), (0.0, 0.0, pi2), 1.0),
            ("2780.dat", 0, (0.074, -0.034, -0.028), (0.0, 0.0, pi2), 1.0),
        ]
        ev_corral = _export_extra_visuals("corral_ldraw", corral_ldraw, att5_dir)
        ev_gate = _export_extra_visuals("gate_ldraw", gate_ldraw, att5_dir)

        spec5 = {
            "name": "seed_collector_tray",
            "visual_version": BUILTIN_ATTACHMENT_VERSION,
            "description": "M14-Doorway-Sized Open-Floor U-Corral + Motorized Port C Trapdoor Gate for Multi-Seed Delivery",
            "parts": [
                {
                    "name": "seed_corral",
                    "port": None,
                    "mount_pos_m": [0.092, 0.0, 0.022],
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range_deg": None,
                    "mass_kg": 0.050,
                    "visual_mesh": str(vis_cr.relative_to(att5_dir)),
                    "extra_visuals": ev_corral,
                    "collision_meshes": [str(h.relative_to(att5_dir)) for h in hulls_cr],
                    "rgba": [0.00, 0.66, 0.85, 1.0],
                    "friction": [0.50, 0.005, 0.0005],
                },
                {
                    "name": "keeper_gate_c",
                    "port": "C",
                    "mount_pos_m": [0.090, 0.0, 0.054],
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range_deg": [-85.0, 35.0],
                    "mass_kg": 0.038,
                    "visual_mesh": str(vis_gt.relative_to(att5_dir)),
                    "extra_visuals": ev_gate,
                    "collision_meshes": [str(h.relative_to(att5_dir)) for h in hulls_gt],
                    "rgba": [0.95, 0.55, 0.10, 1.0],
                    "friction": [0.60, 0.005, 0.0005],
                },
            ],
        }
        yp5.write_text(yaml.safe_dump(spec5, sort_keys=False), encoding="utf-8")
        created.append(yp5)

    return created
