"""Tests for BrickLink Studio (.io) and LDraw (.mpd/.ldr) 3D mesh + CoACD MuJoCo pipeline."""

from __future__ import annotations

import zipfile
from pathlib import Path

import mujoco
import numpy as np
import pytest

from fll_sim.cad.importer import load_attachment_spec
from fll_sim.cad.ldraw import (
    LDU_TO_METERS,
    PART_CATALOG,
    import_studio_attachment,
    ldraw_to_submodel_meshes,
)
from fll_sim.engine import build_scene
from fll_sim.spike_hal import SpikeHAL


def _write_studio_io(io_path: Path, model_ldr_text: str, entry_name: str = "model.ldr") -> Path:
    """Creates a synthetic BrickLink Studio .io ZIP archive containing an LDraw model."""
    with zipfile.ZipFile(io_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(entry_name, model_ldr_text)
        zf.writestr("thumbnail.png", b"\x89PNG\r\n\x1a\n")
    return io_path


def test_studio_io_dimensions_up_axis_and_mass(tmp_path: Path):
    """Verifies LDU->meter scaling, LDraw -Y -> MuJoCo +Z up conversion, and LEGO gram mass."""
    # Single 11m Technic beam (32525.dat: 220x20x20 LDU = 88x8x8 mm, 4.2g) raised by 100 LDU (-Y up)
    # plus 7m Technic beam (32524.dat: 140x20x20 LDU = 56x8x8 mm, 2.6g)
    # plus 5x7 Open Frame (64179.dat: 100x20x140 LDU = 40x8x56 mm, 5.4g)
    # plus 8L Axle (3707.dat: dia 12 LDU, len 160 LDU = 64 mm, 1.05g)
    ldr = "\n".join(
        [
            "0 Name: studio_fork_test.ldr",
            "1 71 0 -100 0 1 0 0 0 1 0 0 0 1 32525.dat",
            "1 4 0 0 40 1 0 0 0 1 0 0 0 1 32524.dat",
            "1 1 60 0 0 1 0 0 0 1 0 0 0 1 64179.dat",
            "1 0 0 0 0 1 0 0 0 1 0 0 0 1 3707.dat",
        ]
    )
    io_path = _write_studio_io(tmp_path / "studio_fork.io", ldr)

    # Pass a non-existent ldraw_dir to guarantee Mode 2 (zero-dependency built-in catalog)
    submodels = ldraw_to_submodel_meshes(io_path, ldraw_dir=tmp_path / "no_ldraw")
    assert list(submodels.keys()) == ["studio_fork"]

    mesh, mass_kg, part_count = submodels["studio_fork"]
    assert part_count == 4
    assert len(mesh.vertices) > 20
    assert len(mesh.faces) > 20

    # Expected LEGO mass: 4.2 + 2.6 + 5.4 + 1.05 = 13.25 g = 0.01325 kg
    expected_kg = (
        PART_CATALOG["32525"].grams
        + PART_CATALOG["32524"].grams
        + PART_CATALOG["64179"].grams
        + PART_CATALOG["3707"].grams
    ) / 1000.0
    assert mass_kg == pytest.approx(expected_kg, rel=1e-4)

    # Check meter-scale bounds and LDraw -Y -> MuJoCo +Z conversion:
    # 32525.dat at y=-100 LDU (half-height 10 LDU) reaches y=-110 LDU -> MuJoCo z = +110 * 0.0004 = +0.044 m
    # 3707.dat along LDraw Y (len 160 LDU -> y in [-80, +80]) reaches z in [-0.032, +0.032] m
    # 32525.dat along X in [-110, +110] and 64179.dat at x=60 with half-width 50 -> X in [-110, +110] = 0.088 m
    bounds = mesh.bounds  # [[min_x, min_y, min_z], [max_x, max_y, max_z]]
    extents = bounds[1] - bounds[0]
    assert extents[0] == pytest.approx(220 * LDU_TO_METERS, abs=1e-4)  # 0.088 m
    assert bounds[1][2] == pytest.approx(110 * LDU_TO_METERS, abs=1e-4)  # +0.044 m (+Z up!)
    assert bounds[0][2] == pytest.approx(-80 * LDU_TO_METERS, abs=1e-4)  # -0.032 m


def test_mpd_nested_submodels_and_4x4_transforms(tmp_path: Path):
    """Verifies multi-submodel .mpd parsing with 3-level nesting, rotations, and reflections."""
    mpd = "\n".join(
        [
            "0 FILE assembly.ldr",
            "1 1 0 0 0 1 0 0 0 1 0 0 0 1 frame_bumper.ldr",
            "1 71 40 -20 0 1 0 0 0 1 0 0 0 1 fork_arm.ldr",
            # Rotate pusher_arm 90 deg around LDraw Y (X -> -Z, Z -> X) and translate to (20, -40, 60)
            "1 14 20 -40 60 0 0 1 0 1 0 -1 0 0 pusher_arm.ldr",
            "",
            "0 FILE frame_bumper.ldr",
            "1 1 0 0 0 1 0 0 0 1 0 0 0 1 64179.dat",
            "",
            "0 FILE fork_arm.ldr",
            "1 71 0 0 0 1 0 0 0 1 0 0 0 1 32524.dat",
            # Two nested tine_tip instances (one mirrored with det = -1 to test winding flip)
            "1 4 60 0 40 1 0 0 0 1 0 0 0 1 tine_tip.ldr",
            "1 4 60 0 -40 1 0 0 0 1 0 0 0 -1 tine_tip.ldr",
            "",
            "0 FILE tine_tip.ldr",
            "1 4 0 0 0 1 0 0 0 1 0 0 0 1 32523.dat",
            "1 0 20 0 0 1 0 0 0 1 0 0 0 1 3707.dat",
            "",
            "0 FILE pusher_arm.ldr",
            "1 14 0 0 0 1 0 0 0 1 0 0 0 1 32525.dat",
            "1 72 0 0 20 1 0 0 0 1 0 0 0 1 32526.dat",
        ]
    )
    mpd_path = tmp_path / "bioglow_rig.mpd"
    mpd_path.write_text(mpd, encoding="utf-8")

    submodels = ldraw_to_submodel_meshes(mpd_path, ldraw_dir=tmp_path / "no_ldraw")

    # tine_tip is nested inside fork_arm and must NOT appear as a separate top-level submodel
    assert set(submodels.keys()) == {"frame_bumper", "fork_arm", "pusher_arm"}

    # 1. frame_bumper: 1 x 64179 (5x7 frame = 0.040m x 0.056m x 0.008m, 5.4g)
    frame_mesh, frame_kg, frame_cnt = submodels["frame_bumper"]
    assert frame_cnt == 1
    assert frame_kg == pytest.approx(5.4 / 1000.0, rel=1e-4)
    assert np.allclose(frame_mesh.extents, [0.040, 0.056, 0.008], atol=1e-4)

    # 2. fork_arm: 1 x 32524 (2.6g) + 2 x (32523 (1.1g) + 3707 (1.05g)) = 5 parts, 6.9g
    fork_mesh, fork_kg, fork_cnt = submodels["fork_arm"]
    assert fork_cnt == 5
    assert fork_kg == pytest.approx((2.6 + 2 * (1.1 + 1.05)) / 1000.0, rel=1e-4)
    # fork_arm is translated by (40, -20, 0) LDU -> (+0.016, 0, +0.008) m;
    # nested tine_tip is at local (60, 0, +-40) -> world x = 100 LDU (0.040m), y = +-40 LDU (+-0.016m)
    assert fork_mesh.bounds[1][0] >= (100 + 30) * LDU_TO_METERS - 1e-4
    assert fork_mesh.bounds[0][1] <= (-40 - 10) * LDU_TO_METERS + 1e-4
    assert fork_mesh.bounds[1][1] >= (40 + 10) * LDU_TO_METERS - 1e-4

    # 3. pusher_arm: 32525 (220 LDU along local X) rotated 90 deg around LDraw Y -> along LDraw Z -> MuJoCo Y!
    pusher_mesh, pusher_kg, pusher_cnt = submodels["pusher_arm"]
    assert pusher_cnt == 2
    assert pusher_kg == pytest.approx((4.2 + 2.4) / 1000.0, rel=1e-4)
    # After 90 deg Y rotation, 220 LDU beam spans 0.088 m along MuJoCo Y axis
    assert pusher_mesh.extents[1] >= 220 * LDU_TO_METERS - 1e-4
    # Translated by y=-40 LDU -> MuJoCo z center at +0.016 m
    assert pusher_mesh.centroid[2] == pytest.approx(40 * LDU_TO_METERS, abs=1e-3)


def test_local_ldraw_library_dat_triangulation_mode(tmp_path: Path):
    """Verifies Mode 1: recursive triangulation of real LDraw .dat triangles (3) and quads (4)."""
    ldraw_root = tmp_path / "ldraw"
    (ldraw_root / "parts" / "s").mkdir(parents=True)

    # Create a closed 40x20x20 LDU prism in parts/s/custom_bar_sub.dat using type 3 & type 4 lines
    sub_dat = "\n".join(
        [
            "0 Custom Subfile Prism",
            # Top (-Y = -10) and Bottom (+Y = +10) quads
            "4 16 -20 -10 -10  20 -10 -10  20 -10 10  -20 -10 10",
            "4 16 -20 10 10   20 10 10   20 10 -10  -20 10 -10",
            # Front (+Z = +10) and Back (-Z = -10) quads
            "4 16 -20 -10 10  20 -10 10  20 10 10  -20 10 10",
            "4 16 20 -10 -10  -20 -10 -10  -20 10 -10  20 10 -10",
            # Left (-X = -20) as two type-3 triangles
            "3 16 -20 -10 -10  -20 -10 10  -20 10 10",
            "3 16 -20 -10 -10  -20 10 10   -20 10 -10",
            # Right (+X = +20) quad
            "4 16 20 -10 10  20 -10 -10  20 10 -10  20 10 10",
        ]
    )
    (ldraw_root / "parts" / "s" / "custom_bar_sub.dat").write_text(sub_dat, encoding="utf-8")

    # Parent part scales subfile 2x along X (80x20x20 LDU = 0.032 x 0.008 x 0.008 m)
    part_dat = "\n".join(
        [
            "0 Custom Test Part",
            "1 16 0 0 0 2 0 0 0 1 0 0 0 1 s\\custom_bar_sub.dat",
        ]
    )
    (ldraw_root / "parts" / "99999.dat").write_text(part_dat, encoding="utf-8")

    ldr_path = tmp_path / "lib_model.ldr"
    ldr_path.write_text("1 71 0 0 0 1 0 0 0 1 0 0 0 1 99999.dat\n", encoding="utf-8")

    submodels = ldraw_to_submodel_meshes(ldr_path, ldraw_dir=ldraw_root)
    mesh, mass_kg, part_count = submodels["lib_model"]
    assert part_count == 1
    assert mass_kg > 0.0
    assert len(mesh.faces) == 12  # 5 quads (10 tris) + 2 tris = 12 triangles
    assert np.allclose(mesh.extents, [80 * LDU_TO_METERS, 20 * LDU_TO_METERS, 20 * LDU_TO_METERS], atol=1e-5)


def test_import_studio_io_to_coacd_and_step_mujoco(tmp_path: Path):
    """End-to-end: BrickLink Studio .io -> CoACD hulls + attachment.yaml -> MuJoCo simulation."""
    # Build a concave U-shaped Technic fork in BrickLink Studio .io format
    ldr = "\n".join(
        [
            "0 Name: studio_lifter.ldr",
            # Crossbar (7m beam along Z via 90 deg Y rotation)
            "1 71 20 0 0 0 0 1 0 1 0 -1 0 0 32524.dat",
            # Left & right tines (11m beams along +X at z = +-40 LDU)
            "1 4 110 10 40 1 0 0 0 1 0 0 0 1 32525.dat",
            "1 4 110 10 -40 1 0 0 0 1 0 0 0 1 32525.dat",
            # Reinforcing 5x7 open frame
            "1 1 70 -10 0 1 0 0 0 1 0 0 0 1 64179.dat",
            # Axle pin shaft
            "1 0 20 0 0 1 0 0 0 1 0 0 0 1 3707.dat",
        ]
    )
    io_path = _write_studio_io(tmp_path / "studio_lifter.io", ldr)

    yaml_path = import_studio_attachment(
        io_or_mpd_path=io_path,
        name="studio_lifter_test",
        out_root=tmp_path / "attachments",
        ldraw_dir=tmp_path / "no_ldraw",
    )
    assert yaml_path.exists()

    spec = load_attachment_spec(yaml_path)
    assert len(spec.parts) == 1
    assert spec.parts[0].port == "C"
    assert spec.parts[0].visual_mesh is not None and spec.parts[0].visual_mesh.exists()
    assert len(spec.parts[0].collision_meshes) >= 1
    assert all(hp.exists() for hp in spec.parts[0].collision_meshes)

    # Load directly into MuJoCo BIOGLOW scene and actuate Port C cleanly
    scene = build_scene(attachment=yaml_path, missions=["M01"])
    hal = SpikeHAL(scene)
    hal.motor_start_direction("C", "clockwise", speed_pct=45.0)
    for _ in range(400):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
    assert np.all(np.isfinite(scene.data.qpos))
    assert np.all(np.isfinite(scene.data.qvel))
    assert abs(hal.motor_degree_counted("C")) > 10.0


def test_import_multi_submodel_mpd_with_port_map_in_mujoco(tmp_path: Path):
    """End-to-end: multi-submodel .mpd -> rigid bumper + Port C & D CoACD arms -> MuJoCo step."""
    mpd = "\n".join(
        [
            "0 FILE full_attachment.ldr",
            "1 1 0 0 0 1 0 0 0 1 0 0 0 1 front_frame.ldr",
            "1 71 0 0 0 1 0 0 0 1 0 0 0 1 left_fork.ldr",
            "1 14 0 0 0 1 0 0 0 1 0 0 0 1 right_sweeper.ldr",
            "",
            "0 FILE front_frame.ldr",
            "1 1 20 0 0 1 0 0 0 1 0 0 0 1 64179.dat",
            "",
            "0 FILE left_fork.ldr",
            "1 71 70 0 20 1 0 0 0 1 0 0 0 1 32524.dat",
            "1 71 70 0 -20 1 0 0 0 1 0 0 0 1 32524.dat",
            "1 0 120 0 0 1 0 0 0 1 0 0 0 1 3707.dat",
            "",
            "0 FILE right_sweeper.ldr",
            "1 14 110 0 0 1 0 0 0 1 0 0 0 1 32525.dat",
            "1 14 180 0 0 1 0 0 0 1 0 0 0 1 32526.dat",
        ]
    )
    mpd_path = tmp_path / "dual_studio_rig.mpd"
    mpd_path.write_text(mpd, encoding="utf-8")

    yaml_path = import_studio_attachment(
        io_or_mpd_path=mpd_path,
        name="dual_studio_rig",
        port_map={
            "front_frame": None,
            "left_fork": "C",
            "right_sweeper": "D",
        },
        out_root=tmp_path / "attachments",
        ldraw_dir=tmp_path / "no_ldraw",
    )
    assert yaml_path.exists()

    spec = load_attachment_spec(yaml_path)
    ports_by_name = {p.name: p.port for p in spec.parts}
    assert ports_by_name == {"front_frame": None, "left_fork": "C", "right_sweeper": "D"}
    for part in spec.parts:
        assert part.visual_mesh is not None and part.visual_mesh.exists()
        assert len(part.collision_meshes) >= 1

    # Load into MuJoCo and drive both Port C and Port D motors simultaneously
    scene = build_scene(attachment=yaml_path, missions=["M01", "M02"])
    hal = SpikeHAL(scene)
    hal.motor_start_direction("C", "counterclockwise", speed_pct=40.0)
    hal.motor_start_direction("D", "clockwise", speed_pct=40.0)
    for _ in range(400):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)

    assert np.all(np.isfinite(scene.data.qpos))
    assert np.all(np.isfinite(scene.data.qvel))
    assert abs(hal.motor_degree_counted("C")) > 10.0
    assert abs(hal.motor_degree_counted("D")) > 10.0


def test_builtin_catalog_spike_prime_and_technic_families(tmp_path: Path):
    """Verifies SPIKE Prime electronics, 56/88mm wheels, frames, angular beams, gears, bricks, plates."""
    part_ids = [
        "32523.dat",   # 3m beam
        "32278.dat",   # 15m beam
        "39794.dat",   # 7x11 open frame
        "39790.dat",   # 11x15 open frame
        "32348.dat",   # 4x4 53.5 deg bent beam
        "3001.dat",    # 2x4 brick
        "3020.dat",    # 2x4 plate
        "3648.dat",    # 24T gear
        "49295.dat",   # 56mm SPIKE wheel
        "49294.dat",   # 88mm SPIKE wheel
        "67718.dat",   # SPIKE Prime Hub
        "54696.dat",   # SPIKE Medium Motor
        "54675.dat",   # SPIKE Large Motor
        "37308.dat",   # SPIKE Color Sensor
        "37316.dat",   # SPIKE Distance Sensor
        "37312.dat",   # SPIKE Force Sensor
        "unknown_part_xyz.dat",  # Graceful fallback
    ]
    lines = [f"1 15 {idx * 300} 0 0 1 0 0 0 1 0 0 0 1 {pid}" for idx, pid in enumerate(part_ids)]
    ldr_path = tmp_path / "spike_catalog_check.ldr"
    ldr_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    submodels = ldraw_to_submodel_meshes(ldr_path, ldraw_dir=tmp_path / "no_ldraw")
    mesh, mass_kg, part_count = submodels["spike_catalog_check"]
    assert part_count == len(part_ids)
    assert len(mesh.vertices) > 100
    assert len(mesh.faces) > 100
    # Hub (210g) + Large Motor (82g) + Medium Motor (58g) + Sensors (86g) + Wheels (54.5g) + frames/parts > 0.50 kg
    assert 0.50 < mass_kg < 0.70

    # Verify individual wheel diameters (56 mm and 88 mm) directly via single-part .ldr
    w56_path = tmp_path / "w56.ldr"
    w56_path.write_text("1 0 0 0 0 1 0 0 0 1 0 0 0 1 49295.dat\n", encoding="utf-8")
    w56_mesh, w56_kg, _ = ldraw_to_submodel_meshes(w56_path, ldraw_dir=tmp_path / "no_ldraw")["w56"]
    assert max(w56_mesh.extents) == pytest.approx(0.056, abs=1e-3)
    assert w56_kg == pytest.approx(0.0185, rel=1e-3)

    w88_path = tmp_path / "w88.ldr"
    w88_path.write_text("1 0 0 0 0 1 0 0 0 1 0 0 0 1 49294.dat\n", encoding="utf-8")
    w88_mesh, w88_kg, _ = ldraw_to_submodel_meshes(w88_path, ldraw_dir=tmp_path / "no_ldraw")["w88"]
    assert max(w88_mesh.extents) == pytest.approx(0.088, abs=1e-3)
    assert w88_kg == pytest.approx(0.036, rel=1e-3)

