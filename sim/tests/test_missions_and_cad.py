"""Tests for all 15 calibrated 3D BIOGLOW mission models, auto-scoring, and CoACD CAD import."""

from pathlib import Path

import mujoco
import trimesh

from fll_sim.cad import create_builtin_attachments, import_cad_attachment
from fll_sim.engine import build_scene
from fll_sim.missions import ALL_MISSIONS, evaluate_bioglow_score
from fll_sim.spike_hal import SpikeHAL


def test_all_15_bioglow_missions_and_coacd_attachments_settle_cleanly():
    create_builtin_attachments()
    for att in ("dual_fork_lifter", "wide_plow_sweeper"):
        scene = build_scene(attachment=att, missions=list(ALL_MISSIONS))
        hal = SpikeHAL(scene)
        for _ in range(500):
            hal.apply_controls(scene.dt)
            mujoco.mj_step(scene.model, scene.data)
        score = evaluate_bioglow_score(scene)
        by_id = {m.mission_id: m for m in score.missions}
        assert len(by_id) == 15
        # Only M10 (Fragile Microhabitats) starts intact at 20 pts; all 14 active missions start at 0 pts
        assert by_id["M10"].points == 20
        for mid in ALL_MISSIONS:
            if mid != "M10":
                assert by_id[mid].points == 0, f"{mid} triggered unexpectedly at rest: {by_id[mid]}"


def test_3d_attachment_physically_scores_exploding_seeds_m02():
    create_builtin_attachments()
    # Mission 02 exact wireframe: x = 0.181 + 0.636 = 0.817, y = 0.541
    scene = build_scene(
        spawn_x_m=0.58,
        spawn_y_m=0.541,
        spawn_heading_deg=0.0,
        attachment="wide_plow_sweeper",
        missions=["M02"],
    )
    hal = SpikeHAL(scene)
    hal.motor_turn_for_degrees("C", "counterclockwise", 25.0, speed_pct=50.0)
    hal.start_dual_speed(45.0, 45.0)
    for _ in range(1800):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
    hal.stop_move()
    hal.motor_stop("C")
    for _ in range(800):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)

    score = evaluate_bioglow_score(scene)
    m02 = score.missions[0]
    assert m02.mission_id == "M02"
    assert m02.points >= 10, f"Expected M02 seeds dislodged, got {m02}"


def test_3d_attachment_physically_scores_humongous_fungus_m07():
    create_builtin_attachments()
    # Mission 07 East tower exact wireframe: x = 0.181 + 1.536 + 0.053 = 1.770, y = 1.068
    scene = build_scene(
        spawn_x_m=1.770,
        spawn_y_m=0.73,
        spawn_heading_deg=-90.0,
        attachment="dual_fork_lifter",
        missions=["M06", "M07"],
    )
    hal = SpikeHAL(scene)
    hal.start_dual_speed(40.0, 40.0)
    for _ in range(2100):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
    hal.stop_move()
    for _ in range(300):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)

    by_id = {m.mission_id: m for m in evaluate_bioglow_score(scene).missions}
    assert by_id["M07"].points == 20, f"Expected M07 mycelium fully extended (20 pts), got {by_id['M07']}"


def test_dock_reassignment_changes_environmental_bonus_dock():
    scene = build_scene(
        missions=["M13", "M14", "M15"],
        dock_assignment="M13=city,M14=mine,M15=farm",
    )
    score = evaluate_bioglow_score(scene, dock_assignment="M13=city,M14=mine,M15=farm")
    by_id = {m.mission_id: m for m in score.missions}
    assert "dock=city" in by_id["M13"].details
    assert "dock=mine" in by_id["M14"].details
    assert "dock=farm" in by_id["M15"].details


def test_import_cad_attachment_coacd_roundtrip(tmp_path: Path):
    stem = trimesh.creation.box(extents=[70.0, 12.0, 12.0])
    stem.apply_translation([35.0, 0.0, 0.0])
    hook = trimesh.creation.box(extents=[12.0, 12.0, 34.0])
    hook.apply_translation([64.0, 0.0, -16.0])
    mesh = trimesh.util.concatenate([stem, hook])
    stl_path = tmp_path / "l_hook_mm.stl"
    mesh.export(stl_path)

    yaml_path = import_cad_attachment(
        mesh_path=stl_path,
        name="test_l_hook",
        port="C",
        scale=0.001,
        mass_kg=0.04,
        out_root=tmp_path / "attachments",
    )
    assert yaml_path.exists()

    scene = build_scene(attachment=yaml_path, missions=["M01"])
    hal = SpikeHAL(scene)
    hal.motor_start_direction("C", "clockwise", speed_pct=40.0)
    for _ in range(400):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
    assert abs(hal.motor_degree_counted("C")) > 10.0
