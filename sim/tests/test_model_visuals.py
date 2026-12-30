"""Regression tests for the part-by-part reconstructed BIOGLOW robot & missions.

The simulator now renders official-model reconstructions: the SPIKE Prime 45681
Advanced Driving Base and all 15 BIOGLOW mission models are baked part-by-part
from LDraw ``.mpd`` sources into per-body/per-color MuJoCo ``.msh`` meshes under
``assets/ldraw_cache/builds/``. These tests compile the real scene (no manifest
fakes) and assert the reconstructed geometry is actually present, correctly
placed, massless/group-2, and that moving assemblies follow their bodies.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from scipy.spatial import cKDTree

from fll_sim.engine import build_scene
from fll_sim.missions import build_missions_bundle
from fll_sim.spike_hal.hal import ULTRASONIC_GEOMGROUP


def _geom_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


def _geom_xml_line(scene, name: str) -> str:
    for line in scene.mjcf_xml.splitlines():
        if line.lstrip().startswith("<geom") and f'name="{name}"' in line:
            return line
    return ""


def _body_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def _joint_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)


def vertices(scene, prefix: str) -> np.ndarray:
    """World-space vertices of every mesh geom whose name starts with ``prefix``."""
    m, d = scene.model, scene.data
    out = []
    for g in range(m.ngeom):
        if not m.geom(g).name.startswith(prefix) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        start = m.mesh_vertadr[mid]
        out.append(m.mesh_vert[start : start + m.mesh_vertnum[mid]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    assert out, prefix
    return np.vstack(out)


def _robot_local(scene, pts: np.ndarray) -> np.ndarray:
    """World points -> robot body local coordinates (robot spawned unrotated)."""
    bid = _body_id(scene.model, "robot")
    return (pts - scene.data.xpos[bid]) @ scene.data.xmat[bid].reshape(3, 3)


def test_stock_adb_is_part_by_part_reconstruction():
    scene = build_scene(spawn_heading_deg=0)
    m, d = scene.model, scene.data

    # No invented outboard fork arms or arm boxes remain on the stock base.
    assert _geom_id(m, "geom_arm_left") < 0
    assert _geom_id(m, "geom_arm_right") < 0
    assert _geom_id(m, "geom_arm_left_mesh") < 0
    assert _geom_id(m, "geom_arm_right_mesh") < 0
    assert "technic_arm_13" not in scene.mjcf_xml

    # Two separate magenta 11x7 tool-mount frames (~56 x 88 mm in robot XY — the
    # official LDraw placement lays the long axis along Y) at the C (+X) and D (-X)
    # ends, circa z = 68 mm.
    for tag, expect_x in (("build_adb_frame_c", 0.062), ("build_adb_frame_d", -0.062)):
        pts = vertices(scene, tag)
        loc = _robot_local(scene, pts)
        cx = float(loc[:, 0].mean())
        cy = float(loc[:, 1].mean())
        cz = float(loc[:, 2].mean())
        assert abs(cx - expect_x) < 0.008, f"{tag} center x={cx:.4f}"
        assert abs(cz - 0.068) < 0.010, f"{tag} center z={cz:.4f}"
        span_x = float(loc[:, 0].max() - loc[:, 0].min())
        span_y = float(loc[:, 1].max() - loc[:, 1].min())
        assert 0.045 < span_x < 0.070, f"{tag} x span {span_x:.3f}"
        assert 0.075 < span_y < 0.105, f"{tag} y span {span_y:.3f}"

    # Black wheel-arch liftarms reach outboard past |Y| = 85 mm.
    arch = vertices(scene, "build_adb_chassis_c0")
    loc = _robot_local(scene, arch)
    assert float(np.abs(loc[:, 1]).max()) > 0.085

    # Wheel rim mesh (dark-gray spokes, color 72 — NOT azure like the tire)
    # spans the full ~88 mm wheel diameter in Z.
    rim = vertices(scene, "build_adb_wheel_c72")
    assert np.ptp(rim[:, 2]) > 0.074

    # Real 28T gears spin on ports C and D (bodies kept for HAL compatibility).
    for side, expect in (("left", (0.062, 0.024, 0.0599)), ("right", (-0.062, -0.024, 0.0595))):
        bid = _body_id(m, f"arm_{side}")
        assert bid >= 0
        pos = d.xpos[bid] - d.xpos[_body_id(m, "robot")]
        assert np.allclose(pos, expect, atol=0.004), f"arm_{side} pos {pos}"
        jid = _joint_id(m, f"joint_arm_{side}")
        assert jid >= 0
        axis = m.jnt_axis[jid]
        assert np.allclose(np.abs(axis), [0.0, 0.0, 1.0], atol=1e-6), f"arm_{side} axis {axis}"
        gear_geoms = [
            g for g in range(m.ngeom)
            if m.geom_bodyid[g] == bid and m.geom(g).name.startswith("build_adb_gear")
        ]
        assert gear_geoms, f"arm_{side} has no gear mesh"
        for g in gear_geoms:
            assert m.geom_type[g] == int(mujoco.mjtGeom.mjGEOM_MESH)
            assert m.geom_group[g] == 2
            assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
            assert 'mass="0"' in _geom_xml_line(scene, m.geom(g).name)

    # Live 5x5 Hub LED matrix sits just above the white hub top (~z = 96.6 mm).
    zs = []
    for row in range(5):
        for col in range(5):
            gid = _geom_id(m, f"hub_led_{row}_{col}")
            assert gid >= 0
            loc = _robot_local(scene, d.geom_xpos[gid][None, :])[0]
            zs.append(loc[2])
            assert abs(loc[2] - 0.0966) < 0.0015, f"hub_led_{row}_{col} z={loc[2]:.4f}"
    assert max(zs) - min(zs) < 1e-6
    gid = _geom_id(m, "hub_led_2_2")
    before = m.geom_rgba[gid].copy()
    scene.update_hub_leds("9" * 25)
    assert not np.allclose(m.geom_rgba[gid], before)
    assert m.geom_rgba[gid][3] == 1.0


def test_mission_reconstructions_span_official_footprints():
    scene = build_scene(missions="all", spawn_heading_deg=0)
    m = scene.model

    # M04 nest spans > 130 mm across its diagonal.
    nest = vertices(scene, "m04_nest")
    span = float(np.linalg.norm(nest.max(axis=0) - nest.min(axis=0)))
    assert span > 0.130, f"m04 nest diagonal {span:.3f} m"

    # M08/M09 assembled rainforest tree reaches >= 245 mm tall.
    tree = vertices(scene, "m0809_tr")
    height = float(tree[:, 2].max() - tree[:, 2].min())
    assert height >= 0.245, f"m08/m09 tree height {height:.3f} m"

    # M01 full drone rig spans > 520 mm along the track.
    rig = np.vstack(
        [vertices(scene, p) for p in ("m01_wa", "m01_et", "m01_dr", "m01_lb", "m01_lm") if _has_prefix(m, p)]
    )
    assert float(rig[:, 0].max() - rig[:, 0].min()) > 0.520

    # M03 upper rock carries green/gray reconstruction geometry well above the base.
    rock = vertices(scene, "m03_rk")
    assert float(rock[:, 2].max()) > 0.060, f"m03 rock top z={rock[:, 2].max():.3f}"
    assert float(rock[:, 2].max() - rock[:, 2].min()) > 0.045

    # M12 red support-tie arch spans >= 65 mm in height.
    tie = vertices(scene, "m12_ti")
    assert float(tie[:, 2].max() - tie[:, 2].min()) >= 0.065, (
        f"m12 tie height {tie[:, 2].max() - tie[:, 2].min():.3f}"
    )


def _has_prefix(model: mujoco.MjModel, prefix: str) -> bool:
    return any(
        model.geom(g).name.startswith(prefix) and model.geom_type[g] == int(mujoco.mjtGeom.mjGEOM_MESH)
        for g in range(model.ngeom)
    )


def test_reconstructed_meshes_are_massless_group2_visuals():
    scene = build_scene(missions="all")
    m = scene.model
    # MuJoCo folds geom mass into body inertia at compile time, so "massless" is
    # verified on the emitted XML: every reconstruction geom must declare mass="0".
    xml_by_name = {}
    for line in scene.mjcf_xml.splitlines():
        if 'type="mesh"' in line and ('name="build_' in line or '_build_' in line):
            xml_by_name[line.split('name="', 1)[1].split('"', 1)[0]] = line
    mesh_group2 = 0
    for g in range(m.ngeom):
        if m.geom_type[g] != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        name = m.geom(g).name
        if not (name.startswith("build_") or "_build_" in name):
            continue
        mesh_group2 += 1
        assert m.geom_group[g] == 2, name
        assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0, name
        assert 'mass="0"' in xml_by_name.get(name, ""), name
    assert mesh_group2 > 100


def test_moving_mission_meshes_follow_their_bodies():
    scene = build_scene(missions="all")
    m, d = scene.model, scene.data

    # M08 vine mesh rotates with the vine hinge; tree mesh stays fixed.
    vine_before = vertices(scene, "m08_vn")
    tree_before = vertices(scene, "m0809_tr")
    jid = _joint_id(m, "m08_vine_joint")
    d.qpos[m.jnt_qposadr[jid]] = 0.6
    mujoco.mj_forward(m, d)
    vine_after = vertices(scene, "m08_vn")
    tree_after = vertices(scene, "m0809_tr")
    assert np.linalg.norm(vine_after.mean(axis=0) - vine_before.mean(axis=0)) > 0.003
    assert np.linalg.norm(tree_after.mean(axis=0) - tree_before.mean(axis=0)) < 1e-9
    d.qpos[m.jnt_qposadr[jid]] = 0.0
    mujoco.mj_forward(m, d)

    # M15 canopy mesh rotates with the canopy hinge; building mesh stays fixed.
    can_before = vertices(scene, "m15_cn")
    bld_before = vertices(scene, "m15_bd")
    jid = _joint_id(m, "m15_canopy_joint")
    d.qpos[m.jnt_qposadr[jid]] = 0.5
    mujoco.mj_forward(m, d)
    can_after = vertices(scene, "m15_cn")
    bld_after = vertices(scene, "m15_bd")
    assert np.linalg.norm(can_after.mean(axis=0) - can_before.mean(axis=0)) > 0.003
    assert np.linalg.norm(bld_after.mean(axis=0) - bld_before.mean(axis=0)) < 1e-9
    d.qpos[m.jnt_qposadr[jid]] = 0.0
    mujoco.mj_forward(m, d)


def test_no_reconstruction_group2_without_lego_visuals_or_with_attachment():
    bundle = build_missions_bundle("all", use_lego_visuals=False)
    assert 'group="2"' not in bundle.worldbody_xml

    scene = build_scene(attachment="adb_dozer_blade")
    m = scene.model
    # Custom attachment keeps its own tool bodies/actuators; the stock C/D gear
    # visuals become fixed chassis geoms (no extra actuators, no arm bodies).
    assert _body_id(m, "arm_left") < 0
    assert _body_id(m, "arm_right") < 0
    for tag in ("build_adb_gear_c", "build_adb_gear_d"):
        pts = vertices(scene, tag)
        assert pts.size > 0
        for g in range(m.ngeom):
            if m.geom(g).name.startswith(tag):
                assert m.geom_bodyid[g] == _body_id(m, "robot")
                assert m.geom_group[g] == 2
                assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
                assert 'mass="0"' in _geom_xml_line(scene, m.geom(g).name)


@pytest.mark.parametrize("layout", [0, 1, 2])
def test_lucky_leaves_seated_in_nest(layout):
    s = build_scene(missions=["M04"], m04_layout=layout)
    nest = vertices(s, "m04_nest")
    nest_tree = cKDTree(nest)
    for tag in ("m04_lf1", "m04_lf2", "m04_kt"):
        part = vertices(s, tag)
        # The base of each removable leaf overlaps a slot, not air/mat.
        root = part[part[:, 2] < 0.022]
        assert root.size, tag
        dist, _ = nest_tree.query(root)
        assert float(dist.min()) < 0.004, f"{tag} layout={layout} nearest nest gap {dist.min():.4f}"


def test_m02_seed_pods_rest_on_trigger_perch():
    s = build_scene(missions=["M02"])
    perch = vertices(s, "m02_tr")
    perch_tree = cKDTree(perch)
    for tag in ("m02_sd1", "m02_sd2", "m02_sd3"):
        pod = vertices(s, tag)
        # Each airborne-at-rest pod hangs from / rests on the trigger mesh.
        dist, _ = perch_tree.query(pod)
        assert float(dist.min()) < 0.0035, f"{tag} nearest trigger gap {dist.min():.4f}"


def test_m12_trunk_still_echoes_for_ultrasonic():
    # The reconstructed tree is group-2 (ray-excluded); the hidden trunk collision
    # cylinder must remain ray-visible at alpha ~0 so the 7-ray cone still works.
    s = build_scene(missions=["M12"])
    bid = _body_id(s.model, "m12_tree_base")
    trunk_center = s.data.xpos[bid] + np.array([0.0, 0.0, 0.088])
    origin = trunk_center + np.array([-0.100, 0.0, 0.0])  # 100 mm west of center
    gid = np.array([-1], dtype=np.int32)
    dist = mujoco.mj_ray(
        s.model, s.data, origin, np.array([1.0, 0.0, 0.0]),
        ULTRASONIC_GEOMGROUP, 1, 0, gid,
    )
    # Trunk radius is 16 mm -> surface at ~84 mm, the real cylinder, not a plate.
    assert abs(float(dist) - 0.084) < 0.004, f"trunk echo distance {dist:.4f}"
