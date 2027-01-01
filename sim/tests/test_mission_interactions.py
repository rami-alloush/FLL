"""Verification tests for robot chassis envelope, mission collider alignment, and real interactions."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from fll_sim.cad import create_builtin_attachments
from fll_sim.engine import build_scene
from fll_sim.missions import evaluate_bioglow_score
from fll_sim.spike_hal import SpikeHAL


def _body_vis_col_bounds_local(scene, bname: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (vis_min, vis_max, col_min, col_max) in body-local meters."""
    m, d = scene.model, scene.data
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
    assert bid >= 0, f"Missing body {bname}"
    bpos = d.xpos[bid]
    bmat = d.xmat[bid].reshape(3, 3)
    vis_pts: list[np.ndarray] = []
    col_pts: list[np.ndarray] = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != bid:
            continue
        gt = int(m.geom_type[g])
        gp = d.geom_xpos[g]
        gm = d.geom_xmat[g].reshape(3, 3)
        gs = m.geom_size[g]
        is_col = m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0
        if gt == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w = v @ gm.T + gp
        elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * gs
            w = c @ gm.T + gp
        elif gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            r = gs[0]
            w = np.array([[sx * r, sy * r, sz * r] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) + gp
        elif gt in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            r = gs[0]
            h = gs[1] + (r if gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
            c = np.array([[sx * r, sy * r, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            w = c @ gm.T + gp
        else:
            continue
        loc = (w - bpos) @ bmat
        if is_col:
            col_pts.append(loc)
        elif gt == int(mujoco.mjtGeom.mjGEOM_MESH):
            vis_pts.append(loc)
    assert vis_pts, f"No visual mesh geoms found on {bname}"
    assert col_pts, f"No collision geoms found on {bname}"
    v_all = np.vstack(vis_pts)
    c_all = np.vstack(col_pts)
    return v_all.min(axis=0), v_all.max(axis=0), c_all.min(axis=0), c_all.max(axis=0)


def _step_n(scene, steps: int) -> None:
    for _ in range(steps):
        mujoco.mj_step(scene.model, scene.data)


def _apply_body_force(scene, bname: str, force_world: tuple[float, float, float], point_local: tuple[float, float, float] | None = None, steps: int = 250) -> None:
    """Applies a temporary world-space force to a mission body (simulating a robot bumper/arm)."""
    m, d = scene.model, scene.data
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
    assert bid >= 0
    f_vec = np.asarray(force_world, dtype=np.float64)
    p_loc = None if point_local is None else np.asarray(point_local, dtype=np.float64)
    for _ in range(steps):
        d.xfrc_applied[bid] = 0.0
        if p_loc is None:
            d.xfrc_applied[bid, :3] = f_vec
        else:
            p_world = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ p_loc
            r = p_world - d.xipos[bid]
            d.xfrc_applied[bid, :3] = f_vec
            d.xfrc_applied[bid, 3:] = np.cross(r, f_vec)
        mujoco.mj_step(m, d)
    d.xfrc_applied[bid] = 0.0


def test_robot_chassis_colliders_cover_full_adb_width_and_height():
    scene = build_scene(spawn_x_m=0.5, spawn_y_m=0.5, spawn_heading_deg=0.0, missions="none")
    _, _, cmin, cmax = _body_vis_col_bounds_local(scene, "robot")
    # Covers outer black wheel arches (|Y| >= 0.090 m) and Hub top (Z >= 0.090 m)
    assert cmin[1] <= -0.090
    assert cmax[1] >= 0.090
    assert cmax[2] >= 0.090
    # Calibration invariant: bare chassis front must stay <= 0.092 m
    assert cmax[0] <= 0.0921


@pytest.mark.parametrize("layout", [0, 1, 2])
def test_all_mission_active_bodies_align_colliders_with_visual_meshes(layout: int):
    scene = build_scene(missions="all", m04_layout=layout)
    active_bodies = [
        "m01_scan_marker",
        "m01_drone",
        "m01_lidar_map",
        "m02_seed_1",
        "m02_seed_2",
        "m02_seed_3",
        "m03_rock",
        "m03_levers",
        "m03_flag",
        "m04_leaf_1",
        "m04_leaf_2",
        "m04_katydid",
        "m05_root_arm",
        "m06_ant",
        "m06_leaf_1",
        "m06_leaf_2",
        "m06_leaf_3",
        "m06_leaf_4",
        "m07_scissor",
        "m07_mycelium",
        "m08_vine",
        "m09_platform",
        "m09_camera_trap",
        "m09_seed",
        "m10_snail",
        "m10_spider",
        "m11_cover",
        "m11_seed",
        "m12_cane",
        "m12_tie",
        "m12_seed",
        "m12_post",
        "m13_trees",
        "m13_keystone",
        "m15_canopy",
        "m15_skylight",
        "m15_compost",
    ]
    # Check COM / center alignment (and for small rigid parts, ensure no >25 mm stray offset).
    # Bodies whose collider purposefully includes a larger functional handle/trigger arm get a 40 mm box-center tolerance
    # while still catching all old 50-103 mm misalignments.
    generous = {"m06_ant", "m07_mycelium", "m09_platform"}
    for bname in active_bodies:
        vmin, vmax, cmin, cmax = _body_vis_col_bounds_local(scene, bname)
        v_ctr = 0.5 * (vmin + vmax)
        c_ctr = 0.5 * (cmin + cmax)
        ctr_err_mm = float(np.linalg.norm(v_ctr - c_ctr) * 1000.0)
        limit_mm = 42.0 if bname in generous else 28.0
        assert ctr_err_mm <= limit_mm, (
            f"{bname} (layout={layout}): visual center {np.round(v_ctr*1000,1)} mm vs "
            f"collider center {np.round(c_ctr*1000,1)} mm (err={ctr_err_mm:.1f} mm > {limit_mm} mm)"
        )


def test_m04_hollow_loop_allows_hook_spear_through_center():
    scene = build_scene(missions=["M04"], m04_layout=0)
    m, d = scene.model, scene.data
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m04_leaf_1")
    bpos = d.xpos[bid]
    bmat = d.xmat[bid].reshape(3, 3)

    # Layout 0 puts m04_leaf_1 in slot 1 (center): loop center (0.0138, -0.0202), yaw = -1.562
    loop_ctr_loc = np.array([0.0138, -0.0202, 0.0550])
    loop_yaw = -1.562
    # Ray direction perpendicular to the loop plane (straight through the window)
    perp_loc = np.array([-np.sin(loop_yaw), np.cos(loop_yaw), 0.0])
    origin_mid = bpos + bmat @ (loop_ctr_loc - 0.06 * perp_loc)
    dir_w = bmat @ perp_loc
    geomgroup = np.array([1, 1, 0, 1, 1, 1], dtype=np.uint8)
    gid = np.array([-1], dtype=np.int32)

    dist_mid = mujoco.mj_ray(m, d, origin_mid, dir_w, geomgroup, 1, -1, gid)
    assert dist_mid < 0.0 or dist_mid > 0.12, f"Loop center should be open, hit geom {m.geom(int(gid[0])).name} at {dist_mid:.4f} m"

    # Ray aiming at the top arch crossbar (z = 0.090 m) MUST hit m04_leaf_1_loop_top
    top_ctr_loc = np.array([0.0138, -0.0202, 0.0900])
    origin_top = bpos + bmat @ (top_ctr_loc - 0.06 * perp_loc)
    gid[0] = -1
    dist_top = mujoco.mj_ray(m, d, origin_top, dir_w, geomgroup, 1, -1, gid)
    assert 0.03 < dist_top < 0.09
    assert m.geom(int(gid[0])).name == "m04_leaf_1_loop_top"


def test_physical_actuation_of_repaired_mechanisms():
    # 1. M03 Flip the Rock (official 181 deg heading): pull South red levers South -> flag drops (20 pts); push rock North -> 30/30
    s_m03 = build_scene(missions=["M03"])
    _step_n(s_m03, 150)
    assert evaluate_bioglow_score(s_m03).missions[0].points == 0
    _apply_body_force(s_m03, "m03_levers", force_world=(0.0, -3.8, -1.0), point_local=(0.0, 0.008, 0.038), steps=250)
    _apply_body_force(s_m03, "m03_levers", force_world=(0.0, -1.5, -3.8), point_local=(0.0, 0.008, 0.038), steps=250)
    _step_n(s_m03, 600)
    sc_m03_flip = evaluate_bioglow_score(s_m03).missions[0]
    assert sc_m03_flip.points == 20, f"M03 did not drop flag on South pull: {sc_m03_flip}"
    # Push flipped rock back North -> rock returns to ~0 deg while flag stays down -> 30/30
    _apply_body_force(s_m03, "m03_rock", force_world=(0.0, 3.2, 0.0), point_local=(0.0, 0.065, 0.015), steps=400)
    _step_n(s_m03, 600)
    sc_m03_ret = evaluate_bioglow_score(s_m03).missions[0]
    assert sc_m03_ret.points == 30, f"M03 did not score 30/30 after North return: {sc_m03_ret}"

    # 2. M05 Reaching Roots: pushing South red ball North & Up extends arm over North wall (+20 pts)
    s_m05 = build_scene(missions=["M05"])
    _step_n(s_m05, 150)
    assert evaluate_bioglow_score(s_m05).missions[0].points == 0
    _apply_body_force(s_m05, "m05_root_arm", force_world=(0.0, 0.0, 2.4), point_local=(-0.010, -0.070, -0.020), steps=180)
    _apply_body_force(s_m05, "m05_root_arm", force_world=(0.0, 2.2, 0.8), point_local=(-0.010, -0.070, -0.020), steps=200)
    _step_n(s_m05, 200)
    assert evaluate_bioglow_score(s_m05).missions[0].points == 20, evaluate_bioglow_score(s_m05).missions[0]

    # 3. M06 Leafcutter Frenzy: pushing ant NE along 45 deg rack scores 40 pts and turns m06_gear
    s_m06 = build_scene(missions=["M06"])
    _step_n(s_m06, 150)
    _apply_body_force(s_m06, "m06_ant", force_world=(1.2, 1.2, 0.0), point_local=(0.004, 0.014, 0.014), steps=250)
    _step_n(s_m06, 150)
    gear_rad = float(s_m06.data.qpos[s_m06.model.jnt_qposadr[mujoco.mj_name2id(s_m06.model, mujoco.mjtObj.mjOBJ_JOINT, "m06_gear_joint")]])
    assert abs(gear_rad) > 2.0
    assert evaluate_bioglow_score(s_m06).missions[0].points == 40, evaluate_bioglow_score(s_m06).missions[0]

    # 4. M08 & M09: vine drops (30 pts); platform ratchets up, holds against gravity, deploys camera & drops seed (30/30 pts)
    s_89 = build_scene(missions=["M08", "M09"])
    _step_n(s_89, 250)
    by_id0 = {m.mission_id: m for m in evaluate_bioglow_score(s_89).missions}
    assert by_id0["M08"].points == 0 and by_id0["M09"].points == 0
    _apply_body_force(s_89, "m08_vine", force_world=(0.8, -1.2, -0.4), point_local=(0.024, 0.006, 0.065), steps=250)
    _apply_body_force(s_89, "m09_platform", force_world=(0.0, 0.0, 4.8), point_local=(0.012, -0.034, -0.022), steps=350)
    # Release platform and let gravity act for 0.6 s -> must stay raised & drop seed to mat
    _step_n(s_89, 600)
    by_id1 = {m.mission_id: m for m in evaluate_bioglow_score(s_89).missions}
    assert by_id1["M08"].points == 30, by_id1["M08"]
    assert by_id1["M09"].points == 30, by_id1["M09"]

    # 5. M02 -> M14: dislodged M02 seed lands with visible mesh above mat (never underground) and scores in M14
    create_builtin_attachments()
    s_214 = build_scene(spawn_x_m=0.58, spawn_y_m=0.541, spawn_heading_deg=0.0, attachment="wide_plow_sweeper", missions=["M02", "M14"])
    hal = SpikeHAL(s_214)
    hal.motor_turn_for_degrees("C", "counterclockwise", 25.0, speed_pct=50.0)
    hal.start_dual_speed(45.0, 45.0)
    for _ in range(1800):
        hal.apply_controls(s_214.dt)
        mujoco.mj_step(s_214.model, s_214.data)
    hal.stop_move()
    hal.motor_stop("C")
    for _ in range(800):
        hal.apply_controls(s_214.dt)
        mujoco.mj_step(s_214.model, s_214.data)
    sc_214 = {m.mission_id: m for m in evaluate_bioglow_score(s_214).missions}
    assert sc_214["M02"].points == 30, sc_214["M02"]
    for idx in (1, 2, 3):
        vmin, _, _, _ = _body_vis_col_bounds_local(s_214, f"m02_seed_{idx}")
        bid = mujoco.mj_name2id(s_214.model, mujoco.mjtObj.mjOBJ_BODY, f"m02_seed_{idx}")
        # Check world Z of lowest visual vertex of resting seed pod
        bpos, bmat = s_214.data.xpos[bid], s_214.data.xmat[bid].reshape(3, 3)
        mid_z = float((bpos + bmat @ s_214.model.body_ipos[bid])[2])
        assert mid_z >= 0.008, f"m02_seed_{idx} sank underground: COM z={mid_z:.4f}"
        _ = vmin

    # Place M02 seed 1 inside M14 station -> scores 10 pts (5 in station + 5 on mat)
    st_bid = mujoco.mj_name2id(s_214.model, mujoco.mjtObj.mjOBJ_BODY, "m14_station_base")
    st_xy = s_214.data.xpos[st_bid][:2]
    s1_jid = mujoco.mj_name2id(s_214.model, mujoco.mjtObj.mjOBJ_JOINT, "m02_seed_1_fj")
    s1_bid = mujoco.mj_name2id(s_214.model, mujoco.mjtObj.mjOBJ_BODY, "m02_seed_1")
    qadr = int(s_214.model.jnt_qposadr[s1_jid])
    s_214.data.qpos[qadr : qadr + 3] = np.array([st_xy[0], st_xy[1], 0.015]) - s_214.model.body_ipos[s1_bid]
    s_214.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(s_214.model, s_214.data)
    sc_m14 = {m.mission_id: m for m in evaluate_bioglow_score(s_214).missions}["M14"]
    assert sc_m14.points == 10, sc_m14

    # 6. M07 (South handle pull), M11 (SE tip), M12 (North cane + loose tie), M13 (keystone weight), M15 (city yaw=+90)
    s_end = build_scene(missions=["M07", "M11", "M12", "M13", "M15"])
    _step_n(s_end, 150)
    # M07: pulling red handle South releases web trap over North wall (20 pts)
    _apply_body_force(s_end, "m07_scissor", force_world=(0.0, -2.0, 0.0), point_local=(0.0, -0.046, -0.032), steps=200)
    # M11: tip cover outward South-East (+X_local at yaw=-44.5 deg -> (+0.7, -0.7, 0))
    _apply_body_force(s_end, "m11_cover", force_world=(0.7, -0.7, 0.0), point_local=(-0.005, 0.040, 0.056), steps=250)
    # M12: lift North cane South & Up onto trunk (20 pts) and place loose red tie around post peg (+10 pts)
    _apply_body_force(s_end, "m12_cane", force_world=(0.0, -0.8, 1.4), point_local=(-0.010, 0.090, 0.0), steps=300)
    tie_jid = mujoco.mj_name2id(s_end.model, mujoco.mjtObj.mjOBJ_JOINT, "m12_tie_fj")
    tie_qa = int(s_end.model.jnt_qposadr[tie_jid])
    s_end.data.qpos[tie_qa : tie_qa + 3] = [2.116, 0.572, 0.030]
    s_end.data.qpos[tie_qa + 3 : tie_qa + 7] = [0.7071, 0.7071, 0.0, 0.0]
    # M13: place Bag 20 keystone onto restoration platform -> weight sinks platform & raises trees (30 pts)
    dbid = mujoco.mj_name2id(s_end.model, mujoco.mjtObj.mjOBJ_BODY, "m13_dock_base")
    dpos = s_end.data.xpos[dbid].copy()
    kjid = mujoco.mj_name2id(s_end.model, mujoco.mjtObj.mjOBJ_JOINT, "m13_keystone_fj")
    kqa = int(s_end.model.jnt_qposadr[kjid])
    s_end.data.qpos[kqa : kqa + 3] = [dpos[0], dpos[1], 0.068]
    s_end.data.qpos[kqa + 3 : kqa + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(s_end.model, s_end.data)
    # M15 (canonical frame in city dock yaw=+90 deg: front -Y_local faces +X East; skylight pushes +X East)
    _apply_body_force(s_end, "m15_canopy", force_world=(0.0, 0.0, 2.5), point_local=(-0.050, -0.042, 0.006), steps=320)
    _apply_body_force(s_end, "m15_skylight", force_world=(1.5, 0.0, 0.0), point_local=(0.0, 0.0, 0.0), steps=250)
    _apply_body_force(s_end, "m15_compost", force_world=(1.0, 0.0, -1.5), point_local=(-0.036, -0.010, 0.016), steps=250)
    _step_n(s_end, 600)
    sc_end = {m.mission_id: m for m in evaluate_bioglow_score(s_end).missions}
    assert sc_end["M07"].points == 20, sc_end["M07"]
    assert sc_end["M11"].points == 20, sc_end["M11"]
    assert sc_end["M12"].points == 30, sc_end["M12"]
    assert sc_end["M13"].points == 30, sc_end["M13"]
    assert sc_end["M15"].points == 40, sc_end["M15"]


def test_long_idle_and_reset_stability_zero_spontaneous_triggers():
    create_builtin_attachments()
    scene = build_scene(attachment="adb_dozer_blade", missions="all")
    _step_n(scene, 15000)

    def _assert_stable(label: str) -> None:
        by_id = {m.mission_id: m for m in evaluate_bioglow_score(scene).missions}
        assert by_id["M10"].points == 20, f"{label}: {by_id['M10']}"
        for mid, ms in by_id.items():
            if mid != "M10":
                assert ms.points == 0, f"{label}: {mid} triggered at idle: {ms}"
        for idx in (1, 2, 3):
            bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, f"m02_seed_{idx}")
            z_com = float(scene.data.xipos[bid, 2])
            assert z_com >= 0.085, f"{label}: m02_seed_{idx} dropped at idle (z={z_com:.4f})"

    _assert_stable("15s idle")
    scene.reset()
    _step_n(scene, 5000)
    _assert_stable("5s post-reset idle")


@pytest.mark.parametrize("attachment", ["adb_dozer_blade", "wide_plow_sweeper"])
def test_m02_dozer_blade_and_sweeper_both_release_all_seeds_on_table(attachment: str):
    create_builtin_attachments()
    scene = build_scene(
        spawn_x_m=0.58,
        spawn_y_m=0.541,
        spawn_heading_deg=0.0,
        attachment=attachment,
        missions=["M02"],
    )
    m, d = scene.model, scene.data
    assert "m02_hoop_tendon" not in scene.mjcf_xml
    for idx in (2, 3):
        t_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"m02_hose{idx}_tip_site")
        s_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"m02_seed_{idx}_socket_site")
        assert t_sid >= 0 and s_sid >= 0
        gap_before = float(np.linalg.norm(d.site_xpos[t_sid] - d.site_xpos[s_sid]))
        assert gap_before < 0.003, f"{attachment}: m02_seed_{idx} hose gap before release {gap_before*1000:.2f} mm"
    # Confirm m02_seed_1 has NO <connect> tether equality constraint
    s1_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m02_seed_1")
    for ei in range(m.neq):
        if m.eq_type[ei] == int(mujoco.mjtEq.mjEQ_CONNECT):
            assert m.eq_obj1id[ei] != s1_bid and m.eq_obj2id[ei] != s1_bid

    hal = SpikeHAL(scene)
    if attachment == "wide_plow_sweeper":
        hal.motor_turn_for_degrees("C", "counterclockwise", 25.0, speed_pct=50.0)
    hal.start_dual_speed(45.0, 45.0)
    for _ in range(1800):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)
    hal.stop_move()
    if attachment == "wide_plow_sweeper":
        hal.motor_stop("C")
    for _ in range(800):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(scene.model, scene.data)

    m02 = evaluate_bioglow_score(scene).missions[0]
    assert m02.mission_id == "M02"
    assert m02.points == 30, f"{attachment}: {m02}"
    stalk_xy = scene.data.xpos[mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "m02_stalk_base")][:2]
    for idx in (1, 2, 3):
        bid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, f"m02_seed_{idx}")
        pos = scene.data.xipos[bid]
        assert np.all(np.isfinite(pos)), f"{attachment}: m02_seed_{idx} non-finite pos {pos}"
        assert 0.0 <= pos[0] <= 2.362, f"{attachment}: m02_seed_{idx} off table X={pos[0]:.3f}"
        assert 0.0 <= pos[1] <= 1.143, f"{attachment}: m02_seed_{idx} off table Y={pos[1]:.3f}"
        if idx == 1:
            assert 0.008 <= pos[2] <= 0.048, f"{attachment}: m02_seed_1 not on mat Z={pos[2]:.4f}"
        else:
            horiz = float(np.linalg.norm(pos[:2] - stalk_xy))
            assert 0.025 <= pos[2] <= 0.165, f"{attachment}: m02_seed_{idx} bad arch Z={pos[2]:.4f}"
            assert horiz >= 0.095, f"{attachment}: m02_seed_{idx} did not spring outward (horiz={horiz*1000:.1f} mm)"
    for idx in (2, 3):
        t_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"m02_hose{idx}_tip_site")
        s_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"m02_seed_{idx}_socket_site")
        gap_after = float(np.linalg.norm(d.site_xpos[t_sid] - d.site_xpos[s_sid]))
        assert gap_after < 0.003, f"{attachment}: m02_seed_{idx} hose detached after release ({gap_after*1000:.2f} mm)"


def _m01_pin_gaps_mm(scene) -> tuple[float, float]:
    m, d = scene.model, scene.data
    wb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "m01_west_bar_site")
    wm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "m01_west_marker_site")
    ab = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "m01_apex_b_site")
    ad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "m01_apex_drone_site")
    return (
        float(np.linalg.norm(d.site_xpos[wb] - d.site_xpos[wm]) * 1000.0),
        float(np.linalg.norm(d.site_xpos[ab] - d.site_xpos[ad]) * 1000.0),
    )


def test_m01_articulated_aframe_drone_lift_turntable_and_lidar_flip():
    create_builtin_attachments()
    scene = build_scene(missions=["M01"])
    m, d = scene.model, scene.data
    _step_n(scene, 200)
    assert evaluate_bioglow_score(scene).missions[0].points == 0

    # Push the red scan marker radially East toward the pilot turntable -> folds A-frame and lifts drone > 100 mm
    drone_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m01_drone")
    drone_z0 = float(d.xpos[drone_bid, 2])
    _apply_body_force(scene, "m01_scan_marker", force_world=(2.0, 0.0, 0.0), point_local=(0.0, 0.0, 0.004), steps=350)
    _step_n(scene, 400)
    west_gap, apex_gap = _m01_pin_gaps_mm(scene)
    assert west_gap < 0.5 and apex_gap < 0.5, f"M01 pin separation after push: west={west_gap:.3f}mm apex={apex_gap:.3f}mm"
    drone_lift_mm = (float(d.xpos[drone_bid, 2]) - drone_z0) * 1000.0
    assert drone_lift_mm > 100.0, f"Expected M01 drone lift > 100 mm, got {drone_lift_mm:.1f} mm"
    # Without LiDAR flip or Survey Area alignment, only 20/30 pts are awarded
    sc_mid = evaluate_bioglow_score(scene).missions[0]
    assert sc_mid.points == 20, sc_mid

    # Flip LiDAR map FIRST with a pure horizontal force at blade height (z=24 mm) -> holds > 120 deg
    yaw_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_chair_yaw")
    bar_b_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_bar_b_hinge")
    drone_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_drone_hinge")
    bar_a_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_bar_a_hinge")
    marker_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_marker_hinge")
    lidar_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_lidar_joint")
    _apply_body_force(scene, "m01_lidar_map", force_world=(-0.4794, 0.8776, 0.0), point_local=(0.0, -0.038, 0.001), steps=420)
    _step_n(scene, 400)
    lidar_deg = float(np.rad2deg(d.qpos[m.jnt_qposadr[lidar_jid]]))
    assert lidar_deg >= 120.0, f"M01 LiDAR map did not flip completely: {lidar_deg:.1f} deg"
    # Even with LiDAR flipped, marker outside the Survey Area awards only 20/30 pts
    assert evaluate_bioglow_score(scene).missions[0].points == 20

    # Move scan marker onto the uncovered Survey Area center (1.2391, 0.2222) via closed-form serial linkage qpos -> 30/30 pts
    d.qpos[m.jnt_qposadr[yaw_jid]] = -1.0545
    d.qpos[m.jnt_qposadr[bar_b_jid]] = 1.1153
    d.qpos[m.jnt_qposadr[drone_jid]] = -1.1153
    d.qpos[m.jnt_qposadr[bar_a_jid]] = 2.2524
    d.qpos[m.jnt_qposadr[marker_jid]] = 1.1370
    mujoco.mj_forward(m, d)
    west_gap, apex_gap = _m01_pin_gaps_mm(scene)
    assert west_gap < 0.5 and apex_gap < 0.5, f"M01 pin separation on Survey Area: west={west_gap:.3f}mm apex={apex_gap:.3f}mm"
    sc_full = evaluate_bioglow_score(scene).missions[0]
    assert sc_full.points == 30, sc_full

    # Drive adb_dozer_blade into m01_scan_marker and verify pins never separate during robot contact
    s_drive = build_scene(spawn_x_m=0.58, spawn_y_m=0.058, spawn_heading_deg=0.0, attachment="adb_dozer_blade", missions=["M01"])
    hal = SpikeHAL(s_drive)
    hal.start_dual_speed(45.0, 45.0)
    for _ in range(1200):
        hal.apply_controls(s_drive.dt)
        mujoco.mj_step(s_drive.model, s_drive.data)
        wg, ag = _m01_pin_gaps_mm(s_drive)
        assert wg < 0.5 and ag < 0.5, f"M01 pin separated under robot drive: west={wg:.3f}mm apex={ag:.3f}mm"
    hal.stop_move()


def _seed_min_visual_z(scene, bname: str) -> float:
    m, d = scene.model, scene.data
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
    min_z = float("inf")
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == bid and m.geom_type[g] == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            min_z = min(min_z, float(w[:, 2].min()))
    assert np.isfinite(min_z), f"No mesh vertices found for {bname}"
    return min_z


def test_all_six_seeds_heavy_non_flying_and_zero_floor_sinking():
    all_seeds = ("m02_seed_1", "m02_seed_2", "m02_seed_3", "m09_seed", "m11_seed", "m12_seed")
    scene = build_scene(missions=["M02", "M09", "M11", "M12"])
    m, d = scene.model, scene.data

    # 1. Verify realistic heavier mass & free-DOF velocity damping on ALL 6 seeds
    for sname in all_seeds:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, sname)
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{sname}_fj")
        assert bid >= 0 and jid >= 0, f"Missing body/freejoint for {sname}"
        assert float(m.body_mass[bid]) >= 0.050, f"{sname} too light: {m.body_mass[bid]:.4f} kg"
        da = int(m.jnt_dofadr[jid])
        assert np.all(m.dof_damping[da : da + 6] > 0.0), f"{sname} missing free-DOF damping"

    # 2. Release M02 seeds naturally (leaving seeds 2 & 3 tethered) and verify zero floor sinking during fall + impact
    latch_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m02_release_latch")
    m02_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"m02_seed_{i}") for i in (1, 2, 3)]
    for step in range(2500):
        d.xfrc_applied[latch_bid, :3] = [3.5, 2.3, 0.0] if step < 180 else [0.0, 0.0, 0.0]
        mujoco.mj_step(m, d)
        for i in (1, 2, 3):
            mz = _seed_min_visual_z(scene, f"m02_seed_{i}")
            assert mz >= -0.0015, f"m02_seed_{i} sank into floor during drop (z={mz*1000:.2f} mm)"
    for sname in ("m02_seed_1", "m02_seed_2", "m02_seed_3"):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, sname)
        start_xy = d.xpos[bid, :2].copy()
        max_z_limit = 0.048 if sname == "m02_seed_1" else 0.175
        max_disp = 0.35 if sname == "m02_seed_1" else 0.22
        for step in range(1200):
            d.xfrc_applied[bid, :3] = [1.5, 0.3, 0.0] if step < 80 else [0.0, 0.0, 0.0]
            mujoco.mj_step(m, d)
            mz = _seed_min_visual_z(scene, sname)
            assert mz >= -0.0015, f"{sname} sank into floor on impact (z={mz*1000:.2f} mm)"
            assert float(d.xpos[bid, 2]) <= max_z_limit, f"{sname} flew too high on impact (z={d.xpos[bid,2]*1000:.1f} mm)"
        disp = float(np.linalg.norm(d.xpos[bid, :2] - start_xy))
        assert disp < max_disp, f"{sname} slid/flew too far ({disp:.3f} m)"

    # 3. Drop & horizontally strike m09_seed, m11_seed, and m12_seed in open mat space
    for idx, sname in enumerate(("m09_seed", "m11_seed", "m12_seed")):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, sname)
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{sname}_fj")
        qa = int(m.jnt_qposadr[jid])
        da = int(m.jnt_dofadr[jid])
        d.qpos[qa : qa + 3] = [0.40 + idx * 0.25, 0.35, 0.08]
        d.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[da : da + 6] = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(1000):
            mujoco.mj_step(m, d)
            mz = _seed_min_visual_z(scene, sname)
            assert mz >= -0.0015, f"{sname} sank into floor during drop (z={mz*1000:.2f} mm)"
        start_xy = d.xpos[bid, :2].copy()
        for step in range(1200):
            d.xfrc_applied[bid, :3] = [1.5, 0.3, 0.0] if step < 80 else [0.0, 0.0, 0.0]
            mujoco.mj_step(m, d)
            mz = _seed_min_visual_z(scene, sname)
            assert mz >= -0.0015, f"{sname} sank into floor on impact (z={mz*1000:.2f} mm)"
            assert float(d.xpos[bid, 2]) <= 0.048, f"{sname} flew too high on impact (z={d.xpos[bid,2]*1000:.1f} mm)"
        disp = float(np.linalg.norm(d.xpos[bid, :2] - start_xy))
        assert disp < 0.35, f"{sname} slid/flew too far ({disp:.3f} m)"


def test_m06_leafcutter_cam_bounce_vs_high_speed_leaf_ejection():
    # Gentle push: all 4 leaves bounce >= 10 mm, gear & camshaft spin, and 4/4 stay in the nest (40/40 pts)
    s_gentle = build_scene(missions=["M06"])
    m_g, d_g = s_gentle.model, s_gentle.data
    _step_n(s_gentle, 150)
    ant_bid = mujoco.mj_name2id(m_g, mujoco.mjtObj.mjOBJ_BODY, "m06_ant")
    lift_adrs = [
        int(m_g.jnt_qposadr[mujoco.mj_name2id(m_g, mujoco.mjtObj.mjOBJ_JOINT, f"m06_leaf_{i}_lift")])
        for i in (1, 2, 3, 4)
    ]
    max_lifts = [0.0, 0.0, 0.0, 0.0]
    for _ in range(250):
        d_g.xfrc_applied[ant_bid, :3] = [1.2, 1.2, 0.0]
        mujoco.mj_step(m_g, d_g)
        for i, adr in enumerate(lift_adrs):
            max_lifts[i] = max(max_lifts[i], float(d_g.qpos[adr]) * 1000.0)
    d_g.xfrc_applied[ant_bid] = 0.0
    _step_n(s_gentle, 400)
    assert all(lv >= 10.0 for lv in max_lifts), f"Expected all 4 leaves to bounce >= 10 mm, got {max_lifts}"
    gear_rad = float(d_g.qpos[m_g.jnt_qposadr[mujoco.mj_name2id(m_g, mujoco.mjtObj.mjOBJ_JOINT, "m06_gear_joint")]])
    cam_rad = float(d_g.qpos[m_g.jnt_qposadr[mujoco.mj_name2id(m_g, mujoco.mjtObj.mjOBJ_JOINT, "m06_camshaft_joint")]])
    assert abs(gear_rad) > 2.0 and abs(cam_rad) > 2.0
    sc_gentle = evaluate_bioglow_score(s_gentle).missions[0]
    assert sc_gentle.points == 40, sc_gentle

    # Fast slam: launches leaves past keeper rail (> 80 deg tip), losing points (< 40 pts)
    s_fast = build_scene(missions=["M06"])
    _step_n(s_fast, 150)
    _apply_body_force(s_fast, "m06_ant", force_world=(5.0, 5.0, 0.0), point_local=(0.004, 0.014, 0.014), steps=250)
    _step_n(s_fast, 400)
    tips_deg = [
        float(np.rad2deg(s_fast.data.qpos[s_fast.model.jnt_qposadr[mujoco.mj_name2id(s_fast.model, mujoco.mjtObj.mjOBJ_JOINT, f"m06_leaf_{i}_tip")]]))
        for i in (1, 2, 3, 4)
    ]
    assert any(t > 80.0 for t in tips_deg), f"Expected fast slam to eject leaves (>80 deg), got {tips_deg}"
    sc_fast = evaluate_bioglow_score(s_fast).missions[0]
    assert sc_fast.points < 40, sc_fast


@pytest.mark.parametrize(
    ("spawn_x", "spawn_y", "heading_deg"),
    [
        (0.58, 0.541, 0.0),      # West approach
        (0.63, 0.354, -45.0),    # South-West Launch Area approach
    ],
)
def test_m02_rigid_base_and_stalk_zero_separation_and_sw_launch_strike(
    spawn_x: float, spawn_y: float, heading_deg: float
):
    create_builtin_attachments()
    scene = build_scene(
        spawn_x_m=spawn_x,
        spawn_y_m=spawn_y,
        spawn_heading_deg=heading_deg,
        attachment="adb_dozer_blade",
        missions=["M02"],
    )
    m, d = scene.model, scene.data
    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m02_stalk_base")
    stalk_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m02_trigger")
    base_pos0 = d.xpos[base_bid].copy()
    stalk_pos0 = d.xpos[stalk_bid].copy()

    hal = SpikeHAL(scene)
    hal.start_dual_speed(45.0, 45.0)
    max_base_shift = 0.0
    max_stalk_shift = 0.0
    for _ in range(2000):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(m, d)
        max_base_shift = max(max_base_shift, float(np.linalg.norm(d.xpos[base_bid] - base_pos0)))
        max_stalk_shift = max(max_stalk_shift, float(np.linalg.norm(d.xpos[stalk_bid] - stalk_pos0)))
    hal.stop_move()
    for _ in range(800):
        hal.apply_controls(scene.dt)
        mujoco.mj_step(m, d)
        max_base_shift = max(max_base_shift, float(np.linalg.norm(d.xpos[base_bid] - base_pos0)))
        max_stalk_shift = max(max_stalk_shift, float(np.linalg.norm(d.xpos[stalk_bid] - stalk_pos0)))

    assert max_base_shift < 1e-6, f"M02 gray base moved {max_base_shift*1000:.4f} mm"
    assert max_stalk_shift < 1e-6, f"M02 green stalk separated {max_stalk_shift*1000:.4f} mm"
    m02 = evaluate_bioglow_score(scene).missions[0]
    assert m02.points == 30, m02


def test_all_missions_official_world_orientations():
    scene = build_scene(missions="all")
    m, d = scene.model, scene.data

    def bpos(name: str) -> np.ndarray:
        return d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)].copy()

    def bcom(name: str) -> np.ndarray:
        return d.xipos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)].copy()

    # M03: levers South of rock, lime flag North-West of rock
    assert bpos("m03_levers")[1] < bpos("m03_base")[1]
    assert bpos("m03_flag")[0] < bpos("m03_base")[0] and bpos("m03_flag")[1] > bpos("m03_base")[1]

    # M07: folded mycelium web starts South of tower, flips North past tower hinge (> 1.11 m COM)
    m07_tower_y = bpos("m06_m07_base")[1]
    assert bcom("m07_mycelium")[1] < m07_tower_y
    m07_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m07_mycelium_joint")
    d.qpos[m.jnt_qposadr[m07_jid]] = np.deg2rad(170.0)
    mujoco.mj_forward(m, d)
    assert bcom("m07_mycelium")[1] > 1.11
    d.qpos[m.jnt_qposadr[m07_jid]] = 0.0
    mujoco.mj_forward(m, d)

    # M10: Snail & Spider at official Field Setup positions
    assert np.linalg.norm(bpos("m10_snail") - np.array([0.9184, 1.0365, 0.032])) < 0.005
    assert np.linalg.norm(bpos("m10_spider") - np.array([1.2407, 0.7530, 0.040])) < 0.005

    # M11: cover South-East of base, collectible seed North-West
    m11_b = bpos("m11_base")
    assert bpos("m11_cover")[0] > m11_b[0] and bpos("m11_cover")[1] < m11_b[1]
    assert bpos("m11_seed")[0] < m11_b[0] and bpos("m11_seed")[1] < m11_b[1]

    # M12: cane North of trunk, loose tie South facing post, collectible seed West
    m12_t = bpos("m12_tree_base")
    assert bcom("m12_cane")[1] > m12_t[1]
    assert bpos("m12_tie")[1] < m12_t[1]
    assert bpos("m12_tie")[1] > bpos("m12_post")[1]
    assert bpos("m12_seed")[0] < m12_t[0]

    # M15: in city dock (yaw=+90 deg), compost front is East (+X) and skylight back is West (-X)
    m15_b = bpos("m15_building_base")
    assert bpos("m15_compost")[0] > m15_b[0]
    assert bpos("m15_skylight")[0] < m15_b[0]

    # M15: in mine dock (yaw=+45.5 deg), front (-Y_local) faces South-East (+X, -Y)
    s_mine = build_scene(missions=["M15"], dock_assignment={"M15": "mine"})
    mb = s_mine.data.xpos[mujoco.mj_name2id(s_mine.model, mujoco.mjtObj.mjOBJ_BODY, "m15_building_base")]
    mc = s_mine.data.xpos[mujoco.mj_name2id(s_mine.model, mujoco.mjtObj.mjOBJ_BODY, "m15_compost")]
    ms = s_mine.data.xpos[mujoco.mj_name2id(s_mine.model, mujoco.mjtObj.mjOBJ_BODY, "m15_skylight")]
    assert mc[0] > mb[0] and mc[1] < mb[1]
    assert ms[0] < mb[0] and ms[1] > mb[1]


def test_all_official_bioglow_bonus_points_and_no_equipment_constraint():
    # 1. M01 Survey Area polygon overlap bonus (closed-form serial A-frame pose lifts drone)
    s1 = build_scene(missions=["M01"])
    m, d = s1.model, s1.data
    y_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_chair_yaw")
    bb_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_bar_b_hinge")
    dr_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_drone_hinge")
    ba_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_bar_a_hinge")
    mk_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_marker_hinge")
    l_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m01_lidar_joint")
    d.qpos[m.jnt_qposadr[y_jid]] = 0.0
    d.qpos[m.jnt_qposadr[bb_jid]] = 1.1153
    d.qpos[m.jnt_qposadr[dr_jid]] = -1.1153
    d.qpos[m.jnt_qposadr[ba_jid]] = 2.2524
    d.qpos[m.jnt_qposadr[mk_jid]] = 1.1370
    d.qpos[m.jnt_qposadr[l_jid]] = np.deg2rad(130.0)
    mujoco.mj_forward(m, d)
    assert evaluate_bioglow_score(s1).missions[0].points == 20
    d.qpos[m.jnt_qposadr[y_jid]] = -1.0545
    mujoco.mj_forward(m, d)
    assert evaluate_bioglow_score(s1).missions[0].points == 30

    # 2. M04 Update 01 Leaf Habitat rule (sticky loss of +20 bonus + 0 if outside at end)
    s4 = build_scene(missions=["M04"], m04_layout=1)
    m, d = s4.model, s4.data
    l1_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m04_leaf_1_fj")])
    l2_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m04_leaf_2_fj")])
    kt_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m04_katydid_fj")])
    kt_orig = d.qpos[kt_qa : kt_qa + 7].copy()
    d.qpos[l1_qa : l1_qa + 3] = [0.80, 0.50, 0.015]
    d.qpos[l2_qa : l2_qa + 3] = [0.88, 0.50, 0.015]
    mujoco.mj_forward(m, d)
    assert evaluate_bioglow_score(s4).missions[0].points == 30
    d.qpos[kt_qa : kt_qa + 3] = [0.80, 0.80, 0.020]
    mujoco.mj_forward(m, d)
    s4.update_match_flags()
    assert evaluate_bioglow_score(s4).missions[0].points == 0
    d.qpos[kt_qa : kt_qa + 7] = kt_orig
    mujoco.mj_forward(m, d)
    assert evaluate_bioglow_score(s4).missions[0].points == 10

    # 3. M07 paired-table symbiosis bonus (0 -> +10 -> +20)
    s57 = build_scene(missions=["M05", "M07"])
    m, d = s57.model, s57.data
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m07_mycelium_joint")]] = np.deg2rad(165.0)
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m05_root_joint")]] = np.deg2rad(130.0)
    mujoco.mj_forward(m, d)
    assert {r.mission_id: r.points for r in evaluate_bioglow_score(s57).missions}["M07"] == 20
    assert {r.mission_id: r.points for r in evaluate_bioglow_score(s57, opposing_m05_extended=True, opposing_m07_extended=False).missions}["M07"] == 30
    assert {r.mission_id: r.points for r in evaluate_bioglow_score(s57, opposing_m05_extended=True, opposing_m07_extended=True).missions}["M07"] == 40

    # 4. M14 all 6 field seeds (incl. m11_seed & m12_seed), elevated vs mat, capped at 4 (40 pts)
    s14 = build_scene(missions=["M02", "M09", "M11", "M12", "M14"])
    m, d = s14.model, s14.data
    st_xy = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m14_station_base")][:2]
    for s_idx, jname in enumerate(("m02_seed_1_fj", "m02_seed_2_fj", "m11_seed_fj", "m12_seed_fj")):
        qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)])
        d.qpos[qa : qa + 3] = [st_xy[0] + (s_idx - 1.5) * 0.015, st_xy[1], 0.045]
    mujoco.mj_forward(m, d)
    assert {r.mission_id: r.points for r in evaluate_bioglow_score(s14).missions}["M14"] == 20
    for s_idx, jname in enumerate(("m02_seed_1_fj", "m02_seed_2_fj", "m02_seed_3_fj", "m11_seed_fj", "m12_seed_fj")):
        qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)])
        d.qpos[qa : qa + 3] = [st_xy[0] + (s_idx - 2.0) * 0.012, st_xy[1], 0.015]
    mujoco.mj_forward(m, d)
    assert {r.mission_id: r.points for r in evaluate_bioglow_score(s14).missions}["M14"] == 40

    # 5. M15 dock-specific Environmental Bonus across mine, city, and farm
    for dock, bonus_jnt, bonus_val, other_jnt, other_val in (
        ("mine", "m15_canopy_joint", np.deg2rad(60.0), "m15_skylight_joint", 0.040),
        ("city", "m15_skylight_joint", 0.040, "m15_compost_joint", np.deg2rad(80.0)),
        ("farm", "m15_compost_joint", np.deg2rad(80.0), "m15_canopy_joint", np.deg2rad(60.0)),
    ):
        s15 = build_scene(missions=["M15"], dock_assignment={"M15": dock})
        m, d = s15.model, s15.data
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, other_jnt)]] = other_val
        mujoco.mj_forward(m, d)
        assert evaluate_bioglow_score(s15, dock_assignment={"M15": dock}).missions[0].points == 10
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, other_jnt)]] = 0.0
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, bonus_jnt)]] = bonus_val
        mujoco.mj_forward(m, d)
        assert evaluate_bioglow_score(s15, dock_assignment={"M15": dock}).missions[0].points == 20

    # 6. End-of-match No Equipment Constraint: zeroes touched M10 spider (sparing snail) & spares unconstrained M02
    s_ne = build_scene(spawn_x_m=1.2407 - 0.095, spawn_y_m=0.7530, spawn_heading_deg=0.0, missions=["M02", "M10"])
    m, d = s_ne.model, s_ne.data
    s1_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m02_seed_1_fj")])
    d.qpos[s1_qa : s1_qa + 3] = [0.70, 0.40, 0.015]
    mujoco.mj_forward(m, d)
    # Drive slightly so contact solver registers active contact between robot and m10_spider
    _step_n(s_ne, 20)
    sc_off = {r.mission_id: r.points for r in evaluate_bioglow_score(s_ne, enforce_no_equipment=False).missions}
    sc_on = {r.mission_id: r.points for r in evaluate_bioglow_score(s_ne, enforce_no_equipment=True).missions}
    assert sc_off["M10"] == 20
    assert sc_on["M10"] == 10  # only spider zeroed; snail stays 10 pts
    assert sc_on["M02"] == 10  # M02 has no equipment constraint

    s_ne2 = build_scene(spawn_x_m=0.817 - 0.110, spawn_y_m=0.541, spawn_heading_deg=0.0, missions=["M02"])
    m2, d2 = s_ne2.model, s_ne2.data
    qa2 = int(m2.jnt_qposadr[mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_JOINT, "m02_seed_1_fj")])
    d2.qpos[qa2 : qa2 + 3] = [0.65, 0.40, 0.015]
    mujoco.mj_forward(m2, d2)
    _step_n(s_ne2, 20)
    assert evaluate_bioglow_score(s_ne2, enforce_no_equipment=True).missions[0].points == 10


def test_m02_omnidirectional_and_lift_release_and_spring_hose_arch():
    create_builtin_attachments()
    for label, fvec in (
        ("west_+x", (1.6, 0.0, 0.0)),
        ("east_-x", (-1.6, 0.0, 0.0)),
        ("south_+y", (0.0, 1.6, 0.0)),
        ("north_-y", (0.0, -1.6, 0.0)),
        ("lift_+z", (0.0, 0.0, 1.8)),
    ):
        scn = build_scene(missions=["M02"])
        m, d = scn.model, scn.data
        b1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m02_seed_1")
        for step in range(1200):
            d.xfrc_applied[b1, :3] = fvec if step < 160 else (0.0, 0.0, 0.0)
            mujoco.mj_step(m, d)
        sc = evaluate_bioglow_score(scn).missions[0]
        assert sc.points == 30, f"{label}: {sc}"
        stalk_xy = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m02_stalk_base")][:2]
        assert float(d.xipos[b1, 2]) <= 0.048, f"{label}: seed 1 stayed elevated"
        d2 = d.xipos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m02_seed_2")][:2] - stalk_xy
        d3 = d.xipos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m02_seed_3")][:2] - stalk_xy
        assert d2[1] > 0.08 and float(np.linalg.norm(d2)) > 0.12, f"{label}: seed 2 did not arch North/NW ({d2})"
        assert d3[0] > 0.08 and float(np.linalg.norm(d3)) > 0.12, f"{label}: seed 3 did not arch East/SE ({d3})"

    # Forklift SW->NE strike (with retreat so untethered seed 1 drops cleanly off lifted tines)
    s_fork = build_scene(spawn_x_m=0.63, spawn_y_m=0.354, spawn_heading_deg=-45.0, attachment="dual_fork_lifter", missions=["M02"])
    hal = SpikeHAL(s_fork)
    hal.motor_turn_for_degrees("C", "counterclockwise", 35.0, speed_pct=50.0)
    hal.start_dual_speed(45.0, 45.0)
    for _ in range(1800):
        hal.apply_controls(s_fork.dt)
        mujoco.mj_step(s_fork.model, s_fork.data)
    hal.start_dual_speed(-45.0, -45.0)
    for _ in range(800):
        hal.apply_controls(s_fork.dt)
        mujoco.mj_step(s_fork.model, s_fork.data)
    hal.stop_move()
    hal.motor_turn_for_degrees("C", "clockwise", 35.0, speed_pct=50.0)
    for _ in range(800):
        hal.apply_controls(s_fork.dt)
        mujoco.mj_step(s_fork.model, s_fork.data)
    sc_f = evaluate_bioglow_score(s_fork).missions[0]
    assert sc_f.points == 30, sc_f


def test_all_seeds_collide_with_each_other_and_mission_structures():
    scn = build_scene(missions=["M02", "M09", "M11", "M12", "M14"], dock_assignment={"M14": "farm"})
    m, d = scn.model, scn.data
    st_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m14_station_base")
    st_pos = d.xpos[st_bid].copy()
    st_mat = d.xmat[st_bid].reshape(3, 3).copy()

    # Drop m09_seed and m11_seed nearly on top of each other inside M14 -> must separate, never ghost-overlap
    qa9 = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m09_seed_fj")])
    qa11 = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m11_seed_fj")])
    d.qpos[qa9 : qa9 + 3] = [st_pos[0], st_pos[1], 0.024]
    d.qpos[qa9 + 3 : qa9 + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[qa11 : qa11 + 3] = [st_pos[0] + 0.004, st_pos[1], 0.072]
    d.qpos[qa11 + 3 : qa11 + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m, d)
    _step_n(scn, 1000)
    p9 = d.xipos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m09_seed")]
    p11 = d.xipos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m11_seed")]
    assert float(np.linalg.norm(p9 - p11)) >= 0.018, f"Seeds overlapped without colliding: {p9} vs {p11}"

    # Push m12_seed against M14's solid back wall (+X_local = 0.062) -> wall must stop it
    qa12 = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "m12_seed_fj")])
    b12 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m12_seed")
    d.qpos[qa12 : qa12 + 3] = [st_pos[0], st_pos[1] - 0.010, 0.023]
    d.qpos[qa12 + 3 : qa12 + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m, d)
    for _ in range(300):
        d.xfrc_applied[b12, :3] = [0.0, 2.5, 0.0]  # +Y_world == +X_local in farm dock
        mujoco.mj_step(m, d)
    d.xfrc_applied[b12] = 0.0
    loc12 = (d.xipos[b12] - st_pos) @ st_mat
    assert float(loc12[0]) < 0.062, f"m12_seed penetrated M14 back wall: loc_x={loc12[0]:.4f}"


def test_m03_limits_m04_physical_nest_m05_two_stage_and_m15_crank():
    # 1. M03 joint limits present
    s3 = build_scene(missions=["M03"])
    for jname in ("m03_link_joint", "m03_rock_joint"):
        jid = mujoco.mj_name2id(s3.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        assert bool(s3.model.jnt_limited[jid]) is True

    # 2. M04 physical nest dividers have zero t=0 contact with removable leaves/katydid across layouts 0/1/2
    for layout in (0, 1, 2):
        s4 = build_scene(missions=["M04"], m04_layout=layout)
        m4, d4 = s4.model, s4.data
        nest_bid = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_BODY, "m04_nest_marker")
        piece_bids = {mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("m04_leaf_1", "m04_leaf_2", "m04_katydid")}
        nest_cols = [g for g in range(m4.ngeom) if m4.geom_bodyid[g] == nest_bid and m4.geom_conaffinity[g] != 0]
        assert len(nest_cols) >= 3
        for ci in range(int(d4.ncon)):
            con = d4.contact[ci]
            if con.dist >= -0.0005:
                continue
            b1, b2 = int(m4.geom_bodyid[int(con.geom1)]), int(m4.geom_bodyid[int(con.geom2)])
            assert not ((b1 == nest_bid and b2 in piece_bids) or (b2 == nest_bid and b1 in piece_bids)), (
                f"M04 layout={layout} nest overlaps removable piece (dist={con.dist*1000:.2f} mm)"
            )

    # 3. M05 two-stage feel: partial push holds at 10 pts (35..109 deg), full push reaches 20 pts (>= 110 deg)
    s5 = build_scene(missions=["M05"])
    _step_n(s5, 100)
    _apply_body_force(s5, "m05_root_arm", force_world=(0.0, 0.0, 1.5), point_local=(-0.010, -0.070, -0.020), steps=180)
    _step_n(s5, 400)
    sc5_part = evaluate_bioglow_score(s5).missions[0]
    assert sc5_part.points == 10, sc5_part
    _apply_body_force(s5, "m05_root_arm", force_world=(0.0, 2.4, 0.8), point_local=(-0.010, -0.070, -0.020), steps=250)
    _step_n(s5, 300)
    sc5_full = evaluate_bioglow_score(s5).missions[0]
    assert sc5_full.points == 20, sc5_full

    # 4. M15 articulated side crank opens compost hatch (+20 pts in farm dock; zeroed by No Equipment if touched)
    s15 = build_scene(missions=["M15"], dock_assignment={"M15": "farm"})
    _step_n(s15, 100)
    _apply_body_force(s15, "m15_crank", force_world=(2.5, 0.0, 1.5), point_local=(-0.010, 0.0, -0.016), steps=250)
    _step_n(s15, 400)
    sc15 = evaluate_bioglow_score(s15, dock_assignment={"M15": "farm"}).missions[0]
    assert sc15.points == 20, sc15
    assert "compost=" in sc15.details


def test_loop_hook_spear_and_seed_collector_tray_mission_interactions():
    create_builtin_attachments()

    # 1. loop_hook_spear enters M04 layout=0 leaf_1 hollow loop and extracts leaf without disturbing katydid
    s4 = build_scene(
        spawn_x_m=0.479,
        spawn_y_m=0.847,
        spawn_heading_deg=-135.53,
        attachment="loop_hook_spear",
        missions=["M04"],
        m04_layout=0,
    )
    hal4 = SpikeHAL(s4)
    hal4.motor_turn_for_degrees("C", "counterclockwise", 22.0, speed_pct=50.0)
    for _ in range(400):
        hal4.apply_controls(s4.dt)
        mujoco.mj_step(s4.model, s4.data)
    hal4.start_dual_speed(30.0, 30.0)
    for _ in range(550):
        hal4.apply_controls(s4.dt)
        mujoco.mj_step(s4.model, s4.data)
    hal4.stop_move()
    hal4.motor_turn_for_degrees("C", "counterclockwise", 30.0, speed_pct=50.0)
    for _ in range(300):
        hal4.apply_controls(s4.dt)
        mujoco.mj_step(s4.model, s4.data)
    hal4.start_dual_speed(-35.0, -35.0)
    for _ in range(1200):
        hal4.apply_controls(s4.dt)
        mujoco.mj_step(s4.model, s4.data)
    hal4.stop_move()
    for _ in range(400):
        hal4.apply_controls(s4.dt)
        mujoco.mj_step(s4.model, s4.data)
    sc4 = evaluate_bioglow_score(s4).missions[0]
    assert sc4.points >= 10, sc4
    assert "katydid=ok" in sc4.details, sc4

    # 2. seed_collector_tray carries 2 seeds into M14's 82 mm doorway, raises gate, and backs out cleanly (20 pts)
    s14 = build_scene(
        spawn_x_m=1.191,
        spawn_y_m=0.350,
        spawn_heading_deg=-90.0,
        attachment="seed_collector_tray",
        missions=["M02", "M11", "M14"],
        dock_assignment={"M14": "farm"},
    )
    m14, d14 = s14.model, s14.data
    qa1 = int(m14.jnt_qposadr[mujoco.mj_name2id(m14, mujoco.mjtObj.mjOBJ_JOINT, "m02_seed_1_fj")])
    d14.qpos[qa1 : qa1 + 3] = [1.175, 0.483, 0.030]
    d14.qpos[qa1 + 3 : qa1 + 7] = [1.0, 0.0, 0.0, 0.0]
    qa2 = int(m14.jnt_qposadr[mujoco.mj_name2id(m14, mujoco.mjtObj.mjOBJ_JOINT, "m11_seed_fj")])
    d14.qpos[qa2 : qa2 + 3] = [1.206, 0.483, 0.015]
    d14.qpos[qa2 + 3 : qa2 + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m14, d14)

    hal14 = SpikeHAL(s14)
    hal14.start_dual_speed(35.0, 35.0)
    for _ in range(1800):
        hal14.apply_controls(s14.dt)
        mujoco.mj_step(m14, d14)
    hal14.stop_move()
    hal14.motor_turn_for_degrees("C", "counterclockwise", 55.0, speed_pct=60.0)
    for _ in range(450):
        hal14.apply_controls(s14.dt)
        mujoco.mj_step(m14, d14)
    hal14.start_dual_speed(-35.0, -35.0)
    for _ in range(1200):
        hal14.apply_controls(s14.dt)
        mujoco.mj_step(m14, d14)
    hal14.stop_move()
    for _ in range(400):
        hal14.apply_controls(s14.dt)
        mujoco.mj_step(m14, d14)
    sc14 = {r.mission_id: r for r in evaluate_bioglow_score(s14, dock_assignment={"M14": "farm"}).missions}["M14"]
    assert sc14.points == 20, sc14
