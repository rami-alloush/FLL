"""2.5-Minute Full Match Multi-Launch Runner for the FLL BIOGLOW Simulator.

Executes a sequence of autonomous robot launches within the official 150-second
FLL Robot Game clock, preserving every mission model and loose cargo joint's
exact MuJoCo state across pit stops and swappable 3D attachment changes.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from fll_sim.engine.scene import FLLScene, RobotProfile, build_scene
from fll_sim.llsp3.parser import LLSP3Program, load_llsp3
from fll_sim.llsp3.runtime import WordBlocksRuntime
from fll_sim.missions.bioglow import ScoreReport, evaluate_bioglow_score
from fll_sim.spike_hal.hal import SpikeHAL

# Official FLL BIOGLOW Precision Token scoring table (remaining tokens -> points)
PRECISION_TOKEN_POINTS: dict[int, int] = {
    6: 50,
    5: 50,
    4: 35,
    3: 25,
    2: 15,
    1: 10,
    0: 0,
}

# Number of generalized coordinates (nq) and velocities (nv) per MuJoCo joint type
_JNT_NQ_NV: dict[int, tuple[int, int]] = {
    int(mujoco.mjtJoint.mjJNT_FREE): (7, 6),
    int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
    int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1),
    int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1),
}


def precision_token_points(tokens: int) -> int:
    """Returns official FLL BIOGLOW Precision Token points for 0..6 remaining tokens."""
    clamped = max(0, min(6, int(tokens)))
    return PRECISION_TOKEN_POINTS[clamped]


@dataclass
class LaunchSpec:
    """Configuration for a single autonomous robot launch during a 2:30 FLL match."""

    name: str
    llsp3_path: Path | str
    attachment: str = "default"
    x_m: float = 0.34
    y_m: float = 0.24
    heading_deg: float = 0.0
    procedure_name: str | None = None
    procedure_args: list[str] = field(default_factory=list)
    pit_stop_s: float = 5.0
    max_launch_s: float = 45.0


@dataclass
class LaunchResult:
    """Outcome and telemetry summary of a single launch inside a match."""

    name: str
    start_time_s: float
    end_time_s: float
    sim_duration_s: float
    completed: bool
    final_pose: tuple[float, float, float]
    trajectory: list[tuple[float, float, float, float]]
    score_delta_pts: int
    error: str | None = None


@dataclass
class MatchReport:
    """Aggregated scorecard and timeline for a full multi-launch BIOGLOW match."""

    launches: list[LaunchResult]
    total_match_time_s: float
    match_limit_s: float
    timed_out: bool
    precision_tokens: int
    precision_points: int
    mission_score: ScoreReport
    total_points: int
    equipment_inspection_passed: bool = False
    equipment_inspection_points: int = 0

    def format_summary(self) -> str:
        status = "TIME EXPIRED" if self.timed_out else "COMPLETED"
        lines = [
            f"=== FLL BIOGLOW Full Match Summary ({status}) ===",
            f"Match Clock: {self.total_match_time_s:.2f} s / {self.match_limit_s:.1f} s",
            "",
            "Launches:",
        ]
        for idx, lr in enumerate(self.launches, start=1):
            x, y, h = lr.final_pose
            flag = "OK" if lr.completed else "TIMEOUT/STOP"
            err_suffix = f" [err: {lr.error}]" if lr.error else ""
            lines.append(
                f"  {idx}. {lr.name:24s} | {lr.start_time_s:6.2f}s -> {lr.end_time_s:6.2f}s "
                f"(dur {lr.sim_duration_s:5.2f}s) | {flag:12s} | "
                f"pose=({x:.3f}, {y:.3f}, {h:+.1f}deg) | delta={lr.score_delta_pts:+d} pts{err_suffix}"
            )
        lines.append("")
        lines.append(self.mission_score.format_table())
        insp_label = "PASS" if self.equipment_inspection_passed else "FAIL"
        lines.append(
            f"  Equipment Inspection ({insp_label}): +{self.equipment_inspection_points} pts"
        )
        lines.append(
            f"  Precision Tokens ({self.precision_tokens}/6): +{self.precision_points} pts"
        )
        lines.append(
            f"  GRAND TOTAL: {self.total_points} pts "
            f"(missions={self.mission_score.total_points}, inspection={self.equipment_inspection_points}, precision={self.precision_points})"
        )
        return "\n".join(lines)


def check_equipment_inspection(scene: FLLScene) -> tuple[bool, int, str]:
    """Evaluates official BIOGLOW Equipment Inspection (+20 pts, Rulebook p. 8 & p. 12).

    Passes when the robot, its attachments, and any team equipment (e.g. ``m13_keystone``)
    fit completely inside one Launch Area quarter-circle (radius 490 mm at either bottom
    mat corner) and under the 305 mm (12 in) height limit.
    """
    m, d = scene.model, scene.data
    bodies = _robot_body_ids(m)
    ks_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m13_keystone")
    if ks_bid >= 0:
        bodies.add(ks_bid)
    if not bodies:
        return (False, 0, "no robot body found")

    pts_list: list[np.ndarray] = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in bodies:
            continue
        is_col = m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0
        gt = int(m.geom_type[g])
        if not is_col and gt != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        gp = d.geom_xpos[g]
        gm = d.geom_xmat[g].reshape(3, 3)
        gs = m.geom_size[g]
        if gt == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            pts_list.append(v @ gm.T + gp)
        elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * gs
            pts_list.append(c @ gm.T + gp)
        elif gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            r = gs[0]
            pts_list.append(np.array([[sx * r, sy * r, sz * r] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) + gp)
        elif gt in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            r = gs[0]
            h = gs[1] + (r if gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
            c = np.array([[sx * r, sy * r, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            pts_list.append(c @ gm.T + gp)

    if not pts_list:
        return (False, 0, "no equipment geoms found")

    all_pts = np.vstack(pts_list)
    max_z = float(all_pts[:, 2].max())
    if max_z > 0.305:
        return (False, 0, f"height {max_z*1000:.1f}mm > 305mm limit")

    # Left & Right Launch Area quarter-circles (radius 490 mm from mat SW/SE corners)
    eps = 1e-4
    left_r = np.hypot(all_pts[:, 0] - 0.181, all_pts[:, 1] - 0.0)
    in_left = bool(
        np.all(all_pts[:, 0] >= 0.181 - eps)
        and np.all(all_pts[:, 1] >= 0.0 - eps)
        and np.all(left_r <= 0.490 + eps)
    )
    right_r = np.hypot(all_pts[:, 0] - 2.181, all_pts[:, 1] - 0.0)
    in_right = bool(
        np.all(all_pts[:, 0] <= 2.181 + eps)
        and np.all(all_pts[:, 1] >= 0.0 - eps)
        and np.all(right_r <= 0.490 + eps)
    )
    if in_left:
        return (True, 20, f"left launch area (max_r={float(left_r.max())*1000:.0f}mm, h={max_z*1000:.0f}mm)")
    if in_right:
        return (True, 20, f"right launch area (max_r={float(right_r.max())*1000:.0f}mm, h={max_z*1000:.0f}mm)")
    return (
        False,
        0,
        f"outside launch area (left_r={float(left_r.max())*1000:.0f}mm, right_r={float(right_r.max())*1000:.0f}mm, h={max_z*1000:.0f}mm)",
    )


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    """Returns body IDs for 'robot' and all descendant bodies (wheels, arms, attachments)."""
    robot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot")
    if robot_bid < 0:
        return set()
    robot_bodies: set[int] = {robot_bid}
    for bid in range(model.nbody):
        if int(model.body_parentid[bid]) in robot_bodies:
            robot_bodies.add(bid)
    return robot_bodies


def capture_mission_state(scene: FLLScene) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Captures exact (qpos, qvel) slices for every non-robot (mission & cargo) joint."""
    model = scene.model
    data = scene.data
    robot_bodies = _robot_body_ids(model)
    state: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for jid in range(model.njnt):
        if int(model.jnt_bodyid[jid]) in robot_bodies:
            continue
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not jname:
            continue
        jtype = int(model.jnt_type[jid])
        nq, nv = _JNT_NQ_NV[jtype]
        qadr = int(model.jnt_qposadr[jid])
        vadr = int(model.jnt_dofadr[jid])
        state[jname] = (
            data.qpos[qadr : qadr + nq].copy(),
            data.qvel[vadr : vadr + nv].copy(),
        )
    return state


def restore_mission_state(
    scene: FLLScene,
    state: dict[str, tuple[np.ndarray, np.ndarray]],
) -> int:
    """Restores persisted (qpos, qvel) slices onto all matching non-robot joints and runs mj_forward."""
    model = scene.model
    data = scene.data
    robot_bodies = _robot_body_ids(model)
    restored = 0

    for jname, (qpos_slice, qvel_slice) in state.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0 or int(model.jnt_bodyid[jid]) in robot_bodies:
            continue
        jtype = int(model.jnt_type[jid])
        nq, nv = _JNT_NQ_NV[jtype]
        if len(qpos_slice) != nq or len(qvel_slice) != nv:
            continue
        qadr = int(model.jnt_qposadr[jid])
        vadr = int(model.jnt_dofadr[jid])
        data.qpos[qadr : qadr + nq] = qpos_slice
        data.qvel[vadr : vadr + nv] = qvel_slice
        restored += 1

    mujoco.mj_forward(model, data)
    return restored


class MatchRunner:
    """Runs a full 2.5-minute (150 s) multi-launch FLL BIOGLOW match with persistent mission state."""

    def __init__(
        self,
        launches: list[LaunchSpec],
        robot_profile: RobotProfile | Path | str | None = None,
        missions: str | list[str] = "all",
        dock_assignment: str | dict[str, str] | None = None,
        m04_layout: int = 0,
        match_limit_s: float = 150.0,
        initial_precision_tokens: int = 6,
        *,
        include_equipment_inspection: bool = True,
        enforce_no_equipment: bool = False,
        opposing_m05_extended: bool | None = None,
        opposing_m07_extended: bool | None = None,
        yaw_drift_dps: float = 0.0,
        sensor_noise: float = 0.0,
        enable_dc_torque_curve: bool = True,
        backlash_deg: float = 1.0,
        vm_tick_s: float = 0.01,
        seed: int = 0,
    ) -> None:
        self.launches = list(launches)
        if robot_profile is None or isinstance(robot_profile, RobotProfile):
            self.robot_profile = robot_profile
        else:
            self.robot_profile = RobotProfile.load(Path(robot_profile))
        self.missions = missions
        self.dock_assignment = dock_assignment
        self.m04_layout = int(m04_layout)
        self.match_limit_s = max(0.0, float(match_limit_s))
        self.initial_precision_tokens = max(0, min(6, int(initial_precision_tokens)))
        self.include_equipment_inspection = bool(include_equipment_inspection)
        self.enforce_no_equipment = bool(enforce_no_equipment)
        self.opposing_m05_extended = opposing_m05_extended
        self.opposing_m07_extended = opposing_m07_extended
        self.yaw_drift_dps = yaw_drift_dps
        self.sensor_noise = sensor_noise
        self.enable_dc_torque_curve = enable_dc_torque_curve
        self.backlash_deg = backlash_deg
        self.vm_tick_s = vm_tick_s
        self.seed = seed
        self.last_scene: FLLScene | None = None

    def _build_launch_scene(self, spec: LaunchSpec | None) -> FLLScene:
        kwargs: dict[str, Any] = {
            "profile": self.robot_profile,
            "missions": self.missions,
            "dock_assignment": self.dock_assignment,
        }
        if spec is not None:
            kwargs["spawn_x_m"] = spec.x_m
            kwargs["spawn_y_m"] = spec.y_m
            kwargs["spawn_heading_deg"] = spec.heading_deg
            kwargs["attachment"] = spec.attachment
        if "m04_layout" in inspect.signature(build_scene).parameters:
            kwargs["m04_layout"] = self.m04_layout
        return build_scene(**kwargs)

    def _evaluate_score(self, scene: FLLScene) -> ScoreReport:
        params = inspect.signature(evaluate_bioglow_score).parameters
        kwargs: dict[str, Any] = {"dock_assignment": self.dock_assignment}
        if "m04_layout" in params:
            kwargs["m04_layout"] = self.m04_layout
        if "enforce_no_equipment" in params:
            kwargs["enforce_no_equipment"] = self.enforce_no_equipment
        if "opposing_m05_extended" in params:
            kwargs["opposing_m05_extended"] = self.opposing_m05_extended
        if "opposing_m07_extended" in params:
            kwargs["opposing_m07_extended"] = self.opposing_m07_extended
        return evaluate_bioglow_score(scene, **kwargs)

    @staticmethod
    def _load_program(source: Path | str | LLSP3Program) -> LLSP3Program:
        if isinstance(source, LLSP3Program):
            return source
        return load_llsp3(source)

    def run(self) -> MatchReport:
        """Executes all configured launches in sequence and returns a complete MatchReport."""
        launch_results: list[LaunchResult] = []
        match_time_s = 0.0
        timed_out = False
        persisted_state: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        persisted_m04_left = False
        equip_passed = False
        equip_pts = 0
        last_scene: FLLScene | None = None
        current_score: ScoreReport | None = None
        prev_mission_pts = 0

        for idx, spec in enumerate(self.launches):
            # Pit stop between Launch k and Launch k+1
            if idx > 0:
                pit_s = max(0.0, float(spec.pit_stop_s))
                match_time_s += pit_s
                if match_time_s >= self.match_limit_s - 1e-9:
                    timed_out = True
                    match_time_s = self.match_limit_s
                    launch_results.append(
                        LaunchResult(
                            name=spec.name,
                            start_time_s=match_time_s,
                            end_time_s=match_time_s,
                            sim_duration_s=0.0,
                            completed=False,
                            final_pose=(spec.x_m, spec.y_m, spec.heading_deg),
                            trajectory=[],
                            score_delta_pts=0,
                            error="Match time limit reached during pit stop",
                        )
                    )
                    continue

            remaining_match_s = max(0.0, self.match_limit_s - match_time_s)
            if remaining_match_s <= 1e-9:
                timed_out = True
                launch_results.append(
                    LaunchResult(
                        name=spec.name,
                        start_time_s=match_time_s,
                        end_time_s=match_time_s,
                        sim_duration_s=0.0,
                        completed=False,
                        final_pose=(spec.x_m, spec.y_m, spec.heading_deg),
                        trajectory=[],
                        score_delta_pts=0,
                        error="Match time limit reached before launch",
                    )
                )
                continue

            # Rebuild scene with this launch's attachment & Launch Area pose
            scene = self._build_launch_scene(spec)
            if idx == 0 and self.include_equipment_inspection:
                equip_passed, equip_pts, _ = check_equipment_inspection(scene)
            if persisted_state is not None:
                restore_mission_state(scene, persisted_state)
                scene.m04_katydid_left_habitat = persisted_m04_left
            else:
                baseline_score = self._evaluate_score(scene)
                prev_mission_pts = baseline_score.total_points

            program = self._load_program(spec.llsp3_path)
            hal = SpikeHAL(
                scene,
                yaw_drift_dps=self.yaw_drift_dps,
                sensor_noise=self.sensor_noise,
                enable_dc_torque_curve=self.enable_dc_torque_curve,
                backlash_deg=self.backlash_deg,
            )

            launch_budget_s = min(max(0.0, float(spec.max_launch_s)), remaining_match_s)
            runtime = WordBlocksRuntime(
                program=program,
                scene=scene,
                hal=hal,
                vm_tick_s=self.vm_tick_s,
                max_sim_time_s=launch_budget_s,
                seed=self.seed + idx,
            )

            start_t = match_time_s
            sim_res = runtime.run_headless(
                procedure_name=spec.procedure_name,
                procedure_args=list(spec.procedure_args),
            )

            # Respect the hard 2:30 match clock cap (accounting for run_headless 0.1 s settle)
            raw_dur = float(sim_res.sim_time_s)
            hit_match_cap = (not sim_res.completed and launch_budget_s >= remaining_match_s - 1e-6) or (
                start_t + raw_dur >= self.match_limit_s - 1e-6 and not sim_res.completed
            )
            sim_duration_s = min(raw_dur, remaining_match_s)
            end_t = min(self.match_limit_s, start_t + sim_duration_s)
            if hit_match_cap:
                timed_out = True
                end_t = self.match_limit_s

            # Shift trajectory timestamps to match-clock timeline
            shifted_traj = [
                (min(self.match_limit_s, start_t + t), x, y, h)
                for (t, x, y, h) in sim_res.trajectory
            ]

            # Persist exact mission & cargo joint state (plus sticky M04 flag) for the next launch
            scene.update_match_flags()
            persisted_m04_left = bool(persisted_m04_left or scene.m04_katydid_left_habitat)
            persisted_state = capture_mission_state(scene)
            current_score = self._evaluate_score(scene)
            score_delta = current_score.total_points - prev_mission_pts
            prev_mission_pts = current_score.total_points

            match_time_s = end_t
            last_scene = scene

            launch_results.append(
                LaunchResult(
                    name=spec.name,
                    start_time_s=start_t,
                    end_time_s=end_t,
                    sim_duration_s=sim_duration_s,
                    completed=bool(sim_res.completed and not hit_match_cap),
                    final_pose=sim_res.final_pose,
                    trajectory=shifted_traj,
                    score_delta_pts=score_delta,
                    error=sim_res.error,
                )
            )

        if last_scene is None or current_score is None:
            last_scene = self._build_launch_scene(None)
            if self.include_equipment_inspection:
                equip_passed, equip_pts, _ = check_equipment_inspection(last_scene)
            current_score = self._evaluate_score(last_scene)

        self.last_scene = last_scene
        prec_tokens = self.initial_precision_tokens
        prec_pts = precision_token_points(prec_tokens)
        total_pts = current_score.total_points + prec_pts + equip_pts

        return MatchReport(
            launches=launch_results,
            total_match_time_s=match_time_s,
            match_limit_s=self.match_limit_s,
            timed_out=timed_out,
            precision_tokens=prec_tokens,
            precision_points=prec_pts,
            mission_score=current_score,
            total_points=total_pts,
            equipment_inspection_passed=equip_passed,
            equipment_inspection_points=equip_pts,
        )
