"""CLI for the FLL BIOGLOW 3D MuJoCo SPIKE Prime Simulator."""

from __future__ import annotations

import argparse
import itertools
import multiprocessing
import signal
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import yaml

from fll_sim.cad import (
    BUILTIN_ATTACHMENT_NAMES,
    create_builtin_attachments,
    import_cad_attachment,
    import_studio_attachment,
    inspect_studio_io,
)
from fll_sim.calibration import (
    CalibrationMeasurement,
    fit_robot_profile,
    render_trajectory_overlay,
    run_sim_calibration_suite,
)
from fll_sim.engine import (
    CAMERA_MODES,
    LaunchSpec,
    MatchRunner,
    RobotProfile,
    build_scene,
    discover_workspace_llsp3,
    run_interactive_drive,
)
from fll_sim.llsp3 import WordBlocksRuntime, load_llsp3
from fll_sim.missions import ALL_MISSIONS, evaluate_bioglow_score, parse_dock_assignment
from fll_sim.spike_hal import SpikeHAL

_DOCK_PERMUTATIONS = [
    f"M13={p[0]},M14={p[1]},M15={p[2]}"
    for p in itertools.permutations(("mine", "farm", "city"))
]


def _ensure_builtin_attachments(att_name: str | None) -> None:
    if att_name in BUILTIN_ATTACHMENT_NAMES:
        create_builtin_attachments()


def _parse_port_map(spec: str | None) -> dict[str, str | None] | None:
    if not spec:
        return None
    out: dict[str, str | None] = {}
    for entry in spec.split(","):
        if "=" not in entry:
            continue
        k, v = entry.split("=", 1)
        val = v.strip().upper()
        out[k.strip()] = None if val in ("", "NONE", "FIXED", "STATIC") else val
    return out or None


def _update_viewer_trail(viewer: object, trajectory: list[tuple[float, float, float, float]]) -> None:
    """Draws a live 3D glowing breadcrumb trail along the BIOGLOW mat inside MuJoCo's user_scn."""
    scn = getattr(viewer, "user_scn", None)
    if scn is None or not trajectory:
        return
    # Sample at most 180 evenly spaced breadcrumbs
    step = max(1, len(trajectory) // 180)
    pts = trajectory[::step]
    max_g = min(len(pts), scn.maxgeom)
    scn.ngeom = 0
    ident = np.eye(3, dtype=np.float64).ravel()
    size = np.array([0.0045, 0.0, 0.0], dtype=np.float64)
    for idx in range(max_g):
        _, x, y, _ = pts[idx]
        frac = idx / max(1, max_g - 1)
        rgba = np.array([0.05 + 0.90 * frac, 0.85, 0.98 - 0.55 * frac, 0.85], dtype=np.float32)
        pos = np.array([x, y, 0.005], dtype=np.float64)
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            size,
            pos,
            ident,
            rgba,
        )
        scn.ngeom += 1


def _cmd_inspect(args: argparse.Namespace) -> None:
    prog = load_llsp3(args.llsp3)
    print(f"Program: {prog.name} ({prog.project_type})")
    print(f"Start hats: {len(prog.start_hats)}")
    print(f"Variables ({len(prog.variables)}): {prog.variables}")
    print(f"My Blocks ({len(prog.procedures)}):")
    for pc, pdef in prog.procedures.items():
        print(f"  - {pc}  args={pdef.arg_names}")
    print(f"Unique opcodes ({len(prog.opcodes)}): {', '.join(sorted(prog.opcodes))}")


def _cmd_import_cad(args: argparse.Namespace) -> None:
    src = Path(args.mesh)
    if src.suffix.lower() in (".io", ".ldr", ".mpd"):
        summary = inspect_studio_io(src)
        print(f"BrickLink Studio / LDraw file: {summary.path.name}")
        print(f"  Total LEGO parts: {summary.total_parts} (est. mass: {summary.estimated_mass_kg*1000:.0f} g)")
        for sm, cnt in summary.submodels.items():
            print(f"    - {sm}: {cnt} parts")
        if args.inspect_only:
            return

        t0 = time.perf_counter()
        yaml_path = import_studio_attachment(
            io_or_mpd_path=src,
            name=args.name,
            port_map=_parse_port_map(args.port_map),
            ldraw_dir=args.ldraw_dir,
        )
        elapsed = time.perf_counter() - t0
        print(f"Converted Studio/LDraw model '{args.name}' via CoACD in {elapsed:.2f}s -> {yaml_path}")
        print(f"Run with: uv run fll-sim run <file.llsp3> --attachment {args.name}")
        return

    port = None if (args.port is None or args.port.lower() in ("none", "fixed", "static")) else args.port.upper()
    jr = (args.min_deg, args.max_deg) if port is not None else None
    t0 = time.perf_counter()
    yaml_path = import_cad_attachment(
        mesh_path=src,
        name=args.name,
        port=port,
        scale=args.scale,
        mass_kg=args.mass_g / 1000.0,
        mount_pos_m=(args.mount_x, args.mount_y, args.mount_z),
        joint_range_deg=jr,
        detail=args.detail,
    )
    elapsed = time.perf_counter() - t0
    print(f"Imported mesh attachment '{args.name}' via CoACD in {elapsed:.2f}s -> {yaml_path}")
    print(f"Run with: uv run fll-sim run <file.llsp3> --attachment {args.name}")


def _cmd_calibrate(args: argparse.Namespace) -> None:
    profile = RobotProfile.load(Path(args.robot) if args.robot else None)
    print(f"Running 6-test MuJoCo calibration benchmark on profile '{profile.name}'...")
    report = run_sim_calibration_suite(profile)
    print(report.format_table())

    if args.fit:
        meas = CalibrationMeasurement(
            straight_target_cm=100.0,
            straight_actual_cm=args.straight_cm,
            straight_lateral_drift_cm=args.lateral_drift_cm,
            turn_90_actual_deg=args.turn_90_deg,
            turn_360_actual_deg=args.turn_360_deg,
        )
        out_path = Path(args.out) if args.out else (Path("assets/robots") / f"{profile.name}_cal.yaml")
        fit = fit_robot_profile(profile, meas, out_path)
        print("\n" + fit.format_summary())


def _cmd_match(args: argparse.Namespace) -> None:
    cfg_path = Path(args.match_yaml).resolve()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    base_dir = cfg_path.parent

    launches: list[LaunchSpec] = []
    for item in raw.get("launches", []):
        att = str(item.get("attachment", "default"))
        _ensure_builtin_attachments(att)
        lp = Path(item["llsp3"])
        if not lp.is_absolute():
            lp = (base_dir / lp).resolve()
        launches.append(
            LaunchSpec(
                name=str(item.get("name", lp.stem)),
                llsp3_path=lp,
                attachment=att,
                x_m=float(item.get("x_m", 0.34)),
                y_m=float(item.get("y_m", 0.24)),
                heading_deg=float(item.get("heading_deg", 0.0)),
                procedure_name=item.get("procedure"),
                procedure_args=[str(a) for a in item.get("procedure_args", [])],
                pit_stop_s=float(item.get("pit_stop_s", 5.0)),
                max_launch_s=float(item.get("max_launch_s", 45.0)),
            )
        )

    profile = RobotProfile.load(Path(args.robot) if args.robot else None)
    runner = MatchRunner(
        launches=launches,
        robot_profile=profile,
        missions=args.missions or raw.get("missions", "all"),
        dock_assignment=args.docks or raw.get("docks"),
        m04_layout=args.m04_layout if args.m04_layout is not None else int(raw.get("m04_layout", 0)),
        match_limit_s=float(raw.get("match_limit_s", 150.0)),
        initial_precision_tokens=int(raw.get("initial_precision_tokens", 6)),
    )
    t0 = time.perf_counter()
    report = runner.run()
    wall = time.perf_counter() - t0
    print(report.format_summary())
    print(f"Wall time: {wall:.2f}s")

    if args.overlay:
        named_trajs = {lr.name: lr.trajectory for lr in report.launches if lr.trajectory}
        out_png = render_trajectory_overlay(
            named_trajs,
            args.overlay,
            title=f"Full Match ({report.total_points} pts, {report.total_match_time_s:.1f}s)",
            monte_carlo=False,
        )
        print(f"Saved multi-launch overlay -> {out_png}")


def _format_hud_line(snap: dict, total_points: int) -> str:
    pose = snap["pose"]
    px = float(pose["x_m"]) if isinstance(pose, dict) else float(pose[0])
    py = float(pose["y_m"]) if isinstance(pose, dict) else float(pose[1])
    return (
        f"\r  t={float(snap['sim_time_s']):5.2f}s | pos=({px:.2f},{py:.2f}) | "
        f"yaw={float(snap['gyro_yaw_deg']):+6.1f}deg | dist={float(snap['distance_mm']):6.0f}mm | "
        f"score={int(total_points):3d} pts   "
    )


def _cmd_run(args: argparse.Namespace) -> None:
    _ensure_builtin_attachments(args.attachment)
    prog = load_llsp3(args.llsp3)
    profile = RobotProfile.load(Path(args.robot) if args.robot else None)
    docks = parse_dock_assignment(args.docks)
    scene = build_scene(
        profile=profile,
        spawn_x_m=args.x,
        spawn_y_m=args.y,
        spawn_heading_deg=args.heading,
        attachment=args.attachment,
        missions=args.missions,
        dock_assignment=docks,
        m04_layout=args.m04_layout,
    )
    hal = SpikeHAL(scene)
    runtime = WordBlocksRuntime(
        program=prog,
        scene=scene,
        hal=hal,
        max_sim_time_s=args.max_time,
    )

    if args.headless:
        t0 = time.perf_counter()
        res = runtime.run_headless(procedure_name=args.proc, procedure_args=args.proc_arg)
        wall = time.perf_counter() - t0
        x, y, h = res.final_pose
        print(
            f"[{res.program_name}] completed={res.completed} sim_t={res.sim_time_s:.2f}s "
            f"(wall={wall:.2f}s, {res.sim_time_s / max(wall, 1e-6):.1f}x RT)"
        )
        print(f"  Final pose: x={x:.3f} m, y={y:.3f} m, heading={h:.1f} deg")
        if res.unknown_opcodes:
            print(f"  Unknown opcodes: {res.unknown_opcodes}")
        if res.error:
            print(f"  ERROR: {res.error}")
        score = evaluate_bioglow_score(scene, dock_assignment=docks, m04_layout=args.m04_layout)
        if score.missions:
            print(score.format_table())
        if args.overlay:
            out_png = render_trajectory_overlay(
                res.trajectory,
                args.overlay,
                title=f"{res.program_name} ({score.total_points} pts)",
            )
            print(f"Saved trajectory overlay -> {out_png}")
        return

    runtime.start(procedure_name=args.proc, procedure_args=args.proc_arg)
    speed_scale = max(0.05, float(args.speed))
    stop_requested = False

    def _on_sigint(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)
    print(
        f"Running '{prog.name}' in studio 3D MuJoCo viewer (speed={speed_scale}x, "
        f"attachment={args.attachment}, missions={args.missions}). Close window or press Ctrl+C to exit."
    )
    finished_program = False
    last_hud_t = -1.0
    prev_sim_time = 0.0
    try:
        with mujoco.viewer.launch_passive(scene.model, scene.data) as viewer:
            viewer.cam.lookat[:] = [1.181, 0.5715, 0.05]
            viewer.cam.distance = 2.45
            viewer.cam.elevation = -55.0
            viewer.cam.azimuth = 90.0

            while viewer.is_running() and not stop_requested:
                # Detect user pressing Backspace (Reset) in MuJoCo viewer and cleanly restart program
                if scene.sim_time < prev_sim_time - 1e-6:
                    scene.reset(x_m=args.x, y_m=args.y, heading_deg=args.heading)
                    hal = SpikeHAL(scene)
                    runtime = WordBlocksRuntime(
                        program=prog,
                        scene=scene,
                        hal=hal,
                        max_sim_time_s=args.max_time,
                    )
                    runtime.start(procedure_name=args.proc, procedure_args=args.proc_arg)
                    finished_program = False
                    last_hud_t = -1.0
                    prev_sim_time = 0.0
                    print("\n[Viewer Reset] Restarting program from t=0.00s...")
                prev_sim_time = scene.sim_time

                if not finished_program:
                    t_start = time.perf_counter()
                    alive = runtime.step_vm_tick()
                    if not args.no_trail:
                        _update_viewer_trail(viewer, scene.trajectory)
                    viewer.sync()
                    if scene.sim_time - last_hud_t >= 0.5:
                        last_hud_t = scene.sim_time
                        snap = hal.telemetry_snapshot()
                        sc_now = evaluate_bioglow_score(scene, dock_assignment=docks, m04_layout=args.m04_layout)
                        print(_format_hud_line(snap, sc_now.total_points), end="", flush=True)
                    if not alive or scene.sim_time >= args.max_time:
                        finished_program = True
                        hal.stop_move()
                        x, y, h = scene.robot_pose()
                        print(
                            f"\nProgram finished at t={scene.sim_time:.2f}s | "
                            f"pose=({x:.3f} m, {y:.3f} m, {h:.1f} deg)"
                        )
                        if runtime.unknown_opcodes:
                            print(f"  Unknown opcodes: {sorted(runtime.unknown_opcodes)}")
                        score = evaluate_bioglow_score(scene, dock_assignment=docks, m04_layout=args.m04_layout)
                        if score.missions:
                            print(score.format_table())
                        if args.overlay:
                            out_png = render_trajectory_overlay(
                                scene.trajectory,
                                args.overlay,
                                title=f"{prog.name} ({score.total_points} pts)",
                            )
                            print(f"Saved trajectory overlay -> {out_png}")
                        if args.auto_close:
                            break
                        print("Viewer paused on final frame — close window or press Ctrl+C to exit.")
                    else:
                        target_dt = runtime.vm_tick_s / speed_scale
                        elapsed = time.perf_counter() - t_start
                        if elapsed < target_dt:
                            time.sleep(target_dt - elapsed)
                else:
                    time.sleep(0.05)
                    viewer.sync()
            if stop_requested and viewer.is_running():
                viewer.close()
    finally:
        signal.signal(signal.SIGINT, prev_handler)

    if stop_requested:
        print("\nExited cleanly.")


def _run_interactive_session(args: argparse.Namespace, *, window_title: str, banner_label: str) -> None:
    _ensure_builtin_attachments(args.attachment)
    profile = RobotProfile.load(Path(args.robot) if args.robot else None)
    docks = parse_dock_assignment(args.docks)
    scene = build_scene(
        profile=profile,
        spawn_x_m=args.x,
        spawn_y_m=args.y,
        spawn_heading_deg=args.heading,
        attachment=args.attachment,
        missions=args.missions,
        dock_assignment=docks,
        m04_layout=args.m04_layout,
    )
    hal = SpikeHAL(scene)

    print(
        f"{banner_label} (robot={profile.name}, attachment={args.attachment}, "
        f"missions={args.missions}, drive_speed={args.drive_speed:.0f}%)"
    )
    discovered = discover_workspace_llsp3()
    if discovered:
        print("  Discovered .llsp3 files (press N to cycle, F to browse, or drag & drop onto window):")
        for p in discovered:
            print(f"    - {p.name}")
    print(
        "  SPIKE Code: Drag & Drop .llsp3 (Shift=Load Only) | Enter = Run/Stop | F = Browse | N = Next | Tab = Entry\n"
        "  Positioning: WASD/Arrows = Drive | Ctrl+Left-Drag = Move (X,Y) | Ctrl+Right-Drag = Aim | "
        "Ctrl+Scroll or ,/. = Rotate | 1/2 = Launch Area | M = Save Start | B = Return | R = Reset Field"
    )
    score = run_interactive_drive(
        scene,
        hal,
        spawn_x_m=args.x,
        spawn_y_m=args.y,
        spawn_heading_deg=args.heading,
        dock_assignment=docks,
        m04_layout=args.m04_layout,
        drive_speed_pct=args.drive_speed,
        arm_speed_pct=args.arm_speed,
        sim_speed=args.speed,
        camera_mode=args.camera,
        show_trail=not args.no_trail,
        show_hud=not args.no_hud,
        window_title=window_title,
        llsp3_path=args.llsp3,
        procedure_name=args.proc,
        auto_run=bool(args.auto_run),
    )
    x, y, h = scene.robot_pose()
    print(
        f"\nSession ended at t={scene.sim_time:.2f}s | "
        f"pose=({x:.3f} m, {y:.3f} m, {h:.1f} deg)"
    )
    if score.missions:
        print(score.format_table())
    if args.overlay and scene.trajectory:
        out_png = render_trajectory_overlay(
            scene.trajectory,
            args.overlay,
            title=f"{banner_label} ({score.total_points} pts)",
        )
        print(f"Saved trajectory overlay -> {out_png}")


def _cmd_drive(args: argparse.Namespace) -> None:
    _run_interactive_session(
        args,
        window_title="FLL BIOGLOW — Interactive Robot Drive",
        banner_label="Interactive Drive Mode",
    )


def _cmd_launch(args: argparse.Namespace) -> None:
    _run_interactive_session(
        args,
        window_title="FLL BIOGLOW — Interactive SPIKE Prime Launcher & Workbench",
        banner_label="Interactive SPIKE Prime Launcher",
    )


def _run_one_batch(
    task: tuple[
        str, str | None, float, float, float, float, float, str | None, list[str], float, int, str, str, str | None, int
    ]
) -> dict:
    (
        llsp3_path,
        robot_path,
        x,
        y,
        h,
        friction_scale,
        drift_dps,
        proc,
        proc_args,
        max_time,
        seed,
        attachment,
        missions,
        docks_spec,
        m04_layout,
    ) = task
    prog = load_llsp3(llsp3_path)
    profile = RobotProfile.load(Path(robot_path) if robot_path else None)
    docks = parse_dock_assignment(docks_spec)
    scene = build_scene(
        profile=profile,
        spawn_x_m=x,
        spawn_y_m=y,
        spawn_heading_deg=h,
        friction_scale=friction_scale,
        attachment=attachment,
        missions=missions,
        dock_assignment=docks,
        m04_layout=m04_layout,
    )
    hal = SpikeHAL(scene, yaw_drift_dps=drift_dps, sensor_noise=1.0)
    rt = WordBlocksRuntime(program=prog, scene=scene, hal=hal, max_sim_time_s=max_time, seed=seed)
    res = rt.run_headless(procedure_name=proc, procedure_args=proc_args)
    score = evaluate_bioglow_score(scene, dock_assignment=docks, m04_layout=m04_layout)
    traj = res.trajectory[::3] + ([res.trajectory[-1]] if res.trajectory else [])
    return {
        "seed": seed,
        "completed": res.completed,
        "sim_time_s": res.sim_time_s,
        "final_pose": res.final_pose,
        "trajectory": traj,
        "error": res.error,
        "total_points": score.total_points,
        "mission_points": {m.mission_id: m.points for m in score.missions},
    }


def _worker_init() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _cmd_batch(args: argparse.Namespace) -> None:
    _ensure_builtin_attachments(args.attachment)
    profile = RobotProfile.load(Path(args.robot) if args.robot else None)
    base_x = profile.spawn_x_m if args.x is None else args.x
    base_y = profile.spawn_y_m if args.y is None else args.y
    base_h = profile.spawn_heading_deg if args.heading is None else args.heading

    rng = np.random.default_rng(args.seed)
    tasks = []
    for i in range(args.runs):
        jx = float(rng.uniform(-args.pos_jitter_mm, args.pos_jitter_mm) / 1000.0)
        jy = float(rng.uniform(-args.pos_jitter_mm, args.pos_jitter_mm) / 1000.0)
        jh = float(rng.uniform(-args.heading_jitter_deg, args.heading_jitter_deg))
        fscale = float(rng.uniform(1.0 - args.friction_jitter, 1.0 + args.friction_jitter))
        drift = float(rng.uniform(-0.15, 0.15))
        m04_lay = int(rng.integers(0, 3)) if args.randomize_m04 else int(args.m04_layout)
        dock_spec = (
            _DOCK_PERMUTATIONS[int(rng.integers(0, len(_DOCK_PERMUTATIONS)))]
            if args.randomize_docks
            else args.docks
        )
        tasks.append((
            str(args.llsp3),
            args.robot,
            base_x + jx,
            base_y + jy,
            base_h + jh,
            fscale,
            drift,
            args.proc,
            args.proc_arg or [],
            args.max_time,
            args.seed + i,
            args.attachment,
            args.missions,
            dock_spec,
            m04_lay,
        ))

    t0 = time.perf_counter()
    results: list[dict] = []
    ctx = multiprocessing.get_context("spawn")
    pool = ctx.Pool(processes=args.workers, initializer=_worker_init)
    try:
        for res in pool.imap_unordered(_run_one_batch, tasks):
            results.append(res)
    except KeyboardInterrupt:
        pool.terminate()
        pool.join()
        print("\nBatch cancelled cleanly.")
        return
    else:
        pool.close()
        pool.join()

    wall = time.perf_counter() - t0
    xs = np.array([r["final_pose"][0] for r in results])
    ys = np.array([r["final_pose"][1] for r in results])
    hs_rad = np.deg2rad([r["final_pose"][2] for r in results])
    mean_h_rad = float(np.arctan2(np.sin(hs_rad).mean(), np.cos(hs_rad).mean()))
    h_diffs = np.rad2deg(np.arctan2(np.sin(hs_rad - mean_h_rad), np.cos(hs_rad - mean_h_rad)))
    ok = sum(1 for r in results if r["completed"] and not r["error"])

    print(f"Batch complete: {ok}/{len(results)} finished in {wall:.2f}s wall time ({args.workers} workers)")
    print(f"  Final X: mean={xs.mean():.3f} m  std={xs.std()*1000:.1f} mm  range=[{xs.min():.3f}, {xs.max():.3f}]")
    print(f"  Final Y: mean={ys.mean():.3f} m  std={ys.std()*1000:.1f} mm  range=[{ys.min():.3f}, {ys.max():.3f}]")
    print(f"  Heading: mean={np.rad2deg(mean_h_rad):.1f} deg std={h_diffs.std():.2f} deg")
    if results and results[0]["mission_points"]:
        pts = np.array([r["total_points"] for r in results])
        print(f"  Score:   mean={pts.mean():.1f} pts  min={pts.min()}  max={pts.max()}")
        for mid in sorted(results[0]["mission_points"].keys()):
            m_pts = [r["mission_points"][mid] for r in results]
            scored = sum(1 for p in m_pts if p > 0)
            if scored > 0 or mid in ("M01", "M02", "M03", "M07", "M10", "M11"):
                print(f"    {mid}: scored in {scored}/{len(results)} runs (avg {np.mean(m_pts):.1f} pts)")

    if args.overlay:
        trajs = [r["trajectory"] for r in results if r["trajectory"]]
        out_png = render_trajectory_overlay(
            trajs,
            args.overlay,
            title=f"{Path(args.llsp3).stem} ({len(results)} Monte Carlo runs)",
            monte_carlo=True,
        )
        print(f"Saved Monte Carlo overlay -> {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="fll-sim", description="FLL BIOGLOW 3D MuJoCo SPIKE Prime Simulator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_insp = sub.add_parser("inspect", help="Inspect a SPIKE App 3 .llsp3 Word Blocks file")
    p_insp.add_argument("llsp3", type=Path)
    p_insp.set_defaults(func=_cmd_inspect)

    p_cad = sub.add_parser("import-cad", help="Convert BrickLink Studio .io/.mpd or STL/OBJ/GLB via CoACD")
    p_cad.add_argument("mesh", type=Path, help="Path to .io, .mpd, .ldr, .stl, .obj, or .glb")
    p_cad.add_argument("--name", type=str, default="custom_attachment", help="Output attachment name")
    p_cad.add_argument("--port", type=str, default="C", help="Motor port for single mesh (C, D, or 'none')")
    p_cad.add_argument("--port-map", type=str, default=None, help="Submodel port map for .io/.mpd, e.g. 'arm=C,bumper=none'")
    p_cad.add_argument("--ldraw-dir", type=str, default=None, help="Optional local LDraw parts library path")
    p_cad.add_argument("--inspect-only", action="store_true", help="Only list submodels & part counts for .io/.mpd")
    p_cad.add_argument("--scale", type=float, default=0.001, help="Mesh scale factor for STL/OBJ (default 0.001 mm->m)")
    p_cad.add_argument("--mass-g", type=float, default=65.0, help="Measured mass in grams (for STL/OBJ)")
    p_cad.add_argument("--mount-x", type=float, default=0.094)
    p_cad.add_argument("--mount-y", type=float, default=0.0)
    p_cad.add_argument("--mount-z", type=float, default=0.052)
    p_cad.add_argument("--min-deg", type=float, default=-110.0)
    p_cad.add_argument("--max-deg", type=float, default=110.0)
    p_cad.add_argument("--detail", choices=["high", "medium"], default="high")
    p_cad.set_defaults(func=_cmd_import_cad)

    p_cal = sub.add_parser("calibrate", help="Run 6-test hardware calibration suite & fit robot YAML profile")
    p_cal.add_argument("--robot", type=str, default=None, help="Base robot YAML profile")
    p_cal.add_argument("--fit", action="store_true", help="Fit calibrated wheel diameter & track width from real measurements")
    p_cal.add_argument("--straight-cm", type=float, default=100.0, help="Measured real robot distance on 100 cm drive")
    p_cal.add_argument("--lateral-drift-cm", type=float, default=0.0, help="Measured lateral drift (cm)")
    p_cal.add_argument("--turn-90-deg", type=float, default=90.0, help="Measured real 90 deg pivot angle")
    p_cal.add_argument("--turn-360-deg", type=float, default=360.0, help="Measured real 360 deg pivot angle")
    p_cal.add_argument("--out", type=str, default=None, help="Output path for fitted calibrated YAML profile")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_match = sub.add_parser("match", help="Run a 2.5-minute multi-launch FLL BIOGLOW match from YAML")
    p_match.add_argument("match_yaml", type=Path, help="Match plan YAML (e.g. assets/matches/sample_bioglow_match.yaml)")
    p_match.add_argument("--robot", type=str, default=None, help="Robot YAML profile")
    p_match.add_argument("--missions", type=str, default=None, help="Override missions spec")
    p_match.add_argument("--docks", type=str, default=None, help="Override dock assignment")
    p_match.add_argument("--m04-layout", type=int, choices=[0, 1, 2], default=None, help="Override M04 katydid slot (0/1/2)")
    p_match.add_argument("--overlay", type=Path, default=None, help="Save color-coded multi-launch path PNG")
    p_match.set_defaults(func=_cmd_match)

    p_run = sub.add_parser("run", help="Simulate a .llsp3 file in MuJoCo")
    p_run.add_argument("llsp3", type=Path)
    p_run.add_argument("--robot", type=str, default=None, help="Path to robot YAML profile")
    p_run.add_argument("--attachment", type=str, default="adb_dozer_blade", help="adb_dozer_blade, dual_fork_lifter, wide_plow_sweeper, loop_hook_spear, seed_collector_tray, default, or path")
    p_run.add_argument("--missions", type=str, default="all", help=f"'all', 'none', or comma list ({','.join(ALL_MISSIONS)})")
    p_run.add_argument("--docks", type=str, default=None, help="Interchangeable dock map, e.g. 'M13=mine,M14=farm,M15=city'")
    p_run.add_argument("--m04-layout", type=int, choices=[0, 1, 2], default=0, help="M04 katydid slot: 0=west, 1=center, 2=east")
    p_run.add_argument("--overlay", type=Path, default=None, help="Save top-down BIOGLOW mat path overlay PNG")
    p_run.add_argument("--no-trail", action="store_true", help="Disable live 3D trajectory ribbon in viewer")
    p_run.add_argument("--headless", action="store_true", help="Run without opening 3D viewer")
    p_run.add_argument("--auto-close", action="store_true", help="Close 3D viewer automatically when program ends")
    p_run.add_argument("--x", type=float, default=None, help="Spawn X (m)")
    p_run.add_argument("--y", type=float, default=None, help="Spawn Y (m)")
    p_run.add_argument("--heading", type=float, default=None, help="Spawn heading CW deg from +X")
    p_run.add_argument("--proc", type=str, default=None, help="Run a specific My Block instead of whenProgramStarts")
    p_run.add_argument("--proc-arg", action="append", default=[], help="Positional argument for --proc (repeatable)")
    p_run.add_argument("--speed", type=float, default=1.0, help="Viewer playback speed multiplier")
    p_run.add_argument("--max-time", type=float, default=60.0, help="Max simulated seconds")
    p_run.set_defaults(func=_cmd_run)

    p_drv = sub.add_parser("drive", help="Interactively drive the robot with keyboard controls in 3D")
    p_drv.add_argument("--robot", type=str, default=None, help="Path to robot YAML profile")
    p_drv.add_argument(
        "--attachment",
        type=str,
        default="adb_dozer_blade",
        help="adb_dozer_blade, dual_fork_lifter, wide_plow_sweeper, loop_hook_spear, seed_collector_tray, default, or path",
    )
    p_drv.add_argument("--missions", type=str, default="all", help=f"'all', 'none', or comma list ({','.join(ALL_MISSIONS)})")
    p_drv.add_argument("--docks", type=str, default=None, help="Interchangeable dock map, e.g. 'M13=mine,M14=farm,M15=city'")
    p_drv.add_argument("--m04-layout", type=int, choices=[0, 1, 2], default=0, help="M04 katydid slot: 0=west, 1=center, 2=east")
    p_drv.add_argument("--x", type=float, default=None, help="Spawn X (m)")
    p_drv.add_argument("--y", type=float, default=None, help="Spawn Y (m)")
    p_drv.add_argument("--heading", type=float, default=None, help="Spawn heading CW deg from +X")
    p_drv.add_argument("--drive-speed", type=float, default=55.0, help="Initial drive speed %% (10-100, adjust live with -/=)")
    p_drv.add_argument("--arm-speed", type=float, default=45.0, help="Attachment motor speed %% for ports C/D (10-100)")
    p_drv.add_argument("--speed", type=float, default=1.0, help="Simulation time scale multiplier")
    p_drv.add_argument("--camera", choices=list(CAMERA_MODES), default="overview", help="Initial camera view (cycle live with V)")
    p_drv.add_argument("--overlay", type=Path, default=None, help="Save top-down BIOGLOW mat path overlay PNG on exit")
    p_drv.add_argument("--no-trail", action="store_true", help="Disable live 3D trajectory breadcrumb trail")
    p_drv.add_argument("--no-hud", action="store_true", help="Hide controls cheat-sheet HUD on startup (toggle with H)")
    p_drv.add_argument("--llsp3", type=Path, default=None, help="Optional .llsp3 file to preload (press Enter to run)")
    p_drv.add_argument("--proc", type=str, default=None, help="Optional My Block name to select when running --llsp3")
    p_drv.add_argument("--auto-run", action="store_true", help="Start executing preloaded --llsp3 immediately")
    p_drv.set_defaults(func=_cmd_drive)

    p_lch = sub.add_parser(
        "launch",
        help="Open interactive 3D workbench with .llsp3 drag-and-drop and manual robot positioning",
    )
    p_lch.add_argument("llsp3", nargs="?", type=Path, default=None, help="Optional .llsp3 program to preload")
    p_lch.add_argument("--robot", type=str, default=None, help="Path to robot YAML profile")
    p_lch.add_argument(
        "--attachment",
        type=str,
        default="adb_dozer_blade",
        help="adb_dozer_blade, dual_fork_lifter, wide_plow_sweeper, loop_hook_spear, seed_collector_tray, default, or path",
    )
    p_lch.add_argument("--missions", type=str, default="all", help=f"'all', 'none', or comma list ({','.join(ALL_MISSIONS)})")
    p_lch.add_argument("--docks", type=str, default=None, help="Interchangeable dock map, e.g. 'M13=mine,M14=farm,M15=city'")
    p_lch.add_argument("--m04-layout", type=int, choices=[0, 1, 2], default=0, help="M04 katydid slot: 0=west, 1=center, 2=east")
    p_lch.add_argument("--x", type=float, default=None, help="Initial X (m)")
    p_lch.add_argument("--y", type=float, default=None, help="Initial Y (m)")
    p_lch.add_argument("--heading", type=float, default=None, help="Initial heading CW deg from +X")
    p_lch.add_argument("--proc", type=str, default=None, help="Optional My Block name to select")
    p_lch.add_argument("--auto-run", action="store_true", help="Start executing preloaded .llsp3 immediately")
    p_lch.add_argument("--drive-speed", type=float, default=55.0, help="Initial drive speed %% (10-100)")
    p_lch.add_argument("--arm-speed", type=float, default=45.0, help="Attachment motor speed %% for ports C/D (10-100)")
    p_lch.add_argument("--speed", type=float, default=1.0, help="Simulation time scale multiplier")
    p_lch.add_argument("--camera", choices=list(CAMERA_MODES), default="overview", help="Initial camera view (cycle with V)")
    p_lch.add_argument("--overlay", type=Path, default=None, help="Save top-down BIOGLOW mat path overlay PNG on exit")
    p_lch.add_argument("--no-trail", action="store_true", help="Disable live 3D trajectory breadcrumb trail")
    p_lch.add_argument("--no-hud", action="store_true", help="Hide controls cheat-sheet HUD on startup (toggle with H)")
    p_lch.set_defaults(func=_cmd_launch)

    p_batch = sub.add_parser("batch", help="Run parallel Monte Carlo robustness sweep")
    p_batch.add_argument("llsp3", type=Path)
    p_batch.add_argument("--robot", type=str, default=None)
    p_batch.add_argument("--attachment", type=str, default="adb_dozer_blade", help="adb_dozer_blade, dual_fork_lifter, wide_plow_sweeper, loop_hook_spear, seed_collector_tray, default, or path")
    p_batch.add_argument("--missions", type=str, default="all")
    p_batch.add_argument("--docks", type=str, default=None)
    p_batch.add_argument("--m04-layout", type=int, choices=[0, 1, 2], default=0)
    p_batch.add_argument("--randomize-m04", action="store_true", help="Randomize M04 katydid/leaf slots across runs")
    p_batch.add_argument("--randomize-docks", action="store_true", help="Randomize M13/M14/M15 docks across runs")
    p_batch.add_argument("--overlay", type=Path, default=None, help="Save Monte Carlo trajectory cloud PNG")
    p_batch.add_argument("--runs", type=int, default=24)
    p_batch.add_argument("--workers", type=int, default=12)
    p_batch.add_argument("--x", type=float, default=None)
    p_batch.add_argument("--y", type=float, default=None)
    p_batch.add_argument("--heading", type=float, default=None)
    p_batch.add_argument("--pos-jitter-mm", type=float, default=5.0)
    p_batch.add_argument("--heading-jitter-deg", type=float, default=2.0)
    p_batch.add_argument("--friction-jitter", type=float, default=0.10)
    p_batch.add_argument("--proc", type=str, default=None)
    p_batch.add_argument("--proc-arg", action="append", default=[])
    p_batch.add_argument("--max-time", type=float, default=45.0)
    p_batch.add_argument("--seed", type=int, default=42)
    p_batch.set_defaults(func=_cmd_batch)

    args = parser.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nExited cleanly.")
        sys.exit(0)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
