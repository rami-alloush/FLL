"""Deterministic virtual-clock interpreter for SPIKE App 3 Word Blocks (.llsp3)."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Generator

import mujoco

from fll_sim.engine.scene import FLLScene
from fll_sim.llsp3.parser import LLSP3Program
from fll_sim.spike_hal.hal import SpikeHAL


@dataclass
class SimResult:
    program_name: str
    sim_time_s: float
    steps: int
    final_pose: tuple[float, float, float]
    trajectory: list[tuple[float, float, float, float]]
    variables: dict[str, Any]
    unknown_opcodes: list[str] = field(default_factory=list)
    completed: bool = True
    error: str | None = None


def _to_num(val: Any) -> float:
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return float(val)
    try:
        s = str(val).strip()
        if s == "":
            return 0.0
        return float(s)
    except (ValueError, TypeError):
        return 0.0


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    s = str(val).strip().lower()
    return s not in ("", "0", "false", "none")


class WordBlocksRuntime:
    """Executes an LLSP3Program deterministically in lockstep with MuJoCo physics."""

    def __init__(
        self,
        program: LLSP3Program,
        scene: FLLScene,
        hal: SpikeHAL,
        vm_tick_s: float = 0.01,
        max_sim_time_s: float = 150.0,
        seed: int = 0,
    ) -> None:
        self.program = program
        self.scene = scene
        self.hal = hal
        self.vm_tick_s = vm_tick_s
        self.max_sim_time_s = max_sim_time_s
        self._rng = random.Random(seed)

        self.variables: dict[str, Any] = dict(program.variables)
        self.lists: dict[str, list[Any]] = {k: list(v) for k, v in program.lists.items()}
        self.unknown_opcodes: set[str] = set()
        self._threads: list[Generator[str, None, None]] = []
        self._stop_all: bool = False

    def start(self, procedure_name: str | None = None, procedure_args: list[Any] | None = None) -> None:
        """Schedules either the program's whenProgramStarts hats or a specific My Block."""
        self._threads.clear()
        self._stop_all = False

        if procedure_name is not None:
            # Find matching procedure (exact or substring)
            proc = self.program.procedures.get(procedure_name)
            if proc is None:
                for pc, pdef in self.program.procedures.items():
                    if pc.lower().startswith(procedure_name.lower()):
                        proc = pdef
                        break
            if proc is None:
                raise KeyError(
                    f"Procedure {procedure_name!r} not found. Available: {list(self.program.procedures.keys())}"
                )
            # First run any setup variable/pair assignments before first procedure call in main hat?
            # Clean default: initialize pair from variables if present, then invoke procedure.
            args_map: dict[str, Any] = {}
            provided = procedure_args or []
            for idx, name in enumerate(proc.arg_names):
                if idx < len(provided):
                    args_map[name] = provided[idx]
                elif idx < len(proc.arg_defaults):
                    args_map[name] = proc.arg_defaults[idx]
                else:
                    args_map[name] = ""
            if "Motor 1" in self.variables and "Motor 2" in self.variables:
                self.hal.set_movement_pair(f"{self.variables['Motor 1']}{self.variables['Motor 2']}")
            self._threads.append(self._run_stack(proc.body_block_id, args_map))
            return

        for hat_id in self.program.start_hats:
            hat_block = self.program.blocks[hat_id]
            self._threads.append(self._run_stack(hat_block.get("next"), {}))

    def step_vm_tick(self) -> bool:
        """Advances all active Word Block stacks by 1 VM tick, then steps MuJoCo physics."""
        if self._stop_all or not self._threads:
            return False

        next_threads: list[Generator[str, None, None]] = []
        for gen in list(self._threads):
            if self._stop_all:
                break
            try:
                next(gen)
                next_threads.append(gen)
            except StopIteration:
                pass
        # Keep any newly spawned broadcast threads appended during this tick
        if len(self._threads) > len(next_threads):
            for gen in self._threads:
                if gen not in next_threads:
                    # Only include freshly spawned generators (not finished ones)
                    pass
        self._threads = next_threads

        # Step MuJoCo physics for vm_tick_s
        n_substeps = max(1, int(round(self.vm_tick_s / self.scene.dt)))
        for _ in range(n_substeps):
            self.hal.apply_controls(self.scene.dt)
            mujoco.mj_step(self.scene.model, self.scene.data)

        self.scene.record_pose()
        return bool(self._threads) and not self._stop_all

    def run_headless(
        self,
        procedure_name: str | None = None,
        procedure_args: list[Any] | None = None,
    ) -> SimResult:
        self.start(procedure_name=procedure_name, procedure_args=procedure_args)
        self.scene.record_pose()
        steps = 0
        completed = True
        err: str | None = None
        try:
            while self.scene.sim_time < self.max_sim_time_s:
                alive = self.step_vm_tick()
                steps += 1
                if not alive:
                    break
            else:
                completed = False
        except Exception as exc:  # pragma: no cover - surfaced in SimResult
            completed = False
            err = f"{type(exc).__name__}: {exc}"

        # Settle for 0.1 s with stop_move
        self.hal.stop_move()
        for _ in range(100):
            self.hal.apply_controls(self.scene.dt)
            mujoco.mj_step(self.scene.model, self.scene.data)
        self.scene.record_pose()

        return SimResult(
            program_name=self.program.name,
            sim_time_s=self.scene.sim_time,
            steps=steps,
            final_pose=self.scene.robot_pose(),
            trajectory=list(self.scene.trajectory),
            variables=dict(self.variables),
            unknown_opcodes=sorted(self.unknown_opcodes),
            completed=completed,
            error=err,
        )

    # ---------- Expression & Input Evaluation ----------

    def _eval_input(self, block: dict[str, Any], name: str, local_args: dict[str, Any], default: Any = "") -> Any:
        inp = block.get("inputs", {}).get(name)
        if not isinstance(inp, list) or len(inp) < 2:
            return default
        val = inp[1]
        if val is None:
            return default
        if isinstance(val, str):
            return self._eval_block(val, local_args)
        if isinstance(val, list):
            tag = val[0]
            if tag == 12:  # variable reporter [12, varName, varId]
                var_name = str(val[1])
                return self.variables.get(var_name, 0)
            if tag == 13:  # list reporter [13, listName, listId]
                return " ".join(str(x) for x in self.lists.get(str(val[1]), []))
            return val[1] if len(val) > 1 else default
        return val

    def _field(self, block: dict[str, Any], name: str, default: Any = "") -> Any:
        f = block.get("fields", {}).get(name)
        if isinstance(f, list) and f:
            return f[0]
        return default

    def _eval_block(self, bid: str, local_args: dict[str, Any]) -> Any:
        b = self.program.blocks.get(bid)
        if not isinstance(b, dict):
            return ""
        op = b.get("opcode", "")

        # Shadow selector / menu blocks return their single field value
        if op in (
            "flippermove_movement-port-selector",
            "flippermotor_multiple-port-selector",
            "flippermoremotor_multiple-port-selector",
            "flippermoremotor_single-motor-selector",
            "flippermotor_custom-icon-direction",
            "flippermove_custom-icon-direction",
            "flippermoremotor_menu_acceleration",
            "flipperlight_matrix-5x5-brightness-image",
            "flippersensors_color-selector",
            "flippersensors_single-sensor-selector",
        ):
            fields = b.get("fields", {})
            for v in fields.values():
                if isinstance(v, list) and v:
                    return v[0]
            return ""

        # Procedure arguments
        if op in ("argument_reporter_string_number", "argument_reporter_boolean"):
            arg_name = str(self._field(b, "VALUE", ""))
            return local_args.get(arg_name, 0)

        # Arithmetic & Comparison Operators
        if op == "operator_add":
            return _to_num(self._eval_input(b, "NUM1", local_args, 0)) + _to_num(
                self._eval_input(b, "NUM2", local_args, 0)
            )
        if op == "operator_subtract":
            return _to_num(self._eval_input(b, "NUM1", local_args, 0)) - _to_num(
                self._eval_input(b, "NUM2", local_args, 0)
            )
        if op == "operator_multiply":
            return _to_num(self._eval_input(b, "NUM1", local_args, 0)) * _to_num(
                self._eval_input(b, "NUM2", local_args, 0)
            )
        if op == "operator_divide":
            n2 = _to_num(self._eval_input(b, "NUM2", local_args, 1))
            if n2 == 0:
                return 0.0
            return _to_num(self._eval_input(b, "NUM1", local_args, 0)) / n2
        if op == "operator_mod":
            n2 = _to_num(self._eval_input(b, "NUM2", local_args, 1))
            return 0.0 if n2 == 0 else _to_num(self._eval_input(b, "NUM1", local_args, 0)) % n2
        if op == "operator_round":
            return round(_to_num(self._eval_input(b, "NUM", local_args, 0)))
        if op == "operator_random":
            lo = _to_num(self._eval_input(b, "FROM", local_args, 0))
            hi = _to_num(self._eval_input(b, "TO", local_args, 1))
            if lo.is_integer() and hi.is_integer():
                return self._rng.randint(int(min(lo, hi)), int(max(lo, hi)))
            return self._rng.uniform(lo, hi)
        if op == "operator_mathop":
            fn = str(self._field(b, "OPERATOR", "abs")).lower()
            x = _to_num(self._eval_input(b, "NUM", local_args, 0))
            if fn == "abs":
                return abs(x)
            if fn == "floor":
                return math.floor(x)
            if fn == "ceiling":
                return math.ceil(x)
            if fn == "sqrt":
                return math.sqrt(max(0.0, x))
            if fn == "sin":
                return math.sin(math.radians(x))
            if fn == "cos":
                return math.cos(math.radians(x))
            if fn == "tan":
                return math.tan(math.radians(x))
            if fn == "asin":
                return math.degrees(math.asin(max(-1.0, min(1.0, x))))
            if fn == "acos":
                return math.degrees(math.acos(max(-1.0, min(1.0, x))))
            if fn == "atan":
                return math.degrees(math.atan(x))
            if fn == "ln":
                return math.log(x) if x > 0 else 0.0
            if fn == "log":
                return math.log10(x) if x > 0 else 0.0
            if fn == "e ^":
                return math.exp(x)
            if fn == "10 ^":
                return 10.0**x
            return x

        if op == "operator_gt":
            return _to_num(self._eval_input(b, "OPERAND1", local_args, 0)) > _to_num(
                self._eval_input(b, "OPERAND2", local_args, 0)
            )
        if op == "operator_lt":
            return _to_num(self._eval_input(b, "OPERAND1", local_args, 0)) < _to_num(
                self._eval_input(b, "OPERAND2", local_args, 0)
            )
        if op == "operator_equals":
            a = self._eval_input(b, "OPERAND1", local_args, "")
            c = self._eval_input(b, "OPERAND2", local_args, "")
            try:
                return float(a) == float(c)
            except (ValueError, TypeError):
                return str(a).strip().lower() == str(c).strip().lower()
        if op == "operator_and":
            return _to_bool(self._eval_input(b, "OPERAND1", local_args, False)) and _to_bool(
                self._eval_input(b, "OPERAND2", local_args, False)
            )
        if op == "operator_or":
            return _to_bool(self._eval_input(b, "OPERAND1", local_args, False)) or _to_bool(
                self._eval_input(b, "OPERAND2", local_args, False)
            )
        if op == "operator_not":
            return not _to_bool(self._eval_input(b, "OPERAND", local_args, False))
        if op == "operator_join":
            return str(self._eval_input(b, "STRING1", local_args, "")) + str(
                self._eval_input(b, "STRING2", local_args, "")
            )

        # SPIKE Sensor & Motor Reporters
        if op == "flippersensors_orientationAxis":
            axis = str(self._field(b, "AXIS", "yaw"))
            return self.hal.orientation_axis(axis)
        if op == "flippermoremotor_position":
            port = str(self._eval_input(b, "PORT", local_args, "A"))
            return self.hal.motor_degree_counted(port)
        if op == "flippermotor_absolutePosition":
            port = str(self._eval_input(b, "PORT", local_args, "A"))
            return self.hal.motor_degree_counted(port) % 360.0
        if op in ("flippersensors_reflectivity", "flippersensors_reflectedLight"):
            port = str(self._eval_input(b, "PORT", local_args, "B"))
            return self.hal.color_reflection(port)
        if op == "flippersensors_color":
            port = str(self._eval_input(b, "PORT", local_args, "B"))
            return self.hal.color_name(port)
        if op == "flippersensors_isColor":
            port = str(self._eval_input(b, "PORT", local_args, "B"))
            target = str(self._eval_input(b, "VALUE", local_args, "")).lower()
            return self.hal.color_name(port) == target
        if op == "flippersensors_distance":
            port = str(self._eval_input(b, "PORT", local_args, "F"))
            unit = str(self._field(b, "UNIT", "cm")).lower()
            mm = self.hal.distance_mm(port)
            if unit == "cm":
                return mm / 10.0
            if unit == "in":
                return mm / 25.4
            if unit == "%":
                return min(100.0, mm / 20.0)
            return mm
        if op == "flippersensors_timer":
            return self.scene.sim_time

        self.unknown_opcodes.add(op)
        return 0

    # ---------- Statement Stack Coroutine ----------

    def _run_stack(self, start_id: str | None, local_args: dict[str, Any]) -> Generator[str, None, None]:
        cur = start_id
        while cur and not self._stop_all:
            b = self.program.blocks.get(cur)
            if not isinstance(b, dict):
                break
            op = b.get("opcode", "")

            # --- Control ---
            if op == "control_wait":
                dur = max(0.0, _to_num(self._eval_input(b, "DURATION", local_args, 0)))
                target_t = self.scene.sim_time + dur
                while self.scene.sim_time < target_t - 1e-9 and not self._stop_all:
                    yield "wait"
            elif op == "control_wait_until":
                while not _to_bool(self._eval_input(b, "CONDITION", local_args, False)) and not self._stop_all:
                    yield "wait_until"
            elif op == "control_repeat":
                times = max(0, int(round(_to_num(self._eval_input(b, "TIMES", local_args, 0)))))
                sub = self._substack(b, "SUBSTACK")
                for _ in range(times):
                    if self._stop_all:
                        break
                    yield from self._run_stack(sub, local_args)
                    yield "loop"
            elif op == "control_repeat_until":
                sub = self._substack(b, "SUBSTACK")
                while not _to_bool(self._eval_input(b, "CONDITION", local_args, False)) and not self._stop_all:
                    yield from self._run_stack(sub, local_args)
                    yield "loop"
            elif op == "control_forever":
                sub = self._substack(b, "SUBSTACK")
                while not self._stop_all:
                    yield from self._run_stack(sub, local_args)
                    yield "loop"
            elif op == "control_if":
                if _to_bool(self._eval_input(b, "CONDITION", local_args, False)):
                    yield from self._run_stack(self._substack(b, "SUBSTACK"), local_args)
            elif op == "control_if_else":
                if _to_bool(self._eval_input(b, "CONDITION", local_args, False)):
                    yield from self._run_stack(self._substack(b, "SUBSTACK"), local_args)
                else:
                    yield from self._run_stack(self._substack(b, "SUBSTACK2"), local_args)
            elif op in ("control_stop", "flippercontrol_stop"):
                opt = str(self._field(b, "STOP_OPTION", "all")).lower()
                if "this" in opt:
                    return
                self._stop_all = True
                return

            # --- Data / Variables ---
            elif op == "data_setvariableto":
                vname = str(self._field(b, "VARIABLE", ""))
                self.variables[vname] = self._eval_input(b, "VALUE", local_args, 0)
            elif op == "data_changevariableby":
                vname = str(self._field(b, "VARIABLE", ""))
                cur_v = _to_num(self.variables.get(vname, 0))
                self.variables[vname] = cur_v + _to_num(self._eval_input(b, "VALUE", local_args, 0))

            # --- Procedures (My Blocks) ---
            elif op == "procedures_call":
                mut = b.get("mutation", {})
                proccode = str(mut.get("proccode", ""))
                proc = self.program.procedures.get(proccode)
                if proc is not None:
                    call_arg_ids = json.loads(mut.get("argumentids", "[]"))
                    child_args: dict[str, Any] = {}
                    for idx, arg_name in enumerate(proc.arg_names):
                        aid = call_arg_ids[idx] if idx < len(call_arg_ids) else (
                            proc.arg_ids[idx] if idx < len(proc.arg_ids) else ""
                        )
                        default_v = proc.arg_defaults[idx] if idx < len(proc.arg_defaults) else ""
                        child_args[arg_name] = self._eval_input(b, aid, local_args, default_v)
                    yield from self._run_stack(proc.body_block_id, child_args)

            # --- SPIKE Movement & More Movement ---
            elif op == "flippermove_setMovementPair":
                pair = str(self._eval_input(b, "PAIR", local_args, "EA"))
                self.hal.set_movement_pair(pair)
            elif op == "flippermove_setDistance":
                val = _to_num(self._eval_input(b, "DISTANCE", local_args, 27.65))
                unit = str(self._field(b, "UNIT", "cm")).lower()
                cm = val * 2.54 if unit == "in" else val
                self.hal.set_movement_cm_per_rot(cm)
            elif op in ("flippermove_movementSpeed", "flippermove_setSpeed"):
                sp = _to_num(self._eval_input(b, "SPEED", local_args, 50))
                self.hal.set_movement_speed(sp)
            elif op == "flippermoremove_startDualSpeed":
                left_sp = _to_num(self._eval_input(b, "LEFT", local_args, 0))
                right_sp = _to_num(self._eval_input(b, "RIGHT", local_args, 0))
                self.hal.start_dual_speed(left_sp, right_sp)
            elif op == "flippermove_move":
                direction = str(self._eval_input(b, "DIRECTION", local_args, "forward"))
                val = _to_num(self._eval_input(b, "VALUE", local_args, 0))
                unit = str(self._field(b, "UNIT", "cm")).lower()
                if unit == "seconds":
                    sp = self.hal.movement_speed_pct
                    d = direction.lower()
                    if d in ("forward", "up"):
                        self.hal.start_dual_speed(sp, sp)
                    elif d in ("back", "backward", "down"):
                        self.hal.start_dual_speed(-sp, -sp)
                    elif d in ("right", "clockwise"):
                        self.hal.start_dual_speed(sp, -sp)
                    else:
                        self.hal.start_dual_speed(-sp, sp)
                    target_t = self.scene.sim_time + max(0.0, val)
                    while self.scene.sim_time < target_t - 1e-9 and not self._stop_all:
                        yield "move_time"
                    self.hal.stop_move()
                else:
                    ports = self.hal.move_for_amount(direction, val, unit)
                    while self.hal.motor_is_busy(ports) and not self._stop_all:
                        yield "move_dist"
            elif op == "flippermove_stopMove":
                self.hal.stop_move()

            # --- SPIKE Motors & More Motors ---
            elif op == "flippermotor_motorSetSpeed":
                port = str(self._eval_input(b, "PORT", local_args, "A"))
                sp = _to_num(self._eval_input(b, "SPEED", local_args, 75))
                self.hal.motor_set_speed(port, sp)
            elif op == "flippermotor_motorStartDirection":
                port = str(self._eval_input(b, "PORT", local_args, "A"))
                direction = str(self._eval_input(b, "DIRECTION", local_args, "clockwise"))
                self.hal.motor_start_direction(port, direction)
            elif op == "flippermotor_motorTurnForDirection":
                port = str(self._eval_input(b, "PORT", local_args, "A"))
                direction = str(self._eval_input(b, "DIRECTION", local_args, "clockwise"))
                val = _to_num(self._eval_input(b, "VALUE", local_args, 0))
                unit = str(self._field(b, "UNIT", "degrees")).lower()
                if unit == "seconds":
                    self.hal.motor_start_direction(port, direction)
                    target_t = self.scene.sim_time + max(0.0, val)
                    while self.scene.sim_time < target_t - 1e-9 and not self._stop_all:
                        yield "motor_time"
                    self.hal.motor_stop(port)
                else:
                    deg = val * 360.0 if unit in ("rotations", "rot") else val
                    ports = self.hal.motor_turn_for_degrees(port, direction, deg)
                    while self.hal.motor_is_busy(ports) and not self._stop_all:
                        yield "motor_deg"
            elif op == "flippermotor_motorStop":
                port = str(self._eval_input(b, "PORT", local_args, "A"))
                self.hal.motor_stop(port)
            elif op == "flippermoremotor_motorSetAcceleration":
                port = str(self._eval_input(b, "PORT", local_args, "A"))
                acc = str(self._eval_input(b, "ACCELERATION", local_args, "1000 1000"))
                self.hal.motor_set_acceleration(port, acc)
            elif op == "flippermoremotor_motorSetDegreeCounted":
                port = str(self._eval_input(b, "PORT", local_args, "A"))
                val = _to_num(self._eval_input(b, "VALUE", local_args, 0))
                self.hal.motor_set_degree_counted(port, val)
            elif op == "flippermoremotor_motorSetStopMethod":
                port = str(self._eval_input(b, "PORT", local_args, "A"))
                stop_code = self._field(b, "STOP", "1")
                self.hal.motor_set_stop_method(port, stop_code)

            # --- SPIKE Sensors & Light ---
            elif op == "flippersensors_resetYaw":
                self.hal.reset_yaw()
            elif op == "flipperlight_lightDisplayImageOn":
                mat = str(self._eval_input(b, "MATRIX", local_args, "0" * 25))
                self.hal.set_matrix_display(mat)
            elif op in ("flipperlight_lightDisplayOff", "flippersound_stopSound", "flippersound_beepForTime"):
                pass

            else:
                self.unknown_opcodes.add(op)

            cur = b.get("next")

    @staticmethod
    def _substack(block: dict[str, Any], key: str) -> str | None:
        sub = block.get("inputs", {}).get(key)
        if isinstance(sub, list) and len(sub) >= 2 and isinstance(sub[1], str):
            return sub[1]
        return None
