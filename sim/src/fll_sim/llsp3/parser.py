"""Parser for LEGO SPIKE App 3 Word Blocks (.llsp3) project files."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ProcedureDef:
    proccode: str
    arg_ids: list[str]
    arg_names: list[str]
    arg_defaults: list[Any]
    body_block_id: str | None
    warp: bool = False


@dataclass
class LLSP3Program:
    path: Path
    name: str
    project_type: str
    blocks: dict[str, dict[str, Any]]
    variables: dict[str, Any]  # var_name -> initial value
    lists: dict[str, list[Any]]  # list_name -> initial list
    procedures: dict[str, ProcedureDef]  # proccode -> ProcedureDef
    start_hats: list[str] = field(default_factory=list)
    broadcast_hats: dict[str, list[str]] = field(default_factory=dict)
    opcodes: set[str] = field(default_factory=set)


def load_llsp3(path: str | Path) -> LLSP3Program:
    p = Path(path).resolve()
    with zipfile.ZipFile(p, "r") as zf:
        manifest = json.loads(zf.read("manifest.json")) if "manifest.json" in zf.namelist() else {}
        if "scratch.sb3" not in zf.namelist():
            raise ValueError(f"{p.name} does not contain scratch.sb3 (type={manifest.get('type')!r})")
        sb3_bytes = zf.read("scratch.sb3")

    with zipfile.ZipFile(io.BytesIO(sb3_bytes), "r") as sb3:
        project = json.loads(sb3.read("project.json"))

    blocks: dict[str, dict[str, Any]] = {}
    variables: dict[str, Any] = {}
    lists: dict[str, list[Any]] = {}

    for target in project.get("targets", []):
        for _vid, vdata in target.get("variables", {}).items():
            if isinstance(vdata, list) and len(vdata) >= 2:
                variables[str(vdata[0])] = vdata[1]
        for _lid, ldata in target.get("lists", {}).items():
            if isinstance(ldata, list) and len(ldata) >= 2:
                lists[str(ldata[0])] = list(ldata[1])
        for bid, bdata in target.get("blocks", {}).items():
            if isinstance(bdata, dict):
                blocks[bid] = bdata

    procedures: dict[str, ProcedureDef] = {}
    start_hats: list[str] = []
    broadcast_hats: dict[str, list[str]] = {}
    opcodes: set[str] = set()

    for bid, b in blocks.items():
        op = b.get("opcode", "")
        if op:
            opcodes.add(op)
        if not b.get("topLevel"):
            continue
        if op in ("flipperevents_whenProgramStarts", "event_whenflagclicked"):
            start_hats.append(bid)
        elif op == "event_whenbroadcastreceived":
            msg = str(b.get("fields", {}).get("BROADCAST_OPTION", [""])[0])
            broadcast_hats.setdefault(msg, []).append(bid)
        elif op == "procedures_definition":
            proto_inp = b.get("inputs", {}).get("custom_block")
            if isinstance(proto_inp, list) and len(proto_inp) >= 2 and isinstance(proto_inp[1], str):
                proto = blocks.get(proto_inp[1], {})
                mut = proto.get("mutation", {})
                proccode = str(mut.get("proccode", ""))
                arg_ids = json.loads(mut.get("argumentids", "[]"))
                arg_names = json.loads(mut.get("argumentnames", "[]"))
                arg_defaults = json.loads(mut.get("argumentdefaults", "[]"))
                warp = str(mut.get("warp", "false")).lower() == "true"
                procedures[proccode] = ProcedureDef(
                    proccode=proccode,
                    arg_ids=arg_ids,
                    arg_names=arg_names,
                    arg_defaults=arg_defaults,
                    body_block_id=b.get("next"),
                    warp=warp,
                )

    return LLSP3Program(
        path=p,
        name=str(manifest.get("name", p.stem)),
        project_type=str(manifest.get("type", "word-blocks")),
        blocks=blocks,
        variables=variables,
        lists=lists,
        procedures=procedures,
        start_hats=start_hats,
        broadcast_hats=broadcast_hats,
        opcodes=opcodes,
    )
