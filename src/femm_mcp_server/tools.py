"""The seven public tools."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.types import ToolAnnotations

from . import __version__, benchmarks, cases, femm5, guide, modelir, modelir_lift
from .runtime import mcp

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
WRITES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)
RUNS = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
MAX_QUERIES = 20
_EXT_PHYSICS = {v["ext"]: k for k, v in cases.PHYSICS.items()}


def _case(case: dict | str) -> tuple[dict, dict]:
    """(case, extra check fields). A ModelIR record or .usda path is converted; ModelIRError lists what cannot be."""
    if isinstance(case, str) and case.strip().lower().endswith(".usda"):
        obj = modelir.read_usda(case.strip())
    else:
        try:
            obj = cases.case_from_json(case)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(f"case is not a JSON object: {exc}") from exc
    if not modelir.is_modelir(obj):
        return obj, {}
    converted, warnings = modelir.to_case(obj)
    return converted, {"source": "ModelIR", "conversion_warnings": warnings}


def _checked(case: dict | str) -> tuple[dict, dict]:
    try:
        c, extra = _case(case)
    except modelir.ModelIRError as exc:
        return {}, {"ok": False, "errors": exc.errors, "warnings": [], "source": "ModelIR"}
    chk = cases.check_case(c, femm5.discover().get("version"))
    chk["warnings"] = extra.pop("conversion_warnings", []) + chk["warnings"]
    return c, chk | extra


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=False, openWorldHint=True))
def femm_detect(femm_home: str = "", check_latest_release: bool = False) -> dict:
    """Find the installed FEMM 5 without launching it.

    Returns the build (FEMM 5.0.YYYYMMDD), the pyfemm-qt binding, known defects of
    that build, and whether a live run is possible. check_latest_release=true also
    asks GitHub for the newest femm-qt release.
    """
    info = femm5.discover(femm_home)
    out: dict[str, Any] = {"server_version": __version__, "femm": info,
                           "live_runs_allowed": femm5.live_allowed(),
                           "can_run": bool(info.get("headless_exe") and info.get("pyfemm_qt") and femm5.live_allowed()),
                           "known_build_defects": femm5.build_notes(info.get("version")),
                           "minimum_recommended_build": f"FEMM 5.0.{femm5.MINIMUM_RECOMMENDED_BUILD}"}
    if not info.get("installed"):
        out["next_step"] = "Install FEMM 5 from https://github.com/dcm3c/femm-qt/releases, or pass femm_home."
    if check_latest_release:
        try:
            out["latest_release"] = femm5.latest_release()
        except Exception as exc:  # noqa: BLE001
            out["latest_release"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def _answer(q: dict[str, Any]) -> Any:
    kind = q.get("kind")
    if kind == "guide":
        return guide.GUIDE
    if kind == "topic":
        name = str(q.get("name", ""))
        if name not in guide.TOPICS:
            raise ValueError(f"unknown topic {name!r}; topics: {sorted(guide.TOPICS)}")
        return guide.TOPICS[name]
    if kind == "topics":
        return sorted(guide.TOPICS)
    if kind == "pitfalls":
        return guide.PITFALLS
    if kind == "pyfemm":
        return guide.PYFEMM_API
    if kind == "femm5_changes":
        data = guide.femm5_changes()
        section = str(q.get("section", ""))
        if section:
            if section not in data["sections"]:
                raise ValueError(f"unknown section {section!r}; sections: {sorted(data['sections'])}")
            return data["sections"][section]
        return {k: v for k, v in data.items() if k != "sections"} | {"sections": sorted(data["sections"])}
    if kind == "case_schema":
        return {"schema": cases.CASE_SCHEMA, "material_fields": cases.MATERIAL_FIELDS,
                "boundary_kinds": cases.BOUNDARY_KINDS,
                "example": benchmarks.BENCHMARKS["skin_effect"]()[0]}
    if kind == "modelir":
        return guide.modelir_help()
    if kind == "modelir_from_file":
        path = Path(str(q.get("path", "")))
        if not path.is_file():
            raise ValueError(f"no such file: {path}")
        try:
            return modelir_lift.lift(path)
        except modelir.ModelIRError as exc:
            raise ValueError("this model cannot be written as ModelIR: " + "; ".join(exc.errors)) from exc
    if kind == "benchmarks":
        return benchmarks.listing()
    raise ValueError(f"unknown kind {kind!r}; use guide, topics, topic, pitfalls, pyfemm, femm5_changes, case_schema, modelir, modelir_from_file or benchmarks")


@mcp.tool(annotations=READ_ONLY)
def femm_inspect(queries: list[dict[str, Any]]) -> dict:
    """Look up guidance in one batch. Read {"kind": "guide"} first in every session.

    Each query is {"kind": ...}: guide; topics; topic (name); pitfalls; pyfemm (API
    summary); femm5_changes (optional section); case_schema (with an example case);
    modelir (what a ModelIR record needs, with an example); modelir_from_file (path of a .fem
    or .fee file: its physics and drawing as a ModelIR record, without outputs); benchmarks.
    At most 20 queries.
    """
    if not queries or len(queries) > MAX_QUERIES:
        raise ValueError(f"give 1 to {MAX_QUERIES} queries")
    answers = []
    for q in queries:
        try:
            answers.append({"query": q, "ok": True, "result": _answer(q)})
        except ValueError as exc:
            answers.append({"query": q, "ok": False, "error_id": "bad_query", "error": str(exc)})
    return {"answers": answers}


@mcp.tool(annotations=READ_ONLY)
def femm_check_case(case: dict | str) -> dict:
    """Check a neutral case description before building or solving it.

    Errors (undefined names, periodic boundaries not on exactly two sides, points
    FEMM would merge, fractional turns on a FEMM build that truncates them, negative r
    in axisymmetric models) block the build; warnings
    (no boundary condition, coarse mesh against the skin depth) do not.

    case is a case description, or a ModelIR record (a dictionary, JSON, or the path of a
    .usda layer) with a drawn 2-D section: see femm_inspect {"kind": "modelir"}. ModelIR
    content FEMM cannot represent is an error; the converted case is returned.
    """
    c, chk = _checked(case)
    return chk | {"case": c} if chk["ok"] and chk.get("source") else chk


@mcp.tool(annotations=WRITES)
def femm_build_case(case: dict | str, out_dir: str) -> dict:
    """Write a runnable pyfemm-qt script <out_dir>/<name>.py for a case description.

    The script builds the model, saves <name>.fem/.fee/.feh/.fec in out_dir, solves it
    and prints the requested outputs as JSON. Run it with femm_run_case. case may also be a
    ModelIR record or .usda path; the run then adds modelir_results, named and in SI units.
    """
    c, chk = _checked(case)
    if not chk["ok"]:
        return femm5.fail("case_invalid", "the case has errors", **chk)
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    script = out / f"{c['name']}.py"
    script.write_text(femm5.worker_prelude() + cases.write_script(c, str(out)), encoding="utf-8")
    return {"ok": True, "script": str(script), "model": str(out / (c["name"] + cases.PHYSICS[c["physics"]]["ext"])),
            "warnings": chk["warnings"]}


@mcp.tool(annotations=RUNS)
def femm_run_case(script: str, confirm: bool = False, timeout_seconds: float = 600, femm_home: str = "") -> dict:
    """Run a script written by femm_build_case with its own headless FEMM on a fresh port.

    Launches FEMM and writes model and result files next to the script. Needs
    confirm=true. The run is a child process with a hard timeout; only FEMM processes
    it created are removed afterwards.
    """
    if not confirm:
        return femm5.fail("confirmation_required", "femm_run_case launches FEMM and writes files; pass confirm=true")
    path = Path(script).expanduser().resolve()
    if not path.is_file():
        return femm5.fail("not_found", f"script not found: {path}")
    code = path.read_text(encoding="utf-8")
    if femm_home:
        code = code.replace("_f5.session('')", f"_f5.session({femm_home!r})", 1)
    timeout = min(max(float(timeout_seconds), 10.0), 3600.0)
    return femm5.run_worker(code, timeout=timeout, cwd=str(path.parent))


@mcp.tool(annotations=RUNS)
def femm_read_results(model: str, outputs: list[dict[str, Any]], confirm: bool = False,
                      timeout_seconds: float = 300, femm_home: str = "") -> dict:
    """Read results from a solved model (.fem/.fee/.feh/.fec with its result file).

    outputs uses the case output forms: {kind: point, at}, {kind: block_integral,
    regions, type}, {kind: circuit, name}, {kind: conductor, name}, {kind:
    gap_integral, name, type}. Launches FEMM read-only; needs confirm=true.
    """
    if not confirm:
        return femm5.fail("confirmation_required", "femm_read_results launches FEMM; pass confirm=true")
    path = Path(model).expanduser().resolve()
    phys = _EXT_PHYSICS.get(path.suffix.lower())
    if phys is None:
        raise ValueError("model must be a .fem, .fee, .feh or .fec file")
    if not path.is_file():
        return femm5.fail("not_found", f"model not found: {path}")
    pre, post = cases.PHYSICS[phys]["pre"], cases.PHYSICS[phys]["post"]
    I = "    "
    lines = ["def _c(v):",
             "    if isinstance(v, complex): return {'re': v.real, 'im': v.imag}",
             "    if isinstance(v, (list, tuple)): return [_c(x) for x in v]",
             "    return v",
             "result = {'ok': False}",
             "try:",
             "  with _session_cm as femm:",
             f"{I}femm.opendocument({str(path)!r})",
             f"{I}femm.{pre}_loadsolution()",
             f"{I}result['femm_version'] = femm.version",
             f"{I}outs = []"]
    lines += cases.output_lines(phys, outputs, I)
    lines += [f"{I}result['outputs'] = outs", f"{I}femm.{post}_close(); femm.{pre}_close()",
              "    result['ok'] = True",
              "except Exception as exc:",
              "    result.update(error_id='femm_error', error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc()[-1500:])",
              "_emit(result)"]
    timeout = min(max(float(timeout_seconds), 10.0), 3600.0)
    return femm5.run_worker(femm5.worker_prelude(femm_home) + "\n".join(lines) + "\n", timeout=timeout, cwd=str(path.parent))


@mcp.tool(annotations=RUNS)
def femm_check_contract(gate: str = "", run: bool = False, femm_home: str = "", timeout_seconds: float = 600) -> dict:
    """Closed-form benchmarks with tolerances fixed in the code.

    With no gate, lists the benchmarks. With a gate and run=true, solves it with the
    installed FEMM and returns the measured error and passed/failed.
    """
    if not gate:
        return {"ok": True, "gates": benchmarks.listing()}
    if not run:
        listing = {g["gate"]: g for g in benchmarks.listing()}
        if gate not in listing:
            return femm5.fail("unknown_gate", f"unknown gate {gate!r}", gates=sorted(listing))
        return {"ok": True, **listing[gate], "note": "pass run=true to solve it"}
    timeout = min(max(float(timeout_seconds), 10.0), 3600.0)
    return benchmarks.run(gate, femm_home=femm_home, timeout=timeout)
