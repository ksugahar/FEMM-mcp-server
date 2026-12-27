"""Neutral 2-D case description: schema, checker and pyfemm-qt script writer."""
from __future__ import annotations

import json
import math
from itertools import combinations
from typing import Any

from . import femm5

PHYSICS = {
    "magnetics": {"doc": 0, "pre": "mi", "post": "mo", "ext": ".fem"},
    "electrostatics": {"doc": 1, "pre": "ei", "post": "eo", "ext": ".fee"},
    "heat": {"doc": 2, "pre": "hi", "post": "ho", "ext": ".feh"},
    "current": {"doc": 3, "pre": "ci", "post": "co", "ext": ".fec"},
}
UNITS = ("inches", "millimeters", "centimeters", "meters", "mils", "micrometers")
_UNIT_M = {"inches": 0.0254, "millimeters": 1e-3, "centimeters": 1e-2, "meters": 1.0, "mils": 2.54e-5, "micrometers": 1e-6}
MU0 = 4e-7 * math.pi

# Material fields per physics, in the order of the *_addmaterial call.
MATERIAL_FIELDS = {
    "magnetics": [("mu_x", 1.0), ("mu_y", 1.0), ("H_c", 0.0), ("J", 0.0), ("sigma_MS_per_m", 0.0),
                  ("lam_d", 0.0), ("phi_hmax", 0.0), ("lam_fill", 1.0), ("lam_type", 0), ("phi_hx", 0.0),
                  ("phi_hy", 0.0), ("n_strands", 0), ("wire_d", 0.0)],
    "electrostatics": [("eps_x", 1.0), ("eps_y", 1.0), ("rho_v", 0.0)],
    "heat": [("k_x", 1.0), ("k_y", 1.0), ("q_v", 0.0), ("c_v", 0.0)],
    "current": [("sigma_x", 0.0), ("sigma_y", 0.0), ("eps_x", 1.0), ("eps_y", 1.0), ("tan_x", 0.0), ("tan_y", 0.0)],
}
# Boundary kinds -> (BdryFormat, fields) per physics.
BOUNDARY_KINDS = {
    "magnetics": {"dirichlet": 0, "mixed": 2, "periodic": 4, "antiperiodic": 5},
    "electrostatics": {"dirichlet": 0, "mixed": 1, "surface_charge": 2, "periodic": 3, "antiperiodic": 4},
    "heat": {"dirichlet": 0, "heat_flux": 1, "convection": 2, "radiation": 3, "periodic": 4, "antiperiodic": 5},
    "current": {"dirichlet": 0, "mixed": 1, "surface_current": 2, "periodic": 3, "antiperiodic": 4},
}

CASE_SCHEMA = {
    "name": "file stem, letters/digits/_/- only",
    "physics": list(PHYSICS),
    "units": list(UNITS),
    "type": ["planar", "axi"],
    "depth": "planar depth in the model units (default 1)",
    "frequency": "Hz, magnetics and current flow only (default 0)",
    "precision": "solver precision (default 1e-8; FEMM clamps larger values to 1e-8)",
    "min_angle": "mesh minimum angle in degrees (default 30)",
    "materials": "[{name, <fields of MATERIAL_FIELDS[physics]>, bh: [[B,H],...] (magnetics, optional)}]",
    "circuits": "magnetics: [{name, current, series (default true)}]",
    "conductors": "electrostatics/heat/current: [{name, value (V or K), fixed (default true)}]",
    "boundaries": ("[{name, kind, value, c0, c1, h, t_inf, beta, a1, a2}] kinds per physics: BOUNDARY_KINDS; "
                   "a1, a2: magnetics dirichlet A = value + a1 x + a2 y, x and y in model units"),
    "geometry": ("[{shape: polygon|circle|rect|arc, points | center+radius | corners | start+end+angle, "
                 "boundary (name), conductor (name, non-magnetic only), maxseg (deg, arcs)}]"),
    "regions": "[{at: [x,y], material ('<No Mesh>' allowed), mesh_size (0 = automatic), circuit, turns, magdir, group}]",
    "outputs": ("[{kind: point, at} | {kind: block_integral, regions: [[x,y],...], type: int} | "
                "{kind: circuit, name} | {kind: conductor, name} | {kind: gap_integral, name, type}]"),
}


def _segments(shape: dict) -> list[tuple[tuple[float, float], tuple[float, float], str, float]]:
    """(p, q, kind, angle) edges of one shape; kind is line or arc."""
    s = shape.get("shape")
    if s == "rect":
        (x1, y1), (x2, y2) = shape["corners"]
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        return [(pts[i], pts[(i + 1) % 4], "line", 0.0) for i in range(4)]
    if s == "polygon":
        pts = [tuple(map(float, p)) for p in shape["points"]]
        closed = shape.get("closed", True)
        n = len(pts) if closed else len(pts) - 1
        return [(pts[i], pts[(i + 1) % len(pts)], "line", 0.0) for i in range(n)]
    if s == "circle":
        cx, cy = shape["center"]
        r = float(shape["radius"])
        return [((cx + r, cy), (cx - r, cy), "arc", 180.0), ((cx - r, cy), (cx + r, cy), "arc", 180.0)]
    if s == "arc":
        return [(tuple(shape["start"]), tuple(shape["end"]), "arc", float(shape["angle"]))]
    raise ValueError(f"unknown shape {s!r}")


def _arc_centre(p, q, angle):
    """Centre of the arc from p to q turning counter-clockwise by angle degrees."""
    (x1, y1), (x2, y2) = p, q
    th = math.radians(angle)
    d = math.hypot(x2 - x1, y2 - y1)
    r = d / (2 * math.sin(th / 2))
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    h = math.sqrt(max(r * r - (d / 2) ** 2, 0.0))
    ux, uy = -(y2 - y1) / d, (x2 - x1) / d          # left normal of p->q
    sign = 1 if angle <= 180 else -1
    return mx + sign * h * ux, my + sign * h * uy


def _arc_mid(p, q, angle):
    """Middle point of the arc from p to q turning counter-clockwise by angle degrees."""
    (x1, y1) = p
    cx, cy = _arc_centre(p, q, angle)
    r = math.hypot(q[0] - x1, q[1] - y1) / (2 * math.sin(math.radians(angle) / 2))
    a0 = math.atan2(y1 - cy, x1 - cx) + math.radians(angle) / 2
    return (cx + r * math.cos(a0), cy + r * math.sin(a0))


TURNS_FIX = "use turns 1 and put turns x current in the circuit (circuit voltage and flux linkage are then per turn)"


def _turns(region: dict) -> float:
    """Number of turns of a region; raises ValueError unless it is a finite nonzero number."""
    t = region.get("turns", 1)
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t == 0:
        raise ValueError(f"turns must be a finite nonzero number, not {t!r}")
    return float(t)


def check_case(case: dict, femm_version: str | None = None) -> dict:
    """Return {ok, errors, warnings}; errors block build/run, warnings do not.

    femm_version is the installed build ("FEMM 5.0.YYYYMMDD"), for checks that depend on it.
    """
    errors: list[str] = []
    warnings: list[str] = []
    phys = case.get("physics")
    if phys not in PHYSICS:
        return {"ok": False, "errors": [f"physics must be one of {list(PHYSICS)}"], "warnings": []}
    name = str(case.get("name", ""))
    if not name or not all(c.isalnum() or c in "_-" for c in name):
        errors.append("name must be non-empty and use letters, digits, '_' or '-' only")
    if case.get("units", "millimeters") not in UNITS:
        errors.append(f"units must be one of {list(UNITS)}")
    if case.get("type", "planar") not in ("planar", "axi"):
        errors.append("type must be planar or axi")
    freq = float(case.get("frequency", 0) or 0)
    if freq and phys not in ("magnetics", "current"):
        errors.append("frequency applies to magnetics and current flow only")
    prec = float(case.get("precision", 1e-8))
    if prec > 1e-8:
        warnings.append("precision above 1e-8 is clamped to 1e-8 by FEMM 5")

    mats = {m.get("name"): m for m in case.get("materials", [])}
    allowed = {f for f, _ in MATERIAL_FIELDS[phys]} | {"name", "bh"}
    for m in mats.values():
        extra = set(m) - allowed
        if extra:
            errors.append(f"material {m.get('name')!r}: unknown fields {sorted(extra)} for {phys}")
        if m.get("bh") and phys != "magnetics":
            errors.append(f"material {m.get('name')!r}: bh curves are magnetics only")
        bh = m.get("bh") or []
        if bh and any(b2 <= b1 or h2 <= h1 for (b1, h1), (b2, h2) in zip(bh, bh[1:])):
            errors.append(f"material {m.get('name')!r}: bh points must increase in both B and H")
    circuits = {c.get("name") for c in case.get("circuits", [])}
    conductors = {c.get("name") for c in case.get("conductors", [])}
    if circuits and phys != "magnetics":
        errors.append("circuits are magnetics only; use conductors")
    if conductors and phys == "magnetics":
        errors.append("conductors are not used in magnetics; use circuits")
    bounds = {b.get("name"): b for b in case.get("boundaries", [])}
    for b in bounds.values():
        if b.get("kind") not in BOUNDARY_KINDS[phys]:
            errors.append(f"boundary {b.get('name')!r}: kind must be one of {list(BOUNDARY_KINDS[phys])}")

    # Geometry
    all_pts: list[tuple[float, float]] = []
    use_count: dict[str, int] = {}
    any_boundary = False
    for i, g in enumerate(case.get("geometry", [])):
        try:
            segs = _segments(g)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"geometry[{i}]: {exc}")
            continue
        for p, q, kind, ang in segs:
            all_pts += [tuple(p), tuple(q)]
            if kind == "arc" and not 0 < ang <= 180:
                errors.append(f"geometry[{i}]: arc angle must be in (0, 180]; split larger arcs")
        b = g.get("boundary")
        if b:
            any_boundary = True
            if b not in bounds:
                errors.append(f"geometry[{i}]: boundary {b!r} is not defined")
            else:
                use_count[b] = use_count.get(b, 0) + len(segs)
        c = g.get("conductor")
        if c and c not in conductors:
            errors.append(f"geometry[{i}]: conductor {c!r} is not defined")
    for b, n in use_count.items():
        if bounds[b].get("kind") in ("periodic", "antiperiodic") and n != 2:
            errors.append(f"boundary {b!r} is {bounds[b]['kind']} and must be on exactly 2 segments or arcs "
                          f"(found {n}); define one boundary per pair")
    if all_pts:
        xs, ys = [p[0] for p in all_pts], [p[1] for p in all_pts]
        diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        tol = 1e-6 * diag
        uniq = sorted(set(all_pts))
        if len(uniq) <= 400:
            for p, q in combinations(uniq, 2):
                d = math.hypot(p[0] - q[0], p[1] - q[1])
                if 0 < d <= 10 * tol:
                    errors.append(f"points {p} and {q} are {d:.3g} apart; FEMM merges points closer than "
                                  f"1e-6 x bounding-box diagonal ({tol:.3g}) without a message, so this feature may vanish")
                    break
        if case.get("type", "planar") == "axi" and min(xs) < -1e-12 * max(diag, 1):
            errors.append("axisymmetric models must have r >= 0 everywhere")
    if not any_boundary and phys in ("magnetics", "electrostatics"):
        warnings.append("no boundary condition is assigned; FEMM's default on outer edges is Neumann, "
                        "so the potential may be undetermined. Add a dirichlet boundary or an open boundary.")

    regions = case.get("regions", [])
    if not regions:
        errors.append("at least one region (block label) is needed")
    for i, r in enumerate(regions):
        mat = r.get("material")
        if mat != "<No Mesh>" and mat not in mats:
            errors.append(f"regions[{i}]: material {mat!r} is not defined")
        if r.get("circuit") and r["circuit"] not in circuits:
            errors.append(f"regions[{i}]: circuit {r['circuit']!r} is not defined")
        if phys == "magnetics":
            try:
                t = _turns(r)
            except ValueError as exc:
                errors.append(f"regions[{i}]: {exc}")
            else:
                truncates = femm5.truncates_turns(femm_version)
                if not t.is_integer() and truncates:
                    errors.append(f"regions[{i}]: {femm_version} drops the fraction of turns {t:g} without a message; {TURNS_FIX}")
                elif not t.is_integer() and truncates is None:
                    warnings.append(f"regions[{i}]: turns {t:g} is not an integer, and FEMM builds up to 5.0.20261206 "
                                    f"drop the fraction without a message; {TURNS_FIX}")
        m = mats.get(mat) or {}
        sigma = float(m.get("sigma_MS_per_m", 0) or 0) * 1e6
        if phys == "magnetics" and freq > 0 and sigma > 0 and not m.get("lam_d"):
            mu = float(m.get("mu_x", 1)) * MU0
            delta = math.sqrt(2 / (2 * math.pi * freq * mu * sigma)) / _UNIT_M[case.get("units", "millimeters")]
            size = float(r.get("mesh_size", 0) or 0)
            if size == 0 or size > delta / 2:
                warnings.append(f"regions[{i}]: skin depth is {delta:.3g} model units; set mesh_size to delta/4 "
                                f"or less (now {size or 'automatic'})")
    for i, o in enumerate(case.get("outputs", [])):
        if o.get("kind") not in ("point", "block_integral", "circuit", "conductor", "gap_integral"):
            errors.append(f"outputs[{i}]: unknown kind {o.get('kind')!r}")
        if o.get("kind") == "circuit" and o.get("name") not in circuits:
            errors.append(f"outputs[{i}]: circuit {o.get('name')!r} is not defined")
        if o.get("kind") == "conductor" and o.get("name") not in conductors:
            errors.append(f"outputs[{i}]: conductor {o.get('name')!r} is not defined")
        if o.get("kind") == "gap_integral" and phys != "magnetics":
            errors.append(f"outputs[{i}]: gap integrals are magnetics only")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def _fmt(v: Any) -> str:
    return repr(v)


def write_script(case: dict, out_dir: str) -> str:
    """pyfemm-qt script text for a checked case. It solves and emits the outputs as JSON."""
    phys = case["physics"]
    P = PHYSICS[phys]
    pre, post = P["pre"], P["post"]
    units, typ = case.get("units", "millimeters"), case.get("type", "planar")
    prec, depth, angle = float(case.get("precision", 1e-8)), float(case.get("depth", 1)), float(case.get("min_angle", 30))
    freq = float(case.get("frequency", 0) or 0)
    L: list[str] = [f"# Generated by femm-mcp-server from case {case['name']!r} ({phys}).",
                    "import os",
                    f"OUT = {out_dir!r}",
                    "os.makedirs(OUT, exist_ok=True)",
                    "def _c(v):",
                    "    if isinstance(v, complex): return {'re': v.real, 'im': v.imag}",
                    "    if isinstance(v, (list, tuple)): return [_c(x) for x in v]",
                    "    return v",
                    "result = {'ok': False, 'case': %r}" % case["name"],
                    "try:",
                    "  with _session_cm as femm:",
                    "    result['femm_version'] = femm.version",
                    f"    femm.newdocument({P['doc']})"]
    I = "    "
    if phys == "magnetics" and any(not _turns(r).is_integer() for r in case.get("regions", [])):
        # The run may use another FEMM than the one the case was checked against.
        L.insert(-1, f"{I}if _f5.truncates_turns(femm.version) is not False: raise RuntimeError("
                     f"f'{{femm.version}} may drop the fraction of the turns without a message; ' + {TURNS_FIX!r})")
    if phys == "magnetics":
        L.append(f"{I}femm.mi_probdef({freq!r}, {units!r}, {typ!r}, {prec!r}, {depth!r}, {angle!r})")
    elif phys == "current":
        L.append(f"{I}femm.ci_probdef({units!r}, {typ!r}, {freq!r}, {prec!r}, {depth!r}, {angle!r})")
    else:
        L.append(f"{I}femm.{pre}_probdef({units!r}, {typ!r}, {prec!r}, {depth!r}, {angle!r})")
    for m in case.get("materials", []):
        vals = [m.get(f, d) for f, d in MATERIAL_FIELDS[phys]]
        L.append(f"{I}femm.{pre}_addmaterial({m['name']!r}, " + ", ".join(_fmt(v) for v in vals) + ")")
        for b, h in m.get("bh") or []:
            L.append(f"{I}femm.mi_addbhpoint({m['name']!r}, {float(b)!r}, {float(h)!r})")
    for c in case.get("circuits", []):
        L.append(f"{I}femm.mi_addcircprop({c['name']!r}, {c.get('current', 0)!r}, {1 if c.get('series', True) else 0})")
    for c in case.get("conductors", []):
        fixed = c.get("fixed", True)
        v, q = (c.get("value", 0), 0) if fixed else (0, c.get("value", 0))
        L.append(f"{I}femm.{pre}_addconductorprop({c['name']!r}, {v!r}, {q!r}, {1 if fixed else 0})")
    for b in case.get("boundaries", []):
        fmt = BOUNDARY_KINDS[phys][b["kind"]]
        val, c0, c1 = b.get("value", 0), b.get("c0", 0), b.get("c1", 0)
        if phys == "magnetics":
            args = [val, b.get("a1", 0), b.get("a2", 0), 0, 0, 0, c0, c1, fmt]
        elif phys == "heat":
            args = [fmt, val if b["kind"] == "dirichlet" else 0, val if b["kind"] == "heat_flux" else 0,
                    b.get("t_inf", 0), b.get("h", 0), b.get("beta", 0)]
        else:
            args = [val if b["kind"] == "dirichlet" else 0, val if b["kind"].startswith("surface") else 0, c0, c1, fmt]
        L.append(f"{I}femm.{pre}_addboundprop({b['name']!r}, " + ", ".join(_fmt(a) for a in args) + ")")
    sel: list[str] = []
    for g in case.get("geometry", []):
        for p, q, kind, ang in _segments(g):
            if kind == "line":
                L.append(f"{I}femm.{pre}_drawline({p[0]!r}, {p[1]!r}, {q[0]!r}, {q[1]!r})")
            else:
                L.append(f"{I}femm.{pre}_drawarc({p[0]!r}, {p[1]!r}, {q[0]!r}, {q[1]!r}, {ang!r}, {float(g.get('maxseg', 1))!r})")
            bname, cname = g.get("boundary") or "<None>", g.get("conductor") or "<None>"
            if bname == "<None>" and cname == "<None>":
                continue
            if kind == "line":
                mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
                tail = "" if phys == "magnetics" else f", {cname!r}"
                sel.append(f"{I}femm.{pre}_selectsegment({mx!r}, {my!r}); femm.{pre}_setsegmentprop({bname!r}, 0, 1, 0, 0{tail}); femm.{pre}_clearselected()")
            else:
                mx, my = _arc_mid(p, q, ang)
                tail = "" if phys == "magnetics" else f", {cname!r}"
                sel.append(f"{I}femm.{pre}_selectarcsegment({mx!r}, {my!r}); femm.{pre}_setarcsegmentprop({float(g.get('maxseg', 1))!r}, {bname!r}, 0, 0{tail}); femm.{pre}_clearselected()")
    L += sel
    for r in case.get("regions", []):
        x, y = r["at"]
        size = float(r.get("mesh_size", 0) or 0)
        auto = 0 if size > 0 else 1
        L.append(f"{I}femm.{pre}_addblocklabel({x!r}, {y!r}); femm.{pre}_selectlabel({x!r}, {y!r})")
        if phys == "magnetics":
            L.append(f"{I}femm.mi_setblockprop({r['material']!r}, {auto}, {size!r}, {r.get('circuit') or '<None>'!r}, "
                     f"{r.get('magdir', 0)!r}, {int(r.get('group', 0))}, {r.get('turns', 1)!r})")
        else:
            L.append(f"{I}femm.{pre}_setblockprop({r['material']!r}, {auto}, {size!r}, {int(r.get('group', 0))})")
        L.append(f"{I}femm.{pre}_clearselected()")
    model = f"{case['name']}{P['ext']}"
    L += [f"{I}model = os.path.join(OUT, {model!r})",
          f"{I}femm.{pre}_saveas(model)",
          f"{I}femm.{pre}_analyze(1)",
          f"{I}femm.{pre}_loadsolution()",
          f"{I}result['model'] = model",
          f"{I}result['nodes'] = int(femm.{post}_numnodes())",
          f"{I}result['elements'] = int(femm.{post}_numelements())",
          f"{I}outs = []"]
    L += output_lines(phys, case.get("outputs", []), I)
    L.append(f"{I}result['outputs'] = outs")
    if case.get("modelir_outputs"):
        L += [f"{I}from femm_mcp_server import modelir as _mir",
              f"{I}result['modelir_results'] = _mir.results({case['modelir_outputs']!r}, outs, {phys!r})"]
    L += [f"{I}femm.{post}_close(); femm.{pre}_close()",
          "    result['ok'] = True",
          "except Exception as exc:",
          "    result.update(error_id='femm_error', error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc()[-1500:])",
          "_emit(result)"]
    return "\n".join(L) + "\n"


def output_lines(phys: str, outputs: list, I: str = "    ") -> list[str]:
    """Script lines that append each requested output to ``outs`` (post-processor must be open)."""
    post = PHYSICS[phys]["post"]
    L: list[str] = []
    for o in outputs:
        k = o["kind"]
        if k == "point":
            x, y = o["at"]
            if phys == "magnetics":
                L.append(f"{I}femm.mo_smooth('off')")
            L.append(f"{I}outs.append({{'kind': 'point', 'at': [{x!r}, {y!r}], 'values': _c(list(femm.{post}_getpointvalues({x!r}, {y!r})))}})")
        elif k == "block_integral":
            for x, y in o["regions"]:
                L.append(f"{I}femm.{post}_selectblock({x!r}, {y!r})")
            L.append(f"{I}outs.append({{'kind': 'block_integral', 'type': {int(o['type'])}, 'value': _c(femm.{post}_blockintegral({int(o['type'])}))}})")
            L.append(f"{I}femm.{post}_clearblock()")
        elif k == "circuit":
            L.append(f"{I}outs.append({{'kind': 'circuit', 'name': {o['name']!r}, 'current_voltage_flux': _c(list(femm.mo_getcircuitproperties({o['name']!r})))}})")
        elif k == "conductor":
            L.append(f"{I}outs.append({{'kind': 'conductor', 'name': {o['name']!r}, 'value_and_total': _c(list(femm.{post}_getconductorproperties({o['name']!r})))}})")
        elif k == "gap_integral":
            L.append(f"{I}outs.append({{'kind': 'gap_integral', 'name': {o['name']!r}, 'type': {int(o['type'])}, 'value': _c(femm.mo_gapintegral({o['name']!r}, {int(o['type'])}))}})")
    return L


def case_from_json(text_or_obj: Any) -> dict:
    return json.loads(text_or_obj) if isinstance(text_or_obj, str) else dict(text_or_obj)
