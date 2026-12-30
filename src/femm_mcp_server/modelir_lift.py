"""FEMM model file (.fem or .fee) -> ModelIR record with a drawn 2-D section.

The record carries the physics and the drawing, not the results. A file that uses something
ModelIR cannot say raises ModelIRError listing every such item.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from .modelir import MU0, UNITS, ModelIRError

_UNIT = {name: key for key, (name, _) in UNITS.items()}
_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _value(text: str):
    text = text.strip()
    if text.startswith('"'):
        return text.strip('"')
    return float(text) if _NUM.match(text) else text


def parse(path: str | Path) -> dict:
    """The file as {header, props: {Bdry, Block, Circuit, Conductor, Point}, tables}."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    out: dict = {"header": {}, "props": {}, "tables": {}}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        m = re.match(r"\[(\w+)\]\s*=\s*(.*)$", line)
        if m:
            key, val = m[1], _value(m[2])
            if key.startswith("Num") and key != "NumStrands":
                out["tables"][key[3:]] = [lines[i + k].split("\t") for k in range(int(val))]
                i += int(val)
            else:
                out["header"][key] = val
            continue
        m = re.match(r"<Begin(\w+)>", line)
        if m:
            kind, rec = m[1], {}
            while not lines[i].strip().startswith("<End"):
                f = re.match(r"<(\w+)>\s*=\s*(.*)$", lines[i].strip())
                i += 1
                if not f:
                    continue
                rec[f[1]] = _value(f[2])
                if f[1] == "BHPoints" and rec["BHPoints"]:
                    n = int(rec["BHPoints"])
                    rec["BHPoints"] = [[float(x) for x in lines[i + k].split()] for k in range(n)]
                    i += n
            i += 1
            out["props"].setdefault(kind, []).append(rec)
    return out


def _magdir(text: str) -> tuple[str, float]:
    """('angle', degrees) or ('radial', +1 or -1); ValueError for any other expression."""
    s = text.strip().strip('"').replace(" ", "").lower()
    if _NUM.match(s):
        return "angle", float(s)
    if s == "theta":
        return "radial", 1
    if s in ("theta+180", "theta-180", "180+theta"):
        return "radial", -1
    raise ValueError(text)


def lift(path: str | Path, name: str = "") -> dict:
    path = Path(path)
    mag = {".fem": True, ".fee": False}.get(path.suffix.lower())
    if mag is None:
        raise ModelIRError(["only .fem (magnetics) and .fee (electrostatics) files can be converted"])
    d = parse(path)
    head, props, tab = d["header"], d["props"], d["tables"]
    err: list[str] = []
    axi = head.get("ProblemType") == "axisymmetric"
    if head.get("LengthUnits") not in _UNIT:
        raise ModelIRError([f"length unit {head.get('LengthUnits')!r} is not supported"])
    unit = _UNIT[head["LengthUnits"]]
    scale = UNITS[unit][1]
    freq = head.get("Frequency", 0) or 0
    if head.get("PrevSoln"):
        err.append("a previous solution (frozen or incremental permeability) is not supported")
    if head.get("Coordinates", "cartesian") != "cartesian":
        err.append("polar coordinates are not supported")

    pts = [[float(v) for v in row[:2]] for row in tab.get("Points", [])]
    if any(int(row[2]) for row in tab.get("Points", [])):
        err.append("point properties are not supported")
    size = 4 if mag else 5
    if any(float(row[size]) > 0 for row in tab.get("Points", []) if len(row) > size and row[size].strip()):
        err.append("a mesh size on a point is not supported")
    if not mag and any(int(row[4]) for row in tab.get("Points", []) if len(row) > 4):
        err.append("conductors on points are not supported")
    bdry, conds = props.get("Bdry", []), props.get("Conductor", [])
    bcs: dict[str, dict] = {}
    applied: dict[str, list[float]] = {}

    def label(b: str, c: str | None, where: str) -> str | None:
        b_i, c_i = int(b), int(c or 0)
        if b_i > 0 and c_i > 0:
            err.append(f"{where} has both a boundary and a conductor")
        if c_i > 0:
            p = conds[c_i - 1]
            n = p["ConductorName"]
            if p["ConductorType"] != 1:
                err.append(f"conductor {n!r} has a prescribed charge")
            v = p["Vc"]
            bcs[n] = {"boundary": n, "kind": "electric_potential", "value": v} if v else {"boundary": n, "kind": "ground"}
            return n
        if b_i > 0:
            p = bdry[b_i - 1]
            n = p["BdryName"]
            value = [p.get(k, 0) for k in (("A_0", "A_1", "A_2") if mag else ("Vs",))]
            if p["BdryType"] != 0:
                err.append(f"boundary {n!r} has type {p['BdryType']:g}; only prescribed potentials are supported")
            elif mag and value[0]:
                err.append(f"boundary {n!r} prescribes a nonzero constant vector potential")
            elif mag and any(value) and p.get("Phi"):
                err.append(f"boundary {n!r} prescribes a vector potential with a phase angle")
            elif mag:
                bcs[n] = {"boundary": n, "kind": "magnetic_insulation"}
                if any(value):
                    applied[n] = [value[2] / scale, -value[1] / scale, 0.0]
            else:
                bcs[n] = {"boundary": n, "kind": "electric_potential", "value": value[0]} if value[0] else {"boundary": n, "kind": "ground"}
            return n
        return None

    shapes: list[dict] = []
    for k, r in enumerate(tab.get("Segments", [])):
        s = {"shape": "polygon", "closed": False, "points": [pts[int(r[0])], pts[int(r[1])]]}
        if float(r[2]) > 0:
            err.append(f"segment {k} has its own mesh size")
        lab = label(r[3], None if mag else r[6], f"segment {k}")
        shapes.append(s | ({"boundary": lab} if lab else {}))
    for k, r in enumerate(tab.get("ArcSegments", [])):
        s = {"shape": "arc", "start": pts[int(r[0])], "end": pts[int(r[1])], "angle": float(r[2]), "maxseg": float(r[3])}
        lab = label(r[4], None if mag else r[7], f"arc {k}")
        shapes.append(s | ({"boundary": lab} if lab else {}))

    blocks, circs = props.get("Block", []), props.get("Circuit", [])
    regions: list[dict] = [{"domain": None, "at": [float(v) for v in r[:2]]} for r in tab.get("Holes", [])]
    materials, sources, radial = [], [], {}
    nonlinear = False
    for k, r in enumerate(tab.get("BlockLabels", [])):
        at, size = [float(r[0]), float(r[1])], float(r[3])
        if int(r[2]) == 0:
            regions.append({"domain": None, "at": at})
            continue
        p = blocks[int(r[2]) - 1]
        flag = 8 if mag else 5
        if len(r) > flag and int(r[flag]):
            err.append(f"the {p['BlockName']!r} label at {at} is marked as external region or default material")
        dom = f"{re.sub(r'[^A-Za-z0-9_-]', '_', p['BlockName'])}_{k + 1}"
        regions.append({"domain": dom, "at": at} | ({"mesh_size": size} if size > 0 else {}))
        if not mag:
            if p["ex"] != p["ey"] or p["qv"]:
                err.append(f"material {p['BlockName']!r} is anisotropic or charged")
            materials.append({"name": p["BlockName"], "domain": dom, "kind": "air" if p["ex"] == 1 else "linear", "eps_r": p["ex"]})
            continue
        if any(p.get(x) for x in ("d_lam", "Phi_h", "Phi_hx", "Phi_hy", "LamType", "NStrands", "J_im")):
            err.append(f"material {p['BlockName']!r} has laminations, hysteresis angle, strands or a complex current density")
        if p.get("LamFill", 1) != 1:
            err.append(f"material {p['BlockName']!r} has fill factor {p['LamFill']:g}")
        bh = p.get("BHPoints") or []
        if p["Mu_x"] != p["Mu_y"] and not bh:
            err.append(f"material {p['BlockName']!r} is anisotropic")
        mu = 1.0 if bh else p["Mu_x"]
        m = {"name": p["BlockName"], "domain": dom, "kind": "linear", "mu_r": mu, "conductivity": p["Sigma"] * 1e6}
        if bh:
            nonlinear = True
            m.update(kind="nonlinear_BH", property_tables=[{"independent_quantity": "magnetic_flux_density",
                                                            "dependent_quantity": "magnetic_field_strength", "samples": bh}])
        if p["H_c"]:
            if bh:
                err.append(f"material {p['BlockName']!r} is a magnet with a B-H curve")
            m.update(kind="permanent_magnet", br=MU0 * mu * p["H_c"])
            try:
                kind, v = _magdir(r[9] if len(r) > 9 and r[9].strip() else r[5])
                if kind == "radial":
                    radial[dom] = {"sign": v, "origin_m": [0.0, 0.0, 0.0]}
                else:
                    m["magnetization_dir"] = [math.cos(math.radians(v)), math.sin(math.radians(v)), 0.0]
            except ValueError as exc:
                err.append(f"magnetization direction {exc} is not supported")
        elif mu == 1 and not bh and not p["Sigma"]:
            m["kind"] = "air"
        materials.append(m)
        if p["J_re"]:
            if axi or int(r[4]) > 0:
                err.append(f"current density in {p['BlockName']!r} cannot be combined with an axisymmetric model or a circuit")
            sources.append({"name": f"J_{dom}", "kind": "current_density", "domain": dom, "j_density": [0.0, 0.0, p["J_re"] * 1e6]})
        if int(r[4]) > 0:
            c, turns = circs[int(r[4]) - 1], float(r[7])
            if c["CircuitType"] != 1 or c.get("TotalAmps_im"):
                err.append(f"circuit {c['CircuitName']!r} is parallel or has a complex current")
            sources.append({"name": c["CircuitName"], "kind": "coil", "domain": dom, "current": c["TotalAmps_re"],
                            "n_turns": abs(turns)} | ({} if turns > 0 else {"direction": [0, 0, -1]}))
            if turns < 0 and axi:
                sources[-1].pop("direction")
                sources[-1]["n_turns"] = turns
    if err:
        raise ModelIRError(list(dict.fromkeys(err)))
    geometry: dict = {"planar_section": {"space": "axisymmetric" if axi else "planar", "shapes": shapes, "regions": regions}}
    if head.get("MinAngle", 30) != 30:
        geometry["planar_section"]["min_angle"] = head["MinAngle"]
    if not head.get("DoSmartMesh", 1):
        geometry["planar_section"]["smart_mesh"] = False
    if not axi:
        geometry["depth_m"] = head["Depth"] * scale
    if radial:
        geometry["radial_magnetization"] = radial
    if applied:
        geometry["applied_field_T"] = applied
    return {"name": name or path.stem, "length_unit": unit, "geometry": geometry, "materials": materials, "sources": sources,
            "formulation": ("magnetodynamic_A" if freq else "magnetostatic_A") if mag else "electrostatic",
            "boundary_conditions": list(bcs.values()),
            "study": {"kind": "frequency" if freq else "stationary", "frequency": freq, "nonlinear": nonlinear},
            "outputs": [], "provenance": {"source_tool": "FEMM", "source_file": path.name}}
