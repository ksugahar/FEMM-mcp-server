"""ModelIR -> FEMM case, and FEMM outputs -> named ModelIR results in SI units.

A solver-neutral ModelIR record says what to solve. FEMM meshes drawn geometry itself, so the
record must also carry the 2-D section as drawn curves, in ``geometry["planar_section"]``
(see SECTION_SCHEMA). Whatever this converter cannot represent is an error, never dropped.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

MU0 = 4e-7 * math.pi
UNITS = {"m": ("meters", 1.0), "cm": ("centimeters", 1e-2), "mm": ("millimeters", 1e-3),
         "um": ("micrometers", 1e-6), "in": ("inches", 0.0254)}
FORMULATIONS = {"magnetostatic_A": "magnetics", "magnetodynamic_A": "magnetics", "electrostatic": "electrostatics",
                "electric_currents": "current", "heat_transfer": "heat"}

SECTION_SCHEMA = {
    "geometry.depth_m": "planar models: depth in metres (required)",
    "geometry.planar_section": {
        "space": "planar | axisymmetric (coordinates x, y or r, z)",
        "shapes": "[{shape: polygon|circle|rect|arc, points | center+radius | corners | start+end+angle, "
                  "boundary (label used by boundary_conditions), maxseg (deg, arcs)}] in length_unit",
        "regions": "[{domain: name used by materials and sources, or null for a hole; at: [x, y] inside it; "
                   "mesh_size (optional)}] in length_unit",
    },
    "geometry.radial_magnetization": "optional, planar: {domain: {sign: 1 outward | -1 inward, origin_m: [0, 0, 0]}} "
                                     "in place of magnetization_dir",
    "geometry.applied_field_T": "optional, planar magnetics: {boundary label: [Bx, By, 0]}, the uniform outside field held on a "
                                "magnetic_insulation boundary (peak value in a frequency study)",
    "geometry.region_groups": "optional: {group: [domains]}, a name for several domains used as an output target",
    "outputs": "point and points are [x, y, 0] or [r, z, 0] in metres",
}
_SHAPE_KEYS = {"polygon": {"points", "closed"}, "circle": {"center", "radius"}, "rect": {"corners"},
               "arc": {"start", "end", "angle"}}
_NATURAL = {"magnetics": {"perfect_magnetic_conductor", "symmetry_tangentialH0", "continuity"},
            "electrostatics": {"electric_insulation", "continuity"}, "current": {"electric_insulation", "continuity"},
            "heat": {"thermal_insulation", "continuity"}}
_POTENTIAL = {"electrostatics": {"electric_potential", "ground"}, "current": {"electric_potential", "ground"},
              "heat": {"fixed_temperature"}}
_DOMAIN_OUTPUTS = {"magnetics": {"energy", "force_maxwell", "torque", "heat_rate"}, "electrostatics": {"energy"},
                   "current": set(), "heat": set()}
# Block integral types: weighted stress tensor force and torque, stored energy.
_FX, _FY, _TORQUE = 18, 19, 22
_LOSS = 4  # resistive loss
_ENERGY = {"magnetics": 2, "electrostatics": 0}
_POINT_OUTPUTS = {"magnetics": {"B_at_point": "T"}, "electrostatics": {"potential": "V"},
                  "current": {"potential": "V"}, "heat": {"temperature": "K"}}
_LUMPED = {"magnetics": {"flux": "Wb", "inductance": "H", "resistance": "ohm"}, "electrostatics": {"capacitance": "F"},
           "current": {"resistance": "ohm"}, "heat": {"heat_rate": "W"}}


class ModelIRError(ValueError):
    """The record cannot be converted; ``errors`` lists every reason found."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def is_modelir(obj: Any) -> bool:
    return isinstance(obj, dict) and "formulation" in obj


def read_usda(path: str) -> dict:
    """Read a .usda ModelIR layer in a child process, so the USD libraries never load into the server."""
    code = ("import json, sys\nfrom radia_mcp.modelir.usd_io import read_model\n"
            "print('@@IR@@' + json.dumps(read_model(sys.argv[1]).to_dict()))")
    p = subprocess.run([sys.executable, "-c", code, str(Path(path).expanduser().resolve())], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=120, stdin=subprocess.DEVNULL)
    if "@@IR@@" not in p.stdout:
        raise ModelIRError([f"cannot read {path}: {(p.stderr or p.stdout).strip()[-400:]}"])
    return json.loads(p.stdout.rsplit("@@IR@@", 1)[1])


def _unused(record: dict, default: dict, used: set[str]) -> list[str]:
    """Fields that hold something this converter does not read."""
    return sorted(k for k, v in record.items() if k not in used and v != default.get(k) and v not in (None, [], {}))


def to_case(record: dict) -> tuple[dict, list[str]]:
    """Return (case, warnings) for a ModelIR dictionary; raises ModelIRError listing every problem."""
    from radia_mcp.modelir import BoundaryCondition, Material, Mesh, ModelIR, Output, Source, Study
    from dataclasses import asdict

    err: list[str] = []
    warn: list[str] = []
    known = set(asdict(ModelIR("x")))
    extra = sorted(k for k, v in record.items() if k not in known and v not in (None, [], {}))
    if extra:
        raise ModelIRError([f"unknown ModelIR members {extra}"])
    try:
        ir = ModelIR.from_dict(record).to_dict()
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise ModelIRError([f"not a valid ModelIR record: {type(exc).__name__}: {exc}"]) from exc

    phys = FORMULATIONS.get(ir["formulation"])
    if phys is None:
        raise ModelIRError([f"formulation {ir['formulation']!r} is not solved by FEMM; use one of {sorted(FORMULATIONS)}"])
    if ir["length_unit"] not in UNITS:
        raise ModelIRError([f"length_unit must be one of {sorted(UNITS)}"])
    unit, scale = UNITS[ir["length_unit"]]
    for k in _unused(ir, asdict(ModelIR("x")), {"name", "formulation", "length_unit", "geometry", "materials", "sources",
                                                "boundary_conditions", "mesh", "study", "outputs", "provenance"}):
        if k == "physics" and set(ir[k]) <= {ir["formulation"]}:
            continue
        err.append(f"{k} is not supported")

    # Section
    geo = ir["geometry"]
    sec = geo.get("planar_section")
    if not isinstance(sec, dict):
        raise ModelIRError(err + ["geometry.planar_section is missing: FEMM meshes drawn curves and cannot import a mesh"])
    err += [f"geometry.{k} is not supported" for k in sorted(set(geo) - {"planar_section", "depth_m", "radial_magnetization", "region_groups", "applied_field_T"})]
    err += [f"planar_section.{k} is unknown" for k in sorted(set(sec) - {"space", "shapes", "regions"})]
    space = sec.get("space")
    if space not in ("planar", "axisymmetric"):
        err.append("planar_section.space must be planar or axisymmetric")
    axi = space == "axisymmetric"
    depth = geo.get("depth_m")
    if axi and depth is not None:
        err.append("geometry.depth_m does not apply to an axisymmetric model")
    if not axi and not (_number(depth) and depth > 0):
        err.append("geometry.depth_m must be a positive number of metres for a planar model")
    shapes, labels = [], set()
    for i, s in enumerate(sec.get("shapes") or []):
        kind = s.get("shape")
        if kind not in _SHAPE_KEYS:
            err.append(f"shapes[{i}]: shape must be one of {sorted(_SHAPE_KEYS)}")
            continue
        bad = set(s) - _SHAPE_KEYS[kind] - {"shape", "boundary", "maxseg"}
        if bad:
            err.append(f"shapes[{i}]: unknown fields {sorted(bad)}")
        if s.get("boundary"):
            labels.add(s["boundary"])
        shapes.append(dict(s))
    if not shapes:
        err.append("planar_section.shapes is empty")

    # Study and mesh
    st, ms = ir["study"], ir["mesh"]
    harmonic = ir["formulation"] == "magnetodynamic_A" or (phys == "current" and st["kind"] == "frequency")
    if st["kind"] != ("frequency" if harmonic else "stationary"):
        err.append(f"study.kind {st['kind']!r} does not fit formulation {ir['formulation']!r} in FEMM")
    if not _number(st["frequency"]) or (st["frequency"] <= 0 if harmonic else st["frequency"] != 0):
        err.append("study.frequency must be positive for a frequency study and 0 for a stationary one")
    amplitude = st.get("phasor_amplitude")          # newer ModelIR versions only
    if amplitude not in (None, "peak"):
        err.append(f"study.phasor_amplitude {amplitude!r} is not supported; FEMM uses peak values")
    elif harmonic and amplitude is None:
        warn.append("the record does not say peak or rms; amplitudes are taken as peak values")
    err += [f"study.{k} is not supported"
            for k in _unused(st, asdict(Study()), {"kind", "frequency", "nonlinear", "phasor_amplitude"})]
    if ms["element_order"] != 1:
        err.append("mesh.element_order must be 1: FEMM has first-order triangles only")
    err += [f"mesh.{k} is not supported" for k in _unused(ms, asdict(Mesh()), {"element_order", "max_size", "symmetry_fraction"})]

    # Regions and materials
    regions, domains = [], {}
    for i, r in enumerate(sec.get("regions") or []):
        bad = set(r) - {"domain", "at", "mesh_size"}
        if bad or "domain" not in r or "at" not in r:
            err.append(f"regions[{i}]: needs domain and at; unknown fields {sorted(bad)}")
            continue
        out = {"at": list(r["at"]), "material": r["domain"] if r["domain"] is not None else "<No Mesh>",
               "mesh_size": r.get("mesh_size") or ms["max_size"] or 0}
        regions.append(out)
        if r["domain"] is not None:
            domains.setdefault(r["domain"], []).append(out)
    radial = geo.get("radial_magnetization") or {}
    err += [f"radial_magnetization {d!r} needs a permanent_magnet material" for d in radial
            if not any(m["domain"] == d and m["kind"] == "permanent_magnet" for m in ir["materials"])]
    if radial and axi:
        err.append("radial_magnetization needs a planar model")
    mats: dict[str, dict] = {}
    for m in ir["materials"]:
        d = m["domain"]
        if d in mats:
            err.append(f"domain {d!r} has two materials")
            continue
        if d not in domains:
            err.append(f"material {m['name']!r}: domain {d!r} is not in planar_section.regions")
            continue
        mats[d] = _material(m, phys, harmonic, domains[d], err, warn, radial.get(d), asdict(Material("x", "x")))
        if mats[d].get("bh") and not st["nonlinear"]:
            err.append(f"material {m['name']!r} has a B-H curve but study.nonlinear is false")
    err += [f"domain {d!r} has no material" for d in domains if d not in mats]

    # Sources
    circuits: dict[str, dict] = {}
    driven: set[str] = set()
    for s in ir["sources"]:
        n, d = s["name"], s["domain"]
        used = {"coil": {"n_turns", "current", "direction"}, "current_density": {"j_density"},
                "heat_source": {"magnitude"}}.get(s["kind"])
        if used is None or (s["kind"] == "heat_source") != (phys == "heat") or phys not in ("magnetics", "heat"):
            err.append(f"source {n!r}: kind {s['kind']!r} is not supported for {phys}")
            continue
        err += [f"source {n!r}: {k} is not used by kind {s['kind']!r}"
                for k in _unused(s, asdict(Source("x", "coil", "x")), used | {"name", "kind", "domain"})]
        if d not in domains or d not in mats:
            err.append(f"source {n!r}: domain {d!r} is not in planar_section.regions or has no material")
            continue
        if d in driven:
            err.append(f"domain {d!r} has two sources")
        driven.add(d)
        if s["kind"] == "heat_source":
            mats[d]["q_v"] = s["magnitude"]
        elif s["kind"] == "current_density":
            j = s["j_density"] or []
            if axi:
                err.append(f"source {n!r}: current_density is supported in planar models only; use a coil")
            elif len(j) != 3 or j[0] or j[1]:
                err.append(f"source {n!r}: j_density must be [0, 0, Jz]")
            else:
                mats[d]["J"] = j[2] * 1e-6
        else:
            sign = _direction(s["direction"], axi)
            if sign is None:
                err.append(f"source {n!r}: direction must be [0, 0, 1] or [0, 0, -1] (planar), or omitted")
                continue
            if len(domains[d]) > 1:
                err.append(f"source {n!r}: domain {d!r} has several regions; give each coil side its own domain")
            c = circuits.setdefault(n, {"name": n, "current": s["current"], "series": True})
            if c["current"] != s["current"]:
                err.append(f"coil {n!r} is given with two different currents")
            for r in domains[d]:
                r["circuit"], r["turns"] = n, sign * s["n_turns"]
            if harmonic and s["n_turns"] != 1 and mats[d].get("sigma_MS_per_m"):
                warn.append(f"coil {n!r} has {s['n_turns']:g} turns in a conducting domain; FEMM treats it as stranded")

    # Boundary conditions
    bounds, conductors, assigned = [], [], {}
    applied = geo.get("applied_field_T") or {}
    if applied and (phys != "magnetics" or axi):
        err.append("applied_field_T needs a planar magnetics model")
    for lab, f in applied.items():
        if not isinstance(f, (list, tuple)) or len(f) != 3 or not all(_number(v) for v in f) or f[2]:
            err.append(f"applied_field_T {lab!r} must be [Bx, By, 0] in tesla")
        if not any(b["boundary"] == lab and b["kind"] == "magnetic_insulation" for b in ir["boundary_conditions"]):
            err.append(f"applied_field_T {lab!r} needs a magnetic_insulation condition on that boundary")
    for b in ir["boundary_conditions"]:
        lab, kind, val = b["boundary"], b["kind"], b["value"]
        if lab in assigned:
            err.append(f"boundary {lab!r} has two conditions")
        assigned[lab] = kind
        if lab not in labels:
            err.append(f"boundary {lab!r} is not on any shape")
        used = {"boundary", "kind", "value"} | ({"convection_coefficient"} if kind == "convection" else set())
        err += [f"boundary {lab!r}: {k} is not supported" for k in _unused(b, asdict(BoundaryCondition("x", "x")), used)]
        if kind in _NATURAL[phys]:
            if val:
                err.append(f"boundary {lab!r}: {kind} takes no value")
        elif phys == "magnetics" and kind in ("magnetic_insulation", "symmetry_normalB0"):
            if val:
                err.append(f"boundary {lab!r}: {kind} takes no value")
            bounds.append({"name": lab, "kind": "dirichlet", "value": 0})
            if kind == "magnetic_insulation" and lab in applied and not err:
                bx, by, _ = applied[lab]
                bounds[-1].update(a1=-by * scale, a2=bx * scale)
        elif kind in _POTENTIAL.get(phys, ()):
            if kind == "ground" and val:
                err.append(f"boundary {lab!r}: ground takes no value")
            elif kind != "ground" and not _number(val):
                err.append(f"boundary {lab!r}: {kind} needs a value")
            conductors.append({"name": lab, "value": val or 0, "fixed": True})
        elif phys == "current" and kind == "terminal_current" and _number(val):
            conductors.append({"name": lab, "value": val, "fixed": False})
        elif phys == "heat" and kind == "convection" and _number(val) and _number(b["convection_coefficient"]):
            bounds.append({"name": lab, "kind": "convection", "h": b["convection_coefficient"], "t_inf": val})
        else:
            err.append(f"boundary {lab!r}: kind {kind!r} (value {val!r}) is not supported for {phys}")
    warn += [f"boundary label {x!r} has no condition; FEMM treats it as natural" for x in sorted(labels - set(assigned))]
    cond_names, bound_names = {c["name"] for c in conductors}, {b["name"] for b in bounds}
    for s in shapes:
        lab = s.pop("boundary", None)
        if lab in cond_names:
            s["conductor"] = lab
        elif lab in bound_names:
            s["boundary"] = lab

    # Outputs
    raw: list[dict] = []
    named: list[dict] = []
    box = _box(shapes)
    default = asdict(Output("x", "x"))
    targets = dict(domains)
    for g, members in (geo.get("region_groups") or {}).items():
        if g in domains or not members or any(d not in domains for d in members) or len(set(members)) != len(members):
            err.append(f"region_groups {g!r} must be a new name for a list of different domains")
        else:
            targets[g] = [r for d in members for r in domains[d]]
    for o in ir["outputs"]:
        err += [f"output {o['name']!r}: {e}" for e in _output(o, phys, axi, scale, box, domains, targets, circuits, conductors, mats,
                                                              harmonic, raw, named, default)]
    if any(isinstance(f, (list, tuple)) and any(f) for f in applied.values()):
        err += [f"output {o['name']!r}: {o['kind']} cannot be separated from applied_field_T; ask for flux"
                for o in ir["outputs"] if phys == "magnetics" and o["kind"] in ("inductance", "resistance")]
    if ms["symmetry_fraction"] != 1 and any(n["kind"] not in _POINT_OUTPUTS[phys] for n in named):
        err.append("mesh.symmetry_fraction other than 1 is supported for point outputs only")
    if len({n["name"] for n in named}) != len(named):
        err.append("output names must be unique")
    if err:
        raise ModelIRError(err)
    case = {"name": "".join(c if c.isascii() and (c.isalnum() or c in "_-") else "_" for c in ir["name"]) or "model",
            "physics": phys, "units": unit, "type": "axi" if axi else "planar",
            "frequency": st["frequency"] if harmonic else 0,
            "materials": [{"name": d, **m} for d, m in mats.items()], "geometry": shapes, "regions": regions,
            "boundaries": bounds, "outputs": raw, "modelir_outputs": named}
    if not axi:
        case["depth"] = depth / scale
    if circuits:
        case["circuits"] = list(circuits.values())
    if conductors:
        case["conductors"] = conductors
    return case, warn


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _direction(d: Any, axi: bool) -> int | None:
    if d is None:
        return 1
    if axi or len(d) != 3 or d[0] or d[1] or abs(d[2]) != 1:
        return None
    return 1 if d[2] > 0 else -1


def _material(m: dict, phys: str, harmonic: bool, regs: list[dict], err: list, warn: list, radial: dict | None,
              default: dict) -> dict:
    n = m["name"]
    used = {"name", "domain", "kind"}
    out: dict[str, Any] = {}
    sigma = m["conductivity"]
    if m["resistivity"] is not None:
        if _number(m["resistivity"]) and m["resistivity"] > 0:
            sigma = 1 / m["resistivity"]
        else:
            err.append(f"material {n!r}: resistivity must be positive")
    if phys == "magnetics":
        used |= {"mu_r", "conductivity", "resistivity", "br", "magnetization_dir", "property_tables", "bh_curve",
                 "recoil_relative_permeability"}
        mu = m["mu_r"]
        if m["kind"] not in ("air", "linear", "nonlinear_BH", "permanent_magnet"):
            err.append(f"material {n!r}: kind {m['kind']!r} is not supported")
        if m["kind"] == "air" and (mu != 1 or m["br"]):
            err.append(f"material {n!r}: kind air must have mu_r 1 and no br")
        if m["kind"] != "permanent_magnet" and (m["br"] or m["recoil_relative_permeability"] is not None):
            err.append(f"material {n!r}: br and recoil_relative_permeability need kind permanent_magnet")
        if m["kind"] == "permanent_magnet":
            mu = m["recoil_relative_permeability"] or mu
            d = m["magnetization_dir"]
            if radial is not None:
                if d or radial.get("sign") not in (1, -1) or any(radial.get("origin_m") or ()) or set(radial) - {"sign", "origin_m"}:
                    err.append(f"material {n!r}: radial magnetization needs sign 1 or -1, the origin as centre and no magnetization_dir")
                if not _number(m["br"]) or m["br"] <= 0:
                    err.append(f"material {n!r}: a permanent magnet needs br > 0")
                else:
                    out["H_c"] = m["br"] / (MU0 * mu)
                for r in regs:
                    r["magdir"] = "theta" if radial.get("sign") == 1 else "theta+180"
            elif not d or len(d) != 3 or d[2] or not math.hypot(d[0], d[1]) or not _number(m["br"]) or m["br"] <= 0:
                err.append(f"material {n!r}: a permanent magnet needs br > 0 and an in-plane magnetization_dir [x, y, 0]")
            else:
                out["H_c"] = m["br"] / (MU0 * mu)
                for r in regs:
                    r["magdir"] = round(math.degrees(math.atan2(d[1], d[0])), 10)
            if harmonic:
                err.append(f"material {n!r}: a permanent magnet has no meaning in a frequency study")
        bh = _bh(m, err)
        if (m["kind"] == "nonlinear_BH") != bool(bh):
            err.append(f"material {n!r}: kind nonlinear_BH and a tabulated B-H property table must come together")
        out.update(mu_x=mu, mu_y=mu, sigma_MS_per_m=sigma * 1e-6)
        if bh:
            out["bh"] = bh
    elif phys == "electrostatics":
        used |= {"eps_r"}
        out.update(eps_x=m["eps_r"], eps_y=m["eps_r"])
    elif phys == "current":
        used |= {"conductivity", "resistivity", "eps_r"}
        if not sigma > 0:
            err.append(f"material {n!r}: current flow needs a positive conductivity")
        out.update(sigma_x=sigma, sigma_y=sigma, eps_x=m["eps_r"], eps_y=m["eps_r"])
    else:
        used |= {"k_thermal"}
        if not m["k_thermal"] > 0:
            err.append(f"material {n!r}: heat transfer needs a positive k_thermal")
        out.update(k_x=m["k_thermal"], k_y=m["k_thermal"])
    left = _unused(m, default, used)
    # These change the solution of the field in hand; the rest belongs to other physics.
    needed = {"magnetics": {"linearized_resistivity", "loss_factor", "sigma_alpha"},
              "current": {"linearized_resistivity", "sigma_alpha", "property_tables", "loss_factor"},
              "electrostatics": {"loss_factor", "property_tables"}, "heat": {"property_tables"}}[phys]
    err += [f"material {n!r}: {k} is not supported" for k in left if k in needed or k not in _OTHER_PHYSICS]
    other = [k for k in left if k not in needed and k in _OTHER_PHYSICS]
    if other:
        warn.append(f"material {n!r}: {other} not used by this {phys} problem")
    return out


_OTHER_PHYSICS = {"mu_r", "conductivity", "resistivity", "br", "magnetization_dir", "bh_curve", "recoil_relative_permeability",
                  "eps_r", "k_thermal", "density", "cp", "youngs_E", "poisson_nu", "cte_alpha", "dynamic_viscosity",
                  "sound_speed", "damping", "mass_proportional_damping", "stiffness_proportional_damping"}


def _bh(m: dict, err: list) -> list:
    b, h = "magnetic_flux_density", "magnetic_field_strength"
    found = []
    for t in m["property_tables"]:
        pair = (t["independent_quantity"], t["dependent_quantity"])
        if pair == (b, h):
            found.append([[x, y] for x, y in t["samples"]])
        elif pair == (h, b):
            found.append([[y, x] for x, y in t["samples"]])
        else:
            err.append(f"material {m['name']!r}: property table {pair} is not supported")
    if len(found) > 1:
        err.append(f"material {m['name']!r} has more than one B-H table")
    if m["bh_curve"] and not found:
        err.append(f"material {m['name']!r}: bh_curve {m['bh_curve']!r} is only a name; give the points in property_tables")
    return found[0] if found else []


def _box(shapes: list[dict]) -> tuple[float, float, float, float] | None:
    """Bounding box of the drawing, slightly enlarged so that a point on its edge counts as inside."""
    from .cases import _arc_centre, _segments

    pts: list = []
    try:
        for s in shapes:
            for p, q, kind, ang in _segments(s):
                pts += [p, q]
                if kind == "arc":
                    cx, cy = _arc_centre(p, q, ang)
                    r, a0 = math.hypot(p[0] - cx, p[1] - cy), math.degrees(math.atan2(p[1] - cy, p[0] - cx))
                    pts += [(cx + r * x, cy + r * y) for k, (x, y) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1)))
                            if (90 * k - a0) % 360 <= ang]
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        return None           # check_case reports the bad shape
    if not pts:
        return None
    x0, y0, x1, y1 = min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)
    e = 1e-9 * max(x1 - x0, y1 - y0)
    return x0 - e, y0 - e, x1 + e, y1 + e


def _output(o: dict, phys: str, axi: bool, scale: float, box: Any, domains: dict, targets: dict, circuits: dict,
            conductors: list, mats: dict, harmonic: bool, raw: list, named: list, default: dict) -> list[str]:
    kind, target = o["kind"], o["target"]
    e: list[str] = []
    n: dict[str, Any] = {"name": o["name"], "kind": kind, "first": len(raw)}
    if kind in _POINT_OUTPUTS[phys]:
        e += [f"{k} is not used by {kind}" for k in _unused(o, default, {"name", "kind", "point", "points"})]
        if o["point"] and o["points"]:
            e.append("give point or points, not both")
        pts = o["points"] or ([o["point"]] if o["point"] else [])
        if not pts:
            e.append("needs a point")
        for p in pts:
            if len(p) != 3 or p[2]:
                e.append(f"point {p} must be [x, y, 0] or [r, z, 0] in metres")
                continue
            x, y = p[0] / scale, p[1] / scale
            if box and not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                e.append(f"point {p} (metres) is outside the drawn model")
            raw.append({"kind": "point", "at": [x, y]})
        n.update(unit=_POINT_OUTPUTS[phys][kind], many=bool(o["points"]))
    elif kind in _DOMAIN_OUTPUTS[phys]:
        e += [f"{k} is not used by {kind}" for k in _unused(o, default, {"name", "kind", "target", "torque_method"})]
        if o["torque_method"] not in (None, "weighted_stress_tensor"):
            e.append("torque_method must be weighted_stress_tensor in FEMM")
        if harmonic != (kind == "heat_rate"):
            e.append(f"{kind} is supported in {'frequency' if kind == 'heat_rate' else 'stationary'} studies only")
        if kind == "torque" and axi:
            e.append("torque needs a planar model")
        if target is None and kind == "energy":
            at = [r["at"] for regs in domains.values() for r in regs]
        elif target in targets:
            at = [r["at"] for r in targets[target]]
        else:
            return e + [f"target {target!r} is not a domain or region group"]
        for t in {"energy": [_ENERGY[phys]], "heat_rate": [_LOSS], "torque": [_TORQUE], "force_maxwell": [_FY] if axi else [_FX, _FY]}[kind]:
            raw.append({"kind": "block_integral", "regions": at, "type": t})
        n["unit"] = {"energy": "J", "heat_rate": "W", "torque": "N*m", "force_maxwell": "N"}[kind]
        n["axi"] = axi
        if kind == "energy" and any(mats.get(d, {}).get("H_c") for d in domains):
            e.append("energy is not supported with permanent magnets: the reference state is a matter of definition")
    elif kind in _LUMPED[phys]:
        e += [f"{k} is not used by {kind}" for k in _unused(o, default, {"name", "kind", "target"})]
        n["unit"] = _LUMPED[phys][kind]
        if phys == "magnetics":
            if target not in circuits:
                return e + [f"target {target!r} is not a coil"]
            raw.append({"kind": "circuit", "name": target})
            if kind == "resistance" and not circuits[target]["current"]:
                e.append("resistance needs a nonzero current in the target coil")
            if kind == "inductance":
                others = [c for c in circuits.values() if c["name"] != target and c["current"]]
                if others or not circuits[target]["current"] or any(m.get("H_c") or m.get("J") for m in mats.values()):
                    e.append("inductance needs the target coil as the only excitation")
                if any(m.get("bh") for m in mats.values()):
                    e.append("inductance is not supported with nonlinear materials; ask for flux")
        else:
            c = next((c for c in conductors if c["name"] == target), None)
            if c is None:
                return e + [f"target {target!r} is not a boundary with a fixed potential, temperature or current"]
            raw.append({"kind": "conductor", "name": target})
            if kind != "heat_rate" and (not c["value"] or any(x["value"] for x in conductors if x is not c)
                                        or not any(x["fixed"] and x is not c for x in conductors)):
                e.append(f"{kind} needs a nonzero target and every other electrode at 0 V")
    else:
        return e + [f"kind {kind!r} is not supported for {phys}"]
    n["count"] = len(raw) - n["first"]
    named.append(n)
    return e


def results(named: list[dict], outs: list[dict], phys: str) -> list[dict]:
    """Named results in SI units from the raw outputs. Runs inside the worker, on Python numbers."""
    def num(v):
        return complex(v["re"], v["im"]) if isinstance(v, dict) else v

    def enc(v):
        if isinstance(v, list):
            return [enc(x) for x in v]
        return {"re": v.real, "im": v.imag} if isinstance(v, complex) else v

    done = []
    for n in named:
        part, kind = outs[n["first"]:n["first"] + n["count"]], n["kind"]
        if kind in _POINT_OUTPUTS[phys]:
            vals = []
            for p in part:
                v = [num(x) for x in p["values"]]
                if not v or v[0] is None:
                    raise RuntimeError(f"output {n['name']!r}: no field at {p['at']} (model units); the point is outside the mesh")
                vals.append([v[1], v[2], 0.0] if kind == "B_at_point" else v[0])
            value: Any = vals if n["many"] else vals[0]
        elif kind == "force_maxwell":
            v = [num(p["value"]) for p in part]
            value = [0.0, v[0], 0.0] if n["axi"] else [v[0], v[1], 0.0]
        elif kind in ("energy", "torque") or (kind == "heat_rate" and phys == "magnetics"):
            v = part[0]["value"]
            value = num(v[0] if isinstance(v, list) else v)  # eo_blockintegral returns two numbers
        elif phys == "magnetics":
            i, volt, flux = (num(x) for x in part[0]["current_voltage_flux"])
            value = {"flux": lambda: flux, "inductance": lambda: flux / i, "resistance": lambda: (volt / i).real}[kind]()
        else:
            v, total = (num(x) for x in part[0]["value_and_total"])
            value = {"capacitance": lambda: total / v, "resistance": lambda: v / total, "heat_rate": lambda: total}[kind]()
        done.append({"name": n["name"], "kind": kind, "value": enc(value), "unit": n["unit"]})
    return done
