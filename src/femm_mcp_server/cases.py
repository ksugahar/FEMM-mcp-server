"""Neutral 2-D case description: schema, checker and pyfemm-qt script writer."""
from __future__ import annotations

import json
import math
from typing import Any

from . import femm5

PHYSICS = {
    "magnetics": {"doc": 0, "pre": "mi", "post": "mo", "ext": ".fem", "sol": ".ans"},
    "electrostatics": {"doc": 1, "pre": "ei", "post": "eo", "ext": ".fee", "sol": ".res"},
    "heat": {"doc": 2, "pre": "hi", "post": "ho", "ext": ".feh", "sol": ".anh"},
    "current": {"doc": 3, "pre": "ci", "post": "co", "ext": ".fec", "sol": ".anc"},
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

# Fields each boundary kind uses; a nonzero value in any other field is an error.
_BOUNDARY_FIELDS = {"mixed": {"c0", "c1"}, "periodic": set(), "antiperiodic": set(), "surface_charge": {"value"},
                    "surface_current": {"value"}, "heat_flux": {"value"}, "convection": {"h", "t_inf"},
                    "radiation": {"beta", "t_inf"}}
# Block integral types: how many there are, and the one that gives the cross-section area.
_INTEGRALS = {"magnetics": (31, 5), "electrostatics": (7, 1), "heat": (5, 1), "current": (12, 4)}
GAP_INTEGRALS = 7

CASE_SCHEMA = {
    "name": "file stem, letters/digits/_/- only",
    "physics": list(PHYSICS),
    "units": list(UNITS),
    "type": ["planar", "axi"],
    "depth": "planar depth in the model units (default 1)",
    "frequency": "Hz, magnetics and current flow only (default 0)",
    "precision": "solver precision (default 1e-8; FEMM clamps larger values to 1e-8)",
    "min_angle": "mesh minimum angle in degrees (default 30)",
    "smart_mesh": "FEMM's automatic refinement near corners (default true)",
    "materials": "[{name, <fields of MATERIAL_FIELDS[physics]>, bh: [[B,H],...] (magnetics, optional)}]",
    "circuits": "magnetics: [{name, current, series (default true)}]; FEMM ignores turns in a parallel circuit, so turns must be 1",
    "conductors": "electrostatics/heat/current: [{name, value, fixed (default true)}]; value is the potential (V) or temperature (K); "
                  "with fixed false it is the total charge (C), heat flow (W) or current (A)",
    "boundaries": ("[{name, kind, value, c0, c1, h, t_inf, beta, a1, a2}] kinds per physics: BOUNDARY_KINDS; "
                   "a1, a2: magnetics dirichlet A = value + a1 x + a2 y, x and y in model units; convection uses h and t_inf, "
                   "radiation beta and t_inf, mixed c0 and c1"),
    "geometry": ("[{shape: polygon|circle|rect|arc, points | center+radius | corners | start+end+angle, "
                 "boundary (name), conductor (name, non-magnetic only), maxseg (deg, arcs)}]"),
    "regions": "[{at: [x,y], material ('<No Mesh>' allowed), mesh_size (0 = automatic), circuit, turns, magdir, group}]",
    "outputs": ("[{kind: point, at} | {kind: block_integral, regions: [[x,y],...], type: int} | "
                "{kind: circuit, name} | {kind: conductor, name}]; one point per region in a block_integral. A case has no air-gap "
                "elements; femm_read_results also takes {kind: gap_integral, name, type} for a .fem that has them"),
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
        if r <= 0:
            raise ValueError("the radius must be positive")
        return [((cx + r, cy), (cx - r, cy), "arc", 180.0), ((cx - r, cy), (cx + r, cy), "arc", 180.0)]
    if s == "arc":
        p, q, angle = tuple(shape["start"]), tuple(shape["end"]), float(shape["angle"])
        if p == q:
            raise ValueError("an arc needs two different end points; use circle for a full circle")
        if not 0 < angle <= 180:
            raise ValueError("arc angle must be in (0, 180]; split larger arcs")
        return [(p, q, "arc", angle)]
    raise ValueError(f"unknown shape {s!r}")


def _arc_centre(p, q, angle):
    """Centre of the arc from p to q turning counter-clockwise by angle degrees."""
    (x1, y1), (x2, y2) = p, q
    k = 0.0 if angle == 180 else 0.5 / math.tan(math.radians(angle) / 2)      # distance from the chord / chord length
    return (x1 + x2) / 2 - k * (y2 - y1), (y1 + y2) / 2 + k * (x2 - x1)


def _arc_mid(p, q, angle):
    """Middle point of the arc from p to q turning counter-clockwise by angle degrees."""
    (x1, y1), (x2, y2) = p, q
    k = 0.5 * math.tan(math.radians(angle) / 4)
    return (x1 + x2) / 2 + k * (y2 - y1), (y1 + y2) / 2 - k * (x2 - x1)


def _circle(edge):
    """(centre x, centre y, radius, start angle in degrees) of an arc edge."""
    p, q, _, ang = edge
    cx, cy = _arc_centre(p, q, ang)
    return cx, cy, math.hypot(p[0] - cx, p[1] - cy), math.degrees(math.atan2(p[1] - cy, p[0] - cx))


def _extent(edge) -> tuple[float, float, float, float]:
    """Bounding box of one edge."""
    p, q, kind, ang = edge
    pts = [p, q]
    if kind == "arc":
        cx, cy, r, a0 = _circle(edge)
        pts += [(cx + r * x, cy + r * y) for k, (x, y) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1)))
                if (90 * k - a0) % 360 <= ang]
    return min(x for x, _ in pts), min(y for _, y in pts), max(x for x, _ in pts), max(y for _, y in pts)


def bounds_of(edges) -> tuple[float, float, float, float]:
    """Bounding box of edges, arcs included."""
    boxes = [_extent(e) for e in edges]
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def _position(edge, x, tol) -> float | None:
    """Where point x lies on the edge (0 to 1), or None if it is off the edge or at one of its ends."""
    p, q, kind, ang = edge
    if min(math.dist(x, p), math.dist(x, q)) <= tol:
        return None
    if kind == "arc":
        cx, cy, r, a0 = _circle(edge)
        t = (math.degrees(math.atan2(x[1] - cy, x[0] - cx)) - a0) % 360 / ang
        off = abs(math.hypot(x[0] - cx, x[1] - cy) - r)
    else:
        dx, dy = q[0] - p[0], q[1] - p[1]
        t = ((x[0] - p[0]) * dx + (x[1] - p[1]) * dy) / (dx * dx + dy * dy)
        off = abs((x[0] - p[0]) * dy - (x[1] - p[1]) * dx) / math.hypot(dx, dy)
    return t if 0 < t < 1 and off <= tol else None


def _crossings(e, f, tol) -> list[tuple[float, float]]:
    """Points where the full lines or circles of two edges meet."""
    if e[2] == "arc" and f[2] == "arc":
        ax, ay, ra, _ = _circle(e)
        bx, by, rb, _ = _circle(f)
        d = math.hypot(bx - ax, by - ay)
        if d <= tol or d > ra + rb + tol or d < abs(ra - rb) - tol:
            return []
        s = (d * d + ra * ra - rb * rb) / (2 * d)
        ux, uy, r2 = (bx - ax) / d, (by - ay) / d, ra * ra
    elif e[2] == "arc" or f[2] == "arc":
        arc, line = (e, f) if e[2] == "arc" else (f, e)
        ax, ay, r, _ = _circle(arc)
        (x1, y1), (x2, y2) = line[:2]
        length = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (y2 - y1) / length, (x1 - x2) / length             # normal of the line
        s, r2 = (x1 - ax) * ux + (y1 - ay) * uy, r * r
        if abs(s) > r + tol:
            return []
    else:
        (x1, y1), (x2, y2), (x3, y3), (x4, y4) = *e[:2], *f[:2]
        ex, ey, fx, fy = x2 - x1, y2 - y1, x4 - x3, y4 - y3
        cross = ex * fy - ey * fx
        if abs(cross) <= 1e-12 * math.hypot(ex, ey) * math.hypot(fx, fy):
            return []
        t = ((x3 - x1) * fy - (y3 - y1) * fx) / cross
        return [(x1 + t * ex, y1 + t * ey)]
    h = math.sqrt(max(r2 - s * s, 0.0))                             # tangent curves count as meeting
    return [(ax + s * ux - h * uy, ay + s * uy + h * ux), (ax + s * ux + h * uy, ay + s * uy - h * ux)]


def _near(points, d):
    """Index pairs (i < j) of points at most d apart."""
    cells: dict[tuple[int, int], list[int]] = {}
    for j, (x, y) in enumerate(points):
        cx, cy = math.floor(x / d), math.floor(y / d)
        for i in [i for a in (-1, 0, 1) for b in (-1, 0, 1) for i in cells.get((cx + a, cy + b), ())]:
            if math.dist(points[i], points[j]) <= d:
                yield i, j
        cells.setdefault((cx, cy), []).append(j)


def _merge_tolerance(edges) -> float:
    """FEMM merges points closer than 1e-6 x the diagonal of the box around all points."""
    xs, ys = [v[0] for e in edges for v in e[:2]], [v[1] for e in edges for v in e[:2]]
    return 1e-6 * math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def labelled_pieces(geometry: list[dict]) -> list[dict]:
    """The edges with a boundary or conductor, cut where FEMM cuts them: at points on them and at crossings.

    FEMM splits an edge into independent segments there, and each one needs its own assignment.
    A cut too many is harmless: the same segment is then assigned twice.
    """
    edges, owner = [], []
    for g in geometry:
        for e in _segments(g):
            if e[0] != e[1]:
                edges.append(e)
                owner.append(g)
    if not any(g.get("boundary") or g.get("conductor") for g in owner):
        return []
    merge = _merge_tolerance(edges)
    nodes = list({v for e in edges for v in e[:2]})
    boxes = [_extent(e) for e in edges]
    out = []
    for i, (e, g) in enumerate(zip(edges, owner)):
        if not (g.get("boundary") or g.get("conductor")):
            continue
        p, q, kind, ang = e
        tol = max(merge, 1e-5 * math.dist(p, q))
        x0, y0, x1, y1 = boxes[i][0] - tol, boxes[i][1] - tol, boxes[i][2] + tol, boxes[i][3] + tol
        cuts = [v for v in nodes if x0 <= v[0] <= x1 and y0 <= v[1] <= y1]
        for j, f in enumerate(edges):
            b = boxes[j]
            if j != i and b[0] <= x1 and b[2] >= x0 and b[1] <= y1 and b[3] >= y0:
                cuts += [v for v in _crossings(e, f, tol)
                         if _position(f, v, tol) is not None or min(math.dist(v, f[0]), math.dist(v, f[1])) <= tol]
        ts = sorted({t for v in cuts if (t := _position(e, v, tol)) is not None})
        apart = tol / (math.dist(p, q) if kind == "line" else _circle(e)[2] * math.radians(ang))
        ts = [t for k, t in enumerate(ts) if k == 0 or t - ts[k - 1] > apart]
        for a, b in zip([0.0, *ts], [*ts, 1.0]):
            if not ts:
                mid = _arc_mid(p, q, ang) if kind == "arc" else ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
            elif kind == "line":
                mid = (p[0] + (a + b) / 2 * (q[0] - p[0]), p[1] + (a + b) / 2 * (q[1] - p[1]))
            else:
                cx, cy, r, a0 = _circle(e)
                th = math.radians(a0 + (a + b) / 2 * ang)
                mid = (cx + r * math.cos(th), cy + r * math.sin(th))
            out.append({"kind": kind, "mid": mid, "boundary": g.get("boundary") or "<None>",
                        "conductor": g.get("conductor") or "<None>", "maxseg": float(g.get("maxseg", 1))})
    return out


def _is_number(v: Any, complex_ok: bool = False) -> bool:
    if isinstance(v, complex) and complex_ok:
        return math.isfinite(v.real) and math.isfinite(v.imag)
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_point(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_number(x) for x in v)


def _name_error(v: Any) -> str | None:
    if not isinstance(v, str) or not v.strip():
        return f"name must be a non-empty text, not {v!r}"
    if '"' in v or any(ord(c) < 32 for c in v):
        return f"{v!r}: FEMM cannot take a double quote, line break or tab in a name"
    if v in ("<None>", "<No Mesh>"):
        return f"{v!r} is reserved by FEMM"
    return None


_LISTS = {"materials": {"name", "bh"}, "circuits": {"name", "current", "series"}, "conductors": {"name", "value", "fixed"},
          "boundaries": {"name", "kind", "value", "c0", "c1", "h", "t_inf", "beta", "a1", "a2"},
          "geometry": {"shape", "points", "closed", "center", "radius", "corners", "start", "end", "angle", "boundary",
                       "conductor", "maxseg"},
          "regions": {"at", "material", "mesh_size", "circuit", "turns", "magdir", "group"}, "outputs": None}


def _structure_errors(case: Any) -> list[str]:
    """What must hold before the other checks can read the case."""
    if not isinstance(case, dict):
        return [f"a case must be an object with the fields of case_schema, not {type(case).__name__}"]
    err = [f"unknown field {k!r}" for k in case if k not in CASE_SCHEMA and k != "modelir_outputs"]
    if case.get("physics") not in PHYSICS:
        return err + [f"physics must be one of {list(PHYSICS)}"]
    for k, least in (("depth", 0), ("precision", 0), ("min_angle", 0), ("frequency", None)):
        v = case.get(k)
        if v is not None and not (_is_number(v) and (v > 0 if least == 0 else v >= 0)):
            err.append(f"{k} must be a {'positive' if least == 0 else 'non-negative'} number, not {v!r}")
    if not isinstance(case.get("smart_mesh", True), bool):
        err.append("smart_mesh must be true or false")
    for key, fields in _LISTS.items():
        items = case.get(key, [])
        if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
            err.append(f"{key} must be a list of objects")
            continue
        for i, x in enumerate(items):
            where = f"{key}[{i}]"
            if fields is not None and key != "materials":
                err += [f"{where}: unknown field {k!r}" for k in x if k not in fields]
            if "name" in (fields or ()):
                bad = _name_error(x.get("name"))
                if bad:
                    err.append(f"{where}: {bad}")
                elif any(y.get("name") == x["name"] for y in items[:i]):
                    err.append(f"{key} has two entries named {x['name']!r}; FEMM would use only one of them")
            numbers = {"materials": set(x) - {"name", "bh"}, "circuits": {"current"}, "conductors": {"value"},
                       "boundaries": set(x) - {"name", "kind"}, "geometry": {"radius", "angle", "maxseg"},
                       "regions": {"mesh_size", "group"}}.get(key, set())
            err += [f"{where}: {k} must be a number, not {x[k]!r}" for k in sorted(numbers)
                    if k in x and not _is_number(x[k], complex_ok=key in ("materials", "circuits", "conductors", "boundaries"))]
            err += [f"{where}: {k} must be true or false" for k in ("series", "fixed", "closed") if not isinstance(x.get(k, True), bool)]
            err += [f"{where}: {k} must be a name, not {x[k]!r}" for k in ("kind", "boundary", "conductor", "material", "circuit")
                    if key != "outputs" and x.get(k) is not None and not isinstance(x[k], str)]
            if key == "materials":
                bh = x.get("bh") or []
                if not isinstance(bh, (list, tuple)) or not all(_is_point(v) for v in bh):
                    err.append(f"{where}: bh must be a list of [B, H] pairs")
            elif key == "geometry":
                err += [f"{where}: {k} must be [x, y]" for k in ("center", "start", "end") if k in x and not _is_point(x[k])]
                for k in ("points", "corners"):
                    v = x.get(k, [])
                    if not isinstance(v, (list, tuple)) or not all(_is_point(p) for p in v):
                        err.append(f"{where}: {k} must be a list of [x, y]")
                if _is_number(x.get("maxseg", 1)) and not x.get("maxseg", 1) > 0:
                    err.append(f"{where}: maxseg must be positive")
                if x.get("shape") == "polygon" and len(x.get("points") or ()) < 2:
                    err.append(f"{where}: a polygon needs at least two points")
            elif key == "regions":
                if not _is_point(x.get("at")):
                    err.append(f"{where}: at must be [x, y]")
                size = x.get("mesh_size", 0)
                if _is_number(size) and size < 0:
                    err.append(f"{where}: mesh_size must not be negative")
                if _is_number(x.get("group", 0)) and int(x.get("group", 0)) != x.get("group", 0):
                    err.append(f"{where}: group must be an integer")
                m = x.get("magdir", 0)
                if not _is_number(m) and (not isinstance(m, str) or _name_error(m)):
                    err.append(f"{where}: magdir must be degrees or an expression in x, y, r, z, theta, R")
    return err


def output_errors(outputs: Any, phys: str, circuits, conductors, gaps) -> list[str]:
    """Reasons why outputs cannot be read as asked. gaps is None for a case, which has no air-gap elements."""
    if not isinstance(outputs, list) or not outputs and gaps is not None:
        return ["outputs must be a list with at least one entry" if gaps is not None else "outputs must be a list of objects"]
    err = []
    for i, o in enumerate(outputs):
        where = f"outputs[{i}]"
        kind = o.get("kind") if isinstance(o, dict) else None
        known = {"point": {"at"}, "block_integral": {"regions", "type"}, "circuit": {"name"}, "conductor": {"name"},
                 "gap_integral": {"name", "type"}}
        if not isinstance(kind, str) or kind not in known:
            err.append(f"{where}: unknown kind {kind!r}; use one of {sorted(known)}")
            continue
        err += [f"{where}: unknown field {k!r}" for k in o if k not in known[kind] | {"kind"}]
        if "name" in known[kind] and not isinstance(o.get("name"), str):
            err.append(f"{where}: name must be a text")
            continue
        t = o.get("type")
        if kind == "point" and not _is_point(o.get("at")):
            err.append(f"{where}: at must be [x, y]")
        elif kind == "block_integral":
            pts, count = o.get("regions"), _INTEGRALS[phys][0]
            if not isinstance(pts, (list, tuple)) or not pts or not all(_is_point(p) for p in pts):
                err.append(f"{where}: regions must be a non-empty list of [x, y], one point per region")
            if not isinstance(t, int) or isinstance(t, bool) or not 0 <= t < count:
                err.append(f"{where}: type must be an integer from 0 to {count - 1} for {phys}")
        elif kind == "gap_integral":
            if phys != "magnetics":
                err.append(f"{where}: gap integrals are magnetics only")
            elif gaps is None:
                err.append(f"{where}: a case has no air-gap elements; use block_integral type 22 for torque, or femm_read_results "
                           "on a .fem that has them")
            elif o.get("name") not in gaps:
                err.append(f"{where}: the model has no air-gap boundary {o.get('name')!r} (it has {sorted(gaps)})")
            if not isinstance(t, int) or isinstance(t, bool) or not 0 <= t < GAP_INTEGRALS:
                err.append(f"{where}: type must be an integer from 0 to {GAP_INTEGRALS - 1}")
        elif kind == "circuit" and (phys != "magnetics" or o.get("name") not in circuits):
            err.append(f"{where}: circuit {o.get('name')!r} is not defined")
        elif kind == "conductor" and (phys == "magnetics" or o.get("name") not in conductors):
            err.append(f"{where}: conductor {o.get('name')!r} is not defined")
    return err


TURNS_FIX = "use turns 1 and put turns x current in the circuit (circuit voltage and flux linkage are then per turn)"


def _turns(region: dict) -> float:
    """Number of turns of a region; raises ValueError unless it is a finite nonzero number."""
    t = region.get("turns", 1)
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t == 0:
        raise ValueError(f"turns must be a finite nonzero number, not {t!r}")
    return float(t)


def _drawing_errors(case: dict, edges: list, bounds: dict) -> list[str]:
    errors = []
    tol = _merge_tolerance(edges)
    uniq = sorted({v for e in edges for v in e[:2]})
    if tol > 0:
        for i, j in _near(uniq, 10 * tol):
            errors.append(f"points {uniq[i]} and {uniq[j]} are {math.dist(uniq[i], uniq[j]):.3g} apart; FEMM merges points closer than "
                          f"1e-6 x bounding-box diagonal ({tol:.3g}) without a message, so this feature may vanish")
            break
    if case.get("type", "planar") == "axi" and bounds_of(edges)[0] < -1e-3 * tol:
        errors.append("axisymmetric models must have r >= 0 everywhere, arcs included")
    if errors or tol == 0:
        return errors
    pieces = labelled_pieces(case["geometry"])
    repeated = set()
    for i, j in _near([p["mid"] for p in pieces], 2 * tol):
        a, b = pieces[i], pieces[j]
        if a["kind"] != b["kind"]:
            continue
        repeated.add(j)
        if (a["boundary"], a["conductor"]) != (b["boundary"], b["conductor"]):
            errors.append(f"the edge through {b['mid']} is drawn twice with different conditions: boundary {a['boundary']!r}, conductor "
                          f"{a['conductor']!r} and boundary {b['boundary']!r}, conductor {b['conductor']!r}; FEMM keeps only the last")
    for name, b in bounds.items():
        n = sum(p["boundary"] == name for k, p in enumerate(pieces) if k not in repeated)
        if n and b["kind"] in ("periodic", "antiperiodic") and n != 2:
            errors.append(f"boundary {name!r} is {b['kind']} and must be on exactly 2 segments or arcs (found {n}, counting the pieces "
                          "that points on an edge or crossing edges cut it into); define one boundary per pair")
    return errors


def check_case(case: dict, femm_version: str | None = None) -> dict:
    """Return {ok, errors, warnings}; errors block build/run, warnings do not.

    femm_version is the installed build ("FEMM 5.0.YYYYMMDD"), for checks that depend on it.
    """
    errors = _structure_errors(case)
    warnings: list[str] = []
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}
    phys = case["physics"]
    name = case.get("name", "")
    if not isinstance(name, str) or not name or not all(c.isalnum() or c in "_-" for c in name):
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
    parallel = {c["name"] for c in case.get("circuits", []) if not c.get("series", True)}
    conductors = {c.get("name") for c in case.get("conductors", [])}
    if circuits and phys != "magnetics":
        errors.append("circuits are magnetics only; use conductors")
    if conductors and phys == "magnetics":
        errors.append("conductors are not used in magnetics; use circuits")
    bounds = {b.get("name"): b for b in case.get("boundaries", [])}
    for b in bounds.values():
        if b.get("kind") not in BOUNDARY_KINDS[phys]:
            errors.append(f"boundary {b.get('name')!r}: kind must be one of {list(BOUNDARY_KINDS[phys])}")
            continue
        uses = _BOUNDARY_FIELDS.get(b["kind"], {"value", "a1", "a2"} if phys == "magnetics" else {"value"})
        errors += [f"boundary {b['name']!r}: kind {b['kind']} does not use {k}, so FEMM would ignore it; it uses {sorted(uses) or 'no values'}"
                   for k in sorted(set(b) - uses - {"name", "kind"}) if b[k]]

    # Geometry
    edges: list = []
    for i, g in enumerate(case.get("geometry", [])):
        try:
            edges += _segments(g)
        except (KeyError, ValueError) as exc:
            errors.append(f"geometry[{i}]: " + (f"{exc} is missing" if isinstance(exc, KeyError) else str(exc)))
        b, c = g.get("boundary"), g.get("conductor")
        if b and b not in bounds:
            errors.append(f"geometry[{i}]: boundary {b!r} is not defined")
        if c and c not in conductors:
            errors.append(f"geometry[{i}]: conductor {c!r} is not defined")
    if not edges:
        errors.append("geometry has no edges")
    elif not errors:
        errors += _drawing_errors(case, edges, bounds)
    used_b = {g.get("boundary") for g in case.get("geometry", [])}
    used_c = {g.get("conductor") for g in case.get("geometry", [])}
    if not (any(n in used_b and b.get("kind") in ("dirichlet", "mixed", "antiperiodic", "convection", "radiation")
                for n, b in bounds.items())
            or any(c.get("name") in used_c and c.get("fixed", True) for c in case.get("conductors", []))):
        warnings.append("nothing fixes the level of the potential: FEMM's default on outer edges is Neumann, "
                        "so the solution may be undetermined. Add a dirichlet boundary, a fixed conductor or an open boundary.")

    regions = case.get("regions", [])
    if not regions:
        errors.append("at least one region (block label) is needed")
    for i, r in enumerate(regions):
        mat = r.get("material")
        if mat != "<No Mesh>" and mat not in mats:
            errors.append(f"regions[{i}]: material {mat!r} is not defined")
        if r.get("circuit") and r["circuit"] not in circuits:
            errors.append(f"regions[{i}]: circuit {r['circuit']!r} is not defined")
        if phys != "magnetics" and (r.get("turns", 1) != 1 or r.get("magdir")):
            errors.append(f"regions[{i}]: turns and magdir are magnetics only")
        if phys == "magnetics":
            if r.get("circuit") in parallel and r.get("turns", 1) != 1:
                errors.append(f"regions[{i}]: circuit {r['circuit']!r} is parallel, where FEMM ignores turns; use turns 1 and the total current")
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
    errors += output_errors(case.get("outputs", []), phys, circuits, conductors, None)
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def _fmt(v: Any) -> str:
    return repr(v)


# Functions a worker script needs for output_lines.
HELPERS = ("def _c(v):",
           "    if isinstance(v, complex): return {'re': v.real, 'im': v.imag}",
           "    if isinstance(v, (list, tuple)): return [_c(x) for x in v]",
           "    return v",
           "def _grown(area, before, at):",
           "    area = abs(area[0] if isinstance(area, (list, tuple)) else area)",
           "    if area > before: return area",
           "    raise ValueError(f'block_integral: the point {at} selects no region that the points before it have not selected')")
SCRIPT_MARK = "# Generated by femm-mcp-server from case "


def write_script(case: dict, out_dir: str = "") -> str:
    """pyfemm-qt script text for a checked case. It solves and emits the outputs as JSON.

    Without out_dir the script writes next to itself.
    """
    phys = case["physics"]
    P = PHYSICS[phys]
    pre, post = P["pre"], P["post"]
    units, typ = case.get("units", "millimeters"), case.get("type", "planar")
    prec, depth, angle = float(case.get("precision", 1e-8)), float(case.get("depth", 1)), float(case.get("min_angle", 30))
    freq = float(case.get("frequency", 0) or 0)
    L: list[str] = [f"{SCRIPT_MARK}{case['name']!r} ({phys}).",
                    "import os",
                    f"OUT = {out_dir!r}" if out_dir else "OUT = os.path.dirname(os.path.abspath(__file__))",
                    "os.makedirs(OUT, exist_ok=True)",
                    *HELPERS,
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
    if not case.get("smart_mesh", True):
        L.append(f"{I}femm.{pre}_smartmesh(0)")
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
    for g in case.get("geometry", []):
        for p, q, kind, ang in _segments(g):
            if kind == "line":
                L.append(f"{I}femm.{pre}_drawline({p[0]!r}, {p[1]!r}, {q[0]!r}, {q[1]!r})")
            else:
                L.append(f"{I}femm.{pre}_drawarc({p[0]!r}, {p[1]!r}, {q[0]!r}, {q[1]!r}, {ang!r}, {float(g.get('maxseg', 1))!r})")
    for p in labelled_pieces(case.get("geometry", [])):
        (mx, my), bname = p["mid"], p["boundary"]
        tail = "" if phys == "magnetics" else f", {p['conductor']!r}"
        if p["kind"] == "line":
            L.append(f"{I}femm.{pre}_selectsegment({mx!r}, {my!r}); femm.{pre}_setsegmentprop({bname!r}, 0, 1, 0, 0{tail}); femm.{pre}_clearselected()")
        else:
            L.append(f"{I}femm.{pre}_selectarcsegment({mx!r}, {my!r}); femm.{pre}_setarcsegmentprop({p['maxseg']!r}, {bname!r}, 0, 0{tail}); femm.{pre}_clearselected()")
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
          f"{I}solution = os.path.splitext(model)[0] + {P['sol']!r}",
          f"{I}if os.path.exists(solution): os.remove(solution)      # a failed solve must not leave an old result to read",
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
          "    result.update(error_id=getattr(exc, 'error_id', 'femm_error'), error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc()[-1500:])",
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
            L.append(f"{I}_v = femm.{post}_getpointvalues({x!r}, {y!r})")
            L.append(f"{I}outs.append({{'kind': 'point', 'at': [{x!r}, {y!r}], 'values': _c(list(_v))}} | ({{}} if _v else {{'outside_mesh': True}}))")
        elif k == "block_integral":
            area = f"femm.{post}_blockintegral({_INTEGRALS[phys][1]})"
            for k, (x, y) in enumerate(o["regions"]):
                # Selecting a region again takes it out of the selection, so its area must grow with every point.
                L.append(f"{I}femm.{post}_selectblock({x!r}, {y!r})")
                if len(o["regions"]) > 1:
                    L.append(f"{I}_a = _grown({area}, {'_a' if k else 0}, ({x!r}, {y!r}))")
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
