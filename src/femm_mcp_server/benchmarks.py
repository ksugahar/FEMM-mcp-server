"""Closed-form benchmarks. Each one is a neutral case, a reference and a tolerance fixed here."""
from __future__ import annotations

import cmath
import math
import tempfile

from . import cases, femm5

MU0 = 4e-7 * math.pi
EPS0 = 8.8541878188e-12


def _jn(n: int, z: complex, terms: int = 80) -> complex:
    """Bessel J_n(z) for complex z by its power series (|z| up to about 30)."""
    total, term = 0j, (z / 2) ** n / math.factorial(n)
    for k in range(terms):
        total += term
        term *= -(z / 2) ** 2 / ((k + 1) * (k + 1 + n))
    return total


def _circle(r, boundary=None, conductor=None, maxseg=1):
    g = {"shape": "circle", "center": [0, 0], "radius": r, "maxseg": maxseg}
    if boundary:
        g["boundary"] = boundary
    if conductor:
        g["conductor"] = conductor
    return g


def _wire_field():
    I, r = 100.0, 50.0
    case = {"name": "bm_wire_field", "physics": "magnetics", "units": "millimeters", "type": "planar", "depth": 1000,
            "materials": [{"name": "Air"}, {"name": "Cu"}], "circuits": [{"name": "I", "current": I}],
            "boundaries": [{"name": "A0", "kind": "dirichlet", "value": 0}],
            "geometry": [_circle(5), _circle(300, "A0")],
            "regions": [{"at": [0, 0], "material": "Cu", "circuit": "I"}, {"at": [0, 150], "material": "Air"}],
            "outputs": [{"kind": "point", "at": [r, 0]}]}

    def judge(res):
        b = _re(res["outputs"][0]["values"][2])          # signed: a current along +z gives By > 0 at x > 0
        ref = MU0 * I / (2 * math.pi * r * 1e-3)
        return {"B_femm_T": b, "B_ref_T": ref, "rel_err": b / ref - 1}, 0.02
    return case, judge, "Straight wire: B = mu0 I / (2 pi r) at r = 50 mm"


def _coax(physics):
    a, b = 1.0, 3.0
    mat = {"electrostatics": {"name": "M", "eps_x": 1, "eps_y": 1},
           "heat": {"name": "M", "k_x": 1, "k_y": 1}}[physics]
    case = {"name": f"bm_coax_{physics}", "physics": physics, "units": "millimeters", "type": "planar", "depth": 1000,
            "materials": [mat], "conductors": [{"name": "in", "value": 1}, {"name": "out", "value": 0}],
            "geometry": [_circle(a, conductor="in"), _circle(b, conductor="out")],
            "regions": [{"at": [0, 2], "material": "M", "mesh_size": 0.05}, {"at": [0, 0], "material": "<No Mesh>"}],
            "outputs": [{"kind": "conductor", "name": "in"}]}
    k = EPS0 if physics == "electrostatics" else 1.0

    def judge(res):
        q = _re(res["outputs"][0]["value_and_total"][1])
        ref = 2 * math.pi * k / math.log(b / a)
        return {"total_femm": q, "total_ref": ref, "rel_err": q / ref - 1}, 0.005
    what = "charge per metre, C = 2 pi eps0 / ln(b/a)" if physics == "electrostatics" else "heat flow per metre, 2 pi k / ln(b/a)"
    return case, judge, f"Coaxial cylinders a = 1 mm, b = 3 mm, 1 V (or K) across: {what}"


def _skin_effect():
    f, R, sig = 1000.0, 5e-3, 58e6
    delta_mm = math.sqrt(2 / (2 * math.pi * f * MU0 * sig)) * 1e3
    case = {"name": "bm_skin_effect", "physics": "magnetics", "units": "millimeters", "type": "planar", "depth": 1000,
            "frequency": f, "materials": [{"name": "Air"}, {"name": "Cu", "sigma_MS_per_m": 58}],
            "circuits": [{"name": "I", "current": 1}], "boundaries": [{"name": "A0", "kind": "dirichlet", "value": 0}],
            "geometry": [_circle(5), _circle(50, "A0")],
            "regions": [{"at": [0, 0], "material": "Cu", "circuit": "I", "mesh_size": round(delta_mm / 4, 3)},
                        {"at": [0, 20], "material": "Air", "mesh_size": 2}],
            "outputs": [{"kind": "circuit", "name": "I"}]}

    def judge(res):
        i, v, _ = res["outputs"][0]["current_voltage_flux"]
        rf = (_cx(v) / _cx(i)).real
        k = cmath.sqrt(-1j * 2 * math.pi * f * MU0 * sig)
        ref = (k / (2 * math.pi * R * sig) * _jn(0, k * R) / _jn(1, k * R)).real
        return {"R_femm_ohm_per_m": rf, "R_bessel_ohm_per_m": ref, "rel_err": rf / ref - 1}, 0.01
    return case, judge, "Round copper wire r = 5 mm at 1 kHz: AC resistance against the Bessel solution"


def _lamination():
    mur, sig, d, fill, f, H = 1000.0, 2e6, 0.5e-3, 0.9, 1000.0, 100.0
    rm = 100.5
    I = H * 2 * math.pi * rm * 1e-3
    case = {"name": "bm_lamination", "physics": "magnetics", "units": "millimeters", "type": "planar", "depth": 1000,
            "frequency": f, "precision": 1e-8,
            "materials": [{"name": "Air"}, {"name": "Wire"},
                          {"name": "Core", "mu_x": mur, "mu_y": mur, "sigma_MS_per_m": sig / 1e6, "lam_d": d * 1e3, "lam_fill": fill}],
            "circuits": [{"name": "I", "current": I}], "boundaries": [{"name": "A0", "kind": "dirichlet", "value": 0}],
            "geometry": [_circle(5), _circle(100), _circle(101), _circle(150, "A0")],
            "regions": [{"at": [0, 0], "material": "Wire", "circuit": "I"}, {"at": [50, 0], "material": "Air", "mesh_size": 3},
                        {"at": [rm, 0], "material": "Core", "mesh_size": 0.1}, {"at": [125, 0], "material": "Air", "mesh_size": 3}],
            "outputs": [{"kind": "point", "at": [rm, 0]}]}

    def judge(res):
        b = _cx(res["outputs"][0]["values"][2])
        k = cmath.sqrt(1j * 2 * math.pi * f * mur * MU0 * sig)
        x = k * d / 2
        ref = (fill * mur * MU0 * cmath.tanh(x) / x + (1 - fill) * MU0) * H
        return {"B_femm": [b.real, b.imag], "B_ref": [ref.real, ref.imag], "rel_err": abs(b) / abs(ref) - 1,
                "phase_err_deg": math.degrees(cmath.phase(b / ref))}, 0.01
    return case, judge, ("Laminated ring core (mu_r 1000, 2 MS/m, 0.5 mm, fill 0.9) at 1 kHz: "
                         "B against mu_eff H with mu_eff = fill mu tanh(kd/2)/(kd/2) + (1 - fill) mu0; also phase within 1 deg")


BENCHMARKS = {
    "wire_field": _wire_field,
    "coax_capacitance": lambda: _coax("electrostatics"),
    "coax_heat_flow": lambda: _coax("heat"),
    "skin_effect": _skin_effect,
    "lamination": _lamination,
}


def _re(v):
    return _cx(v).real


def _cx(v):
    if isinstance(v, dict):
        return complex(v["re"], v["im"])
    return complex(v)


def listing() -> list[dict]:
    out = []
    for name, make in BENCHMARKS.items():
        _, _, what = make()
        out.append({"gate": name, "checks": what})
    return out


def run(name: str, femm_home: str = "", timeout: float = 600) -> dict:
    if name not in BENCHMARKS:
        return femm5.fail("unknown_gate", f"unknown gate {name!r}", gates=list(BENCHMARKS))
    case, judge, what = BENCHMARKS[name]()
    chk = cases.check_case(case)
    if not chk["ok"]:
        return femm5.fail("benchmark_case_invalid", "; ".join(chk["errors"]))
    with tempfile.TemporaryDirectory(prefix="femm_mcp_bm_") as tmp:
        res = femm5.run_worker(femm5.worker_prelude(femm_home) + cases.write_script(case, tmp), timeout=timeout)
    if not res.get("ok"):
        return {"gate": name, "checks": what, **res}
    metrics, tol = judge(res)
    passed = abs(metrics["rel_err"]) <= tol and abs(metrics.get("phase_err_deg", 0.0)) <= 1.0
    return {"ok": True, "gate": name, "checks": what, "passed": passed, "tolerance": tol,
            "femm_version": res.get("femm_version"), "nodes": res.get("nodes"), **metrics}
