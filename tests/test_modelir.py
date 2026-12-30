import copy
import math
import os

import pytest

from femm_mcp_server import cases, femm5, modelir, modelir_lift, tools
from femm_mcp_server.guide import MODELIR_EXAMPLE

LIVE = pytest.mark.skipif(not femm5.discover().get("headless_exe") or os.environ.get("FEMM_MCP_LIVE_TESTS") != "1",
                          reason="needs FEMM 5 and FEMM_MCP_LIVE_TESTS=1")
MU0, EPS0 = 4e-7 * math.pi, 8.8541878188e-12


def _wires():
    return copy.deepcopy(MODELIR_EXAMPLE)


def _errors(rec):
    with pytest.raises(modelir.ModelIRError) as e:
        modelir.to_case(rec)
    return " ".join(e.value.errors)


def _coax(formulation, prop, value, kinds, outputs):
    """a = 10 mm, b = 20 mm, 1 m deep; the inner surface carries the excitation."""
    return {"name": "coax", "formulation": formulation, "length_unit": "mm",
            "geometry": {"depth_m": 1.0, "planar_section": {"space": "planar",
                "shapes": [{"shape": "circle", "center": [0, 0], "radius": 10, "boundary": "inner"},
                           {"shape": "circle", "center": [0, 0], "radius": 20, "boundary": "outer"}],
                "regions": [{"domain": "gap", "at": [0, 15], "mesh_size": 0.5}, {"domain": None, "at": [0, 0]}]}},
            "materials": [{"name": "m", "domain": "gap", "kind": "linear", prop: value}],
            "boundary_conditions": [{"boundary": "inner", **kinds[0]}, {"boundary": "outer", **kinds[1]}],
            "outputs": outputs}


def _magnet():
    return {"name": "rotor", "length_unit": "mm",  "formulation": "magnetostatic_A",
            "geometry": {"depth_m": 0.001, "planar_section": {"space": "planar",
                "shapes": [{"shape": "circle", "center": [0, 0], "radius": r} for r in (10, 12)]
                + [{"shape": "circle", "center": [0, 0], "radius": 22, "boundary": "outer"}],
                "regions": [{"domain": "pm", "at": [5, 0]}, {"domain": "gap", "at": [11, 0]}, {"domain": "iron", "at": [17, 0]}]}},
            "materials": [{"name": "pm", "domain": "pm", "kind": "permanent_magnet", "br": 1.0, "magnetization_dir": [0, 1, 0]},
                          {"name": "air", "domain": "gap"},
                          {"name": "iron", "domain": "iron", "kind": "linear", "mu_r": 1000}],
            "boundary_conditions": [{"boundary": "outer", "kind": "magnetic_insulation"}],
            "outputs": [{"name": "B", "kind": "B_at_point", "point": [0, 0.011, 0]}]}


def test_example_converts_and_compiles(tmp_path):
    chk = tools.femm_check_case(_wires())
    assert chk["ok"] and chk["source"] == "ModelIR", chk
    c = chk["case"]
    assert c["depth"] == 1000 and c["units"] == "millimeters" and cases.check_case(c)["ok"]
    assert c["outputs"][2] == {"kind": "point", "at": [0.0, 10.0]}
    b = tools.femm_build_case(_wires(), str(tmp_path))
    assert b["ok"] and "modelir_results" in (tmp_path / "two_wires.py").read_text(encoding="utf-8")


def test_magnet_and_return_coil():
    c = modelir.to_case(_magnet())[0]
    pm = next(m for m in c["materials"] if m["name"] == "pm")
    assert math.isclose(pm["H_c"], 1 / MU0) and c["regions"][0]["magdir"] == 90 and math.isclose(c["depth"], 1)
    w = _wires()
    w["sources"][1].update(name="I1", direction=[0, 0, -1], n_turns=2)
    c = modelir.to_case(w)[0]
    assert len(c["circuits"]) == 1 and [r.get("turns") for r in c["regions"]] == [None, None, 1, -2]


@pytest.mark.parametrize("change, text", [
    (lambda r: r.update(formulation="solid_mechanics"), "not solved by FEMM"),
    (lambda r: r.update(open_boundary={"method": "kelvin", "center": [0, 0, 0], "inner_radius": 0.3}), "open_boundary is not supported"),
    (lambda r: r.update(couplings=[{"kind": "joule_heating", "source": "a", "target": "b"}]), "couplings is not supported"),
    (lambda r: r.update(future_member=1), "future_member"),
    (lambda r: r["geometry"].pop("planar_section"), "cannot import a mesh"),
    (lambda r: r["geometry"].update(kelvin={}), "geometry.kelvin"),
    (lambda r: r["geometry"].pop("depth_m"), "depth_m"),
    (lambda r: r.update(length_unit="ft"), "length_unit"),
    (lambda r: r["materials"].pop(), "has no material"),
    (lambda r: r["materials"][0].update(sigma_alpha=0.004), "sigma_alpha"),
    (lambda r: r["materials"][1].update(kind="nonlinear_BH", bh_curve="steel"), "only a name"),
    (lambda r: r["boundary_conditions"][0].update(kind="infinity"), "infinity"),
    (lambda r: r["boundary_conditions"][0].update(boundary="nowhere"), "not on any shape"),
    (lambda r: r["sources"][0].update(direction=[1, 0, 0]), "direction"),
    (lambda r: r["mesh"].update(element_order=2), "first-order"),
    (lambda r: r["mesh"].update(symmetry_fraction=0.5), "symmetry_fraction"),
    (lambda r: r["outputs"][1].update(point=[0, 10, 0]), "outside the drawn model"),
    (lambda r: r["outputs"][0].update(kind="iron_loss"), "iron_loss"),
    (lambda r: r["outputs"][0].update(kind="inductance", target="I1"), "only excitation"),
    (lambda r: r["study"].update(kind="frequency", frequency=50), "study.kind"),
])
def test_what_cannot_be_represented_is_an_error(change, text):
    r = _wires() | {"mesh": {}, "study": {}}
    change(r)
    assert text in _errors(r)
    assert not tools.femm_check_case(r)["ok"]


def test_harmonic_and_bh():
    r = _wires() | {"formulation": "magnetodynamic_A", "study": {"kind": "frequency", "frequency": 50}}
    r["materials"][1]["resistivity"] = 1 / 58e6
    r["outputs"].pop(0)
    c, warn = modelir.to_case(r)
    assert c["frequency"] == 50 and any("peak" in w for w in warn)
    assert math.isclose(next(m for m in c["materials"] if m["name"] == "wire1")["sigma_MS_per_m"], 58)
    r = _wires() | {"study": {"nonlinear": True}}
    r["materials"][1].update(kind="nonlinear_BH", property_tables=[{
        "independent_quantity": "magnetic_field_strength", "dependent_quantity": "magnetic_flux_density",
        "samples": [[0, 0], [100, 1.0], [1000, 1.5]]}])
    assert modelir.to_case(r)[0]["materials"][1]["bh"] == [[0, 0], [1.0, 100], [1.5, 1000]]


def test_usda_round_trip(tmp_path):
    from radia_mcp.modelir import ModelIR
    usd_io = pytest.importorskip("radia_mcp.modelir.usd_io")
    path = tmp_path / "w.usda"
    usd_io.write_model(path, ModelIR.from_dict(_wires()))
    assert tools.femm_check_case(str(path))["case"] == tools.femm_check_case(_wires())["case"]


def _solve(rec, tmp_path):
    built = tools.femm_build_case(rec, str(tmp_path))
    assert built["ok"], built
    r = tools.femm_run_case(built["script"], confirm=True, timeout_seconds=300)
    assert r["ok"], r
    return {o["name"]: o["value"] for o in r["modelir_results"]}


@LIVE
def test_live_wire_force(tmp_path):
    out = _solve(_wires(), tmp_path)
    assert out["force_on_wire2"][0] == pytest.approx(-MU0 / (2 * math.pi * 0.02), rel=0.02)


@LIVE
def test_live_magnet_direction_and_field(tmp_path):
    bx, by, _ = _solve(_magnet(), tmp_path)["B"]
    assert by == pytest.approx(0.76, rel=0.02) and abs(bx) < 0.02


@LIVE
@pytest.mark.parametrize("args, name, ref", [
    (("electrostatic", "eps_r", 2.0, ({"kind": "electric_potential", "value": 5}, {"kind": "ground"}),
      [{"name": "q", "kind": "capacitance", "target": "inner"}, {"name": "p", "kind": "potential", "point": [0.015, 0, 0]}]),
     "q", 2 * math.pi * EPS0 * 2 / math.log(2)),
    (("electric_currents", "conductivity", 100.0, ({"kind": "electric_potential", "value": 5}, {"kind": "ground"}),
      [{"name": "q", "kind": "resistance", "target": "inner"}, {"name": "p", "kind": "potential", "point": [0.015, 0, 0]}]),
     "q", math.log(2) / (2 * math.pi * 100)),
    (("electric_currents", "conductivity", 100.0, ({"kind": "terminal_current", "value": 5 * 2 * math.pi * 100 / math.log(2)}, {"kind": "ground"}),
      [{"name": "q", "kind": "resistance", "target": "inner"}, {"name": "p", "kind": "potential", "point": [0.015, 0, 0]}]),
     "q", math.log(2) / (2 * math.pi * 100)),
    (("heat_transfer", "k_thermal", 3.0, ({"kind": "fixed_temperature", "value": 305}, {"kind": "fixed_temperature", "value": 300}),
      [{"name": "q", "kind": "heat_rate", "target": "inner"}, {"name": "p", "kind": "temperature", "point": [0.015, 0, 0]}]),
     "q", 5 * 2 * math.pi * 3 / math.log(2)),
])
def test_live_coax(args, name, ref, tmp_path):
    out = _solve(_coax(*args), tmp_path)
    offset = 300 if args[0] == "heat_transfer" else 0
    assert abs(out[name]) == pytest.approx(ref, rel=0.01)
    assert out["p"] - offset == pytest.approx(5 * math.log(20 / 15) / math.log(2), rel=0.01)


@LIVE
def test_live_convection(tmp_path):
    h, k = 50.0, 3.0
    out = _solve(_coax("heat_transfer", "k_thermal", k,
                       ({"kind": "fixed_temperature", "value": 400}, {"kind": "convection", "value": 300, "convection_coefficient": h}),
                       [{"name": "q", "kind": "heat_rate", "target": "inner"}]), tmp_path)
    ref = 100 / (math.log(2) / (2 * math.pi * k) + 1 / (h * 2 * math.pi * 0.02))
    assert abs(out["q"]) == pytest.approx(ref, rel=0.01)


@LIVE
def test_live_axisymmetric_solenoid_energy_and_inductance(tmp_path):
    """L from flux must equal 2 W / I^2, which ties the depth, units and turns together."""
    rec = {"name": "sol", "formulation": "magnetostatic_A", "length_unit": "mm",
           "geometry": {"planar_section": {"space": "axisymmetric",
               "shapes": [{"shape": "polygon", "points": [[0, -200], [0, 200]], "closed": False},
                          {"shape": "arc", "start": [0, -200], "end": [0, 200], "angle": 180, "maxseg": 2, "boundary": "outer"},
                          {"shape": "rect", "corners": [[10, -25], [12, 25]]}],
               "regions": [{"domain": "air", "at": [5, 0], "mesh_size": 2}, {"domain": "coil", "at": [11, 0], "mesh_size": 0.5}]}},
           "materials": [{"name": "air", "domain": "air"}, {"name": "cu", "domain": "coil", "kind": "linear"}],
           "sources": [{"name": "I", "kind": "coil", "domain": "coil", "current": 2.0, "n_turns": 100}],
           "boundary_conditions": [{"boundary": "outer", "kind": "magnetic_insulation"}],
           "outputs": [{"name": "L", "kind": "inductance", "target": "I"}, {"name": "W", "kind": "energy"},
                       {"name": "F", "kind": "force_maxwell", "target": "coil"}]}
    out = _solve(rec, tmp_path)
    # Long solenoid with the field falling linearly across the winding (r1 = 10, t = 2 mm),
    # and Wheeler's end correction for the mean radius.
    area = math.pi * (0.010**2 + 2 * 0.010 * 0.002 / 3 + 0.002**2 / 6)
    assert out["L"] == pytest.approx(MU0 * 100**2 * area / (0.05 + 0.9 * 0.011), rel=0.02)
    assert 2 * out["W"] / 4 == pytest.approx(out["L"], rel=0.005)
    assert abs(out["F"][1]) < 0.02


def _plate(d=1e-3, sigma=5.8e7, xi=2.0):
    """Conducting plate 1 x 8 mm in a uniform alternating field of 1 T peak along its long side."""
    f = (xi / d) ** 2 / (math.pi * MU0 * sigma)
    rec = {"name": "plate", "length_unit": "mm", "formulation": "magnetodynamic_A",
           "geometry": {"depth_m": 1.0, "applied_field_T": {"outer": [0, 1.0, 0]}, "planar_section": {"space": "planar",
               "shapes": [{"shape": "polygon", "closed": False, "points": [[x, -4], [x, 4]], "boundary": "outer"} for x in (-0.5, 0.5)]
               + [{"shape": "polygon", "closed": False, "points": [[-0.5, y], [0.5, y]]} for y in (-4, 4)],
               "regions": [{"domain": "plate", "at": [0, 0], "mesh_size": 0.05}]}},
           "materials": [{"name": "cu", "domain": "plate", "kind": "linear", "conductivity": sigma}],
           "boundary_conditions": [{"boundary": "outer", "kind": "magnetic_insulation"}],
           "study": {"kind": "frequency", "frequency": f},
           "outputs": [{"name": "P", "kind": "heat_rate", "target": "plate"}]}
    classical = sigma * (2 * math.pi * f * d) ** 2 / 24 * d * 8e-3
    return rec, classical * 3 / xi * (math.sinh(xi) - math.sin(xi)) / (math.cosh(xi) - math.cos(xi))


def test_applied_field_and_angle():
    case, _ = modelir.to_case(_plate()[0])
    assert case["boundaries"][0]["a1"] == -1e-3 and case["boundaries"][0]["a2"] == 0
    bad = _plate()[0]
    bad["geometry"]["applied_field_T"] = {"outer": [0, 0, 1]}
    assert "tesla" in _errors(bad)
    rotor = _magnet()
    a = math.radians(195)
    rotor["materials"][0]["magnetization_dir"] = [math.cos(a), math.sin(a), 0]
    assert next(r["magdir"] for r in modelir.to_case(rotor)[0]["regions"] if "magdir" in r) == -165


def test_radial_magnet_and_region_group():
    rec = _magnet()
    del rec["materials"][0]["magnetization_dir"]
    rec["geometry"].update(radial_magnetization={"pm": {"sign": -1, "origin_m": [0, 0, 0]}}, region_groups={"rotor": ["pm", "gap"]})
    rec["outputs"] = [{"name": "T", "kind": "torque", "target": "rotor"}]
    case, _ = modelir.to_case(rec)
    assert case["outputs"][0]["regions"] == [[5, 0], [11, 0]]
    assert case["regions"][0]["magdir"] == "theta+180"
    rec["geometry"]["region_groups"] = {"rotor": ["pm", "nothing"]}
    assert "region_groups" in _errors(rec)


def test_lift_names_what_it_cannot_say(tmp_path):
    p = tmp_path / "x.fem"
    p.write_text("[Frequency] = 0\n[Depth] = 1\n[LengthUnits] = millimeters\n[ProblemType] = planar\n[BdryProps] = 1\n"
                 "<BeginBdry>\n<BdryName> = \"p\"\n<BdryType> = 4\n<EndBdry>\n[NumPoints] = 2\n0\t0\t0\t0\n1\t0\t0\t0\n"
                 "[NumSegments] = 1\n0\t1\t-1\t1\t0\t0\n", encoding="utf-8")
    a = tools.femm_inspect([{"kind": "modelir_from_file", "path": str(p)}])["answers"][0]
    assert not a["ok"] and "'p'" in a["error"]


DISK_FEM = """[Format]      =  4.0
[Frequency]   =  50
[Precision]   =  1e-08
[MinAngle]    =  30
[Depth]       =  1
[LengthUnits] =  millimeters
[ProblemType] =  planar
[Coordinates] =  cartesian
[PrevSoln]    = ""
[Comment]     =  ""
[PointProps]   = 0
[BdryProps]   = 1
  <BeginBdry>
    <BdryName> = "out"
    <BdryType> = 0
    <A_0> = 0
    <A_1> = -0.001
    <A_2> = 0
    <Phi> = 0
  <EndBdry>
[BlockProps]  = 1
  <BeginBlock>
    <BlockName> = "iron"
    <Mu_x> = 100
    <Mu_y> = 100
    <H_c> = 0
    <H_cAngle> = 0
    <J_re> = 0
    <J_im> = 0
    <Sigma> = 0
    <d_lam> = 0
    <Phi_h> = 0
    <Phi_hx> = 0
    <Phi_hy> = 0
    <LamType> = 0
    <LamFill> = 1
    <NStrands> = 0
    <WireD> = 0
    <BHPoints> = 0
  <EndBlock>
[CircuitProps]  = 0
[NumPoints] = 2
-1	0	0	0
1	0	0	0
[NumSegments] = 0
[NumArcSegments] = 2
0	1	180	5	1	0	0	5
1	0	180	5	1	0	0	5
[NumHoles] = 0
[NumBlockLabels] = 1
0	0	1	0.2	0	0	0	1	0
"""

DISK_FEE = """[Format]      =  1.0
[Precision]   =  1e-08
[MinAngle]    =  30
[Depth]       =  1
[LengthUnits] =  millimeters
[ProblemType] =  planar
[Coordinates] =  cartesian
[Comment]     =  ""
[PointProps]   = 0
[BdryProps]   = 0
[BlockProps]  = 1
  <BeginBlock>
    <BlockName> = "air"
    <ex> = 1
    <ey> = 1
    <qv> = 0
  <EndBlock>
[ConductorProps]  = 2
  <BeginConductor>
    <ConductorName> = "c5"
    <Vc> = 5
    <qc> = 0
    <ConductorType> = 1
  <EndConductor>
  <BeginConductor>
    <ConductorName> = "gnd"
    <Vc> = 0
    <qc> = 0
    <ConductorType> = 1
  <EndConductor>
[NumPoints] = 3
-1	0	0	0	0
1	0	0	0	0
0	0	0	0	0
[NumSegments] = 0
[NumArcSegments] = 2
0	1	180	5	0	0	0	2
1	0	180	5	0	0	0	2
[NumHoles] = 0
[NumBlockLabels] = 1
0.3	0.3	1	0.2	0	0
"""


@pytest.mark.parametrize("text, suffix, old, new, message", [
    (DISK_FEM, ".fem", "<Phi> = 0", "<Phi> = 90", "phase angle"),
    (DISK_FEM, ".fem", "<LamFill> = 1", "<LamFill> = 0.5", "fill factor"),
    (DISK_FEM, ".fem", "0\t0\t1\t0.2\t0\t0\t0\t1\t0", "0\t0\t1\t0.2\t0\t0\t0\t1\t1", "external region"),
    (DISK_FEM, ".fem", "0\t0\t1\t0.2\t0\t0\t0\t1\t0", "0\t0\t1\t0.2\t0\t0\t0\t1\t2", "default material"),
    (DISK_FEE, ".fee", "0.3\t0.3\t1\t0.2\t0\t0", "0.3\t0.3\t1\t0.2\t0\t1", "external region"),
    (DISK_FEE, ".fee", "0\t0\t0\t0\t0\n[NumSeg", "0\t0\t0\t0\t1\n[NumSeg", "conductors on points"),
    (DISK_FEE, ".fee", "0\t0\t0\t0\t0\n[NumSeg", "0\t0\t0\t0\t0\t0.1\n[NumSeg", "mesh size on a point"),
])
def test_lift_refuses_what_would_be_lost(text, suffix, old, new, message, tmp_path):
    p = tmp_path / ("m" + suffix)
    p.write_text(text, encoding="utf-8")
    assert modelir_lift.lift(p)["materials"]
    assert text.count(old) == 1
    p.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(modelir.ModelIRError, match=message):
        modelir_lift.lift(p)


def test_inductance_needs_no_applied_field():
    r = _wires()
    r["sources"][1].update(name="I1", direction=[0, 0, -1])
    r["outputs"] = [{"name": "L", "kind": "inductance", "target": "I1"}]
    r["geometry"]["applied_field_T"] = {"outer": [0, 0, 0]}
    modelir.to_case(r)
    r["geometry"]["applied_field_T"] = {"outer": [0, 1, 0]}
    assert "applied_field_T" in _errors(r)
    r["outputs"][0]["kind"] = "flux"
    modelir.to_case(r)


@pytest.mark.parametrize("frequency", [-60, "60", float("nan")])
def test_stationary_frequency_is_exactly_zero(frequency):
    assert "study.frequency" in _errors(_wires() | {"study": {"kind": "stationary", "frequency": frequency}})


@pytest.mark.parametrize("starts, angle", [((30, 150, 270), 120), ((0, 180), 180), ((100,), 175)])
def test_box_covers_every_arc(starts, angle):
    def at(a):
        return [3 + math.cos(math.radians(a)), 2 + math.sin(math.radians(a))]
    x0, y0, x1, y1 = modelir._box([{"shape": "arc", "start": at(a), "end": at(a + angle), "angle": angle, "maxseg": 2} for a in starts])
    sampled = [at(a + angle * k / 1000) for a in starts for k in range(1001)]
    assert x0 == pytest.approx(min(p[0] for p in sampled), abs=1e-5) and x1 == pytest.approx(max(p[0] for p in sampled), abs=1e-5)
    assert y0 == pytest.approx(min(p[1] for p in sampled), abs=1e-5) and y1 == pytest.approx(max(p[1] for p in sampled), abs=1e-5)


@LIVE
def test_live_plate_in_applied_field(tmp_path):
    rec, ref = _plate()
    # A is held on the two long faces, so the mean flux density is 1 T as in the lamination formula.
    assert _solve(rec, tmp_path)["P"] == pytest.approx(ref, rel=0.02)


@LIVE
@pytest.mark.parametrize("make", [_wires, _magnet, lambda: _plate()[0]])
def test_live_model_file_gives_the_same_result(make, tmp_path):
    rec = make()
    first = _solve(rec, tmp_path / "a")
    back = tools.femm_inspect([{"kind": "modelir_from_file", "path": str(next((tmp_path / "a").glob("*.fem")))}])["answers"][0]
    assert back["ok"], back
    back = back["result"]
    at = {m["domain"]: next(r["at"] for r in rec["geometry"]["planar_section"]["regions"] if r["domain"] == m["domain"]) for m in rec["materials"]}
    new = {tuple(r["at"]): r["domain"] for r in back["geometry"]["planar_section"]["regions"]}
    back["outputs"] = [dict(o, target=new[tuple(at[o["target"]])]) if o.get("target") in at else o for o in rec["outputs"]]
    second = _solve(back, tmp_path / "b")
    for k, v in first.items():
        assert second[k] == pytest.approx(v, rel=1e-9, abs=1e-9)


@LIVE
def test_live_electrostatic_energy(tmp_path):
    rec = _coax("electrostatic", "eps_r", 2.0, ({"kind": "electric_potential", "value": 5}, {"kind": "ground"}),
                [{"name": "W", "kind": "energy"}])
    assert _solve(rec, tmp_path)["W"] == pytest.approx(math.pi * EPS0 * 2 * 25 / math.log(2), rel=0.01)


def test_ac_current_flow_resistance_is_real():
    named = [{"name": "R", "kind": "resistance", "first": 0, "count": 1, "unit": "ohm"}]
    v, z = 1.0, 0.05 - 0.02j
    i = v / z
    out = modelir.results(named, [{"value_and_total": [v, {"re": i.real, "im": i.imag}]}], "current")
    assert out[0]["value"] == pytest.approx(0.05)


def test_resistance_needs_no_applied_field():
    r = _wires()
    r["geometry"]["applied_field_T"] = {r["boundary_conditions"][0]["boundary"]: [0, 1, 0]}
    r["outputs"] = [{"name": "R", "kind": "resistance", "target": r["sources"][0]["name"]}]
    assert "applied_field_T" in _errors(r)


@LIVE
def test_live_ac_current_flow_resistance(tmp_path):
    """Coaxial electrodes, 1 S/m and eps_r 1000 at 18 MHz: R = Re(ln(b/a) / (2 pi d (sigma + j w eps)))."""
    rec = _coax("electric_currents", "conductivity", 1, ({"kind": "electric_potential", "value": 1}, {"kind": "ground"}),
                [{"name": "R", "kind": "resistance", "target": "inner"}])
    rec["materials"][0]["eps_r"], rec["study"] = 1000, {"kind": "frequency", "frequency": 18e6}
    want = (math.log(2) / (2 * math.pi * (1 + 2j * math.pi * 18e6 * 1000 * 8.8541878e-12))).real
    assert _solve(rec, tmp_path)["R"] == pytest.approx(want, rel=0.005)
