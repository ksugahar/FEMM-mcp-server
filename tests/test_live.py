import os
import shutil
from pathlib import Path

import pytest

from femm_mcp_server import benchmarks, cases, femm5, modelir, modelir_lift, tools

pytestmark = pytest.mark.skipif(
    not femm5.discover().get("headless_exe") or os.environ.get("FEMM_MCP_LIVE_TESTS") != "1",
    reason="needs FEMM 5 and FEMM_MCP_LIVE_TESTS=1")


@pytest.mark.parametrize("gate", ["wire_field", "coax_capacitance"])
def test_live_benchmark(gate):
    r = benchmarks.run(gate, timeout=300)
    assert r["ok"] and r["passed"], r


def test_live_fractional_turns_match_the_build_note(tmp_path):
    """The stored turns must agree with truncates_turns, and a generated script must refuse a truncating build."""
    fem = tmp_path / "t.fem"
    code = femm5.worker_prelude() + (
        "with _session_cm as femm:\n"
        "    femm.newdocument(0); femm.mi_probdef(0, 'millimeters', 'planar', 1e-8, 1, 30)\n"
        "    femm.mi_addmaterial('Air', 1, 1); femm.mi_addcircprop('c', 1, 1)\n"
        "    femm.mi_drawrectangle(0, 0, 1, 1); femm.mi_addblocklabel(0.5, 0.5); femm.mi_selectlabel(0.5, 0.5)\n"
        "    femm.mi_setblockprop('Air', 1, 0, 'c', 0, 0, 57.5)\n"
        f"    femm.mi_saveas({str(fem)!r})\n"
        "    _emit({'version': femm.version})\n")
    version = femm5.run_worker(code, timeout=60)["version"]
    label = fem.read_text().split("[NumBlockLabels]")[1].splitlines()[1].split()
    truncates = femm5.truncates_turns(version)
    assert float(label[7]) == (57 if truncates else 57.5), label

    case = benchmarks.BENCHMARKS["wire_field"]()[0]
    case["regions"][0]["turns"] = 57.5
    r = femm5.run_worker(femm5.worker_prelude() + cases.write_script(case, str(tmp_path)), timeout=120)
    assert r["ok"] is (not truncates), r
    if truncates:
        assert "fraction of the turns" in r["error"]


def _run(case, tmp_path, **kw):
    built = tools.femm_build_case(case, str(tmp_path), **kw)
    assert built["ok"], built
    return built, tools.femm_run_case(built["script"], confirm=True, timeout_seconds=120)


def _plates(*extra):
    """Unit square between electrodes at 0 and 1 V: Ey is -1 everywhere."""
    def line(p, q, **kw):
        return {"shape": "polygon", "closed": False, "points": [p, q], **kw}
    return {"name": "plates", "physics": "electrostatics", "units": "meters", "materials": [{"name": "M"}],
            "conductors": [{"name": "lo", "value": 0}, {"name": "hi", "value": 1}],
            "geometry": [line([0, 0], [1, 0], conductor="lo"), line([1, 0], [1, 1]), line([1, 1], [0, 1], conductor="hi"),
                         line([0, 1], [0, 0]), *(line(p, q) for p, q in extra)],
            "regions": [{"at": [0.2, 0.5], "material": "M", "mesh_size": 0.1}, {"at": [0.8, 0.5], "material": "M", "mesh_size": 0.1}],
            "outputs": [{"kind": "point", "at": [0.2, 0.5]}, {"kind": "point", "at": [0.8, 0.5]}, {"kind": "point", "at": [5, 5]},
                        {"kind": "block_integral", "type": 1, "regions": [[0.2, 0.5], [0.8, 0.5]]}]}


@pytest.mark.parametrize("cut", [([0.4, 0], [0.4, 1]), ([0.4, -0.5], [0.4, 1.5])])
def test_electrodes_cut_by_another_line_stay_whole(cut, tmp_path):
    case = _plates(cut)
    r = _run(case, tmp_path)[1]
    assert r["ok"], r
    for o in r["outputs"][:2]:
        assert o["values"][4] == pytest.approx(-1, abs=1e-6)
    assert r["outputs"][2]["outside_mesh"] and r["outputs"][2]["values"] == []
    assert r["outputs"][3]["value"][0] == pytest.approx(1, abs=1e-6)


def test_a_region_selected_twice_stops_the_integral(tmp_path):
    case = _plates(([0.4, 0], [0.4, 1]))
    case["outputs"] = [{"kind": "block_integral", "type": 1, "regions": [[0.2, 0.5], [0.8, 0.5], [0.1, 0.1]]}]
    r = _run(case, tmp_path)[1]
    assert not r["ok"] and "selects no region" in r["error"]


def test_results_after_an_edit_are_refused(tmp_path):
    built, r = _run(_plates(([0.4, 0], [0.4, 1])), tmp_path)
    ask = [{"kind": "point", "at": [0.2, 0.5]}]
    again = tools.femm_read_results(built["model"], ask, confirm=True)
    assert again["ok"] and again["outputs"][0] == r["outputs"][0]
    model = Path(built["model"])
    model.write_text(model.read_text().replace("<Vc> = 1", "<Vc> = 2"))
    assert tools.femm_read_results(built["model"], ask, confirm=True)["error_id"] == "stale_solution"


@pytest.mark.parametrize("physics", ["heat", "current"])
def test_result_files_match_their_models(physics, tmp_path):
    case = benchmarks._coax("heat")[0] | {"name": physics, "physics": physics}
    if physics == "current":
        case["materials"] = [{"name": "M", "sigma_x": 1, "sigma_y": 1}]
    built, r = _run(case, tmp_path)
    again = tools.femm_read_results(built["model"], case["outputs"], confirm=True)
    assert r["ok"] and again["ok"] and again["outputs"] == r["outputs"]


def test_gap_integral_needs_a_gap_of_the_model(tmp_path):
    example = Path(femm5.discover()["examples"]) / "my_SPM_motor_AGB.fem"
    model = tmp_path / example.name
    shutil.copy(example, model)
    code = femm5.worker_prelude() + (f"with _session_cm as femm:\n    femm.opendocument({str(model)!r}); femm.mi_analyze(1)\n    _emit({{}})\n")
    femm5.run_worker(code, timeout=120)
    ask = lambda n: tools.femm_read_results(str(model), [{"kind": "gap_integral", "name": n, "type": 2}], confirm=True)
    assert ask("AGE")["outputs"][0]["value"] > 0
    assert ask("absent")["error_id"] == "bad_request"


def test_mesh_settings_reach_the_model_and_come_back(tmp_path):
    case = _plates(([0.4, 0], [0.4, 1])) | {"min_angle": 25, "smart_mesh": False}
    built, r = _run(case, tmp_path)
    head = modelir_lift.parse(built["model"])["header"]
    assert r["ok"] and head["MinAngle"] == 25 and head["DoSmartMesh"] == 0
    back = modelir.to_case(modelir_lift.lift(built["model"]))[0]
    assert back["min_angle"] == 25 and back["smart_mesh"] is False
