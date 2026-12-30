import asyncio
import copy
import math
import os
import socket
import subprocess
import sys

import pytest

from femm_mcp_server import benchmarks, cases, femm5, tools
from femm_mcp_server.runtime import mcp

SEVEN = {"femm_detect", "femm_inspect", "femm_check_case", "femm_build_case",
         "femm_run_case", "femm_read_results", "femm_check_contract"}


def test_exactly_seven_tools():
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert names == SEVEN


def test_inspect_every_kind():
    kinds = ["guide", "topics", "pitfalls", "pyfemm", "femm5_changes", "case_schema", "benchmarks"]
    out = tools.femm_inspect([{"kind": k} for k in kinds] + [{"kind": "topic", "name": "magnetics"},
                                                             {"kind": "femm5_changes", "section": "mesher"}])
    assert all(a["ok"] for a in out["answers"])
    bad = tools.femm_inspect([{"kind": "nope"}])["answers"][0]
    assert bad["ok"] is False and bad["error_id"] == "bad_query"


def test_benchmark_cases_are_valid_and_scripts_compile():
    for name, make in benchmarks.BENCHMARKS.items():
        case = make()[0]
        assert cases.check_case(case)["ok"], name
        compile(femm5.worker_prelude() + cases.write_script(case, "out"), name, "exec")


def _wire():
    return copy.deepcopy(benchmarks.BENCHMARKS["wire_field"]()[0])


def test_undefined_names_are_errors():
    c = _wire()
    c["regions"][0]["material"] = "Iron"
    c["geometry"][1]["boundary"] = "Nope"
    errs = " ".join(cases.check_case(c)["errors"])
    assert "Iron" in errs and "Nope" in errs


def test_periodic_must_be_on_two_sides():
    c = _wire()
    c["boundaries"].append({"name": "P", "kind": "periodic"})
    c["geometry"].append({"shape": "rect", "corners": [[-400, -400], [400, 400]], "boundary": "P"})
    assert any("exactly 2" in e for e in cases.check_case(c)["errors"])


def test_points_femm_would_merge_are_errors():
    c = _wire()
    c["geometry"].append({"shape": "polygon", "points": [[10, 10], [10.0001, 10], [10, 20]]})
    assert any("merges points" in e for e in cases.check_case(c)["errors"])


def test_skin_depth_warning():
    c = copy.deepcopy(benchmarks.BENCHMARKS["skin_effect"]()[0])
    c["regions"][0]["mesh_size"] = 0
    assert any("skin depth" in w for w in cases.check_case(c)["warnings"])


def test_fractional_turns_by_build(tmp_path, monkeypatch):
    c = _wire()
    c["regions"][0]["turns"] = 57.5
    old = cases.check_case(c, "FEMM 5.0.20261206")
    assert not old["ok"] and any("drops the fraction of turns 57.5" in e for e in old["errors"])
    assert cases.check_case(c, "FEMM 5.0.20270101")["ok"]
    unknown = cases.check_case(c)
    assert unknown["ok"] and any("not an integer" in w for w in unknown["warnings"])
    monkeypatch.setattr(femm5, "discover", lambda *a: {"version": "FEMM 5.0.20261206"})
    assert not tools.femm_check_case(c)["ok"]
    assert tools.femm_build_case(c, str(tmp_path))["error_id"] == "case_invalid"
    script = cases.write_script(c, "out")
    compile(script, "frac", "exec")
    assert "truncates_turns" in script and "truncates_turns" not in cases.write_script(_wire(), "out")


def test_bad_turns_are_errors():
    for bad in (0, "57", float("nan"), None):
        c = _wire()
        c["regions"][0]["turns"] = bad
        assert any("turns must be" in e for e in cases.check_case(c)["errors"]), bad
    c["regions"][0]["turns"] = 57.0
    assert cases.check_case(c, "FEMM 5.0.20261206")["ok"]


def test_run_needs_confirmation(tmp_path):
    out = tools.femm_build_case(_wire() | {"name": "w"}, str(tmp_path))
    assert out["ok"] and (tmp_path / "w.py").is_file()
    assert tools.femm_run_case(out["script"])["error_id"] == "confirmation_required"


def test_invalid_case_is_not_built(tmp_path):
    c = _wire()
    c["regions"] = []
    assert tools.femm_build_case(c, str(tmp_path))["error_id"] == "case_invalid"


def test_build_notes_by_version():
    assert [n["id"] for n in femm5.build_notes("FEMM 5.0.20261206")] == ["fractional_turns_truncated"]
    assert femm5.build_notes("FEMM 5.0.20261207") == []
    assert {n["id"] for n in femm5.build_notes("FEMM 5.0.20261101")} >= {"createmesh_returns_none", "edge_lamination_fill_factor"}
    assert femm5.build_notes("FEMM 4.2") == []


def test_contract_listing():
    assert {g["gate"] for g in tools.femm_check_contract()["gates"]} == set(benchmarks.BENCHMARKS)
    assert tools.femm_check_contract("nope")["error_id"] == "unknown_gate"


def test_guide_states_single_threaded_solver():
    from femm_mcp_server.guide import GUIDE
    assert any("single-threaded" in line and "run 4 femm_run_case" in line for line in GUIDE["read_first"])


def test_guide_states_no_external_mesh():
    from femm_mcp_server.guide import GUIDE
    assert any("no external mesh import" in line for line in GUIDE["read_first"])


def test_worker_removes_its_own_tree_and_nothing_else():
    """A process started by someone else during a run must survive it; the worker's own must not."""
    import subprocess
    import sys
    import threading
    import time

    started = "import subprocess, sys, json\np = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
    emit = "sys.stdout.write('@@FEMM_MCP_JSON@@' + json.dumps({'ok': True, 'pid': p.pid}) + '\\n'); sys.stdout.flush()\n"
    others = []

    def start_other():
        time.sleep(0.5)
        others.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]))

    th = threading.Thread(target=start_other)
    th.start()
    # The orphan keeps stdout open, so the run ends by its timeout.
    r = femm5.run_worker(started + emit + "import time; time.sleep(30)\n", timeout=3)
    th.join()
    try:
        assert r["error_id"] == "timeout"
        assert others[0].poll() is None
        if sys.platform == "win32":
            assert len(r["removed_pids"]) >= 2 and others[0].pid not in r["removed_pids"]
    finally:
        others[0].kill()


def test_worker_result_and_leftovers():
    import sys
    code = ("import subprocess, sys, json\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "sys.stdout.write('@@FEMM_MCP_JSON@@' + json.dumps({'ok': True, 'pid': p.pid}) + '\\n')\n")
    r = femm5.run_worker(code, timeout=20)
    assert r["ok"]
    if sys.platform == "win32":
        assert r["pid"] in r["removed_pids"]


def test_worker_result_is_not_held_up_by_an_orphan():
    """An orphan that keeps the worker's stdout open must not delay the result."""
    import time
    code = ("import subprocess, sys, json\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "sys.stdout.write('@@FEMM_MCP_JSON@@' + json.dumps({'ok': True}) + '\\n')\n")
    t0 = time.monotonic()
    assert femm5.run_worker(code, timeout=30)["ok"]
    assert time.monotonic() - t0 < 20


@pytest.mark.skipif(os.name != "nt", reason="job objects")
def test_failed_start_leaves_no_handle(tmp_path):
    import ctypes

    def count():
        n = ctypes.c_ulong()
        ctypes.windll.kernel32.GetProcessHandleCount(ctypes.c_void_p(-1), ctypes.byref(n))
        return n.value

    def start():
        with pytest.raises(OSError):
            femm5._OwnedTree([sys.executable, "-c", ""], cwd=str(tmp_path / "missing"))

    start()
    before = count()
    for _ in range(20):
        start()
    assert count() - before < 10


@pytest.mark.skipif(os.name != "nt", reason="job objects")
def test_tree_ends_when_its_owner_dies():
    import subprocess
    import time
    owner = ("import os, sys\nfrom femm_mcp_server import femm5\n"
             "t = femm5._OwnedTree([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
             "print(t.proc.pid, flush=True)\nos._exit(1)\n")
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(femm5.__file__)))
    pid = int(subprocess.run([sys.executable, "-c", owner], stdout=subprocess.PIPE, text=True, env=env, timeout=30).stdout)
    for _ in range(50):
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], stdout=subprocess.PIPE, text=True, errors="replace").stdout
        if str(pid) not in listed:
            return
        time.sleep(0.1)
    raise AssertionError("the child outlived its owner")


def _coax(physics="electrostatics"):
    return copy.deepcopy(benchmarks._coax(physics)[0])


def _errors(case):
    return " | ".join(cases.check_case(case)["errors"])


def _line(p, q, **kw):
    return {"shape": "polygon", "closed": False, "points": [p, q], **kw}


@pytest.mark.parametrize("other, cuts", [
    (_line([0.4, 0], [0.4, 1]), 2),                                                        # ends on the edge
    (_line([0.4, -1], [0.4, 1]), 2),                                                       # crosses it
    (_line([0.4, 0.1], [0.4, 1]), 1),
    ({"shape": "arc", "start": [0.8, 0], "end": [0.2, 0], "angle": 180}, 3),
    ({"shape": "circle", "center": [0.5, 0], "radius": 0.2}, 3),
    ({"shape": "circle", "center": [0.5, 0.2], "radius": 0.2}, 2),                          # tangent
])
def test_edge_is_assigned_in_every_piece(other, cuts):
    edge = _line([0, 0], [1, 0], conductor="c")
    pieces = cases.labelled_pieces([edge, other])
    assert len(pieces) == cuts, pieces
    assert all(abs(p["mid"][1]) < 1e-12 and 0 < p["mid"][0] < 1 for p in pieces)


def test_arc_is_assigned_in_every_piece():
    arc = {"shape": "arc", "start": [1, 0], "end": [-1, 0], "angle": 180, "boundary": "b"}
    for other in (_line([0, 0], [0, 2]), {"shape": "circle", "center": [0, 1], "radius": 0.5}):
        pieces = cases.labelled_pieces([arc, other])
        assert len(pieces) in (2, 3) and all(abs(math.hypot(*p["mid"]) - 1) < 1e-12 and p["mid"][1] > 0 for p in pieces)


def test_cut_periodic_side_and_double_conditions_are_errors():
    c = _wire()
    c["boundaries"].append({"name": "P", "kind": "periodic"})
    c["geometry"] += [_line([10, 0], [10, 9], boundary="P"), _line([20, 0], [20, 9], boundary="P")]
    assert cases.check_case(c)["ok"], _errors(c)
    c["geometry"].append(_line([10, 4], [15, 4]))
    assert "found 3" in _errors(c)
    e = _coax()
    e["geometry"].append(dict(e["geometry"][0], conductor="out"))
    assert "drawn twice" in _errors(e)
    e["geometry"][-1]["conductor"] = "in"
    assert cases.check_case(e)["ok"]


def test_names_femm_would_misread_are_errors():
    for bad in ('3" steel', "a\nb", "<None>", "", 5, None):
        e = _coax()
        e["materials"][0]["name"] = bad
        assert not cases.check_case(e)["ok"], bad
    e = _coax()
    e["materials"].append({"name": "M", "eps_x": 4, "eps_y": 4})
    assert "two entries named 'M'" in _errors(e)


def test_values_femm_would_ignore_are_errors():
    c = _wire()
    c["circuits"][0]["series"] = False
    assert cases.check_case(c)["ok"]
    c["regions"][0]["turns"] = 10
    assert "ignores turns" in _errors(c)
    h = _coax("heat")
    h["geometry"][0] = {"shape": "circle", "center": [0, 0], "radius": 1.0, "boundary": "hot"}
    h["conductors"], h["outputs"] = h["conductors"][1:], []
    h["boundaries"] = [{"name": "hot", "kind": "convection", "h": 1000, "t_inf": 300}]
    assert cases.check_case(h)["ok"], _errors(h)
    h["boundaries"][0]["value"] = 10000
    assert "does not use value" in _errors(h)


def test_axisymmetric_arc_beyond_the_axis_is_an_error():
    c = _wire() | {"type": "axi"}
    c["geometry"] = [{"shape": "arc", "start": [0, -50], "end": [0, 50], "angle": 180, "boundary": "A0"},
                     {"shape": "arc", "start": [20, -5], "end": [20, 5], "angle": 180}, _line([20, -5], [20, 5])]
    c["regions"][0]["at"], c["regions"][1]["at"] = [22, 0], [10, 0]
    assert cases.check_case(c)["ok"], _errors(c)
    c["geometry"].append({"shape": "arc", "start": [0.5, 1], "end": [0.5, -1], "angle": 180})
    assert "r >= 0" in _errors(c)


def test_bad_circles_and_arcs_are_errors():
    for bad in ({"shape": "circle", "center": [0, 0], "radius": 0}, {"shape": "circle", "center": [0, 0], "radius": -1},
                {"shape": "arc", "start": [1, 0], "end": [1, 0], "angle": 90}, {"shape": "arc", "start": [1, 0], "end": [2, 0], "angle": 270},
                {"shape": "circle", "center": [0, 0]}, {"shape": "circle", "center": [0], "radius": 1}):
        c = _wire()
        c["geometry"].append(bad)
        assert not cases.check_case(c)["ok"], bad


def test_merged_points_are_found_in_large_drawings():
    c = _wire()
    c["geometry"].append({"shape": "polygon", "closed": False, "points": [[i / 5, 20 + i % 2] for i in range(900)] + [[0, 20.0001]]})
    assert "merges points" in _errors(c)
    c["geometry"][-1]["points"].pop()
    assert cases.check_case(c)["ok"], _errors(c)


@pytest.mark.parametrize("angle", [1e-3, 1, 90, 179.999, 180])
def test_arc_centre_and_middle(angle):
    r, a = 7.0, math.radians(angle)
    p, q = (3 + r, 2.0), (3 + r * math.cos(a), 2 + r * math.sin(a))
    cx, cy = cases._arc_centre(p, q, angle)
    chord = math.dist(p, q)
    assert math.hypot(cx - 3, cy - 2) < 1e-13 * r * r / chord * 100
    assert math.dist(cases._arc_mid(p, q, angle), (3 + r * math.cos(a / 2), 2 + r * math.sin(a / 2))) < 1e-13 * r


def test_malformed_input_is_an_error_not_an_exception(tmp_path):
    region = {"material": "Air"}
    for bad in ("[]", "{", 5, _wire() | {"regions": [region]}, _wire() | {"name": 123}, _wire() | {"materials": "Air"},
                _wire() | {"depht": 3}, _wire() | {"boundaries": [{"name": "A0", "kind": []}]},
                _wire() | {"outputs": [{"kind": "circuit", "name": []}]}, _wire() | {"regions": [{"at": [0, 0], "material": []}]}, _wire() | {"depth": "3"}, _wire() | {"geometry": []}, {"formulation": "magnetostatic_A", "geometry": 5}):
        r = tools.femm_build_case(bad, str(tmp_path / "x"))
        assert r["error_id"] == "case_invalid" and r["errors"], bad
    assert not (tmp_path / "x").exists()


def test_outputs_are_checked():
    for bad in ({"kind": "contour"}, {"kind": "gap_integral", "name": "g", "type": 0}, {"kind": "block_integral", "regions": [], "type": 5},
                {"kind": "block_integral", "regions": [[0, 0]], "type": 99}, {"kind": "point"}, {"kind": "circuit", "name": "no"}, 7):
        c = _wire()
        c["outputs"] = [bad]
        assert not cases.check_case(c)["ok"], bad
    assert cases.output_errors([{"kind": "gap_integral", "name": "g", "type": 0}], "magnetics", (), (), {"g"}) == []
    assert "no air-gap boundary" in cases.output_errors([{"kind": "gap_integral", "name": "h", "type": 0}], "magnetics", (), (), {"g"})[0]
    assert cases.output_errors([], "magnetics", (), (), set())


def test_level_warning_counts_fixed_conductors():
    level = "fixes the level"
    e = _coax()
    assert not any(level in w for w in cases.check_case(e)["warnings"])
    for c in e["conductors"]:
        c["fixed"] = False
    assert any(level in w for w in cases.check_case(e)["warnings"])


def test_build_keeps_existing_files(tmp_path):
    c = _wire() | {"name": "w"}
    assert tools.femm_build_case(c, str(tmp_path))["ok"] and tools.femm_build_case(c, str(tmp_path))["ok"]
    changed = c | {"depth": 5}
    assert tools.femm_build_case(changed, str(tmp_path))["error_id"] == "already_exists"
    assert tools.femm_build_case(changed, str(tmp_path), overwrite=True)["ok"]
    (tmp_path / "v.fem").write_text("mine")
    assert tools.femm_build_case(c | {"name": "v"}, str(tmp_path))["error_id"] == "already_exists"
    assert (tmp_path / "v.fem").read_text() == "mine"


def test_run_takes_only_its_own_scripts_in_their_present_folder(tmp_path, monkeypatch):
    other = tmp_path / "other.py"
    other.write_text("print('hello')")
    assert tools.femm_run_case(str(other), confirm=True)["error_id"] == "not_a_case_script"
    built = tools.femm_build_case(_wire() | {"name": "w"}, str(tmp_path / "a"))
    (tmp_path / "b").mkdir()
    moved = tmp_path / "b" / "w.py"
    os.replace(built["script"], moved)
    seen = []
    monkeypatch.setattr(femm5, "run_worker", lambda code, **kw: seen.append(code) or {"ok": True})
    assert tools.femm_run_case(str(moved), confirm=True)["ok"]
    assert f"OUT = {str(moved.parent)!r}\n" in seen[0]
    with femm5.model_lock(moved):
        assert tools.femm_run_case(str(moved), confirm=True)["error_id"] == "model_busy"
    assert tools.femm_run_case(str(moved), confirm=True)["ok"]


def test_results_of_another_model_version_are_refused(tmp_path):
    fem, ans = tmp_path / "m.fem", tmp_path / "m.ans"
    fem.write_text("[Format] = 4.0\n[NumPoints] = 0\n")
    ask = lambda: tools.femm_read_results(str(fem), [{"kind": "point", "at": [0, 0]}], confirm=True)["error_id"]
    assert ask() == "no_solution"
    ans.write_text("[Format] = 4.0\r\n[NumPoints] = 0\r\n[Solution]\r\n0\r\n")
    assert tools._solution_problem(fem, "magnetics") is None
    fem.write_text("[Format] = 4.0\n[Depth] = 2\n[NumPoints] = 0\n")
    assert ask() == "stale_solution"
    assert tools.femm_read_results(str(fem), [{"kind": "contour"}], confirm=True)["error_id"] == "bad_request"


def test_wire_benchmark_fails_for_a_reversed_field():
    judge = benchmarks._wire_field()[1]
    assert abs(judge({"outputs": [{"values": [0, 0, 4e-4]}]})[0]["rel_err"]) < 1e-9
    assert abs(judge({"outputs": [{"values": [0, 0, -4e-4]}]})[0]["rel_err"]) > 1


def test_version_is_that_of_the_engine_used(tmp_path, monkeypatch):
    for n in ("femm_headlessw", "femm_headless", "femm_gui"):
        (tmp_path / (n + (".exe" if os.name == "nt" else ""))).touch()
    monkeypatch.setattr(femm5, "_product_version", lambda p: "5.0.20270101" if "headless" in p.name else "5.0.20261206")
    assert femm5.discover(str(tmp_path))["version"] == "FEMM 5.0.20270101"


def test_worker_keeps_the_error_id(tmp_path, monkeypatch):
    monkeypatch.setenv("FEMM_DIR", str(tmp_path))
    monkeypatch.setattr(femm5, "discover", lambda *a: {"version": None})
    script = femm5.worker_prelude().replace("from femm_mcp_server import femm5 as _f5\n",
                                            "from femm_mcp_server import femm5 as _f5\n_f5.discover = lambda *a: {'installed': False}\n")
    r = femm5.run_worker(script + cases.write_script(_wire(), str(tmp_path)), timeout=30)
    assert r["error_id"] == "femm_not_installed"


def _fake_engine(tmp_path, body):
    """An 'engine' that is a Python script; returns what subprocess.Popen should start for it."""
    script = tmp_path / "engine.py"
    script.write_text("import socket, sys, time\nport = int(sys.argv[-1])\n" + body)
    real = subprocess.Popen
    return lambda argv, **kw: real([getattr(sys, "_base_executable", sys.executable), str(script), *argv[1:]], **kw)


LISTEN = "s = socket.socket(); s.bind(('127.0.0.1', port)); s.listen(); time.sleep(60)\n"


def test_engine_start_waits_for_its_own_process(tmp_path, monkeypatch):
    monkeypatch.setattr(femm5.subprocess, "Popen", _fake_engine(tmp_path, "time.sleep(1)\n" + LISTEN))
    port = femm5._free_port()
    proc = femm5._start_engine("engine", port, 20)
    try:
        assert femm5._listeners(port) == {proc.pid}
        with pytest.raises(femm5.FemmError) as busy:
            femm5._start_engine("engine", port, 5)
        assert busy.value.error_id == "port_busy"
    finally:
        proc.kill()
        proc.wait()


def test_engine_start_refuses_a_foreign_listener(tmp_path, monkeypatch):
    """Someone else takes the port after the check and before the engine."""
    monkeypatch.setattr(femm5.subprocess, "Popen", _fake_engine(tmp_path, "time.sleep(60)\n"))
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port, real, calls = other.getsockname()[1], femm5._listeners, []
        monkeypatch.setattr(femm5, "_listeners", lambda p: calls.append(p) or (set() if len(calls) == 1 else real(p)))
        with pytest.raises(femm5.FemmError) as e:
            femm5._start_engine("engine", port, 5)
        assert e.value.error_id == "not_owned"
        other.settimeout(0.3)
        with pytest.raises(TimeoutError):
            other.accept()                # nothing connected to it


def test_session_tries_a_new_port_and_reports_every_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(femm5, "discover", lambda *a: {"installed": True, "pyfemm_qt": "x", "headless_exe": "x", "bin_dir": str(tmp_path)})
    monkeypatch.setattr(femm5, "load_binding", lambda p: None)
    monkeypatch.setattr(femm5.subprocess, "Popen", _fake_engine(tmp_path, "sys.exit(3)\n"))
    with pytest.raises(femm5.FemmError) as e:
        femm5.Session()
    assert e.value.error_id == "engine_start_failed" and str(e.value).count("exited with code 3") == 3
