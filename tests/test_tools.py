import asyncio
import copy
import os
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
