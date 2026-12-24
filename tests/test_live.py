import os

import pytest

from femm_mcp_server import benchmarks, cases, femm5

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
