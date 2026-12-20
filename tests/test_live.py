import os

import pytest

from femm_mcp_server import benchmarks, femm5

pytestmark = pytest.mark.skipif(
    not femm5.discover().get("headless_exe") or os.environ.get("FEMM_MCP_LIVE_TESTS") != "1",
    reason="needs FEMM 5 and FEMM_MCP_LIVE_TESTS=1")


@pytest.mark.parametrize("gate", ["wire_field", "coax_capacitance"])
def test_live_benchmark(gate):
    r = benchmarks.run(gate, timeout=300)
    assert r["ok"] and r["passed"], r
