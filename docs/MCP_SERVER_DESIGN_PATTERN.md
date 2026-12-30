# FEMM-mcp-server design

The server drives an installed FEMM 5 (femm-qt) through its own Python binding
(pyfemm-qt, TCP) and gives an agent seven tools. It follows the same pattern as
ELF-mcp-server: few tools, the knowledge in a guide the agent reads first, and a
guarded, confirmed execution path.

## Seven tools

| Tool | Side effects | Purpose |
|---|---|---|
| `femm_detect` | none | Installed FEMM 5 build, binding, known build defects, whether a live run is possible; optional check of the latest upstream release |
| `femm_inspect` | none | Batch lookup: `guide` (read first), `topic` sections, `pyfemm` API, `pitfalls`, `femm5_changes`, `case_schema`, `benchmarks` |
| `femm_build_case` | writes one `.py` file; replaces files only with `overwrite=true` | Turns a neutral case description into a runnable pyfemm-qt script |
| `femm_check_case` | none | Checks a case description before solving (references, labels, boundaries, merge tolerance, periodic pairs) |
| `femm_run_case` | launches FEMM, writes model and result files | Runs a script in an isolated worker with its own headless FEMM on a fresh port; needs `confirm=true` |
| `femm_read_results` | launches FEMM read-only | Reads point values, block integrals, circuit and conductor properties from a solved model |
| `femm_check_contract` | launches FEMM when `run=true` | Built-in benchmarks against closed-form solutions with tolerances fixed in the code |

## Rules

- FEMM 5 only. FEMM 4.2, ActiveX and Lua are not supported.
- Every live run starts its own `femm_headlessw` on a fresh port, in a child
  process with a hard timeout, and removes only the FEMM processes it created.
  It sends nothing until that engine is the process listening on the port.
- Live runs can be switched off on a host with `FEMM_MCP_ALLOW_LIVE=0`.
- Failures are returned as `{"ok": false, "error_id": ..., "error": ...}` with
  stable error ids.
- The package installs nothing. Installing FEMM is the user's step (README).

## Public boundary

The repository and its tool output contain only: FEMM's public documentation,
closed-form physics, generic modelling advice, and defects that were reported
publicly on groups.io/g/femm. Never include machine-local paths of any lab,
private models or their numbers, comparisons with other (commercial) solvers,
or names of people. `tests/test_public_boundary.py` enforces this.

## Module map

| Module | Responsibility |
|---|---|
| `server.py` | entry point, server construction and instructions |
| `tools.py` | the seven tool handlers (thin) |
| `femm5.py` | discovery, version policy, owned session, isolated worker |
| `guide.py` | guide, topics, pitfalls, FEMM 5 changes, pyfemm API summary |
| `cases.py` | case schema, checker and script writer |
| `modelir.py`, `modelir_lift.py` | ModelIR record to case, and FEMM model file to ModelIR record |
| `benchmarks.py` | closed-form benchmarks for the contract tool |
