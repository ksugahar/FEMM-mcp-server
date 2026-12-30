# femm-mcp-server

An MCP server that lets an AI agent work with [FEMM 5 (femm-qt)](https://github.com/dcm3c/femm-qt),
David Meeker's 2-D finite element program for magnetics, electrostatics, heat flow and current flow.

It is not affiliated with FEMM. FEMM is not bundled; install it yourself.

## Install

1. Install FEMM 5 from its [releases](https://github.com/dcm3c/femm-qt/releases)
   (Windows default folder `C:\femm-qt`; otherwise set `FEMM_DIR` or pass `femm_home`).
2. `pip install femm-mcp-server` (also installs `radia-mcp[modelir]`, which provides the ModelIR model format)
3. Add the server to your MCP client, for example:

```json
{"mcpServers": {"femm": {"command": "femm-mcp-server"}}}
```

## Tools

| Tool | What it does |
|---|---|
| `femm_detect` | Finds the installed FEMM 5 build and binding without launching it; lists known defects of that build |
| `femm_inspect` | Guide (read first), topics, pitfalls, pyfemm-qt API summary, FEMM 4.2 -> 5 changes, case schema, benchmarks |
| `femm_check_case` | Checks a neutral case description, or a ModelIR record with a drawn 2-D section, before solving |
| `femm_inspect` with `modelir_from_file` | Turns an existing `.fem` or `.fee` file into a ModelIR record |
| `femm_build_case` | Writes a runnable pyfemm-qt script from the case or ModelIR record; replaces existing files only with `overwrite=true` |
| `femm_run_case` | Solves it with its own headless FEMM on a fresh port (needs `confirm=true`) |
| `femm_read_results` | Point values, block integrals, circuit, conductor and air-gap results from a solved model; refuses results of an edited model |
| `femm_check_contract` | Closed-form benchmarks: straight-wire field, coaxial capacitance and heat flow, skin effect, laminated core |

Every live run is a child process with a hard timeout that starts its own `femm_headless`
on a free port and removes only the FEMM processes it created. Set `FEMM_MCP_ALLOW_LIVE=0`
to switch live runs off on a machine.

## Notes

- FEMM 5 only. FEMM 4.2, ActiveX and Lua are not supported.
- FEMM releases deliberately change some results; record the exact build with every result.
- Some FEMM failures are silent; `femm_inspect` with `{"kind": "pitfalls"}` lists the ones known.

## License

MIT
