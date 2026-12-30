"""Guide, topics, pitfalls and API summary served by femm_inspect."""
from __future__ import annotations

import json
from importlib import resources

GUIDE = {
    "read_first": [
        "This server drives FEMM 5 (femm-qt) only. FEMM 4.2, ActiveX and Lua are not supported.",
        "Order: femm_detect -> femm_inspect(guide) -> write a case description -> femm_check_case -> "
        "femm_build_case -> femm_run_case(confirm=true) -> femm_read_results. Use femm_check_contract "
        "to confirm an installation against closed-form benchmarks.",
        "A model kept in the solver-neutral ModelIR format can be given to femm_check_case and femm_build_case "
        "directly; look up {\"kind\": \"modelir\"} for what FEMM needs in it.",
        "Every live run launches its own femm_headless on a fresh TCP port in a child process with a hard "
        "timeout, and removes only FEMM processes it created. Never point a script at a port another engine uses.",
        "Before comparing numbers across FEMM builds, look up femm5_changes for the quantity involved: "
        "releases deliberately move some results.",
        "The FEMM 5 solvers (fkn, belasolv, hsolv, csolv) are single-threaded: one solve uses one core, "
        "so extra cores do not speed up a single run. Use them by solving separate models in parallel, one run "
        "per core: on a 4-core allocation, run 4 femm_run_case calls at once (for example 4 sweep points). "
        "Each run owns its own engine on its own port, so parallel runs do not collide.",
        "FEMM 5 has no external mesh import: it always meshes the drawn geometry with its built-in mesher, "
        "and its elements are first-order triangles only (no quadrilaterals). Control the mesh through "
        "block mesh sizes, segment and arc settings, MinAngle and smartmesh, not by supplying a mesh.",
        "Read pitfalls before trusting a result. Several FEMM failures are silent: the solve succeeds and the answer is wrong.",
    ],
    "units_and_conventions": [
        "Geometry is in the problem units (probdef). Planar depth is in the same units; quantities per metre need depth = 1 m.",
        "Material conductivity in magnetics is in MS/m. Current density J in MA/m^2. Lamination thickness in mm.",
        "Magnetisation direction is in degrees from the x (r) axis. Expressions may use x, y, r, z, theta (degrees) and R.",
        "Axisymmetric models use r >= 0 and z; the axis r = 0 needs no boundary condition.",
        "Arcs are drawn counter-clockwise from start to end; maxseg is the largest segment angle in degrees.",
    ],
    "error_ids": {
        "femm_not_installed": "FEMM 5 (femm_headless and pyfemm/femm.py) was not found; install FEMM 5 or pass femm_home.",
        "live_disabled": "FEMM_MCP_ALLOW_LIVE=0 on this host.",
        "confirmation_required": "femm_run_case and femm_read_results launch FEMM; pass confirm=true.",
        "case_invalid": "femm_check_case found errors; fix them before building.",
        "timeout": "The worker exceeded its time limit and was stopped.",
        "worker_failed": "The child process returned no result; see stderr_tail.",
        "femm_error": "FEMM raised an error inside the script; see error and trace.",
        "unknown_gate": "femm_check_contract was given a gate name that does not exist.",
        "not_found": "A file or path given to the tool does not exist.",
        "already_exists": "femm_build_case would replace a script or model; choose another name or pass overwrite=true.",
        "not_a_case_script": "femm_run_case runs only scripts written by femm_build_case.",
        "model_busy": "Another run is using the files of this model; wait for it or use another name.",
        "bad_request": "The model file or an entry of outputs cannot be used; the error says which.",
        "no_solution": "The model has no result file; solve it first.",
        "stale_solution": "The model file changed after it was solved; solve it again.",
        "engine_start_failed": "femm_headless did not start or did not answer in three attempts; the error lists each one.",
        "not_owned": "Another process took the port in three attempts; nothing was sent to it.",
        "port_busy": "No free port was found in three attempts.",
    },
}

TOPICS = {
    "magnetics": [
        "Time-harmonic problems use complex phasors; circuit currents are peak values.",
        "Nonlinear AC uses an effective B-H curve built from the fundamental of B(H sin wt) (FEMM 5); it is not a time-domain solution.",
        "Laminated iron at AC uses an effective complex permeability from the lamination thickness and fill. On-edge laminations are refused at AC.",
        "For conductors at AC give at least 4 elements per skin depth delta = sqrt(2 / (w mu sigma)).",
        "Open boundaries: mi_makeABC builds an improvised asymptotic boundary; a dirichlet circle at 5-10 times the model size is the simple alternative.",
        "Rotating machines: periodic/antiperiodic pairs and air-gap (sliding band) elements. Torque from mo_gapintegral or the weighted stress tensor (block integral 22).",
    ],
    "electrostatics_heat_current": [
        "Fixed potentials or temperatures on surfaces are conductor properties assigned to segments, not boundary conditions; "
        "they report total charge, heat flow or current.",
        "A region enclosed by a fixed-potential conductor can be <No Mesh>.",
        "Transient heat: hi_probdef(units, type, precision, depth, minangle, prev_solution.anh, dt) steps backward Euler from a previous solution.",
        "Current flow at AC uses complex conductivity and permittivity; co_blockintegral types 1 and 2 changed meaning in FEMM 5 (see femm5_changes).",
    ],
    "postprocessing": [
        "mo_getpointvalues and mo_getb return nodal-smoothed values by default; call mo_smooth('off') for element values.",
        "Bulk getters (mo_getallb, mo_getallnodes, ...) return the whole mesh in one reply; use them instead of thousands of point queries.",
        "Block integrals act on the selected blocks; select with mo_selectblock(x, y) and clear afterwards. An empty selection is an error.",
        "A point outside the mesh returns an empty reply, not zeros.",
    ],
    "scripting": [
        "pyfemm-qt ships as <install>/pyfemm/femm.py; it is not on PyPI. Load it from the install folder.",
        "FemmSession(port, headless=True, launch=True) starts an engine; it silently attaches if something already listens on the port.",
        "One engine serves one client per port. Parallel runs need separate engines on separate ports.",
        "callfemm parses replies by replacing i/I with 1j: text replies containing i or I are corrupted. Use callfemm_text for text.",
        "A single command line longer than 64 KB is truncated and only its tail is evaluated; send large tables in pieces.",
        "mi_analyze sends the solver's stderr to the null device; a solver message (for example a mesh cap) is not visible.",
    ],
}

PITFALLS = [
    {"symptom": "A thin layer (gap, foil) meshes with triangles far below the minimum angle and no warning.",
     "cause": "The tangle mesher stops refinement at its Steiner-point cap and still reports success.",
     "fix": "Check the smallest element angle with the bulk getters after meshing; give the thin region an explicit mesh size."},
    {"symptom": "A coil with a fractional number of turns (57.5) gives the ampere-turns and flux linkage of 57 turns.",
     "cause": "FEMM 5 builds up to 5.0.20261206 store turns as an integer and drop the fraction without a message.",
     "fix": "Use 1 turn and put turns x current in the circuit; femm_check_case refuses fractional turns on those builds."},
    {"symptom": "A very small feature disappears; its region carries no current or the label reports no material.",
     "cause": "Points closer than 1e-6 x the bounding-box diagonal are merged silently.",
     "fix": "Keep features well above that size relative to the whole model, or model the thin part with a boundary condition."},
    {"symptom": "A periodic or antiperiodic model stops with exit code 12.",
     "cause": "A periodic boundary property must be on exactly two segments or arcs.",
     "fix": "Define one boundary property per pair of sides."},
    {"symptom": "Part of an electrode or boundary has no effect.",
     "cause": "A point on an edge, or a crossing edge, cuts it into segments, and each needs its own assignment.",
     "fix": "Select and assign every piece in your own scripts; femm_build_case does so for its cases."},
    {"symptom": "A coil in a parallel circuit gives the field of a single turn.",
     "cause": "FEMM ignores the number of turns in a parallel circuit.",
     "fix": "Use a series circuit, or 1 turn and the total current; femm_check_case refuses other turns."},
    {"symptom": "A block integral over several points misses a region.",
     "cause": "Selecting a region a second time takes it out of the selection.",
     "fix": "Give one point per region; this server stops when a point adds nothing."},
    {"symptom": "Results do not match the model that was just edited.",
     "cause": "Loading a solution does not check that it belongs to the present model file.",
     "fix": "Solve again after every change; femm_read_results refuses a result of another version."},
    {"symptom": "An air-gap quantity is exactly 0.",
     "cause": "mo_gapintegral and mo_getgapb return 0 for an unknown gap name instead of an error.",
     "fix": "Check the gap name before trusting a zero."},
    {"symptom": "B at a point differs from the element value.",
     "cause": "Point values are smoothed at nodes by default.",
     "fix": "mo_smooth('off') before comparing with element-wise or analytic values."},
    {"symptom": "Two scripts read each other's model.",
     "cause": "Two engines can bind the same port on Windows; a client cannot tell which one answers.",
     "fix": "Launch one engine per script on its own free port and check the launched process (this server does)."},
    {"symptom": "A tight precision on a saturated AC model runs for many minutes.",
     "cause": "The nonlinear AC iteration converges slowly at deep saturation.",
     "fix": "Keep precision at the default 1e-8 unless a finer value is shown to change the answer."},
    {"symptom": "Results move after a FEMM update.",
     "cause": "Releases deliberately change specific numbers (effective B-H, laminations, energy quadrature).",
     "fix": "Record the exact build (FEMM 5.0.YYYYMMDD) with every result and read femm5_changes."},
]

PYFEMM_API = {
    "document": "newdocument(0 magnetics | 1 electrostatics | 2 heat | 3 current); opendocument(path); <pre>_saveas(path); <pre>_close()",
    "problem": "mi_probdef(freq, units, type, precision, depth, minangle); ei/hi_probdef(units, type, precision, depth, minangle[, prev, dt]); "
               "ci_probdef(units, type, freq, precision, depth, minangle)",
    "geometry": "<pre>_drawline(x1, y1, x2, y2); <pre>_drawarc(x1, y1, x2, y2, angle, maxseg); <pre>_drawrectangle(x1, y1, x2, y2); "
                "<pre>_addnode / addsegment / addarc / addblocklabel",
    "selection": "<pre>_selectsegment / selectarcsegment / selectlabel / selectnode(x, y); <pre>_clearselected()",
    "materials": "mi_addmaterial(name, mu_x, mu_y, H_c, J, sigma, lam_d, phi_hmax, lam_fill, lam_type, phi_hx, phi_hy, n_strands, wire_d); "
                 "mi_addbhpoint(name, B, H); ei_addmaterial(name, ex, ey, qv); hi_addmaterial(name, kx, ky, qv, kt); "
                 "ci_addmaterial(name, ox, oy, ex, ey, ltx, lty)",
    "boundaries": "mi_addboundprop(name, A0, A1, A2, phi, mu, sig, c0, c1, format); ei/ci_addboundprop(name, value, surface, c0, c1, format); "
                  "hi_addboundprop(name, format, T, q, Tinf, h, beta)",
    "assignment": "mi_setsegmentprop(boundary, size, automesh, hide, group); ei/hi/ci_setsegmentprop(..., conductor); "
                  "mi_setarcsegmentprop(maxseg, boundary, hide, group); mi_setblockprop(material, automesh, size, circuit, magdir, group, turns); "
                  "ei/hi/ci_setblockprop(material, automesh, size, group)",
    "sources": "mi_addcircprop(name, current, series); ei/hi/ci_addconductorprop(name, value, total, fixed)",
    "solve": "<pre>_createmesh() -> node count; <pre>_analyze(hide); <pre>_loadsolution()",
    "results": "<post>_getpointvalues(x, y); mo_getb(x, y); <post>_selectblock(x, y); <post>_blockintegral(type); "
               "<post>_lineintegral(type); mo_getcircuitproperties(name) -> (I, V, flux); <post>_getconductorproperties(name); "
               "mo_gapintegral(name, type); mo_smooth('on'|'off'); bulk getters mo_getall*, eo_getall*, ho_getall*, co_getall*",
    "prefixes": "magnetics mi/mo, electrostatics ei/eo, heat hi/ho, current flow ci/co",
}


def femm5_changes() -> dict:
    return json.loads(resources.files("femm_mcp_server").joinpath("data/femm5_changes.json").read_text(encoding="utf-8"))


MODELIR_EXAMPLE = {
    "name": "two_wires", "formulation": "magnetostatic_A", "length_unit": "mm",
    "geometry": {"depth_m": 1.0, "planar_section": {
        "space": "planar",
        "shapes": [{"shape": "circle", "center": [0, 0], "radius": 300, "maxseg": 1, "boundary": "outer"},
                   {"shape": "circle", "center": [0, 0], "radius": 30, "maxseg": 2},
                   {"shape": "circle", "center": [-10, 0], "radius": 2, "maxseg": 1},
                   {"shape": "circle", "center": [10, 0], "radius": 2, "maxseg": 1}],
        "regions": [{"domain": "air", "at": [0, 150]},
                    {"domain": "air", "at": [0, 20], "mesh_size": 0.8}, {"domain": "wire1", "at": [-10, 0], "mesh_size": 0.67},
                    {"domain": "wire2", "at": [10, 0], "mesh_size": 0.67}]}},
    "materials": [{"name": "air", "domain": "air"}, {"name": "copper", "domain": "wire1", "kind": "linear"},
                  {"name": "copper", "domain": "wire2", "kind": "linear"}],
    "sources": [{"name": "I1", "kind": "coil", "domain": "wire1", "current": 1.0, "direction": [0, 0, 1]},
                {"name": "I2", "kind": "coil", "domain": "wire2", "current": 1.0, "direction": [0, 0, 1]}],
    "boundary_conditions": [{"boundary": "outer", "kind": "magnetic_insulation"}],
    "outputs": [{"name": "force_on_wire2", "kind": "force_maxwell", "target": "wire2"},
                {"name": "B_mid", "kind": "B_at_point", "point": [0.0, 0.01, 0.0]}],
}


def modelir_help() -> dict:
    from . import modelir as m

    return {
        "section": m.SECTION_SCHEMA,
        "formulations": m.FORMULATIONS,
        "length_units": sorted(m.UNITS),
        "point_outputs": m._POINT_OUTPUTS, "lumped_outputs": m._LUMPED,
        "domain_outputs": {k: sorted(v) for k, v in m._DOMAIN_OUTPUTS.items()},
        "rules": [
            "geometry.planar_section is this server's member of the free-form ModelIR geometry record; a mesh cannot be used.",
            "Drawn coordinates and mesh sizes are in length_unit. Output points are in metres.",
            "Anything FEMM cannot represent (couplings, motion, open-boundary transforms, unknown fields) is an error.",
            "Fixed potentials and temperatures become FEMM conductors, so their total charge, current or heat is available.",
            "Coils with the same name are one circuit: give the return side direction [0, 0, -1].",
            "Currents of a frequency study are peak values.",
        ],
        "example": MODELIR_EXAMPLE,
    }
