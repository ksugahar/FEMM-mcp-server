"""FEMM 5 (femm-qt) discovery, version policy, owned sessions and the isolated worker.

FEMM 5 ships a single-file Python binding ``<install>/pyfemm/femm.py`` (pyfemm-qt)
that talks TCP to ``femm_headless``. One headless engine serves one client per
port, and ``FemmSession`` silently attaches to whatever already listens on a
port, so this module launches the engine itself on a fresh port and connects
only once that process is the one listening there.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PYFEMM_QT = "pyfemm-qt"
DEFAULT_INSTALL = Path(r"C:\femm-qt") if os.name == "nt" else Path("/usr/local")
DEFAULT_PORT = 48015
RELEASES_API = "https://api.github.com/repos/dcm3c/femm-qt/releases/latest"
_VERSION_RE = re.compile(r"^FEMM 5\.0\.(\d{8})(?:-\d+)?$")
RESULT_MARK = "@@FEMM_MCP_JSON@@"

MINIMUM_RECOMMENDED_BUILD = "20261112"
BUILD_NOTES = (
    {"id": "edge_lamination_fill_factor", "fixed_in": "20261112",
     "scope": "magnetics, nonlinear material laminated on edge with fill factor < 1",
     "effect": "before 5.0.20261112 such a block saturated at the full Bsat of the iron"},
    {"id": "createmesh_returns_none", "broken_in": ("20261021", "20261101"),
     "scope": "mi/ei/hi/ci_createmesh",
     "effect": "5.0.20261021 and 5.0.20261101 returned None instead of the node count"},
    {"id": "corner_pairing_and_sliding_band", "fixed_in": "20261101",
     "scope": "periodic/antiperiodic pairs meeting at corners, sliding bands written by other programs, heat radiation boundaries",
     "effect": "before 5.0.20261101 these could give silently wrong answers"},
    {"id": "ac_nonlinear_effective_bh", "fixed_in": "20261021",
     "scope": "time-harmonic magnetics with nonlinear materials",
     "effect": "the effective B-H curve changed in 5.0.20261013/20261021"},
    {"id": "fractional_turns_truncated", "broken_through": "20261206",
     "scope": "magnetics, block with a non-integer number of turns",
     "effect": "mi_setblockprop drops the fraction without a message (57.5 becomes 57, 0.5 becomes 1)"},
)


class FemmError(RuntimeError):
    """Error with a stable id for tool responses."""

    def __init__(self, error_id: str, message: str):
        super().__init__(message)
        self.error_id = error_id


def fail(error_id: str, message: str, **extra: Any) -> dict:
    return {"ok": False, "error_id": error_id, "error": message, **extra}


def live_allowed() -> bool:
    return os.environ.get("FEMM_MCP_ALLOW_LIVE", "1").strip() != "0"


def build_date(version: Any) -> str | None:
    m = _VERSION_RE.match(str(version or "").strip())
    return m.group(1) if m else None


def build_notes(version: Any) -> list[dict]:
    date = build_date(version)
    if not date:
        return []
    out = []
    for note in BUILD_NOTES:
        if "fixed_in" in note and date < note["fixed_in"]:
            out.append(note)
        if date in note.get("broken_in", ()):
            out.append(note)
        if "broken_through" in note and date <= note["broken_through"]:
            out.append(note)
    return out


def truncates_turns(version: Any) -> bool | None:
    """True if this build drops the fraction of the turns; None if the build is unknown."""
    if build_date(version) is None:
        return None
    return any(n["id"] == "fractional_turns_truncated" for n in build_notes(version))


def _product_version(exe: Path) -> str | None:
    """ProductVersion string resource (the fixed fields cannot hold YYYYMMDD)."""
    if os.name != "nt" or not exe.is_file():
        return None
    try:
        import ctypes
        from ctypes import wintypes

        ver = ctypes.WinDLL("version", use_last_error=True)
        size = ver.GetFileVersionInfoSizeW(str(exe), None)
        if not size:
            return None
        buf = ctypes.create_string_buffer(size)
        if not ver.GetFileVersionInfoW(str(exe), 0, size, buf):
            return None
        ptr, length = ctypes.c_void_p(), wintypes.UINT()
        if not ver.VerQueryValueW(buf, "\\VarFileInfo\\Translation", ctypes.byref(ptr), ctypes.byref(length)):
            return None
        pairs = ctypes.cast(ptr, ctypes.POINTER(wintypes.WORD * (length.value // 2))).contents
        for i in range(0, len(pairs) - 1, 2):
            key = f"\\StringFileInfo\\{pairs[i]:04x}{pairs[i + 1]:04x}\\ProductVersion"
            if ver.VerQueryValueW(buf, key, ctypes.byref(ptr), ctypes.byref(length)) and length.value:
                text = ctypes.wstring_at(ptr, length.value).rstrip("\x00").strip()
                if text:
                    return text
    except Exception:  # noqa: BLE001
        return None
    return None


def discover(femm_home: str = "") -> dict:
    """Locate FEMM 5 passively; never launches it."""
    candidates = [Path(p) for p in (femm_home, os.environ.get("FEMM_DIR", "")) if p.strip()]
    candidates.append(DEFAULT_INSTALL / "bin")
    for base in candidates:
        bin_dir = base / "bin" if (base / "bin").is_dir() else base
        exe = ".exe" if os.name == "nt" else ""
        headless = bin_dir / (("femm_headlessw" if os.name == "nt" else "femm_headless") + exe)
        gui = bin_dir / ("femm_gui" + exe)
        if not (headless.exists() or gui.exists()):
            continue
        binding = bin_dir.parent / "pyfemm" / "femm.py"
        raw = _product_version(headless) or _product_version(gui)     # runs use the headless engine
        version = f"FEMM {raw}" if raw else None
        return {
            "installed": True,
            "version": version,
            "version_supported": build_date(version) is not None,
            "bin_dir": str(bin_dir),
            "headless_exe": str(headless) if headless.exists() else None,
            "pyfemm_qt": str(binding) if binding.is_file() else None,
            "pyfemm_qt_version": _binding_version(binding),
            "examples": str(bin_dir.parent / "examples") if (bin_dir.parent / "examples").is_dir() else None,
        }
    return {"installed": False}


def _binding_version(binding: Path) -> str | None:
    try:
        m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', binding.with_name("pyproject.toml").read_text(encoding="utf-8"))
    except OSError:
        return None
    return f"{PYFEMM_QT} {m.group(1)}" if m else None


def latest_release(timeout: float = 15.0) -> dict:
    import urllib.request

    req = urllib.request.Request(RELEASES_API, headers={"User-Agent": "femm-mcp-server", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https URL)
        data = json.loads(resp.read().decode("utf-8"))
    return {"tag": data.get("tag_name"), "published_at": data.get("published_at"), "url": data.get("html_url")}


def _ready(info: dict) -> bool:
    return bool(info.get("installed") and info.get("pyfemm_qt") and info.get("headless_exe"))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _listeners(port: int) -> set[int] | None:
    """PIDs listening on an IPv4 TCP port (-1: a process that may not be inspected); None if the system cannot tell."""
    if os.name != "nt":
        try:
            rows = [r.split() for r in Path("/proc/net/tcp").read_text().splitlines()[1:]]
        except OSError:
            return None
        listening = "0A"
        sockets = {f"socket:[{r[9]}]" for r in rows if r[3] == listening and int(r[1].rsplit(":", 1)[1], 16) == port}
        found = set()
        for fd in Path("/proc").glob("[0-9]*/fd/*") if sockets else ():
            try:
                if os.readlink(fd) in sockets:
                    found.add(int(fd.parts[2]))
            except OSError:
                continue
        return found or ({-1} if sockets else set())
    import ctypes
    from ctypes import wintypes as w

    get = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
    get.argtypes = [ctypes.c_void_p, ctypes.POINTER(w.DWORD), w.BOOL, w.ULONG, ctypes.c_int, w.ULONG]
    get.restype = w.DWORD
    ipv4, listener_table, too_small = 2, 3, 122
    size, code = w.DWORD(0), too_small
    while code == too_small:
        buf = (w.DWORD * (size.value // 4 + 1))()
        size = w.DWORD(ctypes.sizeof(buf))
        code = get(buf, ctypes.byref(size), False, ipv4, listener_table, 0)
    if code:
        raise ctypes.WinError(code)
    rows = (buf[1 + 6 * i:7 + 6 * i] for i in range(buf[0]))     # state, address, port, remote address, remote port, pid
    return {int(r[5]) for r in rows if socket.ntohs(r[2] & 0xFFFF) == port}


START_ATTEMPTS, START_SECONDS = 3, 20.0


def _start_engine(exe: str, port: int, seconds: float) -> subprocess.Popen:
    """Launch an engine on ``port`` and return once that very process listens there; FemmError otherwise."""
    if _listeners(port):
        raise FemmError("port_busy", f"port {port} already has a listener")
    proc = subprocess.Popen([exe, "--port", str(port)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    limit = time.monotonic() + seconds
    try:
        while True:
            if proc.poll() is not None:
                raise FemmError("engine_start_failed", f"the engine exited with code {proc.returncode} before it listened on port {port}")
            owners = _listeners(port)
            if owners is None:
                # An engine serves one client, so a test connection would use it up. Look without connecting.
                owners = {proc.pid} if _port_taken(port) else set()
            if owners - {proc.pid}:
                raise FemmError("not_owned", f"another process listens on port {port}")
            if owners:
                return proc
            if time.monotonic() > limit:
                raise FemmError("engine_start_failed", f"the engine did not listen on port {port} within {seconds:g} s")
            time.sleep(0.05)
    except BaseException:
        proc.kill()
        proc.wait()
        raise


def _port_taken(port: int) -> bool:
    """True if something holds the port; its owner is not known here."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


@contextmanager
def model_lock(path: Path):
    """Hold the files of one model (its path without the extension) for one run at a time.

    The system drops the lock when this process ends, so a crash leaves nothing locked.
    """
    key = hashlib.sha256(os.path.normcase(str(path.with_suffix(""))).encode("utf-8")).hexdigest()[:24]
    lock = Path(tempfile.gettempdir()) / f"femm_mcp_{key}.lock"
    with open(lock, "a+b") as fh:
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise FemmError("model_busy", f"another run is using the files of {path.with_suffix('')}") from None
        yield


def load_binding(path: str):
    loaded = sys.modules.get("femm5_binding")
    if loaded is not None and getattr(loaded, "__file__", None) == path:
        return loaded
    spec = importlib.util.spec_from_file_location("femm5_binding", path)
    if spec is None or spec.loader is None:
        raise FemmError("binding_load_failed", f"cannot load pyfemm-qt from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["femm5_binding"] = module
    spec.loader.exec_module(module)
    return module


class Session:
    """Owned headless FEMM 5; the pyfemm API is available as attributes."""

    def __init__(self, femm_home: str = ""):
        info = discover(femm_home)
        if not _ready(info):
            raise FemmError("femm_not_installed", "FEMM 5 with femm_headless and pyfemm-qt was not found")
        os.environ["FEMM_DIR"] = info["bin_dir"]
        module = load_binding(info["pyfemm_qt"])
        failed: list[FemmError] = []
        while True:
            port = _free_port()
            try:
                self._proc = _start_engine(info["headless_exe"], port, START_SECONDS)
                try:
                    self._s = module.FemmSession(port=port, launch=False)
                    break
                except (RuntimeError, OSError) as exc:
                    self._proc.kill()
                    self._proc.wait()
                    raise FemmError("engine_start_failed", f"the engine on port {port} did not answer: {exc}") from exc
            except FemmError as exc:            # nothing has been sent to a model yet, so a new engine is safe
                failed.append(exc)
                if len(failed) == START_ATTEMPTS:
                    raise FemmError(exc.error_id, f"FEMM did not start in {START_ATTEMPTS} attempts: "
                                    + "; ".join(map(str, failed))) from exc
        self.port, self.version, self.binding_version = port, info.get("version"), info.get("pyfemm_qt_version")

    def __getattr__(self, name):
        return getattr(self._s, name)

    def close(self) -> None:
        self._s.close()
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()


@contextmanager
def session(femm_home: str = ""):
    if not live_allowed():
        raise FemmError("live_disabled", "live FEMM runs are switched off (FEMM_MCP_ALLOW_LIVE=0)")
    s = Session(femm_home)
    try:
        yield s
    finally:
        try:
            s.close()
        except Exception:  # noqa: BLE001
            pass


class _OwnedTree:
    """A child process and everything it starts, and nothing else.

    On Windows the child starts suspended inside a job object, so engines and solvers belong
    to the job from their first instruction, and Windows ends the job if this process dies.
    Elsewhere it leads its own process group; a descendant that starts a session of its own
    leaves that group and is not removed.
    """

    def __init__(self, argv: list[str], **kw: Any):
        if os.name != "nt":
            self.proc = subprocess.Popen(argv, start_new_session=True, **kw)
            return
        import ctypes
        from ctypes import wintypes as w

        self._k = k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = w.HANDLE
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        k.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]
        k.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
        k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        k.CloseHandle.argtypes = [w.HANDLE]
        nt = ctypes.WinDLL("ntdll")
        nt.NtResumeProcess.argtypes = [w.HANDLE]
        nt.NtResumeProcess.restype = ctypes.c_long

        class Limits(ctypes.Structure):       # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
            _fields_ = [("times", ctypes.c_int64 * 2), ("flags", w.DWORD), ("sizes", ctypes.c_size_t * 2), ("active", w.DWORD),
                        ("affinity", ctypes.c_size_t), ("classes", w.DWORD * 2), ("io", ctypes.c_uint64 * 6),
                        ("memory", ctypes.c_size_t * 4)]

        self._job = k.CreateJobObjectW(None, None)
        if not self._job:
            raise ctypes.WinError(ctypes.get_last_error())
        suspended, kill_on_close, extended_limits = 0x4, 0x2000, 9
        self.proc = None
        try:
            limits = Limits(flags=kill_on_close)
            if not k.SetInformationJobObject(self._job, extended_limits, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            self.proc = subprocess.Popen(argv, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | suspended, **kw)
            handle = int(self.proc._handle)
            if not k.AssignProcessToJobObject(self._job, handle):
                raise ctypes.WinError(ctypes.get_last_error())
            if nt.NtResumeProcess(handle) < 0:
                raise OSError("the worker process could not be resumed")
        except BaseException:
            if self.proc is not None:
                self.proc.kill()
                self.proc.wait()
            k.CloseHandle(self._job)
            raise

    def wait(self, timeout: float) -> None:
        """Wait for the child itself; TimeoutExpired as in subprocess."""
        if os.name == "nt" or not hasattr(os, "waitid"):
            self.proc.wait(timeout)
            return
        # Leave the exit status in place: the process group id cannot be reused before end() has signalled it.
        limit = time.monotonic() + timeout
        while os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
            if time.monotonic() > limit:
                raise subprocess.TimeoutExpired(self.proc.args, timeout)
            time.sleep(0.05)

    def pids(self) -> list[int]:
        """Live processes of the tree (Windows only)."""
        if os.name != "nt":
            return []
        import ctypes

        size = 1024

        class PidList(ctypes.Structure):
            _fields_ = [("assigned", ctypes.c_uint32), ("listed", ctypes.c_uint32), ("pid", ctypes.c_size_t * size)]

        info = PidList()
        basic_process_id_list = 3
        if not self._k.QueryInformationJobObject(self._job, basic_process_id_list, ctypes.byref(info), ctypes.sizeof(info), None):
            return []
        return sorted(int(x) for x in info.pid[:info.listed])

    def end(self) -> list[int]:
        """Stop whatever is still running and return its PIDs."""
        if os.name != "nt":
            import signal

            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self.proc.wait(10)
            return []
        left = self.pids()
        self._k.TerminateJobObject(self._job, 1)
        self._k.CloseHandle(self._job)        # ends the job as well, should the call above have failed
        self.proc.wait(10)
        return left


def run_worker(code: str, timeout: float, cwd: str | None = None) -> dict:
    """Run ``code`` in a child Python with a hard timeout.

    The child prints ``RESULT_MARK + json`` as its result. Processes the child started are
    removed afterwards; every other process, such as the FEMM of a parallel run, is untouched.
    """
    if not live_allowed():
        return fail("live_disabled", "live FEMM runs are switched off (FEMM_MCP_ALLOW_LIVE=0)")
    src = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONIOENCODING="utf-8")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(code)
        script = fh.name
    timed_out = False
    leftover: list[int] = []
    try:
        # Files, not pipes: a process that outlives the worker cannot block the reading.
        with tempfile.TemporaryFile() as so, tempfile.TemporaryFile() as se:
            tree = _OwnedTree([sys.executable, "-B", script], stdin=subprocess.DEVNULL, stdout=so, stderr=se, cwd=cwd, env=env)
            proc = tree.proc
            try:
                tree.wait(timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                leftover = tree.end()
            texts = []
            for fh in (so, se):
                fh.seek(0)
                texts.append(fh.read().decode("utf-8", "replace").replace("\r\n", "\n"))
            out, err = texts
    finally:
        os.unlink(script)
    if timed_out:
        return fail("timeout", f"worker exceeded {timeout:g} s", removed_pids=leftover)
    if RESULT_MARK not in (out or ""):
        return fail("worker_failed", "worker returned no result", exit_code=proc.returncode,
                    stdout_tail=(out or "")[-800:], stderr_tail=(err or "")[-800:], removed_pids=leftover)
    result = json.loads(out.rsplit(RESULT_MARK, 1)[1].strip().splitlines()[0])
    if isinstance(result, dict):
        result.setdefault("removed_pids", leftover)
        if err and err.strip():
            result.setdefault("stderr_tail", err[-800:])
    return result


def worker_prelude(femm_home: str = "") -> str:
    """Code a worker script starts with: opens an owned session as ``femm``."""
    return (
        "import json, math, sys, traceback\n"
        "from femm_mcp_server import femm5 as _f5\n"
        "def _emit(obj):\n"
        f"    sys.stdout.write('\\n{RESULT_MARK}' + json.dumps(obj, default=str) + '\\n')\n"
        f"_session_cm = _f5.session({femm_home!r})\n"
    )
