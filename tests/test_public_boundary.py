"""Nothing lab-private may reach the public package, its docs or its tool output."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(
    r"[A-Z]:[\\/]+00_CAE|\bS:[\\/]|\bW:[\\/]|\bradia\b|ngsolve|jmag|\bjsol\b|femtet|comsol|"
    r"kindai|ksugahar@|@ele\.|codex|claude|kominami|kubota|yano\b|host ?100|flow2|groups\.io member",
    re.IGNORECASE)

# The one public dependency that may be named.
ALLOWED = re.compile(r"radia-mcp\[modelir\]|\bradia_mcp\.modelir\b")


def _files():
    """Every file of the repository, or of an unpacked source archive, except this one."""
    try:
        names = subprocess.run(["git", "-c", "safe.directory=*", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                               cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8").split("\0")
        found = [ROOT / n for n in names if n]
    except (OSError, subprocess.CalledProcessError):
        found = [p for p in ROOT.rglob("*") if not {"__pycache__", ".git"} & set(p.parts)]
    for p in found:
        if p.is_file() and p != Path(__file__).resolve() and p.suffix != ".pyc":
            yield p


def test_no_private_terms():
    hits = []
    for p in _files():
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FORBIDDEN.search(ALLOWED.sub("", line)):
                hits.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()[:120]}")
    assert not hits, "\n".join(hits)


def test_package_is_english():
    for p in _files():
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text), p
