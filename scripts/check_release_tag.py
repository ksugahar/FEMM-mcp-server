"""Fail unless the release tag equals v<package version>."""
import re
import sys
from pathlib import Path

tag = sys.argv[1]
text = Path(__file__).resolve().parents[1].joinpath("src/femm_mcp_server/__init__.py").read_text(encoding="utf-8")
version = re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)
if tag != f"v{version}":
    sys.exit(f"tag {tag} does not match package version {version}")
print(f"tag {tag} matches version {version}")
