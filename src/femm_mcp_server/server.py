"""Entry point of femm-mcp-server."""
from __future__ import annotations

from .tools import mcp


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
