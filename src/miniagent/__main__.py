"""Allow launching MiniAgent via `python -m miniagent` (uses $PWD/.miniagent)."""

from __future__ import annotations

from miniagent.cli import main

if __name__ == "__main__":
    main(invoked_via_python=True)
