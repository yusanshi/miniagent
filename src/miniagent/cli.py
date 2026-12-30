"""CLI entry point for MiniAgent (`miniagent` bin and direct Python execution)."""

from __future__ import annotations

import argparse
from pathlib import Path

from miniagent.config import ensure_config_dir, resolve_config_path
from miniagent.ui.app import MiniAgentApp
from miniagent.ui.term_colors import maybe_enable_truecolor, query_terminal_background


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="miniagent", description="MiniAgent Coding TUI")
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Override configuration directory (defaults to ~/.miniagent for bin, $PWD/.miniagent for python).",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    invoked_via_python: bool | None = None,
) -> None:
    args = build_parser().parse_args(argv)
    config_path = resolve_config_path(
        config_dir=args.config_dir,
        invoked_via_python=invoked_via_python,
    )
    ensure_config_dir(config_path.parent)
    terminal_bg = query_terminal_background()
    maybe_enable_truecolor(terminal_bg)
    app = MiniAgentApp(config_path=config_path, terminal_bg=terminal_bg)
    app.run()


if __name__ == "__main__":
    main(invoked_via_python=True)
