"""Configuration loading and config directory resolution for MiniAgent."""

from __future__ import annotations

import sys
import tomllib
from dataclasses import dataclass
from importlib import resources
from importlib.abc import Traversable
from pathlib import Path

CONFIG_DIR_NAME = ".miniagent"
CONFIG_FILE_NAME = "config.toml"


@dataclass(slots=True)
class AgentConfig:
    model: str
    base_url: str
    api_key: str
    model_reasoning_effort: str | None = None


def is_invoked_via_python(argv0: str | None = None) -> bool:
    """Return True when launched via python (`python -m ...`, `python .../main.py`, `-c`),
    and False when launched via the installed `miniagent` console script.
    """
    program = sys.argv[0] if argv0 is None else argv0
    if not program or program in {"-m", "-c"}:
        return True
    return program.endswith(".py")


def resolve_config_dir(
    *,
    invoked_via_python: bool | None = None,
    argv0: str | None = None,
    cwd: Path | None = None,
    home: Path | None = None,
) -> Path:
    """Resolve the active MiniAgent configuration directory.

    - Invoked via `python` (`python -m miniagent` / `python .../main.py`): `$PWD/.miniagent`
    - Invoked via `miniagent` bin: `~/.miniagent`
    """
    use_cwd = (
        is_invoked_via_python(argv0)
        if invoked_via_python is None
        else invoked_via_python
    )
    base_dir = (cwd or Path.cwd()) if use_cwd else (home or Path.home())
    return base_dir / CONFIG_DIR_NAME


def resolve_config_path(
    *,
    config_dir: Path | None = None,
    invoked_via_python: bool | None = None,
    argv0: str | None = None,
    cwd: Path | None = None,
    home: Path | None = None,
) -> Path:
    """Return the path to `config.toml` inside the resolved config directory."""
    directory = (
        config_dir
        if config_dir is not None
        else resolve_config_dir(
            invoked_via_python=invoked_via_python,
            argv0=argv0,
            cwd=cwd,
            home=home,
        )
    )
    return directory / CONFIG_FILE_NAME


def _copy_traversable(src: Traversable, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for child in src.iterdir():
        if child.name in {".gitkeep", "__pycache__"}:
            continue
        target = dst / child.name
        if child.is_dir():
            _copy_traversable(child, target)
        else:
            target.write_bytes(child.read_bytes())


def ensure_config_dir(config_dir: Path) -> bool:
    """Initialize *config_dir* from bundled defaults if it does not exist or is empty.

    Returns True if defaults were copied, False if *config_dir* already contains files.
    """
    if config_dir.exists() and any(config_dir.iterdir()):
        return False

    defaults_root = resources.files("miniagent").joinpath("defaults")
    _copy_traversable(defaults_root, config_dir)
    (config_dir / "skills").mkdir(parents=True, exist_ok=True)
    return True


def load_config(config_path: Path | None = None) -> AgentConfig:
    """Load MiniAgent configuration from a TOML file."""
    path = config_path if config_path is not None else resolve_config_path()
    with path.open("rb") as f:
        raw = tomllib.load(f)

    effort = raw.get("model_reasoning_effort")
    if isinstance(effort, str):
        effort = effort.strip() or None
    else:
        effort = None

    return AgentConfig(
        model=raw["model"],
        base_url=raw["base_url"],
        api_key=raw["api_key"],
        model_reasoning_effort=effort,
    )
