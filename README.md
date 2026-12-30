# MiniAgent

A lightweight interactive Coding Agent TUI built with Python and Textual.

## Installation

```bash
./scripts/install.sh
```

## Configuration

On startup, if the active config directory does not exist or is empty, MiniAgent automatically initializes it from the bundled template (`src/miniagent/defaults/`):

- Running via installed `miniagent` command: `~/.miniagent/config.toml`
- Running via `python` (`python -m miniagent` or `python .../cli.py`): `$PWD/.miniagent/config.toml`

Fill in `api_key` in the generated `config.toml` before sending requests.

## Usage

```bash
# Installed CLI (uses ~/.miniagent)
miniagent

# Module invocation (uses $PWD/.miniagent)
python3 -m miniagent
```

## Testing

```bash
python3 -m unittest discover -s tests -v
```
