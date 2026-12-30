"""Built-in tools available to MiniAgent."""

from __future__ import annotations

from datetime import datetime
from typing import Any

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]


def execute_tool(name: str, _arguments: str = "") -> str:
    """Execute a registered tool and return its string output."""
    if name == "get_current_time":
        return datetime.now().isoformat()
    return f"Unknown tool: {name}"
