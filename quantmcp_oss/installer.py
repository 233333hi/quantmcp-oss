"""Safe MCP client config generator for QuantMCP OSS (Claude Desktop / Cursor / Antigravity / Generic)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

SUPPORTED_CLIENTS = ("claude", "cursor", "antigravity", "generic")

CLIENT_NOTES: Dict[str, str] = {
    "claude": "Paste into Claude Desktop `claude_desktop_config.json` -> `mcpServers`.",
    "cursor": "Paste into Cursor `.cursor/mcp.json` or global `~/.cursor/mcp.json`.",
    "antigravity": "Paste into Antigravity `mcp_config.json` -> `mcpServers`.",
    "generic": "Standard JSON-RPC 2.0 stdio MCP server definition.",
}


def generate_client_config(
    client: str = "claude",
    *,
    python_exe: Optional[str] = None,
    working_dir: Optional[Path] = None,
    portable_cwd: Optional[str] = None,
    server_name: str = "quantmcp-oss",
) -> Dict[str, Any]:
    cli = (client or "claude").strip().lower()
    if cli not in SUPPORTED_CLIENTS:
        raise ValueError(f"Unsupported client '{client}'. Choose one of: {', '.join(SUPPORTED_CLIENTS)}")
    py = python_exe or sys.executable
    cwd = portable_cwd if portable_cwd is not None else str((working_dir or Path(__file__).resolve().parent.parent).resolve())
    return {
        "client": cli,
        "note": CLIENT_NOTES[cli],
        "mcpServers": {
            server_name: {
                "command": py,
                "args": ["-m", "quantmcp_oss.cli", "serve"],
                "cwd": cwd,
                "env": {"PYTHONUTF8": "1", "QUANTMCP_READ_ONLY": "1"},
            }
        },
    }


def write_client_config_explicit(config: Dict[str, Any], write_to: Path) -> Path:
    target = Path(write_to)
    existing: Dict[str, Any] = {}
    if target.is_file():
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            existing = raw
    servers = existing.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    servers.update(config.get("mcpServers") or {})
    existing["mcpServers"] = servers
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
