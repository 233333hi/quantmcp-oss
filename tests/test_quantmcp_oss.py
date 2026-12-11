"""Isolated standalone tests for QuantMCP OSS (MIT Core)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from quantmcp_oss.installer import generate_client_config, write_client_config_explicit
from quantmcp_oss.math_core import calc_black_scholes_greeks_iv, calc_funding_carry_breakeven
from quantmcp_oss.server import run_warm_benchmark

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_black_scholes_parity_iv_and_carry_math() -> None:
    c = calc_black_scholes_greeks_iv(spot=100000.0, strike=105000.0, tte_years=0.25, rate=0.04101, vol=0.58, option_type="call")
    assert c["ok"] is True
    assert c["put_call_parity_residual"] < 1e-10
    inv = calc_black_scholes_greeks_iv(spot=100000.0, strike=105000.0, tte_years=0.25, rate=0.04101, market_price=c["price"], option_type="call")
    assert inv["solved_implied_vol"] is not None
    assert abs(inv["solved_implied_vol"] - 0.58) < 1e-7

    cf = calc_funding_carry_breakeven(funding_rate_per_interval=0.00018, interval_hours=8.0, rf_rate_pct=4.101)
    assert cf["ok"] is True
    assert cf["gross_annualized_apr_pct"] > 15.0
    assert cf["breakeven_days"] > 0.0


def test_real_subprocess_stdio_jsonrpc_and_errors() -> None:
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "calc_black_scholes_greeks_iv", "arguments": {"spot": 100.0, "strike": 100.0, "tte_years": 0.5, "rate": 0.04, "vol": 0.3}}}),
        json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "calc_funding_carry_breakeven", "arguments": {}}}),
        json.dumps({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "verify_causal_signal_shift", "arguments": {"n_bars": 200}}}),
        json.dumps({"jsonrpc": "2.0", "id": 98, "method": "tools/call", "params": {"name": "nonexistent", "arguments": {}}}),
        json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "calc_black_scholes_greeks_iv", "arguments": {"spot": 100.0}}}),
        "{broken-json",
    ]
    cp = subprocess.run(
        [sys.executable, "-m", "quantmcp_oss.cli", "serve"],
        cwd=str(REPO_ROOT),
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert cp.returncode == 0 and cp.stderr.strip() == ""
    resps = [json.loads(ln) for ln in cp.stdout.splitlines() if ln.strip()]
    by_id = {r.get("id"): r for r in resps if r.get("id") is not None}
    assert len(by_id[2]["result"]["tools"]) == 3
    assert by_id[10]["result"]["structuredContent"]["put_call_parity_residual"] < 1e-10
    assert by_id[11]["result"]["structuredContent"]["ok"] is True
    assert by_id[12]["result"]["structuredContent"]["zero_lookahead_passed"] is True
    assert by_id[98]["error"]["code"] == -32601
    assert by_id[99]["error"]["code"] == -32602
    assert any(r.get("error", {}).get("code") == -32700 for r in resps)


def test_warm_benchmark_and_safe_config_generator(tmp_path: Path) -> None:
    bm = run_warm_benchmark()
    assert bm["ok"] is True and bm["tools_benchmarked"] == 3 and bm["warm_max_ms"] < 5.0
    for client in ("claude", "cursor", "antigravity", "generic"):
        cfg = generate_client_config(client, portable_cwd="/path/to/quantmcp-oss")
        assert "quantmcp-oss" in cfg["mcpServers"]
        assert cfg["mcpServers"]["quantmcp-oss"]["env"]["QUANTMCP_READ_ONLY"] == "1"
    out = write_client_config_explicit(generate_client_config("cursor"), tmp_path / "mcp.json")
    assert out.is_file() and "quantmcp-oss" in json.loads(out.read_text(encoding="utf-8"))["mcpServers"]


def test_cli_self_test_subprocess() -> None:
    cp = subprocess.run([sys.executable, "-m", "quantmcp_oss.cli", "self-test"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
    assert cp.returncode == 0, cp.stderr
    st = json.loads(cp.stdout)
    assert st["ok"] is True and st["tools_listed"] == 3 and st["tools_called_ok"] == 3
