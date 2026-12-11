"""Command-line interface for QuantMCP OSS v1.2.0 (MIT Core)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from .installer import SUPPORTED_CLIENTS, generate_client_config, write_client_config_explicit
from .server import QuantMCPOSSServer, run_warm_benchmark


def run_stdio_self_test() -> dict:
    payloads = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "calc_black_scholes_greeks_iv", "arguments": {"spot": 100000.0, "strike": 105000.0, "tte_years": 0.25, "rate": 0.04101, "vol": 0.58}}},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "calc_funding_carry_breakeven", "arguments": {"funding_rate_per_interval": 0.00018, "interval_hours": 8.0, "rf_rate_pct": 4.101}}},
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "verify_causal_signal_shift", "arguments": {"n_bars": 240}}},
        {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "compute_deflated_sharpe", "arguments": {"observed_sharpe": 1.85, "n_obs": 504, "skewness": -0.35, "kurtosis": 4.8, "n_trials": 20}}},
        {"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "compute_sqrt_market_impact", "arguments": {"order_notional_usd": 250000.0, "adv_usd": 25000000.0, "daily_vol_pct": 3.5}}},
        {"jsonrpc": "2.0", "id": 15, "method": "tools/call", "params": {"name": "compute_kelly_leverage_curve", "arguments": {"returns": [0.014, -0.008, 0.011, 0.006, -0.012, 0.018, 0.009, -0.005, 0.013, -0.007, 0.010, -0.006], "leverage_grid": [0.0, 0.5, 1.0, 2.0, 3.0], "periods_per_year": 252.0}}},
        {"jsonrpc": "2.0", "id": 16, "method": "tools/call", "params": {"name": "compute_cash_carry_basis", "arguments": {"spot_price": 50000.0, "futures_price": 51000.0, "dte_days": 73.0}}},
    ]
    stdin_text = "\n".join(json.dumps(p, separators=(",", ":")) for p in payloads) + "\n"
    cp = subprocess.run(
        [sys.executable, "-m", "quantmcp_oss.cli", "serve"],
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    lines = [ln for ln in (cp.stdout or "").splitlines() if ln.strip()]
    resps = [json.loads(ln) for ln in lines]
    by_id = {r.get("id"): r for r in resps if "id" in r}
    tools_listed = len(by_id.get(3, {}).get("result", {}).get("tools", []))
    tools_ok = sum(1 for i in range(10, 17) if by_id.get(i, {}).get("result", {}).get("structuredContent", {}).get("ok") is True)
    ok = cp.returncode == 0 and (cp.stderr or "").strip() == "" and tools_listed == 7 and tools_ok == 7
    return {
        "ok": ok,
        "version": "1.2.0",
        "returncode": cp.returncode,
        "stderr_empty": (cp.stderr or "").strip() == "",
        "tools_listed": tools_listed,
        "tools_called_ok": tools_ok,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="quantmcp-oss", description="QuantMCP OSS — Zero-dependency offline quant research MCP server (MIT)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve", help="Run JSON-RPC 2.0 stdio MCP server")
    p_cfg = sub.add_parser("config", help="Generate safe copy-paste MCP client JSON")
    p_cfg.add_argument("--client", choices=SUPPORTED_CLIENTS, default="claude")
    p_cfg.add_argument("--write-to", default="", help="Optional explicit config file path")
    sub.add_parser("benchmark", help="Run warm latency benchmark")
    sub.add_parser("self-test", help="Run real subprocess stdio JSON-RPC E2E self-test")
    args = ap.parse_args(argv)

    if args.cmd == "serve":
        return QuantMCPOSSServer().serve_stdio()
    if args.cmd == "config":
        cfg = generate_client_config(args.client)
        if args.write_to:
            written = write_client_config_explicit(cfg, Path(args.write_to))
            cfg["written_to"] = str(written.resolve())
        print(json.dumps(cfg, indent=2))
        return 0
    if args.cmd == "benchmark":
        bm = run_warm_benchmark()
        print(json.dumps(bm, indent=2))
        return 0 if bm["ok"] else 1
    if args.cmd == "self-test":
        st = run_stdio_self_test()
        print(json.dumps(st, indent=2))
        return 0 if st["ok"] else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
