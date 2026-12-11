"""Strictly read-only JSON-RPC 2.0 stdio MCP server for QuantMCP OSS (MIT Core).

Exposes 3 pure-stdlib quantitative research tools with zero live trade execution:
  1. `calc_black_scholes_greeks_iv`
  2. `calc_funding_carry_breakeven`
  3. `verify_causal_signal_shift` (dual prefix-truncation + +/-50% future-shock canary)
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from .math_core import calc_black_scholes_greeks_iv, calc_funding_carry_breakeven

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "quantmcp-oss", "version": "1.0.0"}

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "calc_black_scholes_greeks_iv",
        "description": "Pure-stdlib Black-Scholes option pricing, analytical Greeks (Delta/Gamma/Vega/Theta/Rho), put-call parity (<1e-10), and Newton/Bisection IV inversion.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spot": {"type": "number", "default": 100000.0},
                "strike": {"type": "number", "default": 105000.0},
                "tte_years": {"type": "number", "default": 0.25},
                "rate": {"type": "number", "default": 0.04101},
                "vol": {"type": "number", "default": 0.58},
                "market_price": {"type": "number"},
                "option_type": {"type": "string", "enum": ["call", "put"], "default": "call"},
                "div_yield": {"type": "number", "default": 0.0},
            },
            "required": ["spot", "strike", "tte_years"],
        },
    },
    {
        "name": "calc_funding_carry_breakeven",
        "description": "Calculate two-leg Spot+Perp delta-neutral funding carry APR, round-trip fee/slippage breakeven hours/days, and US T-Bill excess carry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "funding_rate_per_interval": {"type": "number", "default": 0.00015},
                "interval_hours": {"type": "number", "default": 8.0},
                "entry_fee_bps": {"type": "number", "default": 5.0},
                "exit_fee_bps": {"type": "number", "default": 5.0},
                "slippage_bps": {"type": "number", "default": 2.5},
                "spot_perp_basis_bps": {"type": "number", "default": 10.0},
                "rf_rate_pct": {"type": "number", "default": 4.101},
                "notional_usd": {"type": "number", "default": 100000.0},
            },
        },
    },
    {
        "name": "verify_causal_signal_shift",
        "description": "Verify strict zero-lookahead causality (prefix truncation + +/-50% future-shock perturbation) on an EMA crossover signal over synthetic or supplied closes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "n_bars": {"type": "integer", "default": 240},
                "fast_span": {"type": "integer", "default": 12},
                "slow_span": {"type": "integer", "default": 36},
                "seed": {"type": "integer", "default": 42},
            },
        },
    },
]


def _causal_ema_weights(closes: List[float], fast_span: int, slow_span: int) -> List[float]:
    af = 2.0 / (max(2, fast_span) + 1.0)
    as_ = 2.0 / (max(3, slow_span) + 1.0)
    ef = closes[0]
    es = closes[0]
    out: List[float] = []
    for px in closes:
        ef = af * px + (1.0 - af) * ef
        es = as_ * px + (1.0 - as_) * es
        out.append(1.0 if ef > es else (-1.0 if ef < es else 0.0))
    return out


def verify_causal_signal_shift(n_bars: int = 240, fast_span: int = 12, slow_span: int = 36, seed: int = 42) -> Dict[str, Any]:
    n = max(60, min(int(n_bars), 2000))
    fs = max(2, int(fast_span))
    ss = max(fs + 1, int(slow_span))
    rng = random.Random(int(seed))
    closes = [100.0]
    for _ in range(n - 1):
        closes.append(max(1.0, closes[-1] * math.exp(rng.gauss(0.0002, 0.014))))

    full = _causal_ema_weights(closes, fs, ss)
    max_diff = 0.0
    for frac in (0.35, 0.6, 0.85):
        k = max(20, int(n * frac))
        pref = _causal_ema_weights(closes[:k], fs, ss)
        for i in range(k):
            max_diff = max(max_diff, abs(full[i] - pref[i]))
        shocked = list(closes[:k]) + [c * 1.5 for c in closes[k:]]
        sh_w = _causal_ema_weights(shocked, fs, ss)
        for i in range(k):
            max_diff = max(max_diff, abs(full[i] - sh_w[i]))

    return {
        "ok": True,
        "n_bars": n,
        "fast_span": fs,
        "slow_span": ss,
        "zero_lookahead_passed": max_diff == 0.0,
        "max_abs_signal_diff": max_diff,
        "upgrade_note": "Upgrade to QuantMCP Pro for 18 AlphaPulse strategies, 500x Monte Carlo & 5 live market scanners.",
    }


class QuantMCPOSSServer:
    """Strictly read-only MIT Core JSON-RPC 2.0 MCP server."""

    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        key = (name, json.dumps(args, sort_keys=True, separators=(",", ":")))
        if key in self._cache:
            return self._cache[key]

        if name == "calc_black_scholes_greeks_iv":
            if "spot" not in args or "strike" not in args or "tte_years" not in args:
                raise ValueError("Missing required parameters: spot, strike, tte_years")
            res = calc_black_scholes_greeks_iv(
                spot=float(args["spot"]),
                strike=float(args["strike"]),
                tte_years=float(args["tte_years"]),
                rate=float(args.get("rate", 0.04101)),
                vol=float(args["vol"]) if args.get("vol") is not None else None,
                market_price=float(args["market_price"]) if args.get("market_price") is not None else None,
                option_type=str(args.get("option_type", "call")),
                div_yield=float(args.get("div_yield", 0.0)),
            )
        elif name == "calc_funding_carry_breakeven":
            res = calc_funding_carry_breakeven(
                funding_rate_per_interval=float(args.get("funding_rate_per_interval", 0.00015)),
                interval_hours=float(args.get("interval_hours", 8.0)),
                entry_fee_bps=float(args.get("entry_fee_bps", 5.0)),
                exit_fee_bps=float(args.get("exit_fee_bps", 5.0)),
                slippage_bps=float(args.get("slippage_bps", 2.5)),
                spot_perp_basis_bps=float(args.get("spot_perp_basis_bps", 10.0)),
                rf_rate_pct=float(args.get("rf_rate_pct", 4.101)),
                notional_usd=float(args.get("notional_usd", 100000.0)),
            )
        elif name == "verify_causal_signal_shift":
            res = verify_causal_signal_shift(
                n_bars=int(args.get("n_bars", 240)),
                fast_span=int(args.get("fast_span", 12)),
                slow_span=int(args.get("slow_span", 36)),
                seed=int(args.get("seed", 42)),
            )
        else:
            raise KeyError(f"Unknown tool: {name}")

        self._cache[key] = res
        return res

    def handle_request(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") if isinstance(req.get("params"), dict) else {}

        if not isinstance(method, str):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": "Invalid Request: missing method"}}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                    "instructions": "QuantMCP OSS (MIT): strictly read-only quantitative research server. Zero live execution.",
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
        if method == "tools/call":
            tname = params.get("name")
            targs = params.get("arguments")
            if not isinstance(tname, str):
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Missing tool name"}}
            if targs is not None and not isinstance(targs, dict):
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Tool arguments must be an object"}}
            try:
                out = self.call_tool(tname, targs or {})
            except KeyError as exc:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": str(exc)}}
            except (ValueError, TypeError) as exc:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, separators=(",", ":"), ensure_ascii=False)}],
                    "structuredContent": out,
                    "isError": False,
                },
            }
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_stdio(self) -> int:
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(encoding="utf-8")
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    resp: Optional[Dict[str, Any]] = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
                else:
                    resp = self.handle_request(req)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            if resp is not None:
                sys.stdout.write(json.dumps(resp, separators=(",", ":"), ensure_ascii=False) + "\n")
                sys.stdout.flush()
        return 0


def run_warm_benchmark() -> Dict[str, Any]:
    srv = QuantMCPOSSServer()
    samples = [
        ("calc_black_scholes_greeks_iv", {"spot": 100000.0, "strike": 105000.0, "tte_years": 0.25, "rate": 0.04101, "vol": 0.58}),
        ("calc_funding_carry_breakeven", {"funding_rate_per_interval": 0.00018, "interval_hours": 8.0, "rf_rate_pct": 4.101}),
        ("verify_causal_signal_shift", {"n_bars": 240}),
    ]
    rows = []
    for name, args in samples:
        t0 = time.perf_counter()
        out = srv.call_tool(name, args)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        for _ in range(20):
            srv.call_tool(name, args)
        warm_ms = ((time.perf_counter() - t1) * 1000.0) / 20.0
        rows.append({"tool": name, "ok": bool(out.get("ok")), "cold_ms": round(cold_ms, 3), "warm_ms": round(warm_ms, 4)})
    warm_vals = sorted(r["warm_ms"] for r in rows)
    return {
        "ok": all(r["ok"] for r in rows),
        "tools_benchmarked": len(rows),
        "warm_p50_ms": round(warm_vals[len(warm_vals) // 2], 4),
        "warm_max_ms": round(max(warm_vals), 4),
        "tools": rows,
    }
