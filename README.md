# QuantMCP OSS v1.1.0: Offline Zero-Lookahead Quantitative Research MCP Server

[![quantmcp-oss MCP server](https://glama.ai/mcp/servers/233333hi/quantmcp-oss/badge)](https://glama.ai/mcp/servers/233333hi/quantmcp-oss)

![QuantMCP Banner](docs/assets/quantmcp-github-og-1280x640.png)

![QuantMCP Live Demo](docs/assets/quantmcp_demo.gif)

> **Strictly read-only quantitative research & analytics software.** Zero live order execution, zero exchange API keys, zero telemetry. Not financial advice.

LLMs are notoriously unreliable when doing Black-Scholes Greeks, implied-volatility inversion, Deflated Sharpe overfitting math, or Almgren-Chriss market impact in their head. QuantMCP OSS v1.1.0 wires **Claude Desktop, Cursor, Antigravity, or Codex** over local **JSON-RPC 2.0 stdio MCP** to **5 deterministic pure-Python stdlib quant tools** (`0` external runtime dependencies).

- **Try Live in Browser (Zero Install):** [QuantMCP Interactive JSON-RPC Sandbox](https://caliperdev.site/playgrounds/quantmcp_live_sandbox.html)
- **Glama MCP Listing:** [https://glama.ai/mcp/servers/233333hi/quantmcp-oss](https://glama.ai/mcp/servers/233333hi/quantmcp-oss)
- **Official Storefront:** [CaliperDev (`caliperdev.site`)](https://caliperdev.site/)

## Verified Capabilities & Benchmarks

| Metric | Verified Result | Notes |
|---|---:|---|
| **Black-Scholes Put-Call Parity** | **`< 1e-10`** | Pure-stdlib `math.erf` + Newton/Bisection IV (`< 1e-8`) |
| **Deflated Sharpe (`compute_deflated_sharpe`)** | **Mertens `sigma_SR` + `DSR <= PSR(0)`** | Bailey & Lopez de Prado multi-trial overfitting & `MinTRL` |
| **Square-Root Market Impact (`compute_sqrt_market_impact`)** | **Almgren-Chriss + AUM Break-Even** | Strictly monotone in order size `Q`, 5-tier capacity curve |
| **Warm Tool Dispatch (Pro 14-Tool)** | **`< 0.05 ms` warm max** | Well under `< 2 ms` SLA across all 14 tools |
| **Causality Enforcement** | **Dual Prefix + `+/-50%` Future-Shock** | Catches 1-bar lookahead leakage immediately |
| **Execution Safety Posture** | **0 Live Trade Execution Tools** | `QUANTMCP_READ_ONLY=1` · zero network upload |

## 30-Second Quickstart

```bash
pip install -e .

# 1. Run real subprocess stdio JSON-RPC 2.0 E2E self-test (5/5 MIT tools)
python -m quantmcp_oss.cli self-test

# 2. Run warm latency benchmark
python -m quantmcp_oss.cli benchmark

# 3. Print safe copy-paste MCP config for Claude Desktop / Cursor / Antigravity
python -m quantmcp_oss.cli config --client claude
```

## MIT Core (5 Tools) vs QuantMCP Pro v1.1.0 (14-Tool Pack)

![QuantMCP Pro Feature Card](docs/assets/quantmcp-feature-1200x675.png)

| Capability | QuantMCP OSS v1.1.0 (MIT, Free) | QuantMCP Pro v1.1.0 (`$39` Indie / `$99` Pro / `$249` Desk) |
|---|:---:|:---:|
| Black-Scholes Pricing, Analytical Greeks & IV Inverter (`<1e-10` parity) | Included | Included |
| Two-Leg Spot+Perp Funding Carry Breakeven + US T-Bill Excess Carry | Included | Included |
| Deflated Sharpe Ratio (`DSR`, `PSR(0)`, Mertens `sigma_SR`, `MinTRL`) | Included | Included |
| Almgren-Chriss Square-Root Market Impact & AUM Capacity Break-Even | Included | Included |
| Lo-MacKinlay Variance-Ratio `VR(q)` / `Z*(q)` Regime Classifier (`VR(1)==1.0`) | No | **Included (`compute_variance_ratio_regime`)** |
| Normal vs Stress-Tail Correlation & Co-Crash `P(Y<=q10 \| X<=q10)` | No | **Included (`compute_tail_coexceedance`)** |
| Dual Zero-Lookahead Causality Proof | EMA Demo | **Full 18 AlphaPulse OSS + Pro Strategies** |
| Head-to-Head 15-Strategy Benchmark + Correlation Matrix + Risk-Parity | No | **Included (`compare_15_strategies`)** |
| Live Cached Funding Arb, L2 Slippage, Cointegration Pairs, DeFi Yields & GPU Spot Scanners | No | **Included (5 Live Read-Only Scanners)** |
| Offline `QMCP` Ed25519 Commercial License + Offline HTML Capabilities Sheet | No | **Included** |

- **Direct Checkout (itch.io, $39 Indie / $99 Pro / $249 Desk):** [https://lllooo165.itch.io/quantmcp-pro](https://lllooo165.itch.io/quantmcp-pro)
- **Official Storefront & Pricing:** [https://caliperdev.site/pricing.html](https://caliperdev.site/pricing.html)

## License

MIT License (see [LICENSE](LICENSE)).
