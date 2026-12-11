# QuantMCP OSS — Offline Zero-Lookahead Quantitative Research MCP Server

[![QuantMCP Glama MCP Server](https://glama.ai/mcp/servers/233333hi/quantmcp-oss/badge)](https://glama.ai/mcp/servers/233333hi/quantmcp-oss)

![QuantMCP Banner](docs/assets/quantmcp-github-og-1280x640.png)

![QuantMCP Live Demo](docs/assets/quantmcp_demo.gif)

> **Strictly read-only quantitative research & analytics software.** Zero live order execution, zero exchange API keys, zero telemetry. Not financial or investment advice.

Connect **Claude Desktop, Cursor, Antigravity, or Codex** directly to deterministic, sub-millisecond quantitative math over **JSON-RPC 2.0 stdio MCP** — with **zero external runtime dependencies** (100% pure Python stdlib).

- **Try Live in Browser (Zero Install):** [QuantMCP Interactive JSON-RPC Sandbox](https://caliperdev.site/playgrounds/quantmcp_live_sandbox.html)
- **Official Storefront:** [CaliperDev (`caliperdev.site`)](https://caliperdev.site/)

## Verified Capabilities & Benchmarks

| Metric | Verified Result | Notes |
|---|---:|---|
| **Black-Scholes Put-Call Parity** | **`< 1e-10`** | Pure-stdlib `math.erf` + Newton/Bisection IV (`< 1e-8`) |
| **Warm Tool Dispatch (Pro 10-Tool)** | **`0.0056 ms` p50 / `0.0141 ms` max** | `350x` faster than `< 5 ms` SLA |
| **Causality Enforcement** | **Dual Prefix + `+/-50%` Future-Shock** | Catches 1-bar lookahead leakage immediately |
| **Execution Safety Posture** | **0 Live Trade Execution Tools** | `QUANTMCP_READ_ONLY=1` · zero network upload |

## 30-Second Quickstart

```bash
pip install -e .

# 1. Run real subprocess stdio JSON-RPC 2.0 E2E self-test
python -m quantmcp_oss.cli self-test

# 2. Run warm latency benchmark
python -m quantmcp_oss.cli benchmark

# 3. Print safe copy-paste MCP config for Claude Desktop / Cursor / Antigravity
python -m quantmcp_oss.cli config --client claude
```

## MIT Core vs QuantMCP Pro (10-Tool Institutional Pack)

![QuantMCP Pro Feature Card](docs/assets/quantmcp-feature-1200x675.png)

| Capability | QuantMCP OSS (MIT — Free) | QuantMCP Pro (`$39` Indie / `$99` Pro / `$249` Desk) |
|---|:---:|:---:|
| Black-Scholes Pricing, Analytical Greeks & IV Inverter (`<1e-10` parity) | Included | Included |
| Two-Leg Spot+Perp Funding Carry Breakeven + US T-Bill Excess Carry | Included | Included |
| Dual Zero-Lookahead Causality Proof | EMA Demo | **Full 18 AlphaPulse OSS + Pro Strategies** |
| Head-to-Head 15-Strategy Benchmark + Correlation Matrix + Risk-Parity | - | **Included (`compare_15_strategies`)** |
| Live Cached Funding Arb, L2 Slippage, Cointegration Pairs, DeFi Yields & GPU Spot Scanners | - | **Included (5 Live Read-Only Scanners)** |
| Offline `QMCP` Ed25519 Commercial License + Paper-Industrial HTML Sheet | - | **Included** |

- **Get QuantMCP Pro ($39 Indie · $99 Pro · $249 Desk):** [https://caliperdev.site/pricing.html](https://caliperdev.site/pricing.html) · [https://lllooo165.itch.io/quantmcp-pro](https://lllooo165.itch.io/quantmcp-pro)
- **Explore All CaliperDev Products & Sandboxes:** [https://caliperdev.site/](https://caliperdev.site/)

## License

MIT License — see [LICENSE](LICENSE).
