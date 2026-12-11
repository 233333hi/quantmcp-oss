"""QuantMCP OSS v1.1.0 — Zero-Dependency Offline Read-Only Quantitative Research MCP Server (MIT)."""

from .math_core import (
    calc_black_scholes_greeks_iv,
    calc_funding_carry_breakeven,
    compute_deflated_sharpe,
    compute_sqrt_market_impact,
)
from .server import QuantMCPOSSServer, TOOL_DEFINITIONS

__version__ = "1.1.0"
__all__ = [
    "QuantMCPOSSServer",
    "TOOL_DEFINITIONS",
    "calc_black_scholes_greeks_iv",
    "calc_funding_carry_breakeven",
    "compute_deflated_sharpe",
    "compute_sqrt_market_impact",
    "__version__",
]
