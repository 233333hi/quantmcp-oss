"""QuantMCP OSS — Zero-Dependency Offline Read-Only Quantitative Research MCP Server (MIT)."""

from .math_core import calc_black_scholes_greeks_iv, calc_funding_carry_breakeven
from .server import QuantMCPOSSServer, TOOL_DEFINITIONS

__version__ = "1.0.0"
__all__ = [
    "QuantMCPOSSServer",
    "TOOL_DEFINITIONS",
    "calc_black_scholes_greeks_iv",
    "calc_funding_carry_breakeven",
    "__version__",
]
