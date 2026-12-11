"""Pure-stdlib quantitative finance math core for QuantMCP Pro.

Includes:
  1. Analytical Black-Scholes option pricing, Greeks (Delta, Gamma, Vega, Theta, Rho),
     exact put-call parity check (<1e-10), and safeguarded Newton-Raphson/Bisection IV solver.
  2. Two-leg Spot+Perp funding carry & basis breakeven / risk-free excess carry calculator.

Strictly research analytics ONLY — zero live trade execution.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT_2))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) * _INV_SQRT_2PI


def bs_price_and_greeks(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    vol: float,
    option_type: str = "call",
    div_yield: float = 0.0,
) -> Dict[str, float]:
    """Exact Black-Scholes-Merton price and analytical Greeks."""
    s = float(spot)
    k = float(strike)
    t = float(tte_years)
    r = float(rate)
    q = float(div_yield)
    sigma = float(vol)
    if s <= 0.0 or k <= 0.0 or t <= 0.0 or sigma <= 0.0:
        raise ValueError("spot, strike, tte_years, and vol must all be strictly positive")

    opt = option_type.strip().lower()
    if opt not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    sqrt_t = math.sqrt(t)
    disc_r = math.exp(-r * t)
    disc_q = math.exp(-q * t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t

    nd1 = _norm_cdf(d1)
    nd2 = _norm_cdf(d2)
    n_neg_d1 = _norm_cdf(-d1)
    n_neg_d2 = _norm_cdf(-d2)
    pdf_d1 = _norm_pdf(d1)

    call_price = s * disc_q * nd1 - k * disc_r * nd2
    put_price = k * disc_r * n_neg_d2 - s * disc_q * n_neg_d1
    parity_rhs = s * disc_q - k * disc_r
    parity_residual = abs((call_price - put_price) - parity_rhs)

    gamma = (disc_q * pdf_d1) / (s * sigma * sqrt_t)
    vega_full = s * disc_q * pdf_d1 * sqrt_t

    if opt == "call":
        price = call_price
        delta = disc_q * nd1
        theta_ann = (
            -(s * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * k * disc_r * nd2
            + q * s * disc_q * nd1
        )
        rho_full = k * t * disc_r * nd2
    else:
        price = put_price
        delta = -disc_q * n_neg_d1
        theta_ann = (
            -(s * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * k * disc_r * n_neg_d2
            - q * s * disc_q * n_neg_d1
        )
        rho_full = -k * t * disc_r * n_neg_d2

    return {
        "price": price,
        "call_price": call_price,
        "put_price": put_price,
        "parity_residual": parity_residual,
        "delta": delta,
        "gamma": gamma,
        "vega_per_1pct": vega_full * 0.01,
        "theta_per_day": theta_ann / 365.0,
        "rho_per_1pct": rho_full * 0.01,
        "d1": d1,
        "d2": d2,
    }


def solve_implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    option_type: str = "call",
    div_yield: float = 0.0,
    tol: float = 1e-11,
    max_iter: int = 80,
) -> float:
    """Safeguarded hybrid Newton-Raphson + Bisection implied volatility solver."""
    target = float(market_price)
    if target <= 0.0:
        raise ValueError("market_price must be strictly positive")

    lo, hi = 1e-5, 5.0
    p_lo = bs_price_and_greeks(spot, strike, tte_years, rate, lo, option_type, div_yield)["price"]
    p_hi = bs_price_and_greeks(spot, strike, tte_years, rate, hi, option_type, div_yield)["price"]
    if target < p_lo - 1e-12 or target > p_hi + 1e-12:
        raise ValueError(f"market_price {target} outside valid BS bounds [{p_lo:.6f}, {p_hi:.6f}]")

    vol = 0.5
    for _ in range(max_iter):
        res = bs_price_and_greeks(spot, strike, tte_years, rate, vol, option_type, div_yield)
        diff = res["price"] - target
        if abs(diff) < tol:
            return vol
        if diff > 0.0:
            hi = vol
        else:
            lo = vol
        vega = res["vega_per_1pct"] * 100.0
        if vega > 1e-10:
            cand = vol - diff / vega
            if lo < cand < hi:
                vol = cand
                continue
        vol = 0.5 * (lo + hi)
    return vol


def calc_black_scholes_greeks_iv(
    *,
    spot: float,
    strike: float,
    tte_years: float,
    rate: float = 0.04101,
    vol: Optional[float] = None,
    market_price: Optional[float] = None,
    option_type: str = "call",
    div_yield: float = 0.0,
) -> Dict[str, Any]:
    """Unified MCP tool handler for analytical BS price, Greeks, parity proof & IV inversion."""
    solved_iv: Optional[float] = None
    if market_price is not None and vol is None:
        solved_iv = solve_implied_volatility(
            market_price=float(market_price),
            spot=spot,
            strike=strike,
            tte_years=tte_years,
            rate=rate,
            option_type=option_type,
            div_yield=div_yield,
        )
        eff_vol = solved_iv
    else:
        eff_vol = float(vol if vol is not None else 0.60)
        if market_price is not None:
            solved_iv = solve_implied_volatility(
                market_price=float(market_price),
                spot=spot,
                strike=strike,
                tte_years=tte_years,
                rate=rate,
                option_type=option_type,
                div_yield=div_yield,
            )

    res = bs_price_and_greeks(spot, strike, tte_years, rate, eff_vol, option_type, div_yield)
    return {
        "ok": True,
        "disclaimer": "Analytical quantitative pricing research ONLY. Not financial advice.",
        "inputs": {
            "spot": float(spot),
            "strike": float(strike),
            "tte_years": float(tte_years),
            "rate": float(rate),
            "div_yield": float(div_yield),
            "option_type": option_type.lower(),
            "vol_used": round(eff_vol, 8),
        },
        "solved_implied_vol": round(solved_iv, 8) if solved_iv is not None else None,
        "price": round(res["price"], 8),
        "call_price": round(res["call_price"], 8),
        "put_price": round(res["put_price"], 8),
        "put_call_parity_residual": res["parity_residual"],
        "greeks": {
            "delta": round(res["delta"], 8),
            "gamma": round(res["gamma"], 10),
            "vega_per_1pct": round(res["vega_per_1pct"], 8),
            "theta_per_day": round(res["theta_per_day"], 8),
            "rho_per_1pct": round(res["rho_per_1pct"], 8),
        },
    }


def calc_funding_carry_breakeven(
    *,
    funding_rate_per_interval: float,
    interval_hours: float = 8.0,
    entry_fee_bps: float = 5.0,
    exit_fee_bps: float = 5.0,
    slippage_bps: float = 3.0,
    spot_perp_basis_bps: float = 0.0,
    rf_rate_pct: float = 4.101,
    notional_usd: float = 10000.0,
) -> Dict[str, Any]:
    """Compute exact two-leg delta-neutral perpetual funding carry APR, breakeven time & T-Bill excess."""
    ih = float(interval_hours)
    if ih <= 0.0:
        raise ValueError("interval_hours must be > 0")
    rate = float(funding_rate_per_interval)
    intervals_per_year = 8760.0 / ih
    gross_apr_pct = rate * intervals_per_year * 100.0
    abs_gross_apr_pct = abs(gross_apr_pct)

    # Two-leg spot+perp round-trip execution friction (entry + exit + slippage on BOTH legs)
    round_trip_cost_bps = 2.0 * (float(entry_fee_bps) + float(exit_fee_bps) + float(slippage_bps))
    # Positive basis helps short-perp/long-spot entry; negative basis helps long-perp/short-spot
    basis_edge_bps = float(spot_perp_basis_bps) if rate >= 0.0 else -float(spot_perp_basis_bps)
    net_entry_cost_bps = max(0.0, round_trip_cost_bps - max(0.0, basis_edge_bps))

    rate_bps_per_hour = (abs(rate) * 10000.0) / ih
    breakeven_hours = (net_entry_cost_bps / rate_bps_per_hour) if rate_bps_per_hour > 1e-12 else float("inf")
    breakeven_days = breakeven_hours / 24.0 if math.isfinite(breakeven_hours) else None

    cost_drag_14d_apr = (round_trip_cost_bps / 100.0) * (365.0 / 14.0)
    cost_drag_30d_apr = (round_trip_cost_bps / 100.0) * (365.0 / 30.0)
    net_14d_apr = abs_gross_apr_pct - cost_drag_14d_apr + (basis_edge_bps / 100.0) * (365.0 / 14.0)
    net_30d_apr = abs_gross_apr_pct - cost_drag_30d_apr + (basis_edge_bps / 100.0) * (365.0 / 30.0)
    excess_30d_over_rf = net_30d_apr - float(rf_rate_pct)
    projected_30d_usd = float(notional_usd) * (net_30d_apr / 100.0) * (30.0 / 365.0)

    structure = "Long Spot / Short Perp (collect positive funding)" if rate >= 0.0 else "Short Spot / Long Perp (collect negative funding)"
    return {
        "ok": True,
        "disclaimer": "Delta-neutral carry breakeven research calculation ONLY. Not financial advice.",
        "structure": structure,
        "funding_rate_per_interval": rate,
        "interval_hours": ih,
        "gross_annualized_apr_pct": round(gross_apr_pct, 4),
        "two_leg_round_trip_cost_bps": round(round_trip_cost_bps, 2),
        "net_entry_cost_bps": round(net_entry_cost_bps, 2),
        "breakeven_hours": round(breakeven_hours, 2) if math.isfinite(breakeven_hours) else None,
        "breakeven_days": round(breakeven_days, 2) if breakeven_days is not None else None,
        "net_14d_annualized_apr_pct": round(net_14d_apr, 3),
        "net_30d_annualized_apr_pct": round(net_30d_apr, 3),
        "rf_rate_pct": round(float(rf_rate_pct), 4),
        "excess_30d_over_tbill_apr_pct": round(excess_30d_over_rf, 3),
        "projected_30d_net_usd": round(projected_30d_usd, 2),
        "notional_usd": round(float(notional_usd), 2),
    }
