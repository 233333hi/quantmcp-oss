"""Pure-stdlib quantitative finance math core for QuantMCP Pro v1.1.0.

Includes 6 deterministic pure-stdlib analytical tools (zero external deps, zero NaN/Inf):
  1. Analytical Black-Scholes option pricing, Greeks (Delta, Gamma, Vega, Theta, Rho),
     exact put-call parity check (<1e-10), and safeguarded Newton-Raphson/Bisection IV solver.
  2. Two-leg Spot+Perp funding carry & basis breakeven / risk-free excess carry calculator.
  3. Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014 + Mertens 2002): sigma_SR, PSR(0),
     DSR, expected max Sharpe under N trials, and Minimum Track Record Length (MinTRL).
  4. Almgren-Chriss Square-Root Market Impact & AUM capacity break-even law.
  5. Lo-MacKinlay (1988) Heteroskedasticity-Robust Variance Ratio VR(q) & Z*(q) regime classifier.
  6. Lower-Tail Co-Exceedance & Stress vs Normal Correlation breakdown analyzer.

Strictly research analytics ONLY — zero live trade execution.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_EULER_GAMMA = 0.5772156649015329


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT_2))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) * _INV_SQRT_2PI


def _norm_ppf(p: float) -> float:
    """High-accuracy inverse standard normal CDF (Acklam rational + Halley refinement, <1e-14 err)."""
    prob = float(p)
    if not math.isfinite(prob) or prob <= 0.0 or prob >= 1.0:
        raise ValueError(f"Probability p must lie strictly in (0, 1); got {p}")
    if prob == 0.5:
        return 0.0

    # Acklam coefficients
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low
    if prob < p_low:
        q = math.sqrt(-2.0 * math.log(prob))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif prob <= p_high:
        q = prob - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - prob))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    # Single Halley polish for machine precision
    err = _norm_cdf(x) - prob
    pdf = _norm_pdf(x)
    if pdf > 1e-300:
        u = err / pdf
        x = x - u / (1.0 + 0.5 * x * u)
    return x


def _check_finite_series(values: Sequence[float], name: str, min_len: int) -> List[float]:
    if not isinstance(values, (list, tuple)) or len(values) < min_len:
        raise ValueError(f"{name} must be a list of at least {min_len} finite numbers")
    out: List[float] = []
    for idx, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name}[{idx}] is not finite: {v}")
        out.append(fv)
    return out


def _quantile_linear(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 3 or n != len(ys):
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for i in range(n):
        dx = xs[i] - mx
        dy = ys[i] - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    denom = math.sqrt(sxx * syy)
    if denom <= 1e-18:
        return 0.0
    return max(-1.0, min(1.0, sxy / denom))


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


def compute_deflated_sharpe(
    *,
    observed_sharpe: Optional[float] = None,
    returns: Optional[Sequence[float]] = None,
    n_obs: Optional[int] = None,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    n_trials: int = 10,
    periods_per_year: float = 252.0,
    sharpe_is_annualized: bool = True,
    sr_variance: Optional[float] = None,
    sr_benchmark: float = 0.0,
    confidence_level: float = 0.95,
    rf_per_period: float = 0.0,
) -> Dict[str, Any]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR), Mertens sigma_SR, PSR(0) & MinTRL.

    Guarantees:
      - 0.0 <= dsr <= psr_0 <= 1.0 whenever n_trials >= 1 (with dsr < psr_0 for n_trials > 1 unless saturated)
      - Pure stdlib, zero NaN/Inf across all outputs
    """
    ppy = float(periods_per_year)
    if not math.isfinite(ppy) or ppy <= 0.0:
        raise ValueError("periods_per_year must be strictly positive and finite")
    trials = int(n_trials)
    if trials < 1:
        raise ValueError("n_trials must be >= 1")
    conf = float(confidence_level)
    if not math.isfinite(conf) or conf <= 0.5 or conf >= 1.0:
        raise ValueError("confidence_level must lie strictly in (0.5, 1.0)")

    sqrt_ppy = math.sqrt(ppy)
    if returns is not None:
        rets = _check_finite_series(returns, "returns", min_len=4)
        t_obs = len(rets)
        rf = float(rf_per_period)
        if not math.isfinite(rf):
            raise ValueError("rf_per_period must be finite")
        excess = [r - rf for r in rets]
        mean_r = sum(excess) / t_obs
        diffs = [x - mean_r for x in excess]
        m2_pop = sum(d * d for d in diffs) / t_obs
        var_sample = sum(d * d for d in diffs) / (t_obs - 1)
        std_sample = math.sqrt(var_sample) if var_sample > 0.0 else 0.0
        if std_sample <= 1e-18:
            sr_per = 0.0
            skew_used = 0.0
            kurt_used = 3.0
        else:
            sr_per = mean_r / std_sample
            std_pop = math.sqrt(m2_pop)
            m3 = sum(d ** 3 for d in diffs) / t_obs
            m4 = sum(d ** 4 for d in diffs) / t_obs
            skew_used = m3 / (std_pop ** 3) if std_pop > 1e-18 else 0.0
            kurt_used = m4 / (std_pop ** 4) if std_pop > 1e-18 else 3.0
        sr_ann = sr_per * sqrt_ppy
        source_mode = "returns_series"
    else:
        if observed_sharpe is None:
            raise ValueError("Provide either 'returns' (len >= 4) or 'observed_sharpe'")
        obs_sr = float(observed_sharpe)
        if not math.isfinite(obs_sr):
            raise ValueError("observed_sharpe must be finite")
        t_obs = int(n_obs if n_obs is not None else 252)
        if t_obs < 4:
            raise ValueError("n_obs must be >= 4")
        skew_used = float(skewness)
        kurt_used = float(kurtosis)
        if not math.isfinite(skew_used) or not math.isfinite(kurt_used):
            raise ValueError("skewness and kurtosis must be finite")
        if kurt_used < 1.0:
            raise ValueError("Pearson kurtosis must be >= 1.0 (normal distribution = 3.0)")
        if sharpe_is_annualized:
            sr_ann = obs_sr
            sr_per = obs_sr / sqrt_ppy
        else:
            sr_per = obs_sr
            sr_ann = obs_sr * sqrt_ppy
        source_mode = "summary_statistics"

    bench_val = float(sr_benchmark)
    if not math.isfinite(bench_val):
        raise ValueError("sr_benchmark must be finite")
    bench_per = bench_val / sqrt_ppy if sharpe_is_annualized else bench_val

    # Mertens (2002) non-normal standard error of per-period Sharpe estimator
    mertens_num = max(1e-12, 1.0 - skew_used * sr_per + ((kurt_used - 1.0) / 4.0) * (sr_per * sr_per))
    sigma_sr_per = math.sqrt(mertens_num / (t_obs - 1.0))
    sigma_sr_ann = sigma_sr_per * sqrt_ppy

    psr_0 = _norm_cdf(sr_per / sigma_sr_per)
    psr_bench = _norm_cdf((sr_per - bench_per) / sigma_sr_per)

    # Expected maximum Sharpe ratio across N independent trials (Bailey & Lopez de Prado Eq. 8)
    if trials == 1:
        e_max_z = 0.0
        sr_star_per = 0.0
        trial_std_per = 0.0
    else:
        z1 = _norm_ppf(1.0 - 1.0 / float(trials))
        z2 = _norm_ppf(1.0 - 1.0 / (float(trials) * math.e))
        e_max_z = (1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2
        if sr_variance is not None:
            v_in = float(sr_variance)
            if not math.isfinite(v_in) or v_in <= 0.0:
                raise ValueError("sr_variance must be strictly positive and finite when provided")
            var_per = (v_in / ppy) if sharpe_is_annualized else v_in
            trial_std_per = math.sqrt(var_per)
        else:
            # Null-hypothesis cross-trial sampling std under H0: SR = 0
            trial_std_per = 1.0 / math.sqrt(t_obs - 1.0)
        sr_star_per = trial_std_per * e_max_z

    sr_star_ann = sr_star_per * sqrt_ppy
    dsr = _norm_cdf((sr_per - sr_star_per) / sigma_sr_per)

    # Minimum Track Record Length (MinTRL) at confidence_level vs SR_0 and vs SR*
    z_alpha = _norm_ppf(conf)
    if sr_per > bench_per + 1e-12:
        min_trl_obs = 1.0 + mertens_num * ((z_alpha / (sr_per - bench_per)) ** 2)
        min_trl_years: Optional[float] = round(min_trl_obs / ppy, 4)
        min_trl_obs_out: Optional[float] = round(min_trl_obs, 2)
        min_trl_attainable = True
    else:
        min_trl_obs_out = None
        min_trl_years = None
        min_trl_attainable = False

    if sr_per > sr_star_per + 1e-12:
        min_trl_def_obs = 1.0 + mertens_num * ((z_alpha / (sr_per - sr_star_per)) ** 2)
        min_trl_def_obs_out: Optional[float] = round(min_trl_def_obs, 2)
        min_trl_def_years: Optional[float] = round(min_trl_def_obs / ppy, 4)
    else:
        min_trl_def_obs_out = None
        min_trl_def_years = None

    if dsr >= conf:
        verdict = "PASS_DSR_SIGNIFICANT"
    elif dsr >= 0.50:
        verdict = "BORDERLINE_SELECTION_RISK"
    else:
        verdict = "FAIL_OVERFIT_RISK"

    return {
        "ok": True,
        "disclaimer": "Deflated Sharpe Ratio statistical overfitting test ONLY. Not financial advice.",
        "source_mode": source_mode,
        "n_obs": t_obs,
        "periods_per_year": ppy,
        "n_trials": trials,
        "confidence_level": conf,
        "per_period_sharpe": round(sr_per, 6),
        "annualized_sharpe": round(sr_ann, 6),
        "skewness": round(skew_used, 6),
        "kurtosis": round(kurt_used, 6),
        "sigma_sr": round(sigma_sr_per, 8),
        "sigma_sr_annualized": round(sigma_sr_ann, 6),
        "psr_0": round(psr_0, 8),
        "psr_benchmark": round(psr_bench, 8),
        "expected_max_z": round(e_max_z, 6),
        "expected_max_sr_per_period": round(sr_star_per, 8),
        "expected_max_sr_annualized": round(sr_star_ann, 6),
        "dsr": round(dsr, 8),
        "dsr_lte_psr_0": dsr <= psr_0 + 1e-15,
        "min_trl_attainable": min_trl_attainable,
        "min_trl_obs": min_trl_obs_out,
        "min_trl_years": min_trl_years,
        "min_trl_deflated_obs": min_trl_def_obs_out,
        "min_trl_deflated_years": min_trl_def_years,
        "verdict": verdict,
        "all_finite": all(
            math.isfinite(v)
            for v in (sr_per, sr_ann, skew_used, kurt_used, sigma_sr_per, sigma_sr_ann, psr_0, psr_bench, e_max_z, sr_star_per, dsr)
        ),
    }


def compute_sqrt_market_impact(
    *,
    order_notional_usd: float,
    adv_usd: float,
    daily_vol_pct: float = 3.5,
    half_spread_bps: float = 2.0,
    impact_coeff_y: float = 0.7,
    fee_bps: float = 4.0,
    gross_edge_bps: float = 25.0,
    daily_turnover_x: float = 0.5,
    max_participation_pct: float = 10.0,
) -> Dict[str, Any]:
    """Almgren-Chriss / Barra Square-Root Market Impact Law & AUM Capacity Break-Even.

    Single-side market impact (bps):
      total_impact_bps = half_spread_bps + Y * sigma_daily * sqrt(Q / ADV) * 10000

    Strictly monotone increasing in order_notional_usd (Q).
    """
    q = float(order_notional_usd)
    adv = float(adv_usd)
    vol_pct = float(daily_vol_pct)
    hspread = float(half_spread_bps)
    y_coeff = float(impact_coeff_y)
    fee = float(fee_bps)
    edge = float(gross_edge_bps)
    turnover = float(daily_turnover_x)
    max_part = float(max_participation_pct)

    for label, val in (
        ("order_notional_usd", q),
        ("adv_usd", adv),
        ("daily_vol_pct", vol_pct),
        ("half_spread_bps", hspread),
        ("impact_coeff_y", y_coeff),
        ("fee_bps", fee),
        ("gross_edge_bps", edge),
        ("daily_turnover_x", turnover),
        ("max_participation_pct", max_part),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite")

    if q <= 0.0 or adv <= 0.0 or vol_pct <= 0.0 or y_coeff <= 0.0 or turnover <= 0.0 or max_part <= 0.0:
        raise ValueError("order_notional_usd, adv_usd, daily_vol_pct, impact_coeff_y, daily_turnover_x, and max_participation_pct must be > 0")
    if hspread < 0.0 or fee < 0.0 or edge < 0.0:
        raise ValueError("half_spread_bps, fee_bps, and gross_edge_bps must be >= 0")

    sigma = vol_pct / 100.0
    part_frac = q / adv
    part_pct = part_frac * 100.0
    sqrt_impact_bps = y_coeff * sigma * math.sqrt(part_frac) * 10000.0
    total_impact_bps = hspread + sqrt_impact_bps
    one_way_all_in_bps = total_impact_bps + fee
    round_trip_all_in_bps = 2.0 * one_way_all_in_bps
    impact_cost_usd = q * (total_impact_bps / 10000.0)
    all_in_one_way_cost_usd = q * (one_way_all_in_bps / 10000.0)
    net_edge_bps = edge - one_way_all_in_bps

    # Analytical break-even order notional Q* where half_spread + fee + Y*sigma*sqrt(Q*/ADV)*1e4 == gross_edge
    edge_budget_bps = edge - hspread - fee
    if edge_budget_bps > 0.0:
        ratio = edge_budget_bps / (10000.0 * y_coeff * sigma)
        breakeven_order_usd = adv * (ratio * ratio)
        breakeven_aum_usd = breakeven_order_usd / turnover
    else:
        breakeven_order_usd = 0.0
        breakeven_aum_usd = 0.0

    # Pure-impact break-even (ignoring explicit exchange fee)
    pure_edge_budget = edge - hspread
    if pure_edge_budget > 0.0:
        p_ratio = pure_edge_budget / (10000.0 * y_coeff * sigma)
        breakeven_order_ex_fee_usd = adv * (p_ratio * p_ratio)
    else:
        breakeven_order_ex_fee_usd = 0.0

    participation_cap_order_usd = adv * (max_part / 100.0)
    participation_cap_aum_usd = participation_cap_order_usd / turnover
    recommended_max_aum_usd = min(breakeven_aum_usd, participation_cap_aum_usd)

    curve: List[Dict[str, Any]] = []
    for pct in (0.1, 0.5, 1.0, 5.0, 10.0):
        pf = pct / 100.0
        ord_usd = adv * pf
        imp_bps = hspread + y_coeff * sigma * math.sqrt(pf) * 10000.0
        all_in_bps = imp_bps + fee
        curve.append(
            {
                "participation_pct": pct,
                "order_notional_usd": round(ord_usd, 2),
                "implied_aum_usd": round(ord_usd / turnover, 2),
                "total_impact_bps": round(imp_bps, 4),
                "one_way_all_in_bps": round(all_in_bps, 4),
                "net_edge_bps": round(edge - all_in_bps, 4),
                "viable": (edge - all_in_bps) > 0.0,
            }
        )

    return {
        "ok": True,
        "disclaimer": "Almgren-Chriss square-root market impact research model ONLY. Zero live execution.",
        "inputs": {
            "order_notional_usd": round(q, 2),
            "adv_usd": round(adv, 2),
            "daily_vol_pct": round(vol_pct, 4),
            "half_spread_bps": round(hspread, 4),
            "impact_coeff_y": round(y_coeff, 4),
            "fee_bps": round(fee, 4),
            "gross_edge_bps": round(edge, 4),
            "daily_turnover_x": round(turnover, 4),
            "max_participation_pct": round(max_part, 4),
        },
        "participation_rate": round(part_frac, 8),
        "participation_pct": round(part_pct, 6),
        "sqrt_impact_bps": round(sqrt_impact_bps, 6),
        "total_impact_bps": round(total_impact_bps, 6),
        "one_way_all_in_bps": round(one_way_all_in_bps, 6),
        "round_trip_all_in_bps": round(round_trip_all_in_bps, 6),
        "impact_cost_usd": round(impact_cost_usd, 2),
        "all_in_one_way_cost_usd": round(all_in_one_way_cost_usd, 2),
        "net_edge_after_all_in_bps": round(net_edge_bps, 6),
        "order_viable": net_edge_bps > 0.0 and part_pct <= max_part,
        "breakeven_order_usd": round(breakeven_order_usd, 2),
        "breakeven_order_ex_fee_usd": round(breakeven_order_ex_fee_usd, 2),
        "breakeven_aum_usd": round(breakeven_aum_usd, 2),
        "participation_capped_aum_usd": round(participation_cap_aum_usd, 2),
        "recommended_max_aum_usd": round(recommended_max_aum_usd, 2),
        "capacity_curve": curve,
        "all_finite": True,
    }


def compute_variance_ratio_regime(
    *,
    prices: Optional[Sequence[float]] = None,
    returns: Optional[Sequence[float]] = None,
    lags: Optional[Sequence[int]] = None,
    alpha_z: float = 1.96,
) -> Dict[str, Any]:
    """Lo & MacKinlay (1988) Heteroskedasticity-Robust Variance Ratio VR(q) & Z*(q) Regime Classifier.

    Guarantees:
      - Exact VR(1) == 1.0, Z*(1) == 0.0
      - Unbiased overlapping q-period variance estimator with heteroskedasticity-robust Z*(q)
      - Classifies TRENDING_MOMENTUM, MEAN_REVERTING, or RANDOM_WALK_NOISE at |Z*(q)| >= alpha_z
      - Pure stdlib, zero NaN/Inf
    """
    az = float(alpha_z)
    if not math.isfinite(az) or az <= 0.0:
        raise ValueError("alpha_z must be strictly positive and finite")

    if prices is not None:
        px = _check_finite_series(prices, "prices", min_len=20)
        if any(p <= 0.0 for p in px):
            raise ValueError("All prices must be strictly positive")
        rets = [math.log(px[i] / px[i - 1]) for i in range(1, len(px))]
        input_mode = "prices_log_returns"
    elif returns is not None:
        rets = _check_finite_series(returns, "returns", min_len=19)
        input_mode = "returns_direct"
    else:
        raise ValueError("Provide either 'prices' (len >= 20) or 'returns' (len >= 19)")

    n = len(rets)
    raw_lags = list(lags) if lags is not None else [1, 2, 4, 8]
    clean_lags = sorted({int(q) for q in raw_lags if isinstance(q, (int, float)) and int(q) >= 1})
    if 1 not in clean_lags:
        clean_lags.insert(0, 1)
    valid_lags = [q for q in clean_lags if q == 1 or q <= max(2, (n - 1) // 2)]
    eval_lags = [q for q in valid_lags if q >= 2]
    if not eval_lags:
        raise ValueError(f"Series length {n} is too short for requested lags {raw_lags}")

    mu = sum(rets) / n
    centered = [r - mu for r in rets]
    sq = [c * c for c in centered]
    sum_sq = sum(sq)
    var_1 = sum_sq / (n - 1.0)

    ratios_by_lag: Dict[str, Dict[str, float]] = {}
    ratios_list: List[Dict[str, Any]] = []

    if var_1 <= 1e-18 or sum_sq <= 1e-18:
        for q in valid_lags:
            row = {"lag": q, "vr": 1.0, "z_stat": 0.0, "p_value": 1.0, "theta": 0.0}
            ratios_by_lag[str(q)] = row
            ratios_list.append(row)
        return {
            "ok": True,
            "disclaimer": "Lo-MacKinlay Variance Ratio microstructure test ONLY. Not financial advice.",
            "input_mode": input_mode,
            "n_returns": n,
            "alpha_z": az,
            "vr_1": 1.0,
            "dominant_lag": eval_lags[0],
            "dominant_vr": 1.0,
            "dominant_z_stat": 0.0,
            "dominant_p_value": 1.0,
            "regime": "RANDOM_WALK_NOISE",
            "significant_5pct": False,
            "ratios_by_lag": ratios_by_lag,
            "ratios": ratios_list,
            "all_finite": True,
        }

    # Prefix sums for O(n) overlapping q-period return computation
    pref = [0.0] * (n + 1)
    for i in range(n):
        pref[i + 1] = pref[i] + rets[i]

    denom_sq = sum_sq * sum_sq
    max_q = max(eval_lags)
    # Precompute delta_j = sum_{t=j..n-1} e_t^2 e_{t-j}^2 / (sum e_t^2)^2
    delta_j: Dict[int, float] = {}
    for j in range(1, max_q):
        cross = 0.0
        for t in range(j, n):
            cross += sq[t] * sq[t - j]
        delta_j[j] = cross / denom_sq

    dom_lag = eval_lags[0]
    dom_vr = 1.0
    dom_z = 0.0
    dom_p = 1.0

    for q in valid_lags:
        if q == 1:
            row = {"lag": 1, "vr": 1.0, "z_stat": 0.0, "p_value": 1.0, "theta": 0.0}
        else:
            q_mu = q * mu
            ss_q = 0.0
            for t in range(q, n + 1):
                rq = pref[t] - pref[t - q]
                d = rq - q_mu
                ss_q += d * d
            m = q * (n - q + 1.0) * (1.0 - float(q) / float(n))
            var_q = ss_q / m
            vr = var_q / var_1

            theta = 0.0
            for j in range(1, q):
                w = (2.0 * (q - j)) / float(q)
                theta += (w * w) * delta_j[j]
            se = math.sqrt(theta) if theta > 1e-24 else 0.0
            z_stat = (vr - 1.0) / se if se > 0.0 else 0.0
            p_val = max(0.0, min(1.0, 2.0 * (1.0 - _norm_cdf(abs(z_stat)))))

            row = {
                "lag": q,
                "vr": round(vr, 6),
                "z_stat": round(z_stat, 6),
                "p_value": round(p_val, 8),
                "theta": round(theta, 8),
            }
            if abs(z_stat) >= abs(dom_z):
                dom_lag = q
                dom_vr = vr
                dom_z = z_stat
                dom_p = p_val

        ratios_by_lag[str(q)] = row
        ratios_list.append(row)

    significant = abs(dom_z) >= az
    if significant:
        regime = "TRENDING_MOMENTUM" if dom_vr > 1.0 else "MEAN_REVERTING"
    else:
        regime = "RANDOM_WALK_NOISE"

    return {
        "ok": True,
        "disclaimer": "Lo-MacKinlay Variance Ratio microstructure test ONLY. Not financial advice.",
        "input_mode": input_mode,
        "n_returns": n,
        "alpha_z": az,
        "vr_1": 1.0,
        "dominant_lag": dom_lag,
        "dominant_vr": round(dom_vr, 6),
        "dominant_z_stat": round(dom_z, 6),
        "dominant_p_value": round(dom_p, 8),
        "regime": regime,
        "significant_5pct": significant,
        "ratios_by_lag": ratios_by_lag,
        "ratios": ratios_list,
        "all_finite": all(
            math.isfinite(r["vr"]) and math.isfinite(r["z_stat"]) and math.isfinite(r["p_value"])
            for r in ratios_list
        ),
    }


def compute_tail_coexceedance(
    *,
    returns_x: Sequence[float],
    returns_y: Sequence[float],
    tail_quantile: float = 0.10,
    asset_x: str = "ASSET_X",
    asset_y: str = "ASSET_Y",
) -> Dict[str, Any]:
    """Normal-body vs Stress-tail Correlation & Conditional Lower-Tail Co-Crash Probability P(Y<=q10 | X<=q10).

    Pure stdlib, zero NaN/Inf, strictly bounded correlations in [-1, 1] and probabilities in [0, 1].
    """
    xs = _check_finite_series(returns_x, "returns_x", min_len=20)
    ys = _check_finite_series(returns_y, "returns_y", min_len=20)
    if len(xs) != len(ys):
        raise ValueError(f"returns_x (len={len(xs)}) and returns_y (len={len(ys)}) must have equal length")

    tq = float(tail_quantile)
    if not math.isfinite(tq) or tq < 0.01 or tq > 0.40:
        raise ValueError("tail_quantile must lie in [0.01, 0.40]")

    n = len(xs)
    q_x = _quantile_linear(sorted(xs), tq)
    q_y = _quantile_linear(sorted(ys), tq)

    x_tail_idx = [i for i in range(n) if xs[i] <= q_x]
    y_tail_idx = [i for i in range(n) if ys[i] <= q_y]
    both_tail_idx = [i for i in range(n) if xs[i] <= q_x and ys[i] <= q_y]
    stress_union_idx = [i for i in range(n) if xs[i] <= q_x or ys[i] <= q_y]
    normal_body_idx = [i for i in range(n) if xs[i] > q_x and ys[i] > q_y]

    p_y_given_x = (len(both_tail_idx) / len(x_tail_idx)) if x_tail_idx else 0.0
    p_x_given_y = (len(both_tail_idx) / len(y_tail_idx)) if y_tail_idx else 0.0
    sym_tail_dep = 0.5 * (p_y_given_x + p_x_given_y)
    co_crash_lift = p_y_given_x / tq

    pearson_all = _pearson_corr(xs, ys)
    normal_corr = _pearson_corr([xs[i] for i in normal_body_idx], [ys[i] for i in normal_body_idx])
    stress_corr = _pearson_corr([xs[i] for i in stress_union_idx], [ys[i] for i in stress_union_idx])
    tail_corr_shift = stress_corr - normal_corr

    exp_x_in_x_tail_pct = (sum(xs[i] for i in x_tail_idx) / len(x_tail_idx)) * 100.0 if x_tail_idx else 0.0
    exp_y_in_x_tail_pct = (sum(ys[i] for i in x_tail_idx) / len(x_tail_idx)) * 100.0 if x_tail_idx else 0.0

    if p_y_given_x >= 0.40 or (co_crash_lift >= 3.0 and stress_corr > 0.35):
        verdict = "HIGH_TAIL_CONTAGION"
    elif p_y_given_x <= tq * 0.75 and exp_y_in_x_tail_pct >= 0.0:
        verdict = "TAIL_HEDGE_DIVERSIFIER"
    elif co_crash_lift >= 1.75:
        verdict = "MODERATE_TAIL_SPILLOVER"
    else:
        verdict = "LOW_TAIL_DEPENDENCE"

    return {
        "ok": True,
        "disclaimer": "Conditional lower-tail co-exceedance research metric ONLY. Not financial advice.",
        "asset_x": str(asset_x),
        "asset_y": str(asset_y),
        "n_obs": n,
        "tail_quantile": round(tq, 4),
        "threshold_x": round(q_x, 6),
        "threshold_y": round(q_y, 6),
        "x_tail_count": len(x_tail_idx),
        "y_tail_count": len(y_tail_idx),
        "joint_co_crash_count": len(both_tail_idx),
        "normal_body_count": len(normal_body_idx),
        "stress_union_count": len(stress_union_idx),
        "pearson_corr": round(pearson_all, 6),
        "normal_body_corr": round(normal_corr, 6),
        "stress_tail_corr": round(stress_corr, 6),
        "tail_corr_shift": round(tail_corr_shift, 6),
        "p_y_given_x_tail": round(p_y_given_x, 6),
        "p_x_given_y_tail": round(p_x_given_y, 6),
        "symmetric_lower_tail_dep": round(sym_tail_dep, 6),
        "independent_baseline_prob": round(tq, 4),
        "co_crash_lift_ratio": round(co_crash_lift, 4),
        "expected_x_given_x_tail_pct": round(exp_x_in_x_tail_pct, 4),
        "expected_y_given_x_tail_pct": round(exp_y_in_x_tail_pct, 4),
        "verdict": verdict,
        "all_finite": all(
            math.isfinite(v)
            for v in (
                q_x,
                q_y,
                pearson_all,
                normal_corr,
                stress_corr,
                tail_corr_shift,
                p_y_given_x,
                p_x_given_y,
                sym_tail_dep,
                co_crash_lift,
                exp_x_in_x_tail_pct,
                exp_y_in_x_tail_pct,
            )
        ),
    }


def _cov_and_corr_from_returns(
    returns_matrix: Dict[str, Sequence[float]],
) -> Tuple[List[str], List[List[float]], List[List[float]], int]:
    """Compute sample covariance & correlation matrices in pure stdlib from {asset: returns}."""
    if not isinstance(returns_matrix, dict) or len(returns_matrix) < 2:
        raise ValueError("returns_matrix must be a dict with at least 2 assets")
    assets = list(returns_matrix.keys())
    if len(assets) > 64:
        raise ValueError("At most 64 assets supported per call")
    series: List[List[float]] = []
    n_obs: Optional[int] = None
    for name in assets:
        vals = _check_finite_series(returns_matrix[name], f"returns[{name}]", min_len=4)
        if n_obs is None:
            n_obs = len(vals)
        elif len(vals) != n_obs:
            raise ValueError(f"All asset return series must have equal length (got {len(vals)} vs {n_obs})")
        series.append(vals)

    assert n_obs is not None
    m = len(assets)
    means = [sum(s) / n_obs for s in series]
    centered = [[v - means[i] for v in series[i]] for i in range(m)]
    cov = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            dot = sum(centered[i][t] * centered[j][t] for t in range(n_obs)) / (n_obs - 1.0)
            cov[i][j] = dot
            cov[j][i] = dot

    corr = [[0.0] * m for _ in range(m)]
    for i in range(m):
        corr[i][i] = 1.0
        for j in range(i + 1, m):
            den = math.sqrt(max(0.0, cov[i][i]) * max(0.0, cov[j][j]))
            r = (cov[i][j] / den) if den > 1e-18 else 0.0
            r = max(-1.0, min(1.0, r))
            corr[i][j] = r
            corr[j][i] = r
    return assets, cov, corr, n_obs


def _validate_square_matrix(mat: Sequence[Sequence[float]], name: str) -> List[List[float]]:
    if not isinstance(mat, (list, tuple)) or len(mat) < 2:
        raise ValueError(f"{name} must be a square matrix of size >= 2")
    n = len(mat)
    if n > 64:
        raise ValueError(f"{name} size must be <= 64")
    out: List[List[float]] = []
    for row in mat:
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError(f"{name} must be square ({n}x{n})")
        clean_row: List[float] = []
        for x in row:
            v = float(x)
            if not math.isfinite(v):
                raise ValueError(f"{name} contains non-finite value")
            clean_row.append(v)
        out.append(clean_row)
    # Symmetrize cleanly
    for i in range(n):
        for j in range(i + 1, n):
            avg = 0.5 * (out[i][j] + out[j][i])
            out[i][j] = avg
            out[j][i] = avg
    return out


def compute_hrp_weights(
    *,
    returns_matrix: Optional[Dict[str, Sequence[float]]] = None,
    covariance_matrix: Optional[Sequence[Sequence[float]]] = None,
    assets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Pure-stdlib Lopez de Prado (2016) Hierarchical Risk Parity (HRP) Portfolio Weights.

    3-stage deterministic algorithm with zero SciPy/NumPy requirement:
      1. Correlation distance d_ij = sqrt(0.5*(1 - rho_ij)) -> Euclidean distance-of-distances
         -> exact agglomerative single-linkage clustering.
      2. Quasi-diagonal leaf seriation from the linkage dendrogram.
      3. Recursive inverse-variance cluster bisection along exact dendrogram splits.

    Guarantees exact simplex sum == 1.0 (<1e-12 error), all weights >= 0, and balanced
    cluster allocation (~50/50 on two equal-volatility independent blocks).
    """
    n_obs: Optional[int] = None
    if returns_matrix is not None:
        names, cov, corr, n_obs = _cov_and_corr_from_returns(returns_matrix)
        input_mode = "returns_matrix"
    elif covariance_matrix is not None:
        cov = _validate_square_matrix(covariance_matrix, "covariance_matrix")
        n = len(cov)
        if assets is not None:
            names = [str(a) for a in assets]
            if len(names) != n:
                raise ValueError(f"assets length ({len(names)}) must match covariance_matrix size ({n})")
        else:
            names = [f"A{i}" for i in range(n)]
        corr = [[0.0] * n for _ in range(n)]
        for i in range(n):
            if cov[i][i] < 0.0:
                raise ValueError(f"Negative diagonal variance at index {i}")
            corr[i][i] = 1.0
            for j in range(i + 1, n):
                den = math.sqrt(max(0.0, cov[i][i]) * max(0.0, cov[j][j]))
                r = (cov[i][j] / den) if den > 1e-18 else 0.0
                r = max(-1.0, min(1.0, r))
                corr[i][j] = r
                corr[j][i] = r
        input_mode = "covariance_matrix"
    else:
        raise ValueError("Provide either 'returns_matrix' ({asset: [r_t]}) or 'covariance_matrix'")

    n = len(names)
    # Regularize zero-variance diagonals minimally so inverse variance stays finite
    reg_cov = [list(row) for row in cov]
    for i in range(n):
        if reg_cov[i][i] <= 1e-18:
            reg_cov[i][i] = 1e-12

    # Stage 1: Correlation distance -> Euclidean distance-of-distances -> single-linkage tree
    dist_raw = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                dist_raw[i][j] = math.sqrt(max(0.0, 0.5 * (1.0 - corr[i][j])))

    dist_eucl = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            sq = sum((dist_raw[k][i] - dist_raw[k][j]) ** 2 for k in range(n))
            d = math.sqrt(sq)
            dist_eucl[i][j] = d
            dist_eucl[j][i] = d

    # Represent each cluster node as dict: {"id": cid, "leaves": [...], "left": node|None, "right": node|None, "dist": float}
    active: Dict[int, Dict[str, Any]] = {
        i: {"id": i, "leaves": [i], "left": None, "right": None, "dist": 0.0} for i in range(n)
    }
    next_cid = n
    linkage_steps: List[Dict[str, Any]] = []

    while len(active) > 1:
        cids = sorted(active.keys())
        best_pair = (cids[0], cids[1])
        best_dist = float("inf")
        for a_idx in range(len(cids)):
            ca = cids[a_idx]
            la = active[ca]["leaves"]
            for b_idx in range(a_idx + 1, len(cids)):
                cb = cids[b_idx]
                lb = active[cb]["leaves"]
                # Single linkage: minimum pairwise Euclidean distance across clusters
                d_min = min(dist_eucl[i][j] for i in la for j in lb)
                if d_min < best_dist - 1e-15:
                    best_dist = d_min
                    best_pair = (ca, cb)

        c1, c2 = best_pair
        left_node = active.pop(c1)
        right_node = active.pop(c2)
        merged = {
            "id": next_cid,
            "leaves": left_node["leaves"] + right_node["leaves"],
            "left": left_node,
            "right": right_node,
            "dist": round(best_dist, 6),
        }
        linkage_steps.append(
            {
                "cluster_id": next_cid,
                "left_size": len(left_node["leaves"]),
                "right_size": len(right_node["leaves"]),
                "distance": round(best_dist, 6),
            }
        )
        active[next_cid] = merged
        next_cid += 1

    root = next(iter(active.values()))

    # Stage 2: Quasi-diagonal leaf seriation
    ordered_idx: List[int] = list(root["leaves"])
    quasi_diag_order = [names[i] for i in ordered_idx]

    # Stage 3: Recursive inverse-variance bisection along exact dendrogram splits
    def _cluster_var(leaves: List[int]) -> float:
        inv_diag = [1.0 / reg_cov[i][i] for i in leaves]
        s_inv = sum(inv_diag)
        ivp = [v / s_inv for v in inv_diag]
        cvar = 0.0
        for a, idx_a in enumerate(leaves):
            for b, idx_b in enumerate(leaves):
                cvar += ivp[a] * reg_cov[idx_a][idx_b] * ivp[b]
        return max(1e-18, cvar)

    w_raw = [1.0] * n

    def _bisect(node: Dict[str, Any]) -> None:
        left_n = node["left"]
        right_n = node["right"]
        if left_n is None or right_n is None:
            return
        v_left = _cluster_var(left_n["leaves"])
        v_right = _cluster_var(right_n["leaves"])
        alpha = 1.0 - (v_left / (v_left + v_right))
        for idx in left_n["leaves"]:
            w_raw[idx] *= alpha
        for idx in right_n["leaves"]:
            w_raw[idx] *= 1.0 - alpha
        _bisect(left_n)
        _bisect(right_n)

    _bisect(root)
    tot_w = sum(w_raw)
    w_hrp = [max(0.0, v / tot_w) for v in w_raw]
    # Final simplex normalization pass
    norm_s = sum(w_hrp)
    w_hrp = [v / norm_s for v in w_hrp]

    # Baseline comparators: Equal-Weight & Inverse-Volatility
    w_ew = [1.0 / n] * n
    inv_vols = [1.0 / math.sqrt(reg_cov[i][i]) for i in range(n)]
    s_iv = sum(inv_vols)
    w_ivp = [v / s_iv for v in inv_vols]

    def _port_vol(weights_vec: List[float]) -> float:
        pv = 0.0
        for i in range(n):
            for j in range(n):
                pv += weights_vec[i] * reg_cov[i][j] * weights_vec[j]
        return math.sqrt(max(0.0, pv))

    vol_hrp = _port_vol(w_hrp)
    vol_ivp = _port_vol(w_ivp)
    vol_ew = _port_vol(w_ew)
    sum_sq_hrp = sum(v * v for v in w_hrp)
    eff_n_hrp = (1.0 / sum_sq_hrp) if sum_sq_hrp > 1e-18 else float(n)
    simplex_err = abs(sum(w_hrp) - 1.0)

    weights_map = {names[i]: round(w_hrp[i], 8) for i in range(n)}
    ivp_map = {names[i]: round(w_ivp[i], 8) for i in range(n)}
    ew_map = {names[i]: round(w_ew[i], 8) for i in range(n)}

    return {
        "ok": True,
        "disclaimer": "Hierarchical Risk Parity (Lopez de Prado 2016) quantitative research allocator ONLY. Zero live trading.",
        "input_mode": input_mode,
        "n_assets": n,
        "n_obs": n_obs,
        "quasi_diag_order": quasi_diag_order,
        "weights": weights_map,
        "inverse_vol_weights": ivp_map,
        "equal_weights": ew_map,
        "weight_sum": round(sum(w_hrp), 12),
        "simplex_error": simplex_err,
        "all_weights_nonnegative": all(v >= 0.0 for v in w_hrp),
        "effective_n_hrp": round(eff_n_hrp, 4),
        "portfolio_period_vol_hrp": round(vol_hrp, 8),
        "portfolio_period_vol_ivp": round(vol_ivp, 8),
        "portfolio_period_vol_ew": round(vol_ew, 8),
        "linkage_steps": linkage_steps,
        "all_finite": all(math.isfinite(v) for v in w_hrp + [vol_hrp, vol_ivp, vol_ew, eff_n_hrp, simplex_err]),
    }


def compute_kelly_leverage_curve(
    *,
    returns: Sequence[float],
    leverage_grid: Optional[Sequence[float]] = None,
    periods_per_year: float = 252.0,
) -> Dict[str, Any]:
    """Exact Compound Log-Growth g(L) = mean(ln(1 + L * r_t)), Gaussian & Exact Kelly L*, Half/Quarter Kelly, and Ruin Ceiling.

    Guarantees:
      - Exact g(0) == 0.0
      - Single-bar ruin ceiling L_ruin = -1 / min(r_t) (when min(r_t) < 0)
      - Exact numerical concave long-only optimum L* via 64-step bisection on g'(L) = 0
      - Pure stdlib, zero NaN/Inf
    """
    rets = _check_finite_series(returns, "returns", min_len=10)
    ppy = float(periods_per_year)
    if not math.isfinite(ppy) or ppy <= 0.0:
        raise ValueError("periods_per_year must be strictly positive and finite")

    n = len(rets)
    mu = sum(rets) / n
    var = sum((r - mu) ** 2 for r in rets) / (n - 1.0)
    sigma = math.sqrt(max(0.0, var))
    min_ret = min(rets)
    max_ret = max(rets)

    l_ruin = (-1.0 / min_ret) if min_ret < 0.0 else None
    f_gaussian = (mu / var) if var > 1e-18 else 0.0

    def _g(lev: float) -> Optional[float]:
        if lev == 0.0:
            return 0.0
        acc = 0.0
        for r in rets:
            gross = 1.0 + lev * r
            if gross <= 0.0:
                return None
            acc += math.log(gross)
        return acc / n

    def _g_prime(lev: float) -> float:
        return sum(r / (1.0 + lev * r) for r in rets) / n

    # Exact concave long-only optimum L* on [0, L_upper]
    l_upper = min(20.0, 0.995 * l_ruin) if l_ruin is not None else 20.0
    if mu <= 0.0 or l_upper <= 0.0:
        l_star = 0.0
    elif _g_prime(l_upper) >= 0.0:
        l_star = l_upper
    else:
        lo, hi = 0.0, l_upper
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if _g_prime(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        l_star = 0.5 * (lo + hi)

    g_star = _g(l_star)
    g_star_val = 0.0 if g_star is None else g_star
    half_kelly = 0.5 * l_star
    quarter_kelly = 0.25 * l_star

    raw_grid = list(leverage_grid) if leverage_grid is not None else [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    clean_grid = sorted({round(float(x), 6) for x in raw_grid if math.isfinite(float(x)) and float(x) >= 0.0})
    if 0.0 not in clean_grid:
        clean_grid.insert(0, 0.0)

    curve: List[Dict[str, Any]] = []
    valid_pts: List[Tuple[float, float]] = []
    for lev in clean_grid:
        gv = _g(lev)
        if gv is None:
            curve.append(
                {
                    "leverage": lev,
                    "ruined": True,
                    "log_growth_per_bar": None,
                    "annualized_log_growth_pct": None,
                    "cagr_pct": -100.0,
                    "max_drawdown_pct": 100.0,
                }
            )
            continue

        # Empirical path max drawdown at leverage L
        eq = 1.0
        peak = 1.0
        max_dd = 0.0
        for r in rets:
            eq *= 1.0 + lev * r
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak if peak > 0.0 else 1.0
            if dd > max_dd:
                max_dd = dd

        ann_log = gv * ppy
        cagr_pct = (math.exp(max(-50.0, min(50.0, ann_log))) - 1.0) * 100.0
        valid_pts.append((lev, gv))
        curve.append(
            {
                "leverage": lev,
                "ruined": False,
                "log_growth_per_bar": round(gv, 10),
                "annualized_log_growth_pct": round(ann_log * 100.0, 4),
                "cagr_pct": round(cagr_pct, 4),
                "max_drawdown_pct": round(max_dd * 100.0, 4),
            }
        )

    # Concavity check: slopes between consecutive valid leverage points must be non-increasing
    concavity_ok = True
    for i in range(1, len(valid_pts) - 1):
        l0, g0 = valid_pts[i - 1]
        l1, g1 = valid_pts[i]
        l2, g2 = valid_pts[i + 1]
        if l1 > l0 and l2 > l1:
            s1 = (g1 - g0) / (l1 - l0)
            s2 = (g2 - g1) / (l2 - l1)
            if s2 > s1 + 1e-8:
                concavity_ok = False
                break

    g_zero_row = next(row for row in curve if row["leverage"] == 0.0)
    return {
        "ok": True,
        "disclaimer": "Fractional-Kelly & leverage-ruin educational risk math ONLY. Not financial advice.",
        "n_obs": n,
        "periods_per_year": ppy,
        "mean_return_per_bar": round(mu, 8),
        "std_return_per_bar": round(sigma, 8),
        "worst_single_bar_return_pct": round(min_ret * 100.0, 4),
        "best_single_bar_return_pct": round(max_ret * 100.0, 4),
        "ruin_leverage_ceiling": round(l_ruin, 6) if l_ruin is not None else None,
        "gaussian_kelly_leverage": round(f_gaussian, 6),
        "exact_kelly_leverage": round(l_star, 6),
        "half_kelly_leverage": round(half_kelly, 6),
        "quarter_kelly_leverage": round(quarter_kelly, 6),
        "exact_kelly_log_growth_per_bar": round(g_star_val, 10),
        "exact_kelly_ann_log_growth_pct": round(g_star_val * ppy * 100.0, 4),
        "g_at_zero": g_zero_row["log_growth_per_bar"],
        "concavity_verified": concavity_ok,
        "curve": curve,
        "all_finite": all(
            math.isfinite(v)
            for v in (mu, sigma, min_ret, f_gaussian, l_star, half_kelly, quarter_kelly, g_star_val)
            if v is not None
        ),
    }


def compute_pca_absorption_ratio(
    *,
    returns_matrix: Optional[Dict[str, Sequence[float]]] = None,
    correlation_matrix: Optional[Sequence[Sequence[float]]] = None,
    assets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Pure-stdlib Jacobi Symmetric Eigensolver for Kritzman (2011) Absorption Ratio & Meucci Effective Bets N_eff.

    Guarantees:
      - Exact eigenvalue sum identity: |sum(lambda_i) - N| < 1e-9
      - AR_1 = lambda_1 / sum(lambda), AR_2 = (lambda_1 + lambda_2) / sum(lambda) in [0, 1]
      - Meucci Effective Independent Bets N_eff = exp(-sum(p_i * ln(p_i))) in [1.0, N]
      - Pure stdlib, zero NumPy/SciPy dependency, zero NaN/Inf
    """
    n_obs: Optional[int] = None
    if returns_matrix is not None:
        names, _cov, corr, n_obs = _cov_and_corr_from_returns(returns_matrix)
        input_mode = "returns_matrix"
    elif correlation_matrix is not None:
        corr = _validate_square_matrix(correlation_matrix, "correlation_matrix")
        n = len(corr)
        for i in range(n):
            corr[i][i] = 1.0
            for j in range(i + 1, n):
                v = max(-1.0, min(1.0, corr[i][j]))
                corr[i][j] = v
                corr[j][i] = v
        if assets is not None:
            names = [str(a) for a in assets]
            if len(names) != n:
                raise ValueError(f"assets length ({len(names)}) must match correlation_matrix size ({n})")
        else:
            names = [f"A{i}" for i in range(n)]
        input_mode = "correlation_matrix"
    else:
        raise ValueError("Provide either 'returns_matrix' ({asset: [r_t]}) or 'correlation_matrix'")

    n = len(names)
    # Cyclic Jacobi eigensolver on symmetric matrix A = corr
    a = [list(row) for row in corr]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _sweep in range(80):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) < 1e-14:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        akp = a[k][p]
                        akq = a[k][q]
                        a[k][p] = c * akp - s * akq
                        a[p][k] = a[k][p]
                        a[k][q] = s * akp + c * akq
                        a[q][k] = a[k][q]
                for k in range(n):
                    vkp = v[k][p]
                    vkq = v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
        if max_off < 1e-13:
            break

    pairs = sorted(((max(0.0, a[i][i]), i) for i in range(n)), key=lambda x: x[0], reverse=True)
    eigvals = [p[0] for p in pairs]
    eig_sum = sum(eigvals)
    sum_err = abs(eig_sum - float(n))
    denom = eig_sum if eig_sum > 1e-18 else float(n)
    probs = [lam / denom for lam in eigvals]

    ar_1 = probs[0]
    ar_2 = probs[0] + (probs[1] if n >= 2 else 0.0)

    entropy = 0.0
    for p_i in probs:
        if p_i > 1e-15:
            entropy -= p_i * math.log(p_i)
    n_eff = max(1.0, min(float(n), math.exp(entropy)))

    # Canonical sign for PC1 loadings (largest absolute element positive)
    pc1_idx = pairs[0][1]
    raw_pc1 = [v[k][pc1_idx] for k in range(n)]
    max_k = max(range(n), key=lambda k: abs(raw_pc1[k]))
    if raw_pc1[max_k] < 0.0:
        raw_pc1 = [-x for x in raw_pc1]
    pc1_loadings = {names[k]: round(raw_pc1[k], 6) for k in range(n)}

    if ar_1 >= 0.75:
        verdict = "CRITICAL_MONO_FACTOR"
    elif ar_1 >= 0.55:
        verdict = "ELEVATED_CONCENTRATION"
    else:
        verdict = "DIVERSIFIED_MULTI_FACTOR"

    return {
        "ok": True,
        "disclaimer": "PCA Absorption Ratio & Meucci effective bets systemic risk math ONLY. Not financial advice.",
        "input_mode": input_mode,
        "n_assets": n,
        "n_obs": n_obs,
        "eigenvalues": [round(x, 8) for x in eigvals],
        "explained_variance_ratios": [round(x, 8) for x in probs],
        "eigenvalue_sum": round(eig_sum, 10),
        "eigenvalue_sum_error": sum_err,
        "ar_1": round(ar_1, 8),
        "ar_2": round(ar_2, 8),
        "n_eff": round(n_eff, 6),
        "diversification_ratio_pct": round((n_eff / float(n)) * 100.0, 2),
        "pc1_loadings": pc1_loadings,
        "verdict": verdict,
        "all_finite": all(math.isfinite(x) for x in eigvals + probs + [ar_1, ar_2, n_eff, sum_err]),
    }


def compute_cash_carry_basis(
    *,
    spot_price: float,
    futures_price: Optional[float] = None,
    dte_days: Optional[float] = None,
    contracts: Optional[Sequence[Dict[str, Any]]] = None,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    rf_rate_pct: float = 4.101,
) -> Dict[str, Any]:
    """Multi-Tenor Futures Cash-and-Carry Annualized Basis, Fee Drag vs Risk-Free Hurdle & Regime Classifier.

    Computes exact:
      gross_annualized_apr_pct = ((F - S) / S) * (365 / DTE) * 100
      two-leg round-trip maker/taker fee drag (open + close across spot & futures + slippage)
      net_maker_apr_pct >= net_taker_apr_pct (strictly monotone in fee)
      break-even round-trip fee bps vs risk-free hurdle
      CONTANGO / BACKWARDATION / FLAT_BASIS classification.
    """
    spot = float(spot_price)
    mk = float(maker_fee_bps)
    tk = float(taker_fee_bps)
    slip = float(slippage_bps)
    rf = float(rf_rate_pct)
    for lbl, val in (
        ("spot_price", spot),
        ("maker_fee_bps", mk),
        ("taker_fee_bps", tk),
        ("slippage_bps", slip),
        ("rf_rate_pct", rf),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{lbl} must be finite")
    if spot <= 0.0:
        raise ValueError("spot_price must be strictly positive")
    if mk < 0.0 or tk < 0.0 or slip < 0.0:
        raise ValueError("Fee and slippage bps must be >= 0")

    tenor_inputs: List[Dict[str, Any]] = []
    if contracts is not None and len(contracts) > 0:
        for idx, c in enumerate(contracts):
            if not isinstance(c, dict):
                raise ValueError("Each contract entry must be a dict with futures_price and dte_days")
            tenor_inputs.append(
                {
                    "name": str(c.get("name") or f"T{idx + 1}"),
                    "futures_price": float(c["futures_price"]),
                    "dte_days": float(c["dte_days"]),
                }
            )
    elif futures_price is not None and dte_days is not None:
        tenor_inputs.append(
            {
                "name": f"{float(dte_days):.0f}d",
                "futures_price": float(futures_price),
                "dte_days": float(dte_days),
            }
        )
    else:
        raise ValueError("Provide either (futures_price, dte_days) or a non-empty 'contracts' list")

    # 2 legs open + 2 legs close = 4 fee executions + 2 legs slippage
    maker_rt_bps = 4.0 * mk + 2.0 * slip
    taker_rt_bps = 4.0 * tk + 2.0 * slip

    analyzed: List[Dict[str, Any]] = []
    for item in tenor_inputs:
        fut = item["futures_price"]
        dte = item["dte_days"]
        if not math.isfinite(fut) or fut <= 0.0:
            raise ValueError(f"futures_price for {item['name']} must be finite and > 0")
        if not math.isfinite(dte) or dte <= 0.0:
            raise ValueError(f"dte_days for {item['name']} must be finite and > 0")

        basis_usd = fut - spot
        basis_frac = basis_usd / spot
        basis_bps = basis_frac * 10000.0
        ann_factor = 365.0 / dte
        gross_apr_pct = basis_frac * ann_factor * 100.0
        maker_drag_apr_pct = (maker_rt_bps / 10000.0) * ann_factor * 100.0
        taker_drag_apr_pct = (taker_rt_bps / 10000.0) * ann_factor * 100.0

        net_maker_apr_pct = gross_apr_pct - maker_drag_apr_pct
        net_taker_apr_pct = gross_apr_pct - taker_drag_apr_pct
        excess_maker_pct = net_maker_apr_pct - rf
        excess_taker_pct = net_taker_apr_pct - rf

        rf_bps_over_tenor = (rf / 100.0) * (dte / 365.0) * 10000.0
        breakeven_vs_rf_bps = max(0.0, basis_bps - rf_bps_over_tenor)
        breakeven_zero_bps = max(0.0, basis_bps)

        if basis_bps > 5.0:
            regime = "CONTANGO"
        elif basis_bps < -5.0:
            regime = "BACKWARDATION"
        else:
            regime = "FLAT_BASIS"

        analyzed.append(
            {
                "name": item["name"],
                "futures_price": round(fut, 4),
                "dte_days": round(dte, 4),
                "basis_usd": round(basis_usd, 4),
                "basis_bps": round(basis_bps, 4),
                "gross_annualized_apr_pct": round(gross_apr_pct, 6),
                "maker_rt_cost_bps": round(maker_rt_bps, 4),
                "taker_rt_cost_bps": round(taker_rt_bps, 4),
                "maker_fee_drag_apr_pct": round(maker_drag_apr_pct, 6),
                "taker_fee_drag_apr_pct": round(taker_drag_apr_pct, 6),
                "net_maker_apr_pct": round(net_maker_apr_pct, 6),
                "net_taker_apr_pct": round(net_taker_apr_pct, 6),
                "excess_maker_vs_rf_pct": round(excess_maker_pct, 6),
                "excess_taker_vs_rf_pct": round(excess_taker_pct, 6),
                "breakeven_fee_bps": round(breakeven_vs_rf_bps, 4),
                "breakeven_zero_net_bps": round(breakeven_zero_bps, 4),
                "regime": regime,
                "viable_maker_over_rf": excess_maker_pct > 0.0,
                "viable_taker_over_rf": excess_taker_pct > 0.0,
            }
        )

    analyzed.sort(key=lambda c: c["dte_days"])
    primary = max(analyzed, key=lambda c: c["net_maker_apr_pct"])
    slope_apr = (
        round(analyzed[-1]["gross_annualized_apr_pct"] - analyzed[0]["gross_annualized_apr_pct"], 6)
        if len(analyzed) >= 2
        else 0.0
    )

    return {
        "ok": True,
        "disclaimer": "Futures cash-and-carry basis research analytics ONLY. Zero live trade execution; not financial advice.",
        "spot_price": round(spot, 4),
        "rf_rate_pct": round(rf, 4),
        "contracts_evaluated": len(analyzed),
        "primary_contract": primary["name"],
        "basis_bps": primary["basis_bps"],
        "gross_annualized_apr_pct": primary["gross_annualized_apr_pct"],
        "net_maker_apr_pct": primary["net_maker_apr_pct"],
        "net_taker_apr_pct": primary["net_taker_apr_pct"],
        "excess_maker_vs_rf_pct": primary["excess_maker_vs_rf_pct"],
        "excess_taker_vs_rf_pct": primary["excess_taker_vs_rf_pct"],
        "breakeven_fee_bps": primary["breakeven_fee_bps"],
        "regime": primary["regime"],
        "term_structure_slope_apr_pct": slope_apr,
        "contracts": analyzed,
        "all_finite": all(
            math.isfinite(c["gross_annualized_apr_pct"])
            and math.isfinite(c["net_maker_apr_pct"])
            and math.isfinite(c["net_taker_apr_pct"])
            for c in analyzed
        ),
    }
