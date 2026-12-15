"""
All option pricing models used in the ensemble.

Models:
  1. Black-Scholes (baseline)
  2. Heston stochastic volatility (semi-analytic, Fourier inversion)
  3. Merton jump diffusion (closed-form Poisson sum)
  4. Bates (Heston + Merton jumps)
  5. MMAR surrogate (Hurst-based volatility scaling)
  6. DOTS spot adjustment (put-call parity midpoint)
  7. Ensemble (weighted combination)

All prices are European. NSE index options are European; stock options
are American, but for ATM +/-1 with short maturity the European
approximation is acceptable for a monitoring signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import integrate


# ------------------------------------------------------------
# Normal CDF
# ------------------------------------------------------------
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ------------------------------------------------------------
# Black-Scholes
# ------------------------------------------------------------
def bs_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    side: str,
) -> float:
    if T <= 1e-9 or sigma <= 0:
        if side == "CE":
            return max(S - K, 0.0)
        return max(K - S, 0.0)

    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (
        sigma * math.sqrt(T)
    )
    d2 = d1 - sigma * math.sqrt(T)

    if side == "CE":
        return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)


def bs_price_vec(
    S: float,
    strikes: np.ndarray,
    T: float,
    r: float,
    sigma: float,
    side: str,
) -> np.ndarray:
    """Vectorized Black-Scholes over an array of strikes."""
    strikes = np.asarray(strikes, dtype=float)
    if T <= 1e-9 or sigma <= 0:
        if side == "CE":
            return np.maximum(S - strikes, 0.0)
        return np.maximum(strikes - S, 0.0)

    d1 = (np.log(S / strikes) + (r + 0.5 * sigma * sigma) * T) / (
        sigma * math.sqrt(T)
    )
    d2 = d1 - sigma * math.sqrt(T)

    n_d1 = 0.5 * (1.0 + np.vectorize(math.erf)(d1 / math.sqrt(2.0)))
    n_d2 = 0.5 * (1.0 + np.vectorize(math.erf)(d2 / math.sqrt(2.0)))

    if side == "CE":
        return S * n_d1 - strikes * math.exp(-r * T) * n_d2
    return strikes * math.exp(-r * T) * (1 - n_d2) - S * (1 - n_d1)


# ------------------------------------------------------------
# Heston characteristic function (vectorized over u)
# ------------------------------------------------------------
def _heston_cf_grid(
    u: np.ndarray,
    S: float,
    T: float,
    r: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    b: float,
) -> np.ndarray:
    """
    Heston (1993) characteristic function for log(S_T),
    evaluated on a grid of u values.

    b = kappa - rho*sigma for P1, b = kappa for P2.
    """
    i = 1j
    x = np.log(S)
    a = kappa * theta

    # d(u) = sqrt((rho*sigma*i*u - b)^2 + sigma^2*(i*u + u^2))
    d = np.sqrt((rho * sigma * i * u - b) ** 2 + sigma**2 * (i * u + u**2))

    # g = (b - rho*sigma*i*u + d) / (b - rho*sigma*i*u - d)
    num = b - rho * sigma * i * u + d
    den = b - rho * sigma * i * u - d
    # Guard against den == 0
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    g = num / den

    # C = r*i*u*T + (a/sigma^2)*[(b - rho*sigma*i*u + d)*T - 2*log((1 - g*e^{dT})/(1 - g))]
    e_dT = np.exp(d * T)
    one_minus_g_e = 1 - g * e_dT
    one_minus_g = 1 - g

    # Guard logs
    one_minus_g_e = np.where(np.abs(one_minus_g_e) < 1e-12, 1e-12, one_minus_g_e)
    one_minus_g = np.where(np.abs(one_minus_g) < 1e-12, 1e-12, one_minus_g)

    C = r * i * u * T + (a / sigma**2) * (
        (b - rho * sigma * i * u + d) * T
        - 2 * np.log(one_minus_g_e / one_minus_g)
    )

    # D = ((b - rho*sigma*i*u + d)/sigma^2) * (1 - e^{dT}) / (1 - g*e^{dT})
    D = ((b - rho * sigma * i * u + d) / sigma**2) * (
        (1 - e_dT) / one_minus_g_e
    )

    return np.exp(C + D * v0 + i * u * x)


def heston_price_vec(
    S: float,
    strikes: np.ndarray,
    T: float,
    r: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    side: str,
    u_max: float = 100.0,
    n_u: int = 400,
) -> np.ndarray:
    """
    Heston (1993) prices for an array of strikes via trapezoidal
    integration of the two probabilities.
    """
    strikes = np.asarray(strikes, dtype=float)
    u = np.linspace(1e-6, u_max, n_u)
    i = 1j

    cf1 = _heston_cf_grid(u, S, T, r, v0, kappa, theta, sigma, rho, kappa - rho * sigma)
    cf2 = _heston_cf_grid(u, S, T, r, v0, kappa, theta, sigma, rho, kappa)

    log_K = np.log(strikes)[:, None]  # shape (n_strikes, 1)
    u_row = u[None, :]                # shape (1, n_u)

    integrand1 = np.real(np.exp(-i * u_row * log_K) * cf1 / (i * u_row))
    integrand2 = np.real(np.exp(-i * u_row * log_K) * cf2 / (i * u_row))

    P1 = 0.5 + np.trapz(integrand1, u, axis=1) / np.pi
    P2 = 0.5 + np.trapz(integrand2, u, axis=1) / np.pi

    calls = S * P1 - strikes * math.exp(-r * T) * P2

    if side == "CE":
        return calls
    # Put via put-call parity
    return calls - S + strikes * math.exp(-r * T)


# ------------------------------------------------------------
# Merton jump diffusion
# ------------------------------------------------------------
def merton_price_vec(
    S: float,
    strikes: np.ndarray,
    T: float,
    r: float,
    sigma: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    side: str,
    n_terms: int = 25,
) -> np.ndarray:
    """
    Merton (1976) jump-diffusion prices via Poisson-weighted sum of
    Black-Scholes prices.
    """
    strikes = np.asarray(strikes, dtype=float)
    total = np.zeros_like(strikes)

    for n in range(n_terms):
        weight = math.exp(-lam * T) * (lam * T) ** n / math.factorial(n)
        if weight < 1e-12:
            continue

        sigma_n = math.sqrt(sigma**2 + n * sigma_j**2 / T)
        drift_n = mu_j * n
        S_adj = S * math.exp(drift_n)
        total += weight * bs_price_vec(S_adj, strikes, T, r, sigma_n, side)

    return total


# ------------------------------------------------------------
# Bates (Heston + Merton jumps)
# ------------------------------------------------------------
def _bates_cf_grid(
    u: np.ndarray,
    S: float,
    T: float,
    r: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    b: float,
) -> np.ndarray:
    """
    Bates (1996) characteristic function = Heston diffusion CF
    times compound-Poisson jump CF.

    Jump size ln(J) ~ N(mu_log, sigma_j^2) where
    mu_log = ln(1 + mu_j) - 0.5*sigma_j^2, and E[J] = 1 + mu_j.
    """
    i = 1j

    # Heston diffusion part, with drift adjusted by -lam*mu_j
    r_eff = r - lam * mu_j
    heston_cf = _heston_cf_grid(
        u, S, T, r_eff, v0, kappa, theta, sigma, rho, b
    )

    # Jump part: exp(lam*T*(phi_J(u) - 1))
    mu_log = math.log(1.0 + mu_j) - 0.5 * sigma_j**2
    phi_J = np.exp(i * u * mu_log - 0.5 * sigma_j**2 * u**2)
    jump_cf = np.exp(lam * T * (phi_J - 1.0))

    return heston_cf * jump_cf


def bates_price_vec(
    S: float,
    strikes: np.ndarray,
    T: float,
    r: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    side: str,
    u_max: float = 100.0,
    n_u: int = 400,
) -> np.ndarray:
    """Bates (1996) prices for an array of strikes."""
    strikes = np.asarray(strikes, dtype=float)
    u = np.linspace(1e-6, u_max, n_u)
    i = 1j

    cf1 = _bates_cf_grid(
        u, S, T, r, v0, kappa, theta, sigma, rho,
        lam, mu_j, sigma_j, kappa - rho * sigma,
    )
    cf2 = _bates_cf_grid(
        u, S, T, r, v0, kappa, theta, sigma, rho,
        lam, mu_j, sigma_j, kappa,
    )

    log_K = np.log(strikes)[:, None]
    u_row = u[None, :]

    integrand1 = np.real(np.exp(-i * u_row * log_K) * cf1 / (i * u_row))
    integrand2 = np.real(np.exp(-i * u_row * log_K) * cf2 / (i * u_row))

    P1 = 0.5 + np.trapz(integrand1, u, axis=1) / np.pi
    P2 = 0.5 + np.trapz(integrand2, u, axis=1) / np.pi

    calls = S * P1 - strikes * math.exp(-r * T) * P2

    if side == "CE":
        return calls
    return calls - S + strikes * math.exp(-r * T)


# ------------------------------------------------------------
# MMAR surrogate (Hurst-based volatility scaling)
# ------------------------------------------------------------
def mmar_price_vec(
    S: float,
    strikes: np.ndarray,
    T: float,
    r: float,
    sigma_mkt: float,
    hurst: float,
    side: str,
) -> np.ndarray:
    """
    Simplified MMAR surrogate.

    The Multifractal Model of Asset Returns implies volatility scales
    with time horizon as T^(H - 0.5) relative to Brownian motion.
    For H = 0.5, this reduces to Black-Scholes.

    This is a fast approximation suitable for live monitoring. A full
    MMAR implementation (multiplicative cascade + fBm simulation) is
    performed offline to calibrate the Hurst exponent.
    """
    if T <= 1e-9 or sigma_mkt <= 0:
        return bs_price_vec(S, strikes, T, r, sigma_mkt, side)

    sigma_eff = sigma_mkt * (T ** (hurst - 0.5))
    # Guard against extreme values
    sigma_eff = max(min(sigma_eff, 5.0), 0.01)

    return bs_price_vec(S, strikes, T, r, sigma_eff, side)


# ------------------------------------------------------------
# DOTS spot adjustment
# ------------------------------------------------------------
@dataclass
class DOTSResult:
    midpoint: float
    lower: float
    upper: float
    adjusted_spot: float
    applied: bool
    deviation_pct: float


def dots_adjusted_spot(
    spot: float,
    call_bid: float,
    call_ask: float,
    put_bid: float,
    put_ask: float,
    strike: float,
    T: float,
    r: float,
    pv_div: float = 0.0,
    threshold: float = 0.005,
) -> DOTSResult:
    """
    Put-call parity bounds for American options with transaction costs.

    Lower bound on stock ask:
        S^L = C_bid + K*e^{-rT} - P_ask
    Upper bound on stock bid:
        S^U = C_ask + K + PV(Div) - P_bid

    Midpoint is used as an option-implied fundamental value.
    If the midpoint deviates from the traded spot by more than
    `threshold`, the midpoint is returned as the adjusted spot.
    """
    if not all(
        v > 0 for v in [call_bid, call_ask, put_bid, put_ask, strike]
    ):
        return DOTSResult(
            midpoint=spot,
            lower=spot,
            upper=spot,
            adjusted_spot=spot,
            applied=False,
            deviation_pct=0.0,
        )

    lower = call_bid + strike * math.exp(-r * T) - put_ask
    upper = call_ask + strike + pv_div - put_bid

    if lower <= 0 or upper <= 0 or upper < lower:
        return DOTSResult(
            midpoint=spot,
            lower=lower,
            upper=upper,
            adjusted_spot=spot,
            applied=False,
            deviation_pct=0.0,
        )

    midpoint = 0.5 * (upper + lower)
    deviation = abs(midpoint - spot) / spot if spot > 0 else 0.0

    if deviation > threshold:
        return DOTSResult(
            midpoint=midpoint,
            lower=lower,
            upper=upper,
            adjusted_spot=midpoint,
            applied=True,
            deviation_pct=deviation,
        )

    return DOTSResult(
        midpoint=midpoint,
        lower=lower,
        upper=upper,
        adjusted_spot=spot,
        applied=False,
        deviation_pct=deviation,
    )


# ------------------------------------------------------------
# Ensemble
# ------------------------------------------------------------
def ensemble_price(
    prices: dict[str, float],
    weights: dict[str, float],
) -> Optional[float]:
    """
    Weighted average of model prices. Skips any model whose price
    is None, NaN, or <= 0, and renormalizes the remaining weights.
    """
    valid = {
        k: v
        for k, v in prices.items()
        if v is not None and not math.isnan(v) and v > 0
    }
    if not valid:
        return None

    total_weight = sum(weights.get(k, 0.0) for k in valid)
    if total_weight <= 0:
        # Fall back to equal weighting
        return sum(valid.values()) / len(valid)

    return sum(valid[k] * weights.get(k, 0.0) for k in valid) / total_weight
