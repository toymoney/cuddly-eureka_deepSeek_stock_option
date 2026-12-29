"""
Option pricing engine: every model is calibrated to the live option chain
(or, for MMAR, to the underlying's own price history), so a "gap" means the
market price disagrees with a fitted model, not with a hard-coded guess.

Models
  bs      Black-Scholes on a smile fitted across the whole chain
          (sigma^2(k) = a + b*k + c*k^2 + d*k^3, k = ln(K/F)). Not the option's own IV.
  heston  Heston (1993) stochastic volatility, calibrated per chain
  merton  Merton (1976) jump diffusion (compensated), calibrated per chain
  bates   Bates (1996) = Heston + Merton jumps, calibrated per chain
  mmar    Multifractal surrogate: realized volatility of the underlying's
          10-minute returns, scaled to expiry with its Hurst exponent.
          Independent of option prices -> the "volatility gap" model.
  dots    Put-call parity: option-implied forward from call/put mids near
          ATM; every model is priced off this forward, not the raw spot.

Heston, Merton, Bates and BS-in-CF-form are priced with one engine: the
Lewis (2001) single-integral formula on the characteristic function of
ln(S_T / F). All prices are European (NSE index options are European;
for short-dated ATM stock options the early-exercise premium is small).

Time to expiry is measured to the minute (expiry 15:30 IST), not in whole
calendar days.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from typing import Callable, Optional

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

SECONDS_PER_YEAR = 365.0 * 86400.0
EXPIRY_TIME = dtime(15, 30)
BARS_PER_DAY = 37.5  # 10-minute bars, 09:15-15:30


# ------------------------------------------------------------
# Time
# ------------------------------------------------------------
def years_to_expiry(expiry: str, now: datetime) -> float:
    """Exact year fraction from `now` (tz-aware IST) to expiry 15:30 IST."""
    exp_dt = datetime.combine(date.fromisoformat(expiry[:10]), EXPIRY_TIME,
                              tzinfo=now.tzinfo)
    return max((exp_dt - now).total_seconds(), 0.0) / SECONDS_PER_YEAR


def trading_days_between(d0: date, d1: date) -> int:
    """Weekdays strictly after d0 up to and including d1 (holidays ignored)."""
    n, d = 0, d0
    while d < d1:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n += 1
    return n


# ------------------------------------------------------------
# Black-Scholes on the forward (closed form)
# ------------------------------------------------------------
def bs_forward(F, K, T, r, sigma, is_call):
    """Black-76 price. Arrays broadcast. is_call: bool array or bool."""
    F = np.asarray(F, float)
    K = np.asarray(K, float)
    sigma = np.maximum(np.asarray(sigma, float), 1e-8)
    sd = sigma * math.sqrt(max(T, 1e-12))
    d1 = (np.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    df = math.exp(-r * T)
    call = df * (F * ndtr(d1) - K * ndtr(d2))
    put = df * (K * ndtr(-d2) - F * ndtr(-d1))
    return np.where(is_call, call, put)


def implied_vol(price, F, K, T, r, is_call, lo=1e-3, hi=5.0) -> float:
    """Bisection IV (robust, used only for initial guesses)."""
    intrinsic = max(0.0, (F - K) if is_call else (K - F)) * math.exp(-r * T)
    if price <= intrinsic + 1e-8:
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(bs_forward(F, K, T, r, mid, is_call)) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ------------------------------------------------------------
# Characteristic functions of X = ln(S_T / F)  (martingale: phi(-i) = 1)
# ------------------------------------------------------------
def cf_bs(u, T, sigma):
    return np.exp(-0.5 * sigma * sigma * T * (1j * u + u * u))


def _jump_log_cf(u, T, lam, mu_j, sigma_j):
    """Compensated compound-Poisson part, ln(jump size) ~ N(mu_j, sigma_j^2)."""
    kbar = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    phi_j = np.exp(1j * u * mu_j - 0.5 * sigma_j * sigma_j * u * u)
    return lam * T * (phi_j - 1.0 - 1j * u * kbar)


def cf_merton(u, T, sigma, lam, mu_j, sigma_j):
    return np.exp(-0.5 * sigma * sigma * T * (1j * u + u * u)
                  + _jump_log_cf(u, T, lam, mu_j, sigma_j))


def _heston_log_cf(u, T, v0, kappa, theta, sigma, rho):
    """Albrecher et al. 'little trap' form (no branch-cut problems)."""
    iu = 1j * u
    beta = kappa - rho * sigma * iu
    d = np.sqrt(beta * beta + sigma * sigma * (iu + u * u))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    C = (kappa * theta / (sigma * sigma)) * (
        (beta - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g))
    )
    D = ((beta - d) / (sigma * sigma)) * (1.0 - e) / (1.0 - g * e)
    return C + D * v0


def cf_heston(u, T, v0, kappa, theta, sigma, rho):
    return np.exp(_heston_log_cf(u, T, v0, kappa, theta, sigma, rho))


def cf_bates(u, T, v0, kappa, theta, sigma, rho, lam, mu_j, sigma_j):
    return np.exp(_heston_log_cf(u, T, v0, kappa, theta, sigma, rho)
                  + _jump_log_cf(u, T, lam, mu_j, sigma_j))


# ------------------------------------------------------------
# Lewis (2001) pricing from a characteristic function
# ------------------------------------------------------------
_GL_Z, _GL_W = np.polynomial.legendre.leggauss(1024)


def lewis_price(cf: Callable, F: float, K, T: float, r: float, is_call,
                var_level: float):
    """
    Call = e^{-rT} [F - sqrt(FK)/pi * int_0^inf Re(e^{iuk} phi(u - i/2)) /
                    (u^2 + 1/4) du],   k = ln(F/K).
    The integral is taken on u in [0, 22/sqrt(var_level*T)] with 1024-point
    Gauss-Legendre, so the grid follows the option's horizon (minutes to
    months).
    """
    K = np.atleast_1d(np.asarray(K, float))
    is_call = np.broadcast_to(np.asarray(is_call, bool), K.shape)
    w = max(var_level * T, 1e-9)
    u_max = 22.0 / math.sqrt(w)
    u = 0.5 * u_max * (_GL_Z + 1.0)
    wts = 0.5 * u_max * _GL_W
    phi = cf(u - 0.5j)                                  # (n_u,)
    k = np.log(F / K)[:, None]                          # (n_k, 1)
    integrand = np.real(np.exp(1j * u[None, :] * k) * phi[None, :]) / (
        u[None, :] ** 2 + 0.25
    )
    integral = integrand @ wts
    df = math.exp(-r * T)
    call = df * (F - np.sqrt(F * K) / math.pi * integral)
    put = call - df * (F - K)
    price = np.where(is_call, call, put)
    # No-arbitrage floor (numerical noise deep OTM)
    intrinsic = df * np.where(is_call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    return np.maximum(price, intrinsic)


# ------------------------------------------------------------
# Model pricers (params as dicts)
# ------------------------------------------------------------
def price_bs_smile(p, F, K, T, r, is_call):
    k = np.log(np.asarray(K, float) / F)
    var = np.maximum(p["a"] + k * (p["b"] + k * (p["c"] + k * p["d"])), 1e-5)
    return bs_forward(F, K, T, r, np.sqrt(var), is_call)


def price_heston(p, F, K, T, r, is_call):
    cf = lambda u: cf_heston(u, T, p["v0"], p["kappa"], p["theta"],
                             p["sigma"], p["rho"])
    return lewis_price(cf, F, K, T, r, is_call, max(p["v0"], p["theta"]))


def price_merton(p, F, K, T, r, is_call):
    cf = lambda u: cf_merton(u, T, p["sigma"], p["lam"], p["mu_j"],
                             p["sigma_j"])
    lvl = p["sigma"] ** 2 + p["lam"] * (p["mu_j"] ** 2 + p["sigma_j"] ** 2)
    return lewis_price(cf, F, K, T, r, is_call, lvl)


def price_bates(p, F, K, T, r, is_call):
    cf = lambda u: cf_bates(u, T, p["v0"], p["kappa"], p["theta"],
                            p["sigma"], p["rho"], p["lam"], p["mu_j"],
                            p["sigma_j"])
    lvl = max(p["v0"], p["theta"]) + p["lam"] * (p["mu_j"] ** 2
                                                 + p["sigma_j"] ** 2)
    return lewis_price(cf, F, K, T, r, is_call, lvl)


MODEL_SPECS = {
    # name: (pricer, param names, lower bounds, upper bounds, max evals)
    "bs": (price_bs_smile, ["a", "b", "c", "d"],
           [1e-5, -5.0, -50.0, -5000.0], [9.0, 5.0, 2000.0, 5000.0], 200),
    "heston": (price_heston, ["v0", "kappa", "theta", "sigma", "rho"],
               [1e-4, 0.1, 1e-4, 0.05, -0.99], [4.0, 20.0, 4.0, 5.0, 0.99],
               250),
    "merton": (price_merton, ["sigma", "lam", "mu_j", "sigma_j"],
               [0.01, 0.0, -0.5, 0.005], [3.0, 20.0, 0.5, 0.5], 250),
    "bates": (price_bates, ["v0", "kappa", "theta", "sigma", "rho",
                            "lam", "mu_j", "sigma_j"],
              [1e-4, 0.1, 1e-4, 0.05, -0.99, 0.0, -0.5, 0.005],
              [4.0, 20.0, 4.0, 5.0, 0.99, 20.0, 0.5, 0.5], 350),
}


def initial_guess(model: str, atm_iv: float) -> dict:
    v = atm_iv * atm_iv
    if model == "bs":
        return {"a": v, "b": -0.1 * v, "c": 0.5, "d": 0.0}
    if model == "heston":
        return {"v0": v, "kappa": 3.0, "theta": v, "sigma": 0.8, "rho": -0.5}
    if model == "merton":
        return {"sigma": atm_iv * 0.9, "lam": 1.0, "mu_j": -0.03,
                "sigma_j": 0.05}
    return {"v0": v * 0.9, "kappa": 3.0, "theta": v * 0.9, "sigma": 0.6,
            "rho": -0.5, "lam": 1.0, "mu_j": -0.03, "sigma_j": 0.05}


@dataclass
class Fit:
    params: dict
    rmse: float      # residual RMS near ATM, in units of the quote's half-spread
    n: int
    ok: bool


def calibrate(model: str, F: float, T: float, r: float, K: np.ndarray,
              is_call: np.ndarray, mid: np.ndarray, err: np.ndarray,
              x0: dict, max_rmse: float, n_local: int = 7) -> Fit:
    """
    Robust least-squares fit of one model to chain mids. Errors are in
    half-spread units and the soft-L1 loss stops one mispriced quote (the
    gap we are looking for) from bending the whole fit. The model counts as
    usable when its RMS error on the n_local quotes nearest the forward,
    leaving out the single worst one, is within max_rmse half-spreads.
    """
    pricer, names, lo, hi, nfev = MODEL_SPECS[model]
    lo_a, hi_a = np.array(lo), np.array(hi)
    x = np.clip(np.array([x0.get(n, 0.0) for n in names], float),
                lo_a + 1e-9, hi_a - 1e-9)

    def resid(vec):
        p = dict(zip(names, vec))
        with np.errstate(all="ignore"):
            model_px = pricer(p, F, K, T, r, is_call)
        res = (model_px - mid) / err
        return np.where(np.isfinite(res), res, 1e3)

    try:
        sol = least_squares(resid, x, bounds=(lo_a, hi_a), method="trf",
                            loss="soft_l1", f_scale=2.0, x_scale="jac",
                            max_nfev=nfev)
        vec = sol.x
        res = resid(vec)
    except Exception as exc:
        print(f"{model} calibration error: {exc}")
        return Fit(x0, float("inf"), len(K), False)

    local = np.argsort(np.abs(np.log(K / F)))[:n_local]
    loc = np.sort(np.abs(res[local]))
    if len(loc) > 3:
        loc = loc[:-1]
    rmse = float(np.sqrt(np.mean(loc ** 2)))
    params = {n: float(v) for n, v in zip(names, vec)}
    return Fit(params, rmse, len(K),
               bool(np.isfinite(rmse) and rmse <= max_rmse))


# ------------------------------------------------------------
# DOTS: option-implied forward from put-call parity
# ------------------------------------------------------------
@dataclass
class DOTSResult:
    forward: float
    implied_spot: float
    deviation_pct: float   # implied spot vs traded spot
    n_strikes: int


def dots_forward(spot: float, quotes: list[dict], T: float, r: float,
                 n_nearest: int = 5) -> DOTSResult:
    """
    F = K + e^{rT} (C_mid - P_mid), median over the strikes nearest spot
    that have two-sided call and put quotes. Falls back to spot*e^{rT}.
    """
    growth = math.exp(r * T)
    cands = []
    for q in sorted(quotes, key=lambda q: abs(q["strike"] - spot)):
        c, p = q.get("call"), q.get("put")
        if c and p:
            cands.append(q["strike"] + growth * (c["mid"] - p["mid"]))
        if len(cands) >= n_nearest:
            break
    if not cands:
        F = spot * growth
        return DOTSResult(F, spot, 0.0, 0)
    F = float(np.median(cands))
    implied_spot = F / growth
    return DOTSResult(F, implied_spot, (implied_spot - spot) / spot, len(cands))


# ------------------------------------------------------------
# MMAR surrogate: realized vol + Hurst scaling from 10-min closes
# ------------------------------------------------------------
@dataclass
class MMARForecast:
    sigma: float   # annualized vol for the option's horizon
    hurst: float
    n_returns: int


def mmar_forecast(series: list[tuple[datetime, float]], now: datetime,
                  expiry: str, T: float,
                  h_clip=(0.40, 0.60)) -> Optional[MMARForecast]:
    """
    Intraday 10-min returns give bar variance s2 and the Hurst exponent H
    (aggregated-variance method: Var(sum of m bars) ~ m^{2H}). Variance to
    expiry = s2 * N^{2H} (N = 10-min bars left) + nights * overnight var.
    """
    if not series or len(series) < 120 or T <= 0:
        return None
    ts = [t for t, _ in series]
    px = np.array([c for _, c in series], float)
    if np.any(px <= 0):
        return None
    ret = np.diff(np.log(px))
    same_day = np.array([ts[i + 1].date() == ts[i].date()
                         for i in range(len(ts) - 1)])
    intra, overnight = ret[same_day], ret[~same_day]
    if len(intra) < 100:
        return None
    s2 = float(np.mean(intra ** 2))
    if s2 <= 0:
        return None

    # Hurst: aggregate non-overlapping blocks of m bars within each day
    days: dict[date, list[float]] = {}
    for i in np.where(same_day)[0]:
        days.setdefault(ts[i + 1].date(), []).append(ret[i])
    ms, vs = [], []
    for m in (1, 2, 3, 4, 6, 9, 12):
        sums = []
        for r_day in days.values():
            r_day = np.asarray(r_day)
            nb = len(r_day) // m
            if nb:
                sums.extend(r_day[: nb * m].reshape(nb, m).sum(axis=1))
        if len(sums) >= 20:
            ms.append(m)
            vs.append(np.mean(np.square(sums)))
    hurst = 0.5
    if len(ms) >= 4:
        hurst = 0.5 * float(np.polyfit(np.log(ms), np.log(vs), 1)[0])
    hurst = float(min(max(hurst, h_clip[0]), h_clip[1]))

    s2_night = float(np.mean(overnight ** 2)) if len(overnight) >= 5 else 4 * s2

    exp_date = date.fromisoformat(expiry[:10])
    close_today = datetime.combine(now.date(), EXPIRY_TIME, tzinfo=now.tzinfo)
    bars_today = max((close_today - now).total_seconds(), 0) / 600.0
    nights = trading_days_between(now.date(), exp_date)
    n_bars = bars_today + nights * BARS_PER_DAY
    if n_bars <= 0.5:
        return None
    var_h = s2 * n_bars ** (2 * hurst) + nights * s2_night
    return MMARForecast(math.sqrt(var_h / T), hurst, len(intra))


def price_mmar(fc: MMARForecast, F, K, T, r, is_call):
    return bs_forward(F, K, T, r, fc.sigma, is_call)


# ------------------------------------------------------------
# Ensemble
# ------------------------------------------------------------
def ensemble_price(prices: dict[str, float],
                   weights: dict[str, float]) -> Optional[float]:
    """Weighted mean of valid (finite, > 0) model prices, renormalized."""
    valid = {k: v for k, v in prices.items()
             if v is not None and math.isfinite(v) and v > 0
             and weights.get(k, 0) > 0}
    if not valid:
        return None
    tw = sum(weights[k] for k in valid)
    return sum(valid[k] * weights[k] for k in valid) / tw
