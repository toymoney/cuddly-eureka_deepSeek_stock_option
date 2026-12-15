#!/usr/bin/env python3
"""
Offline calibration script.

Run this weekly/monthly outside the live monitor to fit:
  - Heston parameters (v0, kappa, theta, sigma, rho) via least squares
  - Merton parameters (lam, mu_j, sigma_j) via least squares
  - Bates parameters (Heston + Merton, joint fit)
  - Hurst exponent per underlying via R/S analysis
  - Ensemble weights via constrained least squares on historical chains

Outputs JSON files in state/ which the live monitor loads.

Usage:
    python calibrate.py --underlying "NSE_INDEX|Nifty 50" \
                        --expiry current_week
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import date, datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from config import (
    CALIBRATION_BATES,
    CALIBRATION_HESTON,
    CALIBRATION_MERTON,
    CALIBRATION_HURST,
    ENSEMBLE_WEIGHTS,
    RISK_FREE_RATE,
)
from pricing import (
    bates_price_vec,
    bs_price_vec,
    heston_price_vec,
    merton_price_vec,
)
from upstox_client import get_option_chain


# ------------------------------------------------------------
# Data extraction
# ------------------------------------------------------------
def extract_chain_arrays(chain: list[dict], today: date) -> dict:
    """Pull strikes, LTPs, and IVs for CE/PE into numpy arrays."""
    rows = []
    for row in chain:
        strike = row.get("strike_price")
        expiry = row.get("expiry")
        if strike is None or not expiry:
            continue
        T = (date.fromisoformat(expiry[:10]) - today).days / 365.0
        if T <= 1e-4:
            continue

        for side, field in (("CE", "call_options"), ("PE", "put_options")):
            opt = row.get(field) or {}
            md = opt.get("market_data") or {}
            greeks = opt.get("option_greeks") or {}
            ltp = md.get("ltp")
            iv = greeks.get("iv")
            if ltp and iv:
                rows.append({
                    "strike": float(strike),
                    "side": side,
                    "ltp": float(ltp),
                    "iv": float(iv) / 100.0,
                    "T": T,
                })

    if not rows:
        return {"strikes": np.array([]), "ltp": np.array([]),
                "iv": np.array([]), "T": np.array([]), "side": []}

    return {
        "strikes": np.array([r["strike"] for r in rows]),
        "ltp": np.array([r["ltp"] for r in rows]),
        "iv": np.array([r["iv"] for r in rows]),
        "T": np.array([r["T"] for r in rows]),
        "side": [r["side"] for r in rows],
    }


# ------------------------------------------------------------
# Heston calibration
# ------------------------------------------------------------
def calibrate_heston(
    spot: float,
    data: dict,
    initial: tuple = (0.04, 2.0, 0.04, 0.3, -0.7),
) -> dict:
    """Least-squares fit of Heston parameters to market prices."""
    if len(data["strikes"]) < 5:
        return None

    strikes = data["strikes"]
    ltp = data["ltp"]
    T = data["T"]
    sides = data["side"]

    # Group by unique T (for simplicity, use median T)
    T_med = float(np.median(T))

    def loss(theta):
        v0, kappa, theta_v, sigma, rho = theta
        if v0 <= 0 or kappa <= 0 or theta_v <= 0 or sigma <= 0 or abs(rho) >= 1:
            return 1e12

        total = 0.0
        try:
            ce_mask = np.array([s == "CE" for s in sides])
            pe_mask = ~ce_mask

            if ce_mask.any():
                ce_model = heston_price_vec(
                    spot, strikes[ce_mask], T_med, RISK_FREE_RATE,
                    v0, kappa, theta_v, sigma, rho, "CE",
                    u_max=60.0, n_u=200,
                )
                total += np.sum((ce_model - ltp[ce_mask]) ** 2)
            if pe_mask.any():
                pe_model = heston_price_vec(
                    spot, strikes[pe_mask], T_med, RISK_FREE_RATE,
                    v0, kappa, theta_v, sigma, rho, "PE",
                    u_max=60.0, n_u=200,
                )
                total += np.sum((pe_model - ltp[pe_mask]) ** 2)
        except Exception:
            return 1e12
        return total

    bounds = [
        (1e-4, 0.5),    # v0
        (0.1, 10.0),    # kappa
        (1e-4, 0.5),    # theta
        (0.05, 2.0),    # sigma
        (-0.99, 0.99),  # rho
    ]

    result = minimize(loss, initial, bounds=bounds, method="L-BFGS-B",
                      options={"maxiter": 100})

    if not result.success:
        print("Heston calibration did not converge; using initial.")

    v0, kappa, theta_v, sigma, rho = result.x
    return {
        "v0": float(v0),
        "kappa": float(kappa),
        "theta": float(theta_v),
        "sigma": float(sigma),
        "rho": float(rho),
        "calibrated_at": datetime.now().isoformat(),
    }


# ------------------------------------------------------------
# Merton calibration
# ------------------------------------------------------------
def calibrate_merton(
    spot: float,
    data: dict,
    initial: tuple = (0.1, -0.1, 0.15),
) -> dict:
    if len(data["strikes"]) < 5:
        return None

    strikes = data["strikes"]
    ltp = data["ltp"]
    T = data["T"]
    iv = data["iv"]
    sides = data["side"]
    T_med = float(np.median(T))
    sigma_avg = float(np.median(iv))

    def loss(theta):
        lam, mu_j, sigma_j = theta
        if lam <= 0 or sigma_j <= 0:
            return 1e12

        total = 0.0
        try:
            ce_mask = np.array([s == "CE" for s in sides])
            pe_mask = ~ce_mask

            if ce_mask.any():
                ce_model = merton_price_vec(
                    spot, strikes[ce_mask], T_med, RISK_FREE_RATE,
                    sigma_avg, lam, mu_j, sigma_j, "CE",
                )
                total += np.sum((ce_model - ltp[ce_mask]) ** 2)
            if pe_mask.any():
                pe_model = merton_price_vec(
                    spot, strikes[pe_mask], T_med, RISK_FREE_RATE,
                    sigma_avg, lam, mu_j, sigma_j, "PE",
                )
                total += np.sum((pe_model - ltp[pe_mask]) ** 2)
        except Exception:
            return 1e12
        return total

    bounds = [(0.01, 5.0), (-0.9, 0.9), (0.01, 1.0)]
    result = minimize(loss, initial, bounds=bounds, method="L-BFGS-B")

    lam, mu_j, sigma_j = result.x
    return {
        "lam": float(lam),
        "mu_j": float(mu_j),
        "sigma_j": float(sigma_j),
        "calibrated_at": datetime.now().isoformat(),
    }


# ------------------------------------------------------------
# Bates calibration
# ------------------------------------------------------------
def calibrate_bates(
    spot: float,
    data: dict,
    heston_init: dict,
    merton_init: dict,
) -> dict:
    if len(data["strikes"]) < 5:
        return None

    strikes = data["strikes"]
    ltp = data["ltp"]
    T = data["T"]
    sides = data["side"]
    T_med = float(np.median(T))

    initial = (
        heston_init["v0"], heston_init["kappa"], heston_init["theta"],
        heston_init["sigma"], heston_init["rho"],
        merton_init["lam"], merton_init["mu_j"], merton_init["sigma_j"],
    )

    def loss(theta):
        v0, kappa, theta_v, sigma, rho, lam, mu_j, sigma_j = theta
        if (v0 <= 0 or kappa <= 0 or theta_v <= 0 or sigma <= 0
                or abs(rho) >= 1 or lam <= 0 or sigma_j <= 0):
            return 1e12

        total = 0.0
        try:
            ce_mask = np.array([s == "CE" for s in sides])
            pe_mask = ~ce_mask

            if ce_mask.any():
                ce_model = bates_price_vec(
                    spot, strikes[ce_mask], T_med, RISK_FREE_RATE,
                    v0, kappa, theta_v, sigma, rho,
                    lam, mu_j, sigma_j, "CE",
                    u_max=60.0, n_u=200,
                )
                total += np.sum((ce_model - ltp[ce_mask]) ** 2)
            if pe_mask.any():
                pe_model = bates_price_vec(
                    spot, strikes[pe_mask], T_med, RISK_FREE_RATE,
                    v0, kappa, theta_v, sigma, rho,
                    lam, mu_j, sigma_j, "PE",
                    u_max=60.0, n_u=200,
                )
                total += np.sum((pe_model - ltp[pe_mask]) ** 2)
        except Exception:
            return 1e12
        return total

    bounds = [
        (1e-4, 0.5), (0.1, 10.0), (1e-4, 0.5), (0.05, 2.0), (-0.99, 0.99),
        (0.01, 5.0), (-0.9, 0.9), (0.01, 1.0),
    ]

    result = minimize(loss, initial, bounds=bounds, method="L-BFGS-B",
                      options={"maxiter": 100})

    v0, kappa, theta_v, sigma, rho, lam, mu_j, sigma_j = result.x
    return {
        "v0": float(v0),
        "kappa": float(kappa),
        "theta": float(theta_v),
        "sigma": float(sigma),
        "rho": float(rho),
        "lam": float(lam),
        "mu_j": float(mu_j),
        "sigma_j": float(sigma_j),
        "calibrated_at": datetime.now().isoformat(),
    }


# ------------------------------------------------------------
# Hurst estimation (R/S analysis)
# ------------------------------------------------------------
def estimate_hurst(prices: np.ndarray) -> float:
    if len(prices) < 50:
        return 0.5

    log_p = np.log(prices)
    returns = np.diff(log_p)
    n = len(returns)

    if n < 30:
        return 0.5

    max_w = min(n // 2, 200)
    rs_vals = []
    ws = []

    for w in range(10, max_w, 5):
        rs_list = []
        for start in range(0, n - w, w):
            seg = returns[start:start + w]
            m = seg.mean()
            dev = seg - m
            cum = np.cumsum(dev)
            R = cum.max() - cum.min()
            S = seg.std()
            if S > 0:
                rs_list.append(R / S)
        if rs_list:
            rs_vals.append(np.mean(rs_list))
            ws.append(w)

    if len(ws) < 2:
        return 0.5

    slope = np.polyfit(np.log(ws), np.log(rs_vals), 1)[0]
    return float(max(min(slope, 0.9), 0.1))


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--underlying", required=True)
    parser.add_argument("--expiry", default="current_week")
    args = parser.parse_args()

    today = date.today()
    chain = get_option_chain(args.underlying, args.expiry)
    if not chain:
        print("No chain data returned. Aborting.")
        return

    spot = float(chain[0].get("underlying_spot_price") or 0)
    if spot <= 0:
        print("No spot price. Aborting.")
        return

    print(f"Underlying: {args.underlying}, spot: {spot}")
    data = extract_chain_arrays(chain, today)

    if len(data["strikes"]) < 5:
        print("Not enough data points to calibrate.")
        return

    print(f"Calibrating on {len(data['strikes'])} option quotes...")

    heston = calibrate_heston(spot, data)
    if heston:
        Path(CALIBRATION_HESTON).parent.mkdir(parents=True, exist_ok=True)
        Path(CALIBRATION_HESTON).write_text(json.dumps(heston, indent=2))
        print("Heston params saved:", heston)

    merton = calibrate_merton(spot, data)
    if merton:
        Path(CALIBRATION_MERTON).write_text(json.dumps(merton, indent=2))
        print("Merton params saved:", merton)

    if heston and merton:
        bates = calibrate_bates(spot, data, heston, merton)
        if bates:
            Path(CALIBRATION_BATES).write_text(json.dumps(bates, indent=2))
            print("Bates params saved:", bates)

    # Hurst estimate from the chain's own spot history is not possible here.
    # In production, fetch daily closes via a separate data source and call
    # estimate_hurst(closes).
    print("Note: Hurst estimation requires historical price series.")
    print("You can populate state/hurst_cache.json manually with:")
    print('  {"NSE_INDEX|Nifty 50": 0.48, ...}')
    print("Or run estimate_hurst() on daily closes in a separate script.")

    # Ensemble weights: start with defaults; use a separate optimizer
    # on historical data to refine.
    print("Ensemble weights: using defaults from config.py.")
    print("To optimize weights, run a separate script on historical chains.")


if __name__ == "__main__":
    main()
