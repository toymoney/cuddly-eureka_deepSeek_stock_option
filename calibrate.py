#!/usr/bin/env python3
"""
Optional check: fetch one option chain and print how each model fits it.
Not needed for running the bot - monitor.py calibrates every chain itself
on every scan and saves the fits to state/calibration.json.

    python calibrate.py --underlying "NSE_INDEX|Nifty 50" --expiry current_week
"""

from __future__ import annotations

import argparse
from datetime import datetime

from config import IST, RISK_FREE_RATE
from monitor import build_quotes, calibrate_chain
from pricing import dots_forward, years_to_expiry
from upstox_client import get_option_chain


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--underlying", required=True)
    parser.add_argument("--expiry", default="current_week")
    args = parser.parse_args()

    chain = get_option_chain(args.underlying, args.expiry)
    if not chain:
        print("No chain data returned.")
        return
    now = datetime.now(IST)
    spot = float(chain[0].get("underlying_spot_price") or 0)
    quotes = build_quotes(chain)
    T = years_to_expiry(quotes[0]["expiry"], now)
    dots = dots_forward(spot, quotes, T, RISK_FREE_RATE)
    print(f"spot {spot}  forward {dots.forward:.2f}  "
          f"T {T * 365:.3f} days  DOTS deviation {dots.deviation_pct:.3%}")
    cal = calibrate_chain(args.underlying, quotes, dots.forward, T, now)
    print(f"quotes used: {cal['n_quotes']}  ATM IV: {cal.get('atm_iv', 0):.2%}")
    for model, fit in cal["fits"].items():
        print(f"{model:7s} ok={fit['ok']!s:5s} rmse={fit['rmse']:.2f} "
              f"half-spreads  {fit['params']}")


if __name__ == "__main__":
    main()
