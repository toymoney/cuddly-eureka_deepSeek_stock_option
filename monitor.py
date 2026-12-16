#!/usr/bin/env python3
"""
NSE option-chain underpricing monitor — full universe edition.

Adds:
  - Parallel option-chain fetching (ThreadPoolExecutor).
  - Per-contract liquidity filter to skip stale/illiquid quotes.
  - Capped Heston/Bates grid for live pricing.
  - Thread-safe state updates.
"""

from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, time as dtime
from pathlib import Path

import numpy as np

from config import (
    IST,
    DOTS_THRESHOLD,
    VORTEX_ENABLED,
    OPTION_REQUIRE_VORTEX,
    OPTION_SCAN_INTERVAL_SEC,
    HESTON_N_U,
    HESTON_U_MAX,
    MARKET_CLOSE,
    MARKET_OPEN,
    MAX_WORKERS,
    MIN_BID_ASK_SPREAD_PCT,
    MIN_OI,
    MIN_PRICE_DIFF_PCT,
    MIN_VOLUME,
    RISK_FREE_RATE,
    SHADOW_SL_PCT,
    USE_ALL_UNDERLYINGS,
)
from pricing import (
    bates_price_vec,
    bs_price_vec,
    dots_adjusted_spot,
    ensemble_price,
    heston_price_vec,
    merton_price_vec,
    mmar_price_vec,
)
from state import (
    get_hurst,
    load_alerts_state,
    load_bates_params,
    load_ensemble_weights,
    load_heston_params,
    load_merton_params,
    save_alerts_state,
)
from telegram_client import send_telegram
from vortex_scanner import get_bias, run_vortex_scan, vortex_due
from upstox_client import (
    fetch_ltp_map,
    get_option_chain,
    load_all_nse_option_underlyings,
)

WATCHLIST_PATH = Path("watchlist.json")

# Thread-safety primitives
_STATE_LOCK = threading.Lock()
_UPSTOX_THROTTLE = threading.Semaphore(5)  # max 5 concurrent Upstox calls


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def fmt_num(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


def years_to_expiry(expiry: str, today: date) -> float:
    expiry_date = date.fromisoformat(expiry[:10])
    days = max((expiry_date - today).days, 0)
    return days / 365.0


def load_manual_watchlist() -> list[dict]:
    data = json.loads(WATCHLIST_PATH.read_text())
    out = []

    for item in data.get("indices", []):
        out.append({
            "name": item["name"],
            "instrument_key": item["instrument_key"],
            "expiry": item.get("expiry", "current_week"),
        })

    for item in data.get("stocks", []):
        out.append({
            "name": item["name"],
            "instrument_key": item["instrument_key"],
            "expiry": item.get("expiry", "current_month"),
        })

    return out


def load_underlyings() -> list[dict]:
    if USE_ALL_UNDERLYINGS:
        try:
            found = load_all_nse_option_underlyings()
            if found:
                return found
        except Exception as exc:
            print(f"Instrument master failed: {exc}")
            try:
                send_telegram(f"⚠️ Instrument master failed ({exc}); using watchlist.json")
            except Exception:
                pass
    return load_manual_watchlist()


def throttled_option_chain(instrument_key: str, expiry: str) -> list[dict]:
    with _UPSTOX_THROTTLE:
        return get_option_chain(instrument_key, expiry)


# ------------------------------------------------------------
# Shadow trade tracking
# ------------------------------------------------------------
def update_open_trades(state: dict) -> None:
    open_trades = [
        (key, trade)
        for key, trade in state["alerts"].items()
        if trade.get("status") == "OPEN"
    ]

    if not open_trades:
        return

    keys = [trade["instrument_key"] for _, trade in open_trades]
    ltp_map = fetch_ltp_map(keys)

    for _, trade in open_trades:
        ltp = ltp_map.get(trade["instrument_key"])
        if ltp is None:
            continue

        previous_ltp = float(trade.get("last_ltp", trade["entry"]))
        target = float(trade["target"])
        stop_loss = float(trade["sl"])

        if ltp >= target and previous_ltp < target:
            trade["status"] = "HIT_TARGET"
            trade["exit_ltp"] = ltp
            trade["exit_time"] = datetime.now(IST).isoformat()

        elif ltp <= stop_loss and previous_ltp > stop_loss:
            trade["status"] = "HIT_SL"
            trade["exit_ltp"] = ltp
            trade["exit_time"] = datetime.now(IST).isoformat()

        trade["last_ltp"] = ltp


# ------------------------------------------------------------
# Signal generation (thread-safe)
# ------------------------------------------------------------
def process_underlying(
    underlying: dict,
    state: dict,
    today: date,
    heston_params: dict,
    merton_params: dict,
    bates_params: dict,
    weights: dict[str, float],
) -> int:
    """
    Process one underlying. Returns number of new alerts created.
    Safe to call from multiple threads: all state mutation is locked.
    """
    new_alerts = 0

    chain = throttled_option_chain(
        underlying["instrument_key"],
        underlying["expiry"],
    )
    if not chain:
        return -2

    spot = float(chain[0].get("underlying_spot_price") or 0)
    if spot <= 0:
        return 0

    strikes = sorted({
        float(row["strike_price"])
        for row in chain
        if row.get("strike_price") is not None
    })
    if not strikes:
        return 0

    atm = min(strikes, key=lambda k: abs(k - spot))
    atm_idx = strikes.index(atm)
    selected = strikes[max(0, atm_idx - 1): atm_idx + 2]

    by_strike = {float(row["strike_price"]): row for row in chain}

    for strike in selected:
        row = by_strike.get(strike)
        if not row:
            continue

        expiry = row.get("expiry")
        if not expiry:
            continue

        T = years_to_expiry(expiry, today)
        if T <= 1e-6:
            continue

        call = row.get("call_options") or {}
        put = row.get("put_options") or {}
        call_md = call.get("market_data") or {}
        put_md = put.get("market_data") or {}

        dots = dots_adjusted_spot(
            spot=spot,
            call_bid=float(call_md.get("bid_price") or 0),
            call_ask=float(call_md.get("ask_price") or 0),
            put_bid=float(put_md.get("bid_price") or 0),
            put_ask=float(put_md.get("ask_price") or 0),
            strike=strike,
            T=T,
            r=RISK_FREE_RATE,
            threshold=DOTS_THRESHOLD,
        )
        S_adj = dots.adjusted_spot

        for side, option, greeks in (
            ("CE", call, call.get("option_greeks") or {}),
            ("PE", put, put.get("option_greeks") or {}),
        ):
            md = option.get("market_data") or {}
            ltp = float(md.get("ltp") or 0)
            if ltp <= 0:
                continue

            # --- Vortex+DEMA gate: CE needs BUY, PE needs SELL ---
            bias = get_bias(underlying["instrument_key"])
            if OPTION_REQUIRE_VORTEX and VORTEX_ENABLED:
                wanted = "BUY" if side == "CE" else "SELL"
                if not bias or bias["direction"] != wanted:
                    continue

            # --- Liquidity filter ---
            bid = float(md.get("bid_price") or 0)
            ask = float(md.get("ask_price") or 0)
            volume = float(md.get("volume") or 0)
            oi = float(md.get("oi") or 0)

            if bid <= 0 or ask <= 0:
                continue
            if (ask - bid) / ltp > MIN_BID_ASK_SPREAD_PCT:
                continue
            if volume < MIN_VOLUME and oi < MIN_OI:
                continue

            iv_raw = greeks.get("iv")
            sigma_mkt = float(iv_raw) / 100.0 if iv_raw else 0.0

            strikes_arr = np.array([strike], dtype=float)
            prices: dict[str, float] = {}

            if sigma_mkt > 0:
                try:
                    prices["bs"] = float(
                        bs_price_vec(
                            S_adj, strikes_arr, T, RISK_FREE_RATE,
                            sigma_mkt, side,
                        )[0]
                    )
                except Exception as exc:
                    print(f"BS error {underlying['name']} {strike} {side}: {exc}")

            try:
                prices["heston"] = float(
                    heston_price_vec(
                        S_adj, strikes_arr, T, RISK_FREE_RATE,
                        v0=heston_params["v0"],
                        kappa=heston_params["kappa"],
                        theta=heston_params["theta"],
                        sigma=heston_params["sigma"],
                        rho=heston_params["rho"],
                        side=side,
                        u_max=HESTON_U_MAX,
                        n_u=HESTON_N_U,
                    )[0]
                )
            except Exception as exc:
                print(f"Heston error {underlying['name']} {strike} {side}: {exc}")

            if sigma_mkt > 0:
                try:
                    prices["merton"] = float(
                        merton_price_vec(
                            S_adj, strikes_arr, T, RISK_FREE_RATE,
                            sigma=sigma_mkt,
                            lam=merton_params["lam"],
                            mu_j=merton_params["mu_j"],
                            sigma_j=merton_params["sigma_j"],
                            side=side,
                        )[0]
                    )
                except Exception as exc:
                    print(f"Merton error {underlying['name']} {strike} {side}: {exc}")

            try:
                prices["bates"] = float(
                    bates_price_vec(
                        S_adj, strikes_arr, T, RISK_FREE_RATE,
                        v0=bates_params["v0"],
                        kappa=bates_params["kappa"],
                        theta=bates_params["theta"],
                        sigma=bates_params["sigma"],
                        rho=bates_params["rho"],
                        lam=bates_params["lam"],
                        mu_j=bates_params["mu_j"],
                        sigma_j=bates_params["sigma_j"],
                        side=side,
                        u_max=HESTON_U_MAX,
                        n_u=HESTON_N_U,
                    )[0]
                )
            except Exception as exc:
                print(f"Bates error {underlying['name']} {strike} {side}: {exc}")

            if sigma_mkt > 0:
                try:
                    H = get_hurst(underlying["instrument_key"])
                    prices["mmar"] = float(
                        mmar_price_vec(
                            S_adj, strikes_arr, T, RISK_FREE_RATE,
                            sigma_mkt=sigma_mkt,
                            hurst=H,
                            side=side,
                        )[0]
                    )
                except Exception as exc:
                    print(f"MMAR error {underlying['name']} {strike} {side}: {exc}")

            theoretical = ensemble_price(prices, weights)
            if theoretical is None or theoretical <= 0:
                continue

            difference_pct = (theoretical - ltp) / ltp
            if difference_pct < MIN_PRICE_DIFF_PCT:
                continue

            instrument_key = option.get("instrument_key")
            if not instrument_key:
                continue

            trade_key = f"{today.isoformat()}|{instrument_key}"

            # Fast pre-check (no lock needed for read-only check)
            if trade_key in state["alerts"]:
                continue

            entry = round(ltp, 2)
            target = round(theoretical, 2)
            stop_loss = round(entry * (1.0 - SHADOW_SL_PCT), 2)
            if target <= entry:
                continue

            display = f"{underlying['name']} {fmt_num(strike)} {side}"
            message = (
                f"Buy {underlying['name']} {fmt_num(strike)} {side} "
                f"at {fmt_num(entry)}, Target {fmt_num(target)}, "
                f"SL {fmt_num(stop_loss)}"
            )
            if bias:
                message += (
                    f" | Vortex {bias['direction']} "
                    f"{bias['candle_time']:%H:%M}"
                )

            trade_data = {
                "display": display,
                "underlying": underlying["name"],
                "instrument_key": instrument_key,
                "strike": strike,
                "side": side,
                "entry": entry,
                "target": target,
                "sl": stop_loss,
                "theoretical": target,
                "alert_ltp": ltp,
                "last_ltp": entry,
                "difference_pct": round(difference_pct * 100, 2),
                "status": "OPEN",
                "created_at": datetime.now(IST).isoformat(),
                "model_prices": {k: round(v, 4) for k, v in prices.items()},
                "weights": weights,
                "vortex": bias["direction"] if bias else None,
                "vortex_candle": (
                    bias["candle_time"].isoformat() if bias else None
                ),
                "dots_applied": dots.applied,
                "dots_deviation_pct": round(dots.deviation_pct * 100, 3),
            }

            # Send Telegram first (slow IO), then record under lock
            try:
                send_telegram(message)
            except Exception as exc:
                print(f"Telegram error for {display}: {exc}")
                continue

            with _STATE_LOCK:
                if trade_key in state["alerts"]:
                    continue
                state["alerts"][trade_key] = trade_data
                save_alerts_state(state)
                new_alerts += 1

    return new_alerts


def process_underlying_safe(
    underlying: dict,
    state: dict,
    today: date,
    heston_params: dict,
    merton_params: dict,
    bates_params: dict,
    weights: dict[str, float],
) -> tuple[str, int]:
    """Wrapper that catches exceptions so the pool does not die."""
    try:
        n = process_underlying(
            underlying, state, today,
            heston_params, merton_params, bates_params, weights,
        )
        return underlying.get("name", "?"), n
    except Exception as exc:
        print(f"Error on {underlying.get('name')}: {exc}")
        return underlying.get("name", "?"), -1


# ------------------------------------------------------------
# EOD summary
# ------------------------------------------------------------
def send_eod_summary(state: dict) -> None:
    today = datetime.now(IST).date().isoformat()
    trades = [
        trade
        for key, trade in state["alerts"].items()
        if key.startswith(today + "|")
    ]

    counts: dict[str, int] = {}
    details: list[str] = []

    for trade in trades:
        status = trade.get("status", "OPEN")
        counts[status] = counts.get(status, 0) + 1

        line = (
            f"- {trade['display']} | "
            f"entry {fmt_num(trade['entry'])} | "
            f"target {fmt_num(trade['target'])} | "
            f"SL {fmt_num(trade['sl'])} | "
            f"{status}"
        )
        if trade.get("exit_ltp") is not None:
            line += f" @ {fmt_num(trade['exit_ltp'])}"
        details.append(line)

    # Telegram message limit is ~4096 chars; truncate if needed
    if len(details) > 50:
        details = details[:50] + [f"... and {len(trades) - 50} more"]

    summary = [
        f"NSE option alert summary {today}",
        f"Alerts sent: {len(trades)}",
        f"HIT_TARGET: {counts.get('HIT_TARGET', 0)}",
        f"HIT_SL: {counts.get('HIT_SL', 0)}",
        f"OPEN: {counts.get('OPEN', 0)}",
        "",
    ]
    summary.extend(details if details else ["No alerts today."])
    send_telegram("\n".join(summary))


# ------------------------------------------------------------
# Entry point
# ------------------------------------------------------------
SCAN_INTERVAL_SEC = 60
MAX_RUN_MINUTES = 350  # GitHub hosted jobs are capped at 360 min


def run_scan(state, underlyings, params) -> tuple[int, int, int]:
    heston_params, merton_params, bates_params, weights = params
    today = datetime.now(IST).date()
    total_new = errors = empty = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [
            pool.submit(
                process_underlying_safe,
                u, state, today,
                heston_params, merton_params, bates_params, weights,
            )
            for u in underlyings
        ]
        for fut in as_completed(futures):
            _, n = fut.result()
            if n == -1:
                errors += 1
            elif n == -2:
                empty += 1
            else:
                total_new += n
    return total_new, errors, empty


def main() -> None:
    started = datetime.now(IST)
    if started.weekday() >= 5:
        return

    open_dt = started.replace(
        hour=MARKET_OPEN[0], minute=MARKET_OPEN[1], second=0, microsecond=0
    )
    close_dt = started.replace(
        hour=MARKET_CLOSE[0], minute=MARKET_CLOSE[1], second=0, microsecond=0
    )
    if started >= close_dt:
        state = load_alerts_state()
        update_open_trades(state)
        today = started.date().isoformat()
        if state.get("last_eod_summary_date") != today:
            send_eod_summary(state)
            state["last_eod_summary_date"] = today
        save_alerts_state(state)
        return

    # Wait for the open (cron may start the job a little early)
    wait = (open_dt - started).total_seconds()
    if wait > 0:
        if wait > 45 * 60:
            return
        time.sleep(wait)

    deadline = min(close_dt, started + timedelta(minutes=MAX_RUN_MINUTES))

    state = load_alerts_state()
    params = (
        load_heston_params(),
        load_merton_params(),
        load_bates_params(),
        load_ensemble_weights(),
    )
    underlyings = load_underlyings()
    print(f"Loaded {len(underlyings)} underlyings, {MAX_WORKERS} workers")
    if not underlyings:
        try:
            send_telegram("⚠️ Option scanner: 0 underlyings loaded")
        except Exception as exc:
            print(f"Telegram error: {exc}")
        return

    try:
        send_telegram(
            f"Option monitor running until "
            f"{deadline.strftime('%H:%M')} IST "
            f"({len(underlyings)} underlyings)"
        )
    except Exception as exc:
        print(f"Telegram error: {exc}")

    cycle = 0
    last_scan = 0.0
    empty_alerted = False
    while True:
        cycle_start = time.time()
        cycle += 1
        try:
            update_open_trades(state)
            if VORTEX_ENABLED and vortex_due(datetime.now(IST)):
                v_new = run_vortex_scan(underlyings, state)
                print(f"Vortex scan done ({v_new} standalone alerts)")
            if time.time() - last_scan >= OPTION_SCAN_INTERVAL_SEC:
                total_new, errors, empty = run_scan(
                    state, underlyings, params
                )
                last_scan = time.time()
                print(
                    f"[{datetime.now(IST):%H:%M:%S}] cycle {cycle}: "
                    f"{total_new} new, {errors} errors, "
                    f"{empty}/{len(underlyings)} empty chains"
                )
                if empty == len(underlyings) and not empty_alerted:
                    empty_alerted = True
                    send_telegram(
                        "⚠️ Option scanner: every option chain came back "
                        "empty (Upstox token expired or rate limit hit - "
                        "see Actions log for the HTTP status)"
                    )
                elif empty < len(underlyings):
                    empty_alerted = False
            save_alerts_state(state)
        except Exception as exc:
            print(f"Cycle {cycle} failed: {exc}")

        now = datetime.now(IST)
        if now >= deadline:
            break
        sleep_for = SCAN_INTERVAL_SEC - (time.time() - cycle_start)
        remaining = (deadline - now).total_seconds()
        time.sleep(max(1, min(sleep_for, remaining)))

    now = datetime.now(IST)
    if now >= close_dt - timedelta(seconds=5):
        update_open_trades(state)
        today = now.date().isoformat()
        if state.get("last_eod_summary_date") != today:
            send_eod_summary(state)
            state["last_eod_summary_date"] = today
        save_alerts_state(state)


if __name__ == "__main__":
    main()
