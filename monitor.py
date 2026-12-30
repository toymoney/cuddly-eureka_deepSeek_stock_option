#!/usr/bin/env python3
"""
NSE option-chain gap monitor.

Each scan, for every underlying whose Vortex+DEMA signal is active:
  1. Fetch the option chain.
  2. DOTS: get the option-implied forward from put-call parity.
  3. Calibrate the smile-BS, Heston, Merton and Bates models to the chain
     (OTM mids, errors measured in half-spreads). Models that cannot fit the
     chain within CAL_MAX_RMSE half-spreads are dropped for that underlying.
  4. MMAR: forecast volatility to expiry from the underlying's own 10-min
     returns and Hurst exponent (no option prices used).
  5. For ATM +/- STRIKES_EACH_SIDE in the signal's direction (CE for BUY,
     PE for SELL), compare the ensemble fair value with the ASK. Alert when
     the gap >= MIN_PRICE_DIFF_PCT and enough models agree.
Shadow trades are tracked to target / SL / end of day and summarised on
Telegram.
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
    CAL_MAX_RMSE,
    CAL_MAX_SPREAD_PCT,
    CAL_MAX_STRIKES,
    CAL_MIN_MID,
    CAL_MIN_QUOTES,
    CAL_REFIT_MIN,
    DAILY_PICK_ENABLED,
    DAILY_PICK_TIME,
    IST,
    MARKET_CLOSE,
    MARKET_OPEN,
    MAX_WORKERS,
    MIN_BID_ASK_SPREAD_PCT,
    MIN_MINUTES_TO_EXPIRY,
    MIN_MODELS_AGREE,
    AGREE_MARGIN_PCT,
    CHAIN_GAP_MIN_PCT,
    MMAR_MAX_IV_RATIO,
    MIN_OI,
    MIN_PRICE_DIFF_PCT,
    MIN_VALID_MODELS,
    MIN_VOLUME,
    OPTION_REQUIRE_VORTEX,
    OPTION_SCAN_INTERVAL_SEC,
    RISK_FREE_RATE,
    SHADOW_SL_PCT,
    STRIKES_EACH_SIDE,
    USE_ALL_UNDERLYINGS,
    VORTEX_ENABLED,
)
from paper import Paper
from pricing import (
    MODEL_SPECS,
    calibrate,
    dots_forward,
    ensemble_price,
    implied_vol,
    initial_guess,
    mmar_forecast,
    price_mmar,
    years_to_expiry,
)
from state import (
    OLD_MODEL_STATUS,
    load_alerts_state,
    load_calibration_state,
    load_ensemble_weights,
    save_alerts_state,
    save_calibration_state,
)
from telegram_client import send_telegram
from upstox_client import (
    fetch_ltp_map,
    get_option_chain,
    load_all_nse_option_underlyings,
)
from vortex_scanner import get_bias, get_close_series, run_vortex_scan, vortex_due

WATCHLIST_PATH = Path("watchlist.json")
CAL_MODELS = ("bs", "heston", "merton", "bates")

_STATE_LOCK = threading.Lock()
_CAL_LOCK = threading.Lock()
_UPSTOX_THROTTLE = threading.Semaphore(5)  # max 5 concurrent Upstox calls
PAPER = Paper()                            # paper trades, never real orders
_CALIBRATION: dict = {}                    # underlying_key -> latest fits


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def fmt_num(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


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


def _quote(option: dict) -> dict | None:
    """Two-sided quote from an Upstox chain leg, or None."""
    md = option.get("market_data") or {}
    bid = float(md.get("bid_price") or 0)
    ask = float(md.get("ask_price") or 0)
    if bid <= 0 or ask <= 0 or ask < bid:
        return None
    greeks = option.get("option_greeks") or {}
    return {
        "bid": bid,
        "ask": ask,
        "mid": 0.5 * (bid + ask),
        "ltp": float(md.get("ltp") or 0),
        "volume": float(md.get("volume") or 0),
        "oi": float(md.get("oi") or 0),
        "iv": float(greeks.get("iv") or 0) / 100.0,
        "instrument_key": option.get("instrument_key"),
    }


def build_quotes(chain: list[dict]) -> list[dict]:
    out = []
    for row in chain:
        if row.get("strike_price") is None:
            continue
        out.append({
            "strike": float(row["strike_price"]),
            "expiry": row.get("expiry"),
            "call": _quote(row.get("call_options") or {}),
            "put": _quote(row.get("put_options") or {}),
        })
    return sorted(out, key=lambda q: q["strike"])


def calibration_set(quotes: list[dict], F: float):
    """OTM quotes near the forward: strikes, is_call, mids, errors."""
    near = sorted(quotes, key=lambda q: abs(q["strike"] - F))[:CAL_MAX_STRIKES]
    K, is_call, mid, err = [], [], [], []
    for q in near:
        call_side = q["strike"] >= F
        leg = q["call"] if call_side else q["put"]
        if not leg or leg["mid"] < CAL_MIN_MID:
            continue
        if (leg["ask"] - leg["bid"]) / leg["mid"] > CAL_MAX_SPREAD_PCT:
            continue
        K.append(q["strike"])
        is_call.append(call_side)
        mid.append(leg["mid"])
        err.append(max(0.5 * (leg["ask"] - leg["bid"]), 0.05, 0.005 * leg["mid"]))
    return (np.array(K), np.array(is_call, bool), np.array(mid), np.array(err))


def atm_iv_guess(quotes, F, T, r) -> float:
    q = min(quotes, key=lambda q: abs(q["strike"] - F))
    for leg, is_call in ((q["call"], True), (q["put"], False)):
        if leg:
            iv = implied_vol(leg["mid"], F, q["strike"], T, r, is_call)
            if math.isfinite(iv):
                return iv
            if leg.get("iv"):
                return leg["iv"]
    return 0.2


def calibrate_chain(key: str, quotes: list[dict], F: float, T: float,
                    now: datetime) -> dict:
    """Fit every calibrated model to this chain; warm-start from last fit."""
    with _CAL_LOCK:
        prev = _CALIBRATION.get(key) or {}
    if (CAL_REFIT_MIN > 0 and prev.get("time")
            and now - datetime.fromisoformat(prev["time"])
            < timedelta(minutes=CAL_REFIT_MIN)
            and abs(prev.get("forward", F) / F - 1) < 0.003):
        return prev

    K, is_call, mid, err = calibration_set(quotes, F)
    result = {"time": now.isoformat(), "forward": F, "T": T,
              "n_quotes": int(len(K)), "fits": {}}
    if len(K) < CAL_MIN_QUOTES:
        return result

    atm_iv = atm_iv_guess(quotes, F, T, RISK_FREE_RATE)
    result["atm_iv"] = atm_iv
    prev_fits = prev.get("fits") or {}
    for model in CAL_MODELS:
        x0 = (prev_fits.get(model) or {}).get("params")
        if not x0 or set(x0) != set(MODEL_SPECS[model][1]):
            x0 = initial_guess(model, atm_iv)
        if model == "bates" and "heston" in result["fits"] and not prev_fits.get("bates"):
            x0 = {**initial_guess("bates", atm_iv),
                  **result["fits"]["heston"]["params"]}
        fit = calibrate(model, F, T, RISK_FREE_RATE, K, is_call, mid, err,
                        x0, CAL_MAX_RMSE)
        result["fits"][model] = {"params": fit.params,
                                 "rmse": round(fit.rmse, 3), "ok": fit.ok}

    with _CAL_LOCK:
        _CALIBRATION[key] = result
    return result


def note_gap(state: dict, today: str, display: str, gap: float,
             agree: int, valid: int) -> None:
    """Keep the day's largest gap for the EOD report."""
    with _STATE_LOCK:
        stats = state["gap_stats"].setdefault(today, {"checked": 0})
        stats["checked"] = stats.get("checked", 0) + 1
        if gap > stats.get("max_gap_frac", -1e9):
            stats.update({"max_gap_frac": gap, "max_gap": round(gap * 100, 2),
                          "display": display, "agree": f"{agree}/{valid}"})


# ------------------------------------------------------------
# Shadow trade tracking
# ------------------------------------------------------------
def update_open_trades(state: dict) -> None:
    open_trades = [t for t in state["alerts"].values()
                   if t.get("status") == "OPEN"]
    if not open_trades:
        return

    ltp_map = fetch_ltp_map([t["instrument_key"] for t in open_trades])
    for trade in open_trades:
        ltp = ltp_map.get(trade["instrument_key"])
        if ltp is None:
            continue
        trade["ltp_updates"] = trade.get("ltp_updates", 0) + 1
        trade["max_ltp"] = max(float(trade.get("max_ltp", ltp)), ltp)
        trade["min_ltp"] = min(float(trade.get("min_ltp", ltp)), ltp)
        if ltp >= float(trade["target"]):
            trade["status"] = "HIT_TARGET"
        elif ltp <= float(trade["sl"]):
            trade["status"] = "HIT_SL"
        if trade["status"] != "OPEN":
            trade["exit_ltp"] = ltp
            trade["exit_time"] = datetime.now(IST).isoformat()
        trade["last_ltp"] = ltp


def close_day_trades(state: dict, today: str) -> None:
    """Intraday shadow trades still open at EOD exit at the last price."""
    for key, trade in state["alerts"].items():
        if trade.get("status") == "OPEN" and key[:10] <= today:
            trade["status"] = "EOD_EXIT"
            trade["exit_ltp"] = trade.get("last_ltp", trade["entry"])
            trade["exit_time"] = datetime.now(IST).isoformat()


# ------------------------------------------------------------
# Signal generation (thread-safe)
# ------------------------------------------------------------
def process_underlying(underlying: dict, state: dict, now: datetime,
                       weights: dict[str, float],
                       candidates: list | None = None,
                       ignore_vortex: bool = False) -> int:
    """
    Returns new alerts, -2 for an empty chain, -3 when skipped (no signal).
    Every option priced above its ask by a majority of models is appended to
    `candidates` (for the daily pick), whether or not it reaches the trigger.
    ignore_vortex: daily-pick fallback scan, checks both CE and PE and sends
    nothing itself.
    """
    key = underlying["instrument_key"]
    gate = OPTION_REQUIRE_VORTEX and VORTEX_ENABLED and not ignore_vortex
    bias = get_bias(key)
    if gate and not bias:
        return -3
    sides = ("CE", "PE")
    if gate:
        sides = ("CE",) if bias["direction"] == "BUY" else ("PE",)

    chain = throttled_option_chain(key, underlying["expiry"])
    if not chain:
        return -2
    spot = float(chain[0].get("underlying_spot_price") or 0)
    quotes = build_quotes(chain)
    if spot <= 0 or not quotes or not quotes[0].get("expiry"):
        return 0

    expiry = quotes[0]["expiry"]
    T = years_to_expiry(expiry, now)
    if T * 365 * 24 * 60 < MIN_MINUTES_TO_EXPIRY:
        return 0

    dots = dots_forward(spot, quotes, T, RISK_FREE_RATE)
    F = dots.forward
    cal = calibrate_chain(key, quotes, F, T, now)
    fits = {m: f for m, f in cal["fits"].items() if f["ok"]}

    mmar = mmar_forecast(get_close_series(key), now, expiry, T)
    if mmar and cal.get("atm_iv"):
        # One wild week must not double a price: cap MMAR vol vs implied vol
        mmar.sigma = min(mmar.sigma, MMAR_MAX_IV_RATIO * cal["atm_iv"])

    strikes = [q["strike"] for q in quotes]
    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - F))
    targets = quotes[max(0, atm_idx - STRIKES_EACH_SIDE):
                     atm_idx + STRIKES_EACH_SIDE + 1]
    today = now.date().isoformat()
    new_alerts = 0

    for q in targets:
        for side in sides:
            leg = q["call"] if side == "CE" else q["put"]
            if not leg or not leg.get("instrument_key"):
                continue
            if (leg["ask"] - leg["bid"]) / leg["mid"] > MIN_BID_ASK_SPREAD_PCT:
                continue
            if leg["volume"] < MIN_VOLUME and leg["oi"] < MIN_OI:
                continue

            K = np.array([q["strike"]])
            is_call = side == "CE"
            prices: dict[str, float] = {}
            for model, fit in fits.items():
                pricer = MODEL_SPECS[model][0]
                try:
                    prices[model] = float(pricer(fit["params"], F, K, T,
                                                 RISK_FREE_RATE, is_call)[0])
                except Exception as exc:
                    print(f"{model} price error {underlying['name']}: {exc}")
            if mmar:
                prices["mmar"] = float(price_mmar(mmar, F, K, T,
                                                  RISK_FREE_RATE, is_call)[0])

            valid = {m: p for m, p in prices.items()
                     if math.isfinite(p) and p > 0}
            fair = ensemble_price(valid, weights)
            if fair is None:
                continue
            ask = leg["ask"]
            gap = (fair - ask) / ask
            # A model "agrees" only if it is clearly above the ask
            agree = sum(1 for p in valid.values()
                        if p >= ask * (1.0 + AGREE_MARGIN_PCT))
            # The gap must exist in the chain-fitted models on their own;
            # MMAR (realized vol) can only confirm it, not create it.
            chain_px = {m: p for m, p in valid.items() if m in CAL_MODELS}
            chain_fair = ensemble_price(chain_px, weights)
            chain_gap = (chain_fair - ask) / ask if chain_fair else -1.0
            chain_up = sum(1 for p in chain_px.values() if p > ask)
            mmar_ok = "mmar" not in valid or valid["mmar"] > ask
            display = f"{underlying['name']} {fmt_num(q['strike'])} {side}"
            note_gap(state, today, display, chain_gap, agree, len(valid))

            trade_key = f"{today}|{leg['instrument_key']}"
            if trade_key in state["alerts"]:
                continue

            entry = round(ask, 2)
            target = round(chain_fair or fair, 2)
            stop_loss = round(entry * (1.0 - SHADOW_SL_PCT), 2)
            model_txt = ", ".join(f"{m} {fmt_num(round(p, 2))}"
                                  for m, p in sorted(valid.items()))
            message = (
                f"Buy {display} at {fmt_num(entry)} (ask), "
                f"Target {fmt_num(target)}, SL {fmt_num(stop_loss)}\n"
                f"Gap {chain_gap * 100:.1f}% (chain models), "
                f"{gap * 100:.1f}% with MMAR | {agree}/{len(valid)} models "
                f"{AGREE_MARGIN_PCT * 100:.0f}%+ above ask\n"
                f"Models: {model_txt}"
            )
            if bias:
                message += (f"\nVortex {bias['direction']} "
                            f"{bias['candle_time']:%H:%M}")
            elif ignore_vortex:
                message += "\nNo Vortex filter (fallback scan)"

            trade_data = {
                "display": display,
                "underlying": underlying["name"],
                "underlying_key": key,
                "instrument_key": leg["instrument_key"],
                "expiry": expiry,
                "strike": q["strike"],
                "side": side,
                "entry": entry,
                "target": target,
                "sl": stop_loss,
                "theoretical": target,
                "bid": leg["bid"],
                "ask": leg["ask"],
                "alert_ltp": leg["ltp"],
                "last_ltp": leg["ltp"] or entry,
                "difference_pct": round(gap * 100, 2),
                "chain_gap_pct": round(chain_gap * 100, 2),
                "models_agree": f"{agree}/{len(valid)}",
                "status": "OPEN",
                "created_at": now.isoformat(),
                "T_years": round(T, 6),
                "spot": spot,
                "forward": round(F, 2),
                "dots_deviation_pct": round(dots.deviation_pct * 100, 3),
                "model_prices": {k: round(v, 4) for k, v in prices.items()},
                "fit_rmse": {m: f["rmse"] for m, f in cal["fits"].items()},
                "mmar_sigma": round(mmar.sigma, 4) if mmar else None,
                "hurst": round(mmar.hurst, 3) if mmar else None,
                "atm_iv": round(cal.get("atm_iv", 0), 4),
                "weights": weights,
                "vortex": bias["direction"] if bias else None,
                "vortex_candle": (bias["candle_time"].isoformat()
                                  if bias else None),
            }

            if (candidates is not None and len(chain_px) >= 2
                    and chain_up * 2 > len(chain_px) and chain_gap > 0
                    and mmar_ok):
                with _STATE_LOCK:
                    candidates.append({"gap": chain_gap, "key": trade_key,
                                       "trade": trade_data,
                                       "message": message})

            if ignore_vortex:
                continue
            if len(valid) < MIN_VALID_MODELS or agree < MIN_MODELS_AGREE:
                continue
            if len(chain_px) < 2 or chain_gap < CHAIN_GAP_MIN_PCT:
                continue
            if gap < MIN_PRICE_DIFF_PCT or not mmar_ok:
                continue

            try:
                send_telegram(message)
            except Exception as exc:
                print(f"Telegram error for {display}: {exc}")
                continue

            with _STATE_LOCK:
                if trade_key in state["alerts"]:
                    continue
                state["alerts"][trade_key] = trade_data
                PAPER.enter(trade_data, "normal")
                save_alerts_state(state)
                new_alerts += 1

    return new_alerts


def process_underlying_safe(underlying: dict, state: dict, now: datetime,
                            weights: dict[str, float],
                            candidates: list | None = None,
                            ignore_vortex: bool = False) -> tuple[str, int]:
    try:
        return underlying.get("name", "?"), process_underlying(
            underlying, state, now, weights, candidates, ignore_vortex)
    except Exception as exc:
        print(f"Error on {underlying.get('name')}: {exc}")
        return underlying.get("name", "?"), -1


# ------------------------------------------------------------
# EOD summary
# ------------------------------------------------------------
def send_eod_summary(state: dict) -> None:
    today = datetime.now(IST).date().isoformat()
    trades = [t for k, t in state["alerts"].items() if k.startswith(today + "|")]

    counts: dict[str, int] = {}
    details: list[str] = []
    pnl: list[float] = []
    for trade in trades:
        status = trade.get("status", "OPEN")
        counts[status] = counts.get(status, 0) + 1
        tag = "📌 " if trade.get("pick") == "daily" else ""
        line = (f"- {tag}{trade['display']} | entry {fmt_num(trade['entry'])} | "
                f"target {fmt_num(trade['target'])} | SL {fmt_num(trade['sl'])}"
                f" | {status}")
        if trade.get("exit_ltp") is not None:
            move = (float(trade["exit_ltp"]) - trade["entry"]) / trade["entry"]
            pnl.append(move)
            line += f" @ {fmt_num(trade['exit_ltp'])} ({move * 100:+.1f}%)"
        details.append(line)

    if len(details) > 40:
        details = details[:40] + [f"... and {len(trades) - 40} more"]

    stats = state.get("gap_stats", {}).get(today, {})
    summary = [
        f"NSE option gap summary {today}",
        f"Alerts sent: {len(trades)}",
        f"HIT_TARGET: {counts.get('HIT_TARGET', 0)} | "
        f"HIT_SL: {counts.get('HIT_SL', 0)} | "
        f"EOD_EXIT: {counts.get('EOD_EXIT', 0)}",
    ]
    if pnl:
        summary.append(f"Avg move per alert: {np.mean(pnl) * 100:+.2f}% "
                       f"(from entry at ask)")
    if stats.get("checked"):
        summary.append(
            f"Options checked: {stats['checked']} | biggest gap: "
            f"{stats.get('max_gap', 0):+.1f}% on {stats.get('display')} "
            f"({stats.get('agree')} models) | trigger "
            f"{MIN_PRICE_DIFF_PCT * 100:.0f}%")
    with _CAL_LOCK:
        fitted = list(_CALIBRATION.values())
    if fitted:
        ok = {m: sum(1 for c in fitted if c["fits"].get(m, {}).get("ok"))
              for m in CAL_MODELS}
        summary.append("Chains fitted: " + ", ".join(
            f"{m} {n}/{len(fitted)}" for m, n in ok.items()))
    summary.append("")
    summary.extend(details if details else ["No alerts today."])
    send_telegram("\n".join(summary))


def finish_day(state: dict) -> None:
    today = datetime.now(IST).date().isoformat()
    update_open_trades(state)
    close_day_trades(state, today)
    if state.get("last_eod_summary_date") != today:
        send_eod_summary(state)
        state["last_eod_summary_date"] = today
    save_alerts_state(state)
    with _CAL_LOCK:
        if _CALIBRATION:
            save_calibration_state(_CALIBRATION)
    PAPER.finish()


# ------------------------------------------------------------
# Entry point
# ------------------------------------------------------------
SCAN_INTERVAL_SEC = 60
MAX_RUN_MINUTES = 350  # GitHub hosted jobs are capped at 360 min


def run_scan(state, underlyings, weights, candidates=None,
             ignore_vortex=False) -> tuple[int, int, int, int]:
    now = datetime.now(IST)
    total_new = errors = empty = skipped = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(process_underlying_safe, u, state, now, weights,
                               candidates, ignore_vortex)
                   for u in underlyings]
        for fut in as_completed(futures):
            _, n = fut.result()
            if n == -1:
                errors += 1
            elif n == -2:
                empty += 1
            elif n == -3:
                skipped += 1
            else:
                total_new += n
    with _CAL_LOCK:
        if _CALIBRATION:
            save_calibration_state(_CALIBRATION)
    return total_new, errors, empty, skipped


def _pick_time(now: datetime) -> datetime:
    hh, mm = (int(x) for x in DAILY_PICK_TIME.split(":"))
    return now.replace(hour=hh, minute=mm, second=0, microsecond=0)


def maybe_daily_pick(state: dict, candidates: list, weights: dict) -> None:
    """
    Guarantee one alert a day: if no option has crossed the trigger by
    DAILY_PICK_TIME, send the best option from the latest scan (biggest gap
    below fair value, majority of models agreeing). If the latest scan had no
    candidate, scan the watchlist.json names without the Vortex filter.
    """
    if not DAILY_PICK_ENABLED:
        return
    now = datetime.now(IST)
    today = now.date().isoformat()
    if state.get("daily_pick_date") == today or now < _pick_time(now):
        return
    if now.time() >= dtime(MARKET_CLOSE[0], MARKET_CLOSE[1]) or any(
            k.startswith(today + "|") and t.get("status") != OLD_MODEL_STATUS
            for k, t in state["alerts"].items()):
        state["daily_pick_date"] = today  # already alerted today / too late
        return

    pool = [c for c in candidates if c["key"] not in state["alerts"]]
    if not pool:
        fallback: list = []
        run_scan(state, load_manual_watchlist(), weights, fallback,
                 ignore_vortex=True)
        pool = [c for c in fallback if c["key"] not in state["alerts"]]

    state["daily_pick_date"] = today
    if not pool:
        best = state.get("gap_stats", {}).get(today, {})
        send_telegram(
            f"📌 Daily pick {today}: no option is priced below fair value by "
            f"most models right now, so no buy today. Biggest gap seen: "
            f"{best.get('max_gap', 0):+.1f}% on {best.get('display', '-')}.")
        return

    best = max(pool, key=lambda c: c["gap"])
    trade = {**best["trade"], "pick": "daily"}
    send_telegram(
        "📌 Daily pick (no alert passed all filters today; this is the "
        "best gap right now)\n" + best["message"])
    with _STATE_LOCK:
        state["alerts"][best["key"]] = trade
        PAPER.enter(trade, "daily")
        save_alerts_state(state)


def main() -> None:
    started = datetime.now(IST)
    if started.weekday() >= 5:
        return

    open_dt = started.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1],
                              second=0, microsecond=0)
    close_dt = started.replace(hour=MARKET_CLOSE[0], minute=MARKET_CLOSE[1],
                               second=0, microsecond=0)
    if started >= close_dt:
        finish_day(load_alerts_state())
        return

    wait = (open_dt - started).total_seconds()
    if wait > 0:
        if wait > 45 * 60:
            return
        time.sleep(wait)

    deadline = min(close_dt, started + timedelta(minutes=MAX_RUN_MINUTES))

    state = load_alerts_state()
    save_alerts_state(state)
    _CALIBRATION.update(load_calibration_state())  # warm starts
    weights = load_ensemble_weights()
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
            f"Option gap monitor (calibrated models) running until "
            f"{deadline.strftime('%H:%M')} IST ({len(underlyings)} underlyings)"
        )
    except Exception as exc:
        print(f"Telegram error: {exc}")

    PAPER.start()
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
                candidates: list = []
                total_new, errors, empty, skipped = run_scan(
                    state, underlyings, weights, candidates)
                maybe_daily_pick(state, candidates, weights)
                last_scan = time.time()
                fetched = len(underlyings) - skipped
                print(f"[{datetime.now(IST):%H:%M:%S}] cycle {cycle}: "
                      f"{total_new} new, {errors} errors, {empty}/{fetched} "
                      f"empty chains, {skipped} without Vortex signal")
                if fetched and empty == fetched and not empty_alerted:
                    empty_alerted = True
                    send_telegram(
                        "⚠️ Option scanner: every option chain came back "
                        "empty (Upstox token expired or rate limit hit - "
                        "see Actions log for the HTTP status)")
                elif empty < fetched:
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

    if datetime.now(IST) >= close_dt - timedelta(seconds=5):
        finish_day(state)
    else:
        save_alerts_state(state)
        PAPER.stop()  # the second window picks up what is still open


if __name__ == "__main__":
    main()
