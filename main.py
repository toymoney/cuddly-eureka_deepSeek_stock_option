"""
NSE OPTION-CHAIN MISPRICING ALERT SYSTEM
=========================================
Informational only – NOT investment advice.

Scope: only ATM, ATM+1, ATM-1 strikes are scanned. At most ONE alert per
stock per run; a stock with an existing OPEN alert is skipped until the
alert resolves.

Fixes in this revision
----------------------
* fetch_spot_quote() now uses the v3 LTP endpoint (the v2 one is deprecated
  and returns {"status":"success","data":{}} for index keys such as
  NSE_INDEX|Nifty Bank).
* The v3 response 'data' object is keyed by <EXCHANGE>:<TRADING_SYMBOL>
  (e.g. 'NSE_INDEX:Nifty 50'), so the lookup converts the request key's
  pipe '|' into a colon ':'.
* Index loop is now resilient: if the LTP call fails, it falls back to the
  option chain's underlying_spot_price and treats the spot move as neutral,
  so PCR + OI-bias cross-verification still runs.
* send_telegram() honours Telegram's 429 retry_after and logs each send.
"""

import os
import json
import math
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests
import yaml
from scipy.stats import norm

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
CONFIG_PATH = Path(__file__).parent / "config.yaml"
STATE_PATH  = Path(__file__).parent / "state.json"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


CFG = load_config()

UPSTOX_BASE   = "https://api.upstox.com"
TELEGRAM_BASE = "https://api.telegram.org/bot"


# ---------------------------------------------------------------------------
# UPSTOX HELPERS
# ---------------------------------------------------------------------------
def upstox_headers() -> dict:
    token = os.environ.get("UPSTOX_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN is not set")
    return {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
        "User-Agent": "NSE-Options-Alert/1.0",
    }


def upstox_get(path: str, params: dict | None = None) -> dict:
    r = requests.get(f"{UPSTOX_BASE}{path}", headers=upstox_headers(),
                     params=params, timeout=20)
    if r.status_code == 401:
        raise RuntimeError("UPSTOX_TOKEN_EXPIRED")
    r.raise_for_status()
    return r.json()


def fetch_option_chain(instrument_key: str, expiry: str) -> dict:
    return upstox_get("/v2/option/chain", {
        "instrument_key": instrument_key,
        "expiry_date": expiry,
    })


def fetch_spot_quote(instrument_key: str) -> dict:
    """
    Returns {'ltp': float, 'prev_close': float}.

    Uses the V3 LTP endpoint (V2 is deprecated and returns an empty data
    object for index keys such as NSE_INDEX|Nifty Bank). The response 'data'
    object is keyed by <EXCHANGE>:<TRADING_SYMBOL>, so the request key's
    pipe becomes a colon in the response (e.g. 'NSE_INDEX:Nifty 50').
    """
    data = upstox_get("/v3/market-quote/ltp",
                      {"instrument_key": instrument_key})
    payload = data.get("data") or {}

    response_key = instrument_key.replace("|", ":")
    row = payload.get(response_key)
    if row is None and len(payload) == 1:
        # Tolerate a different normalisation of the trading symbol
        row = next(iter(payload.values()))
    if row is None:
        raise KeyError(
            f"LTP response missing {response_key!r}; got {list(payload)}"
        )

    prev_close = row.get("cp") or row.get("prev_close") or row["last_price"]
    return {"ltp": float(row["last_price"]),
            "prev_close": float(prev_close)}


# ---------------------------------------------------------------------------
# BLACK-SCHOLES & GREEKS
# ---------------------------------------------------------------------------
def bs_price(S, K, T, r, q, sigma, option_type="call"):
    if T <= 0 or sigma <= 0:
        return max(S - K, 0) if option_type == "call" else max(K - S, 0)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def bs_rho(S, K, T, r, q, sigma, option_type="call"):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "call":
        return K * T * math.exp(-r * T) * norm.cdf(d2) / 100.0
    return -K * T * math.exp(-r * T) * norm.cdf(-d2) / 100.0


def compute_fair_value_and_rho(spot, strike, expiry_dt, iv, option_type):
    now = datetime.now(timezone.utc)
    T = max((expiry_dt - now).total_seconds() / (365.25 * 24 * 3600), 0)
    r = CFG["risk_free_rate"]
    q = CFG["dividend_yield"]
    sigma = iv / 100.0
    fair = bs_price(spot, strike, T, r, q, sigma, option_type)
    rho  = bs_rho(spot, strike, T, r, q, sigma, option_type)
    return fair, rho, T


# ---------------------------------------------------------------------------
# ATM ± N STRIKE SELECTION
# ---------------------------------------------------------------------------
def get_atm_strikes(chain_data: dict, spot: float, n_up_down: int = 1) -> set:
    """
    Return the set {ATM-N, ..., ATM, ..., ATM+N}. ATM = strike closest to spot.
    """
    strikes = sorted({row["strike_price"] for row in chain_data["data"]})
    if not strikes:
        return set()
    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
    lo = max(0, atm_idx - n_up_down)
    hi = min(len(strikes) - 1, atm_idx + n_up_down)
    return set(strikes[lo:hi + 1])


# ---------------------------------------------------------------------------
# LIQUIDITY
# ---------------------------------------------------------------------------
def is_liquid(market_data: dict) -> bool:
    volume = market_data.get("volume", 0)
    bid    = market_data.get("bid_price", 0)
    ask    = market_data.get("ask_price", 0)
    if volume > 0:
        return True
    if bid <= 0 or ask <= 0:
        return False
    mid = (bid + ask) / 2.0
    spread_pct = (ask - bid) / mid if mid > 0 else 1.0
    return spread_pct <= CFG["max_bid_ask_spread_pct"]


# ---------------------------------------------------------------------------
# INDEX BIAS
# ---------------------------------------------------------------------------
def compute_index_bias(chain_data: dict, spot_change_pct: float) -> dict:
    total_call_oi = total_put_oi = 0
    call_oi_change = put_oi_change = 0
    for row in chain_data["data"]:
        for side in ("call_options", "put_options"):
            md = row[side]["market_data"]
            oi = md.get("oi", 0)
            prev_oi = md.get("prev_oi", oi)
            chg = oi - prev_oi
            if side == "call_options":
                total_call_oi += oi
                call_oi_change += chg
            else:
                total_put_oi  += oi
                put_oi_change += chg
    pcr = total_put_oi / total_call_oi if total_call_oi else 0
    oi_change_bias = put_oi_change - call_oi_change

    if spot_change_pct > CFG["index_spot_move_threshold_pct"]:
        spot_dir = "BULLISH"
    elif spot_change_pct < -CFG["index_spot_move_threshold_pct"]:
        spot_dir = "BEARISH"
    else:
        spot_dir = "NEUTRAL"

    if pcr > CFG["index_pcr_bullish"] and oi_change_bias > 0:
        opt_dir = "BULLISH"
    elif pcr < CFG["index_pcr_bearish"] and oi_change_bias < 0:
        opt_dir = "BEARISH"
    else:
        opt_dir = "NEUTRAL"

    direction = spot_dir if spot_dir == opt_dir and spot_dir != "NEUTRAL" else "NEUTRAL"
    return {
        "direction": direction,
        "pcr": round(pcr, 3),
        "oi_change_bias": oi_change_bias,
        "spot_change_pct": round(spot_change_pct, 3),
        "spot_dir": spot_dir,
        "opt_dir": opt_dir,
    }


# ---------------------------------------------------------------------------
# TELEGRAM
# ---------------------------------------------------------------------------
def send_telegram(text: str, max_retries: int = 5):
    """
    Send a Telegram message. Handles 429 rate limits by honouring the
    server-provided retry_after value (with exponential-backoff fallback).
    Logs each successful send so the Actions log shows what happened.
    """
    token   = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    url     = f"{TELEGRAM_BASE}{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }

    for attempt in range(max_retries):
        r = requests.post(url, json=payload, timeout=15)

        if r.status_code == 429:
            try:
                retry_after = r.json().get("parameters", {}).get("retry_after", 0)
            except Exception:
                retry_after = 0
            wait = retry_after + 1 if retry_after else min(2 ** attempt, 60)
            print(f"Telegram 429 – sleeping {wait}s before retry {attempt + 1}/{max_retries}")
            time.sleep(wait)
            continue

        r.raise_for_status()
        # Compact success log (second line carries the symbol/strike)
        lines = text.splitlines()
        summary = lines[1] if len(lines) > 1 else text[:80]
        print(f"✅ Telegram sent: {summary}")
        return

    raise RuntimeError(f"Telegram sendMessage failed after {max_retries} retries")


def format_alert(a: dict) -> str:
    return (
        f"<b>DEEPSEEK ALERT</b>\n"
        f"Symbol: {a['symbol']} | Strike: {a['strike']} | Type: {a['option_type']}\n"
        f"LTP: {a['ltp']:.2f} | Theoretical: {a['theoretical']:.2f} | Gap: {a['gap_pct']:.2f}%\n"
        f"IV: {a['iv']:.2f}% | Delta: {a['delta']:.4f} | Gamma: {a['gamma']:.6f}\n"
        f"Theta: {a['theta']:.4f} | Vega: {a['vega']:.4f} | Rho: {a['rho']:.4f}\n"
        f"Days to expiry: {a['days_to_expiry']:.2f} | Years: {a['years_to_expiry']:.4f}\n"
        f"OI: {a['oi']} | OI change: {a['oi_change']}\n"
        f"Spot: {a['spot']:.2f}\n"
        f"Signal: {a['signal_direction']} | Index confirmation: {a['index_confirmation']}"
    )


# ---------------------------------------------------------------------------
# STATE
# ---------------------------------------------------------------------------
def load_state() -> dict:
    if STATE_PATH.exists():
        with open(STATE_PATH, "r") as f:
            return json.load(f)
    return {"alerts": {}, "last_index_bias": {}}


def save_state(state: dict):
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2, default=str)


def has_open_alert_for_stock(state: dict, symbol: str) -> bool:
    return any(a["symbol"] == symbol and a["status"] == "OPEN"
               for a in state["alerts"].values())


# ---------------------------------------------------------------------------
# OUTCOME TRACKING
# ---------------------------------------------------------------------------
def check_outcomes(state: dict):
    for key, alert in state["alerts"].items():
        if alert["status"] != "OPEN":
            continue
        try:
            quote = upstox_get("/v2/market-quote/ltp",
                               {"instrument_key": alert["instrument_key"]})
            current_ltp = quote["data"][alert["instrument_key"]]["last_price"]
        except Exception:
            continue
        if current_ltp >= alert["target"]:
            alert["status"] = "HIT"
            alert["resolved_at"] = datetime.now(timezone.utc).isoformat()
            send_telegram(
                f"<b>DEEPSEEK ALERT – TARGET HIT</b>\n"
                f"{alert['symbol']} {alert['strike']} {alert['option_type']} "
                f"reached target {alert['target']:.2f} (LTP {current_ltp:.2f})\n"
                f"Entry {alert['entry']:.2f} → Target {alert['target']:.2f}"
            )


# ---------------------------------------------------------------------------
# REVERSE TRADE (PAPER)
# ---------------------------------------------------------------------------
def maybe_send_reverse_trade(alert: dict):
    delta = abs(alert["delta"])
    days  = alert["days_to_expiry"]
    if delta < CFG["reverse_trade_min_delta"] and days < CFG["reverse_trade_max_days"]:
        send_telegram(
            f"<b>DEEPSEEK ALERT – PAPER REVERSE TRADE SUGGESTION</b>\n"
            f"Paper only – not a real order.\n"
            f"{alert['symbol']} {alert['strike']} {alert['option_type']}\n"
            f"Reason: Delta {delta:.4f} and {days:.1f} days left – "
            f"target {alert['target']:.2f} unlikely.\n"
            f"Suggested entry: {alert['ltp']:.2f} | Suggested exit: {alert['target']:.2f}\n"
            f"Time-based exit signal (not a stop-loss)."
        )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    state = load_state()
    now_utc = datetime.now(timezone.utc)
    errors = []

    # 1. Index cross-verification data – resilient to LTP endpoint failure
        # 1. Index cross-verification data – resilient to BOTH
    #    an LTP endpoint failure and an empty option chain
    index_bias = {}
    for idx in CFG["indices"]:
        try:
            chain = fetch_option_chain(idx["instrument_key"], idx["expiry_keyword"])

            # Upstox returns {"status":"success","data":[]} for an invalid
            # or expired expiry keyword (e.g. current_week on Bank Nifty,
            # which has monthly-only expiries since Nov 2024). Guard it.
            if not chain.get("data"):
                raise ValueError(
                    f"empty option chain for {idx['instrument_key']} "
                    f"with expiry keyword {idx['expiry_keyword']!r} "
                    f"- check that this index actually has that expiry"
                )

            spot = chain["data"][0]["underlying_spot_price"]

            try:
                q = fetch_spot_quote(idx["instrument_key"])
                change_pct = ((q["ltp"] - q["prev_close"]) / q["prev_close"]) * 100
            except Exception as e:
                print(f"Index {idx['name']}: LTP unavailable ({e}); "
                      f"using chain spot, spot move treated as neutral")
                change_pct = 0.0

            index_bias[idx["name"]] = compute_index_bias(chain, change_pct)
            print(f"Index {idx['name']}: {index_bias[idx['name']]}")
        except Exception as e:
            errors.append(f"Index {idx['name']}: {e}")

    state["last_index_bias"] = index_bias

    # 2. Stocks – ATM ± 1 only, at most one alert per stock per run
    for stock in CFG["stocks"]:
        if has_open_alert_for_stock(state, stock["symbol"]):
            print(f"Skipping {stock['symbol']}: OPEN alert already exists")
            continue

        candidates = []
        for expiry_kw in stock["expiry_keywords"]:
            try:
                chain = fetch_option_chain(stock["instrument_key"], expiry_kw)
            except Exception as e:
                errors.append(f"{stock['symbol']} {expiry_kw}: {e}")
                continue
            if not chain.get("data"):
                continue

            spot         = chain["data"][0]["underlying_spot_price"]
            expiry_str   = chain["data"][0]["expiry"]
            expiry_dt    = datetime.strptime(expiry_str, "%Y-%m-%d").replace(
                hour=15, minute=30,
                tzinfo=timezone(timedelta(hours=5, minutes=30)))
            days_to_exp  = (expiry_dt - now_utc).total_seconds() / 86400
            years_to_exp = days_to_exp / 365.25

            atm_strikes = get_atm_strikes(chain, spot,
                                          CFG.get("atm_strikes_each_side", 1))
            print(f"{stock['symbol']} {expiry_kw}: spot={spot} "
                  f"ATM±1={sorted(atm_strikes)}")

            for row in chain["data"]:
                strike = row["strike_price"]
                if strike not in atm_strikes:
                    continue
                for side, opt_type in (("call_options", "CE"),
                                       ("put_options",  "PE")):
                    opt    = row[side]
                    md     = opt["market_data"]
                    greeks = opt["option_greeks"]

                    if not is_liquid(md):
                        continue
                    ltp = md["ltp"]
                    if ltp <= 0:
                        continue
                    iv = greeks.get("iv", 0)
                    if iv <= 0:
                        continue

                    fair, rho, _ = compute_fair_value_and_rho(
                        spot, strike, expiry_dt, iv, opt_type.lower())
                    gap_pct = ((fair - ltp) / ltp) * 100
                    if abs(gap_pct) < CFG["min_gap_pct"]:
                        print(f"  scan {strike} {opt_type}: gap={gap_pct:+.2f}% "
                              f"(below {CFG['min_gap_pct']}%)")
                        continue
                    print(f"  candidate {strike} {opt_type}: gap={gap_pct:+.2f}%")

                    if gap_pct > 0:
                        signal_dir = "BULLISH" if opt_type == "CE" else "BEARISH"
                    else:
                        signal_dir = "BEARISH" if opt_type == "CE" else "BULLISH"

                    idx_bias  = index_bias.get(stock.get("index", "Nifty 50"),
                                               {"direction": "NEUTRAL"})
                    idx_dir   = idx_bias["direction"]
                    if idx_dir == signal_dir or idx_dir == "NEUTRAL":
                        confirmation = "CONFIRMED" if idx_dir == signal_dir else "NEUTRAL"
                    else:
                        print(f"  CONFLICT: {stock['symbol']} {strike} {opt_type} "
                              f"{signal_dir} vs index {idx_dir}")
                        continue

                    candidates.append({
                        "symbol": stock["symbol"],
                        "strike": strike,
                        "option_type": opt_type,
                        "instrument_key": opt["instrument_key"],
                        "expiry": expiry_str,
                        "entry": ltp, "target": fair,
                        "ltp": ltp, "theoretical": fair,
                        "gap_pct": round(gap_pct, 2),
                        "iv": round(iv, 2),
                        "delta": round(greeks.get("delta", 0), 4),
                        "gamma": round(greeks.get("gamma", 0), 6),
                        "theta": round(greeks.get("theta", 0), 4),
                        "vega":  round(greeks.get("vega", 0), 4),
                        "rho":   round(rho, 4),
                        "days_to_expiry":  round(days_to_exp, 2),
                        "years_to_expiry": round(years_to_exp, 4),
                        "oi": md.get("oi", 0),
                        "oi_change": md.get("oi", 0) - md.get("prev_oi", md.get("oi", 0)),
                        "spot": spot,
                        "signal_direction": signal_dir,
                        "index_confirmation": confirmation,
                        "status": "OPEN",
                        "alerted_at": now_utc.isoformat(),
                    })

            # Prefer the nearest expiry that produced a candidate
            if candidates:
                break

        if not candidates:
            print(f"{stock['symbol']}: no qualifying candidate this run")
            continue

        # Exactly one alert per stock: highest |gap| wins
        candidates.sort(key=lambda a: abs(a["gap_pct"]), reverse=True)
        best = candidates[0]
        alert_key = f"{best['instrument_key']}_{best['expiry']}"
        if alert_key in state["alerts"] and state["alerts"][alert_key]["status"] == "OPEN":
            continue

        send_telegram(format_alert(best))
        state["alerts"][alert_key] = best

        # Stay under Telegram's ~1 msg/sec per-chat limit
        time.sleep(1.2)
        maybe_send_reverse_trade(best)

    # 3. Resolve open alerts
    check_outcomes(state)

    # 4. Persist
    save_state(state)

    # 5. Loud failure on any index/chain error
    if errors:
        send_telegram("<b>DEEPSEEK ALERT – SYSTEM ERRORS</b>\n"
                      + "\n".join(errors[:5]))


if __name__ == "__main__":
    main()
