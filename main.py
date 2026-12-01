"""NSE option alerts: repaired pricing, quote lookup and state tracking."""

import html
import json
import math
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests
import yaml
from scipy.stats import norm


ROOT = Path(__file__).resolve().parent
STATE_PATH = ROOT / "state.json"
IST = timezone(timedelta(hours=5, minutes=30))
PRICING_VERSION = 2

with (ROOT / "config.yaml").open(encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


def utcnow():
    return datetime.now(timezone.utc)


def log(message):
    print(f"{utcnow().isoformat()} {message}", flush=True)


def upstox_get(path, params=None):
    token = os.environ.get("UPSTOX_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN is not set")

    try:
        response = requests.get(
            "https://api.upstox.com" + path,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
                "User-Agent": "NSE-Options-Alert/2.0",
            },
            params=params,
            timeout=20,
        )
    except requests.RequestException:
        raise RuntimeError(f"Upstox network failure: {path}") from None

    if response.status_code == 401:
        raise RuntimeError("UPSTOX_TOKEN_EXPIRED")
    if not response.ok:
        raise RuntimeError(
            f"Upstox HTTP {response.status_code}: {path}"
        )

    try:
        result = response.json()
    except ValueError:
        raise RuntimeError(f"Upstox invalid JSON: {path}") from None

    if result.get("status") != "success":
        raise RuntimeError(f"Upstox unsuccessful response: {path}")
    return result


def fetch_option_chain(instrument_key, expiry):
    # Preserve the existing expiry selections.
    return upstox_get(
        "/v2/option/chain",
        {"instrument_key": instrument_key, "expiry_date": expiry},
    )


def fetch_spot_quote(instrument_key):
    result = upstox_get(
        "/v3/market-quote/ltp",
        {"instrument_key": instrument_key},
    )
    payload = result.get("data") or {}

    # The response dictionary key can be exchange:trading_symbol.
    # Match the instrument token inside the returned row first.
    row = next(
        (
            value
            for value in payload.values()
            if isinstance(value, dict)
            and (
                value.get("instrument_token") == instrument_key
                or value.get("instrument_key") == instrument_key
            )
        ),
        None,
    )

    if row is None:
        row = payload.get(instrument_key.replace("|", ":"))

    # This request contains exactly one instrument. Permit a singleton
    # response without an identifying field, but reject a mismatched token.
    if row is None and len(payload) == 1:
        candidate = next(iter(payload.values()))
        if isinstance(candidate, dict):
            token = (
                candidate.get("instrument_token")
                or candidate.get("instrument_key")
            )
            if token in (None, instrument_key):
                row = candidate

    if not isinstance(row, dict) or row.get("last_price") is None:
        raise RuntimeError(f"Quote missing for {instrument_key}")

    ltp = float(row["last_price"])
    if not math.isfinite(ltp) or ltp < 0:
        raise RuntimeError(f"Invalid LTP for {instrument_key}")

    previous = row.get("cp") or row.get("prev_close") or ltp
    return {"ltp": ltp, "prev_close": float(previous)}


def normalize_option_type(option_type):
    mapping = {
        "ce": "call",
        "call": "call",
        "pe": "put",
        "put": "put",
    }
    try:
        return mapping[option_type.lower()]
    except (KeyError, AttributeError):
        raise ValueError(f"Unknown option type: {option_type}") from None


def bs_price(S, K, T, r, q, sigma, option_type="call"):
    option_type = normalize_option_type(option_type)
    if T <= 0 or sigma <= 0:
        return (
            max(S - K, 0)
            if option_type == "call"
            else max(K - S, 0)
        )

    d1 = (
        math.log(S / K) + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    if option_type == "call":
        return (
            S * math.exp(-q * T) * norm.cdf(d1)
            - K * math.exp(-r * T) * norm.cdf(d2)
        )
    return (
        K * math.exp(-r * T) * norm.cdf(-d2)
        - S * math.exp(-q * T) * norm.cdf(-d1)
    )


def bs_rho(S, K, T, r, q, sigma, option_type="call"):
    option_type = normalize_option_type(option_type)
    if T <= 0 or sigma <= 0:
        return 0.0

    d1 = (
        math.log(S / K) + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    if option_type == "call":
        return K * T * math.exp(-r * T) * norm.cdf(d2) / 100
    return -K * T * math.exp(-r * T) * norm.cdf(-d2) / 100


def compute_fair_value_and_rho(spot, strike, expiry_dt, iv, option_type):
    T = max(
        (expiry_dt - utcnow()).total_seconds()
        / (365.25 * 24 * 3600),
        0,
    )
    args = (
        spot,
        strike,
        T,
        CFG["risk_free_rate"],
        CFG["dividend_yield"],
        iv / 100,
        option_type,
    )
    return bs_price(*args), bs_rho(*args), T


def get_atm_strikes(chain, spot, n_up_down=1):
    strikes = sorted({row["strike_price"] for row in chain["data"]})
    if not strikes:
        return set()

    atm = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
    return set(
        strikes[
            max(0, atm - n_up_down):
            min(len(strikes), atm + n_up_down + 1)
        ]
    )


def is_liquid(md):
    # Existing liquidity behaviour deliberately preserved.
    volume = md.get("volume", 0)
    bid = md.get("bid_price", 0)
    ask = md.get("ask_price", 0)
    if volume > 0:
        return True
    if bid <= 0 or ask <= 0:
        return False
    mid = (bid + ask) / 2
    spread_pct = (ask - bid) / mid if mid > 0 else 1.0
    return spread_pct <= CFG["max_bid_ask_spread_pct"]


def compute_index_bias(chain, spot_change_pct):
    call_oi = put_oi = call_change = put_change = 0
    for row in chain["data"]:
        for side in ("call_options", "put_options"):
            md = row[side]["market_data"]
            oi = md.get("oi", 0)
            change = oi - md.get("prev_oi", oi)
            if side == "call_options":
                call_oi += oi
                call_change += change
            else:
                put_oi += oi
                put_change += change

    pcr = put_oi / call_oi if call_oi else 0
    oi_bias = put_change - call_change
    threshold = CFG["index_spot_move_threshold_pct"]

    spot_dir = (
        "BULLISH" if spot_change_pct > threshold
        else "BEARISH" if spot_change_pct < -threshold
        else "NEUTRAL"
    )
    opt_dir = (
        "BULLISH"
        if pcr > CFG["index_pcr_bullish"] and oi_bias > 0
        else "BEARISH"
        if pcr < CFG["index_pcr_bearish"] and oi_bias < 0
        else "NEUTRAL"
    )
    direction = (
        spot_dir
        if spot_dir == opt_dir and spot_dir != "NEUTRAL"
        else "NEUTRAL"
    )
    return {
        "direction": direction,
        "pcr": round(pcr, 3),
        "oi_change_bias": oi_bias,
        "spot_change_pct": round(spot_change_pct, 3),
        "spot_dir": spot_dir,
        "opt_dir": opt_dir,
    }


def send_telegram(text, max_retries=5):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("Telegram secrets are missing")

    # Avoid logging request exceptions containing the bot-token URL.
    for attempt in range(max_retries):
        try:
            response = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=15,
            )
        except requests.RequestException:
            raise RuntimeError("Telegram network failure") from None

        try:
            result = response.json()
        except ValueError:
            result = {}

        if response.status_code == 429:
            wait = (
                result.get("parameters", {}).get("retry_after", 0)
                or min(2**attempt, 60)
            )
            log(f"Telegram rate limit; retrying after {wait + 1}s")
            time.sleep(wait + 1)
            continue

        if not response.ok or not result.get("ok"):
            raise RuntimeError(
                f"Telegram send failed: HTTP {response.status_code}"
            )

        log("Telegram message delivered")
        return

    raise RuntimeError("Telegram retry limit reached")


def format_alert(a):
    return (
        "<b>DEEPSEEK ALERT</b>\n"
        f"Symbol: {a['symbol']} | Strike: {a['strike']} | "
        f"Type: {a['option_type']}\n"
        f"LTP: {a['ltp']:.2f} | Theoretical: {a['theoretical']:.2f} | "
        f"Gap: {a['gap_pct']:.2f}%\n"
        f"IV: {a['iv']:.2f}% | Delta: {a['delta']:.4f} | "
        f"Gamma: {a['gamma']:.6f}\n"
        f"Theta: {a['theta']:.4f} | Vega: {a['vega']:.4f} | "
        f"Rho: {a['rho']:.4f}\n"
        f"Days to expiry: {a['days_to_expiry']:.2f} | "
        f"Years: {a['years_to_expiry']:.4f}\n"
        f"OI: {a['oi']} | OI change: {a['oi_change']}\n"
        f"Spot: {a['spot']:.2f}\n"
        f"Signal: {a['signal_direction']} | "
        f"Index confirmation: {a['index_confirmation']}"
    )


def maybe_send_reverse_trade(a):
    if (
        abs(a["delta"]) < CFG["reverse_trade_min_delta"]
        and a["days_to_expiry"] < CFG["reverse_trade_max_days"]
    ):
        send_telegram(
            "<b>DEEPSEEK ALERT – PAPER REVERSE TRADE SUGGESTION</b>\n"
            "Paper only – not a real order.\n"
            f"{a['symbol']} {a['strike']} {a['option_type']}\n"
            f"Reason: Delta {abs(a['delta']):.4f} and "
            f"{a['days_to_expiry']:.1f} days left – "
            f"target {a['target']:.2f} unlikely.\n"
            f"Suggested entry: {a['ltp']:.2f} | "
            f"Suggested exit: {a['target']:.2f}\n"
            "Time-based exit signal (not a stop-loss)."
        )


def load_state():
    if STATE_PATH.exists():
        with STATE_PATH.open(encoding="utf-8") as f:
            state = json.load(f)
    else:
        state = {"alerts": {}, "last_index_bias": {}}

    if not isinstance(state.get("alerts"), dict):
        raise RuntimeError("Invalid state.json: alerts must be an object")

    state.setdefault("history", [])
    state.setdefault("last_index_bias", {})
    state.setdefault("notification_outbox", [])
    return state


def save_state(state):
    temp = STATE_PATH.with_suffix(".json.tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(STATE_PATH)


def queue_notification(state, message):
    state["notification_outbox"].append(message)


def flush_notifications(state, errors):
    while state["notification_outbox"]:
        try:
            send_telegram(state["notification_outbox"][0])
        except Exception as exc:
            errors.append(f"Notification: {exc}")
            return
        state["notification_outbox"].pop(0)
        save_state(state)
        time.sleep(1.2)


def migrate_legacy_pricing(state):
    changed = 0
    for alert in state["alerts"].values():
        if (
            alert.get("status") == "OPEN"
            and alert.get("option_type") == "CE"
            and alert.get("pricing_version", 1) < PRICING_VERSION
        ):
            alert["status"] = "INVALID_PRICING"
            alert["resolved_at"] = utcnow().isoformat()
            alert["resolution_reason"] = (
                "Legacy CE target used the put formula; "
                "original entry and target retained for audit."
            )
            changed += 1

    if changed:
        queue_notification(
            state,
            "<b>DEEPSEEK ALERT – PRICING REPAIR</b>\n"
            f"{changed} legacy OPEN CE alert(s) marked INVALID_PRICING.\n"
            "Their original records are retained. They no longer block scanning.",
        )
        log(f"Invalidated {changed} legacy CE alert(s)")


def has_open_alert_for_stock(state, symbol):
    return any(
        a["symbol"] == symbol and a["status"] == "OPEN"
        for a in state["alerts"].values()
    )


def check_outcomes(state, errors):
    for key, alert in state["alerts"].items():
        if alert["status"] != "OPEN":
            continue

        try:
            current = fetch_spot_quote(alert["instrument_key"])["ltp"]
            checked_at = utcnow().isoformat()
            alert["last_checked_at"] = checked_at
            alert["last_ltp"] = current
            alert["observed_high"] = max(
                alert.get("observed_high", alert["entry"]), current
            )
            alert["observed_low"] = min(
                alert.get("observed_low", alert["entry"]), current
            )
            alert.pop("tracking_error", None)

            # Absolute-gap strategy includes targets above and below entry.
            upward_target = alert["target"] >= alert["entry"]
            hit = (
                current >= alert["target"]
                if upward_target
                else current <= alert["target"]
            )
            log(
                f"Tracking {key}: LTP={current:.2f}, "
                f"target={alert['target']:.2f}, hit={hit}"
            )

            if hit:
                alert["status"] = "HIT"
                alert["resolved_at"] = checked_at
                queue_notification(
                    state,
                    "<b>DEEPSEEK ALERT – TARGET HIT</b>\n"
                    f"{alert['symbol']} {alert['strike']} "
                    f"{alert['option_type']}\n"
                    f"Entry {alert['entry']:.2f} → "
                    f"Target {alert['target']:.2f}\n"
                    f"Observed LTP: {current:.2f}",
                )
        except Exception as exc:
            alert["tracking_error"] = str(exc)
            alert["tracking_error_at"] = utcnow().isoformat()
            errors.append(f"Tracking {key}: {exc}")
            log(f"TRACKING ERROR {key}: {exc}")


def scan_stock(stock, state, index_bias, errors):
    symbol = stock["symbol"]
    if has_open_alert_for_stock(state, symbol):
        log(f"Skipping {symbol}: OPEN alert already exists")
        return

    candidates = []
    now = utcnow()

    for expiry_kw in stock["expiry_keywords"]:
        try:
            chain = fetch_option_chain(stock["instrument_key"], expiry_kw)
            if not chain.get("data"):
                raise RuntimeError("Empty option chain")

            spot = chain["data"][0]["underlying_spot_price"]
            expiry_str = chain["data"][0]["expiry"]
            expiry_dt = datetime.strptime(expiry_str, "%Y-%m-%d").replace(
                hour=15, minute=30, tzinfo=IST
            )
            days = (expiry_dt - now).total_seconds() / 86400
            strikes = get_atm_strikes(
                chain, spot, CFG.get("atm_strikes_each_side", 1)
            )
            log(
                f"{symbol} {expiry_kw}: spot={spot}, "
                f"selected strikes={sorted(strikes)}"
            )

            for row in chain["data"]:
                strike = row["strike_price"]
                if strike not in strikes:
                    continue

                for side, opt_type in (
                    ("call_options", "CE"),
                    ("put_options", "PE"),
                ):
                    opt = row[side]
                    md = opt["market_data"]
                    greeks = opt["option_greeks"]
                    ltp = md["ltp"]
                    iv = greeks.get("iv", 0)

                    if not is_liquid(md) or ltp <= 0 or iv <= 0:
                        continue

                    fair, rho, _ = compute_fair_value_and_rho(
                        spot, strike, expiry_dt, iv, opt_type
                    )
                    gap = (fair - ltp) / ltp * 100
                    log(f"Scan {symbol} {strike} {opt_type}: gap={gap:+.2f}%")
                    if abs(gap) < CFG["min_gap_pct"]:
                        continue

                    if gap > 0:
                        direction = "BULLISH" if opt_type == "CE" else "BEARISH"
                    else:
                        direction = "BEARISH" if opt_type == "CE" else "BULLISH"

                    index_dir = index_bias.get(
                        stock.get("index", "Nifty 50"),
                        {"direction": "NEUTRAL"},
                    )["direction"]

                    if index_dir not in (direction, "NEUTRAL"):
                        log(
                            f"CONFLICT: {symbol} {strike} {opt_type} "
                            f"{direction} vs index {index_dir}"
                        )
                        continue

                    candidates.append({
                        "symbol": symbol,
                        "strike": strike,
                        "option_type": opt_type,
                        "instrument_key": opt["instrument_key"],
                        "expiry": expiry_str,
                        "entry": ltp,
                        "target": fair,
                        "ltp": ltp,
                        "theoretical": fair,
                        "gap_pct": round(gap, 2),
                        "iv": round(iv, 2),
                        "delta": round(greeks.get("delta", 0), 4),
                        "gamma": round(greeks.get("gamma", 0), 6),
                        "theta": round(greeks.get("theta", 0), 4),
                        "vega": round(greeks.get("vega", 0), 4),
                        "rho": round(rho, 4),
                        "days_to_expiry": round(days, 2),
                        "years_to_expiry": round(days / 365.25, 4),
                        "oi": md.get("oi", 0),
                        "oi_change": (
                            md.get("oi", 0)
                            - md.get("prev_oi", md.get("oi", 0))
                        ),
                        "spot": spot,
                        "signal_direction": direction,
                        "index_confirmation": (
                            "CONFIRMED" if index_dir == direction else "NEUTRAL"
                        ),
                        "status": "OPEN",
                        "alerted_at": now.isoformat(),
                        "pricing_version": PRICING_VERSION,
                    })

            if candidates:
                break
        except Exception as exc:
            errors.append(f"{symbol} {expiry_kw}: {exc}")
            log(f"SCAN ERROR {symbol} {expiry_kw}: {exc}")

    if not candidates:
        log(f"{symbol}: no qualifying candidate this run")
        return

    candidates.sort(key=lambda a: abs(a["gap_pct"]), reverse=True)
    best = candidates[0]
    key = f"{best['instrument_key']}_{best['expiry']}"

    # Preserve a previous record if this contract qualifies again.
    if key in state["alerts"]:
        previous = state["alerts"][key]
        if previous["status"] == "OPEN":
            return
        state["history"].append(dict(previous))

    # Persist before sending; retry pending messages on later runs.
    state["alerts"][key] = best
    queue_notification(state, format_alert(best))
    save_state(state)
    flush_notifications(state, errors)

    try:
        maybe_send_reverse_trade(best)
    except Exception as exc:
        errors.append(f"Reverse notification {symbol}: {exc}")


def main():
    state = load_state()
    errors = []
    state["last_run_started_at"] = utcnow().isoformat()
    log("Scanner starting")

    try:
        migrate_legacy_pricing(state)
        save_state(state)

        # Resolve earlier alerts before deciding whether a stock is blocked.
        check_outcomes(state, errors)
        save_state(state)
        flush_notifications(state, errors)

        index_bias = {}
        for idx in CFG["indices"]:
            try:
                chain = fetch_option_chain(
                    idx["instrument_key"], idx["expiry_keyword"]
                )
                if not chain.get("data"):
                    raise RuntimeError("Empty index option chain")

                try:
                    quote = fetch_spot_quote(idx["instrument_key"])
                    change = (
                        (quote["ltp"] - quote["prev_close"])
                        / quote["prev_close"] * 100
                    )
                except Exception as exc:
                    # Preserve the existing neutral fallback.
                    log(
                        f"Index {idx['name']}: LTP unavailable ({exc}); "
                        "spot move treated as neutral"
                    )
                    change = 0.0

                index_bias[idx["name"]] = compute_index_bias(chain, change)
                log(f"Index {idx['name']}: {index_bias[idx['name']]}")
            except Exception as exc:
                errors.append(f"Index {idx['name']}: {exc}")
                log(f"INDEX ERROR {idx['name']}: {exc}")

        state["last_index_bias"] = index_bias

        for stock in CFG["stocks"]:
            scan_stock(stock, state, index_bias, errors)

        flush_notifications(state, errors)
    except Exception as exc:
        errors.append(f"System: {exc}")
        log(f"SYSTEM ERROR: {exc}")
    finally:
        state["last_run_completed_at"] = utcnow().isoformat()
        state["last_run_errors"] = errors
        state["last_run_status"] = "ERROR" if errors else "OK"
        save_state(state)

    if errors:
        try:
            send_telegram(
                "<b>DEEPSEEK ALERT – SYSTEM ERRORS</b>\n"
                + html.escape("\n".join(errors[:5]))
            )
        except Exception as exc:
            log(f"Could not deliver error report: {exc}")
        raise SystemExit(1)

    log(
        "Scanner completed successfully; "
        f"OPEN alerts={sum(a['status'] == 'OPEN' for a in state['alerts'].values())}"
    )


if __name__ == "__main__":
    main()
