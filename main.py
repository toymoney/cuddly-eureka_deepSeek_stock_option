"""
NSE OPTION-CHAIN MISPRICING ALERT SYSTEM — LIVE / BUY-ONLY
==========================================================
Informational only — NOT investment advice.

* BUY-ONLY: only alerts when the option is UNDERVALUED (fair > LTP).
  Overvalued options (gap < 0) are skipped — they would require selling.
* Observe qualifying stock options across multiple sweeps before shortlisting.
* Track one selected paper idea until a bid target, expiry, or qualified switch.
* Designed to be called repeatedly by live_runner.py.
"""

import gzip
import os
import json
import math
import time
from datetime import date, datetime, time as clock_time, timezone, timedelta
from html import escape
from pathlib import Path

import requests
import yaml
from scipy.stats import norm

CONFIG_PATH = Path(__file__).parent / "config.yaml"
STATE_PATH  = Path(__file__).parent / "state.json"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


CFG = load_config()
UPSTOX_BASE   = "https://api.upstox.com"
TELEGRAM_BASE = "https://api.telegram.org/bot"
IST = timezone(timedelta(hours=5, minutes=30))
STOCK_ROLLOVER_DAYS = 6
CONTRACT_CACHE = {}
NSE_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
NSE_STOCK_CACHE = None
NEXT_CHAIN_REQUEST = 0.0
CHAIN_REQUEST_INTERVAL = 1.1
OBSERVE_MINUTES = 5
MAX_OBSERVATION_GAP_MINUTES = 12
ALERT_SPACING_MINUTES = 30
MAX_ALERTS_PER_DAY = 3
MAX_SPREAD_PCT = 2.0
SWITCH_MIN_UPSIDE_PCT = 8.0
SWITCH_EXTRA_POINTS = 5.0
TRACK_INTERVAL_SECONDS = 30
MARKET_CLOSE = clock_time(15, 30)


# ---------------------------------------------------------------------------
# UPSTOX HELPERS
# ---------------------------------------------------------------------------
def upstox_headers() -> dict:
    token = os.environ.get("UPSTOX_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN is not set")
    return {"Accept": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "NSE-Options-Alert/1.0"}


def upstox_get(path: str, params: dict | None = None) -> dict:
    r = requests.get(f"{UPSTOX_BASE}{path}", headers=upstox_headers(),
                     params=params, timeout=20)
    if r.status_code == 401:
        raise RuntimeError("UPSTOX_TOKEN_EXPIRED")
    r.raise_for_status()
    return r.json()


def fetch_option_chain(instrument_key: str, expiry: str) -> dict:
    global NEXT_CHAIN_REQUEST
    delay = NEXT_CHAIN_REQUEST - time.monotonic()
    if delay > 0:
        time.sleep(delay)
    NEXT_CHAIN_REQUEST = time.monotonic() + CHAIN_REQUEST_INTERVAL
    return upstox_get("/v2/option/chain",
                      {"instrument_key": instrument_key, "expiry_date": expiry})


def listed_expiries(instrument_key: str) -> tuple[date, ...]:
    now = time.monotonic()
    cached = CONTRACT_CACHE.get(instrument_key)
    if cached and now < cached[0]:
        return cached[1]

    response = upstox_get("/v2/option/contract", {"instrument_key": instrument_key})
    expiries = tuple(sorted({
        date.fromisoformat(contract["expiry"])
        for contract in response.get("data") or []
    }))
    if not expiries:
        raise ValueError(f"no listed expiries for {instrument_key}")
    CONTRACT_CACHE[instrument_key] = (now + 300, expiries)
    return expiries


def nse_option_stocks(today: date) -> list[dict]:
    global NSE_STOCK_CACHE
    if NSE_STOCK_CACHE and NSE_STOCK_CACHE[0] == today:
        return NSE_STOCK_CACHE[1]

    response = requests.get(NSE_INSTRUMENTS_URL, timeout=30)
    response.raise_for_status()
    payload = response.content
    if payload.startswith(b"\x1f\x8b"):
        payload = gzip.decompress(payload)

    stocks = {}
    for row in json.loads(payload):
        if (row.get("segment") != "NSE_FO"
                or row.get("instrument_type") not in ("CE", "PE")
                or row.get("underlying_type") != "EQUITY"):
            continue
        key = row.get("underlying_key") or ""
        symbol = row.get("underlying_symbol")
        timestamp = row.get("expiry")
        if not key.startswith("NSE_EQ|") or not symbol or not timestamp:
            continue
        expiry = datetime.fromtimestamp(timestamp / 1000, IST).date()
        if expiry < today:
            continue
        stock = stocks.setdefault(key, {
            "symbol": symbol, "instrument_key": key, "expiries": set(),
        })
        stock["expiries"].add(expiry)

    if not stocks:
        raise ValueError("Upstox NSE instrument file has no active stock options")

    for configured in CFG.get("stocks", []):
        stock = stocks.get(configured["instrument_key"])
        if stock and configured.get("index"):
            stock["index"] = configured["index"]

    universe = sorted(stocks.values(), key=lambda stock: stock["symbol"])
    NSE_STOCK_CACHE = (today, universe)
    print(f"Loaded {len(universe)} NSE stock-option underlyings from Upstox", flush=True)
    return universe


def stock_expiry(expiries, today: date) -> date:
    current_month = (today.year, today.month)
    next_month_date = today.replace(day=28) + timedelta(days=4)
    next_month = (next_month_date.year, next_month_date.month)

    current = max((expiry for expiry in expiries
                   if (expiry.year, expiry.month) == current_month), default=None)
    if current and (current - today).days > STOCK_ROLLOVER_DAYS:
        return current

    following = max((expiry for expiry in expiries
                     if (expiry.year, expiry.month) == next_month), default=None)
    if following is None:
        raise ValueError(f"next-month expiry is missing for {next_month_date:%b %Y}")
    return following


def fetch_dated_chain(instrument_key: str, expiry: date) -> dict:
    expiry_str = expiry.isoformat()
    chain = fetch_option_chain(instrument_key, expiry_str)
    rows = chain.get("data")
    if not rows:
        raise ValueError(f"empty chain for {instrument_key} ({expiry_str})")
    if any(row.get("expiry") != expiry_str for row in rows):
        raise ValueError(f"chain expiry mismatch for {instrument_key} ({expiry_str})")
    return chain


def fetch_spot_quote(instrument_key: str) -> dict:
    data = upstox_get("/v3/market-quote/ltp",
                      {"instrument_key": instrument_key})
    payload = data.get("data") or {}
    response_key = instrument_key.replace("|", ":")
    row = payload.get(response_key)
    if row is None and len(payload) == 1:
        row = next(iter(payload.values()))
    if row is None:
        raise KeyError(f"LTP response missing {response_key!r}; got {list(payload)}")
    prev_close = row.get("cp") or row.get("prev_close") or row["last_price"]
    return {"ltp": float(row["last_price"]),
            "prev_close": float(prev_close)}


# ---------------------------------------------------------------------------
# BLACK-SCHOLES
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
    r, q = CFG["risk_free_rate"], CFG["dividend_yield"]
    sigma = iv / 100.0
    fair = bs_price(spot, strike, T, r, q, sigma, option_type)
    rho  = bs_rho(spot, strike, T, r, q, sigma, option_type)
    return fair, rho, T


# ---------------------------------------------------------------------------
# ATM ± N
# ---------------------------------------------------------------------------
def get_atm_strikes(chain_data: dict, spot: float, n_up_down: int = 1) -> set:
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
    volume = market_data.get("volume") or 0
    bid = market_data.get("bid_price") or 0
    ask = market_data.get("ask_price") or 0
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
            oi, prev_oi = md.get("oi", 0), md.get("prev_oi", md.get("oi", 0))
            chg = oi - prev_oi
            if side == "call_options":
                total_call_oi += oi; call_oi_change += chg
            else:
                total_put_oi += oi; put_oi_change += chg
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
    return {"direction": direction, "pcr": round(pcr, 3),
            "oi_change_bias": oi_change_bias,
            "spot_change_pct": round(spot_change_pct, 3),
            "spot_dir": spot_dir, "opt_dir": opt_dir}


# ---------------------------------------------------------------------------
# TELEGRAM (retry-aware)
# ---------------------------------------------------------------------------
def send_telegram(text: str, max_retries: int = 5):
    token, chat_id = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    url = f"{TELEGRAM_BASE}{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML",
               "disable_web_page_preview": True}
    for attempt in range(max_retries):
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 429:
            try:
                retry_after = r.json().get("parameters", {}).get("retry_after", 0)
            except Exception:
                retry_after = 0
            wait = retry_after + 1 if retry_after else min(2 ** attempt, 60)
            print(f"Telegram 429 — sleeping {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        lines = text.splitlines()
        print(f"✅ Telegram sent: {lines[1] if len(lines) > 1 else text[:80]}")
        return
    raise RuntimeError(f"Telegram failed after {max_retries} retries")


def format_contract(a: dict) -> str:
    expiry = date.fromisoformat(a["expiry"])
    return (f"{a['symbol']} | Strike: {a['strike']} | Type: {a['option_type']}\n"
            f"Expiry: {expiry:%d %b %Y} | Instrument: {a['instrument_key']}")


def format_alert(a: dict) -> str:
    scan_time = datetime.fromisoformat(a["alerted_at"]).astimezone(IST)
    return (
        f"<b>DEEPSEEK — PAPER BUY</b>\n"
        f"{format_contract(a)}\n"
        f"Scan time: {scan_time:%d %b %Y %H:%M:%S} IST\n"
        f"Entry ask: {a['entry']:.2f} | Target: {a['target']:.2f} | Upside: {a['upside']:.2f}%\n"
        f"LTP: {a['ltp']:.2f} | Bid: {a['bid']:.2f} | Spread: {a['spread_pct']:.2f}%\n"
        f"Observed for {a['observed_minutes']:.1f} min across {a['observations']} scans\n"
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
    temporary = STATE_PATH.with_suffix(".tmp")
    with temporary.open("w") as f:
        json.dump(state, f, indent=2, default=str)
    temporary.replace(STATE_PATH)


def contract_id(candidate: dict) -> str:
    return f"{candidate['instrument_key']}_{candidate['expiry']}"


def book_prices(bid: float, ask: float) -> float | None:
    if not (0 < bid <= ask and math.isfinite(ask)):
        return None
    return 100 * (ask - bid) / ((ask + bid) / 2)


def observe(book: dict, candidate: dict, sweep: int):
    key = contract_id(candidate)
    seen = datetime.fromisoformat(candidate["alerted_at"])
    previous = book.get(key)
    if (previous and previous["sweep"] == sweep - 1
            and seen - datetime.fromisoformat(previous["last_seen"])
            <= timedelta(minutes=MAX_OBSERVATION_GAP_MINUTES)):
        first_seen = previous["first_seen"]
        count = previous["count"] + 1
        floor = min(previous["upside"], candidate["upside"])
    else:
        first_seen = seen.isoformat()
        count = 1
        floor = candidate["upside"]
    book[key] = {
        **candidate,
        "first_seen": first_seen, "last_seen": seen.isoformat(), "count": count,
        "sweep": sweep, "ranking_upside": floor,
    }


def get_live_book(instrument_key: str) -> dict:
    response = upstox_get("/v2/market-quote/quotes", {"instrument_key": instrument_key})
    quote = next((row for row in (response.get("data") or {}).values()
                  if row.get("instrument_token") == instrument_key), None)
    if quote is None:
        raise ValueError(f"Missing live quote for {instrument_key}")
    stamp = quote.get("timestamp")
    try:
        stamp_dt = datetime.fromtimestamp(float(stamp) / 1000, timezone.utc)
    except (TypeError, ValueError):
        stamp_dt = datetime.fromisoformat(stamp)
    now = datetime.now(timezone.utc)
    if stamp_dt.tzinfo is None or not -5 <= (now - stamp_dt).total_seconds() <= 60:
        raise ValueError(f"Stale live quote for {instrument_key}")
    depth = quote.get("depth") or {}
    buyers, sellers = depth.get("buy") or [], depth.get("sell") or []
    bid = max((level["price"] for level in buyers if level.get("quantity", 0) > 0), default=0)
    ask = min((level["price"] for level in sellers
               if level.get("quantity", 0) > 0 and level.get("price", 0) > 0), default=0)
    return {"bid": bid, "ask": ask, "ltp": quote.get("last_price") or 0,
            "quoted_at": now.isoformat()}


def track_active(state: dict, force: bool = False) -> dict | None:
    key = state.get("active_paper_alert")
    if not key:
        return None
    alert = state["alerts"][key]
    now = datetime.now(timezone.utc)
    expires_at = datetime.fromisoformat(alert["expiry"] + "T15:30:00+05:30")
    if now >= expires_at:
        status = "EXPIRED"
        message = f"Target {alert['target']:.2f} was never observed at the bid before expiry."
        live = None
    else:
        checked = alert.get("last_checked_at")
        if not force and checked and now - datetime.fromisoformat(checked) < timedelta(seconds=TRACK_INTERVAL_SECONDS):
            return None
        alert["last_checked_at"] = now.isoformat()
        try:
            live = get_live_book(alert["instrument_key"])
        except (requests.RequestException, ValueError, TypeError, RuntimeError) as exc:
            print(f"Active quote unavailable: {exc}", flush=True)
            return None
        alert["last_live_quote"] = live
        if live["bid"] < alert["target"]:
            return live
        status = "HIT"
        message = f"Target {alert['target']:.2f} reached at bid {live['bid']:.2f}."

    send_telegram(f"<b>DEEPSEEK — PAPER {status}</b>\n{format_contract(alert)}\n{message}")
    alert.update(status=status, resolved_at=now.isoformat())
    state.pop("active_paper_alert", None)
    save_state(state)
    return None


def refresh_candidate(candidate: dict) -> dict | None:
    expiry = date.fromisoformat(candidate["expiry"])
    chain = fetch_dated_chain(candidate["underlying_key"], expiry)
    side = "call_options" if candidate["option_type"] == "CE" else "put_options"
    pricing_type = "call" if side == "call_options" else "put"
    for row in chain["data"]:
        option = row.get(side) or {}
        if option.get("instrument_key") != candidate["instrument_key"]:
            continue
        spot = row.get("underlying_spot_price") or 0
        iv = (option.get("option_greeks") or {}).get("iv") or 0
        if spot <= 0 or iv <= 0 or row["strike_price"] not in get_atm_strikes(
                chain, spot, CFG.get("atm_strikes_each_side", 1)):
            return None
        expiry_dt = datetime.fromisoformat(candidate["expiry"] + "T15:30:00+05:30")
        fair, _, _ = compute_fair_value_and_rho(spot, candidate["strike"], expiry_dt, iv, pricing_type)
        live = get_live_book(candidate["instrument_key"])
        bid, ask = live["bid"], live["ask"]
        spread = book_prices(bid, ask)
        if spread is None or spread > MAX_SPREAD_PCT or live["ltp"] <= 0:
            return None
        upside = (fair - ask) / ask * 100
        if upside < CFG["min_gap_pct"]:
            return None
        return {**candidate, "entry": ask, "bid": bid, "ltp": live["ltp"],
                "target": fair, "upside": upside, "spread_pct": spread,
                "alerted_at": live["quoted_at"]}
    return None


def select_alert(state: dict, session: dict) -> bool:
    now = datetime.now(timezone.utc)
    if now.astimezone(IST).time() >= MARKET_CLOSE:
        return False
    last = session.get("last_idea_at")
    if (session["ideas"] >= MAX_ALERTS_PER_DAY
            or last and now - datetime.fromisoformat(last) < timedelta(minutes=ALERT_SPACING_MINUTES)):
        return False

    ready = []
    for key, item in session["candidates"].items():
        minutes = (datetime.fromisoformat(item["last_seen"]) -
                   datetime.fromisoformat(item["first_seen"])).total_seconds() / 60
        if (item["sweep"] == session["sweep"] and item["count"] >= 2
                and minutes >= OBSERVE_MINUTES and key not in session["sent"]):
            ready.append({**item, "observed_minutes": minutes, "observations": item["count"]})

    ready.sort(key=lambda a: (a["index_confirmation"] != "CONFIRMED",
                              -a["ranking_upside"], a["spread_pct"]))
    refreshed = []
    for item in ready[:5]:
        try:
            candidate = refresh_candidate(item)
        except (requests.RequestException, ValueError, TypeError, RuntimeError) as exc:
            print(f"Shortlist refresh failed for {item['symbol']}: {exc}", flush=True)
            continue
        if candidate:
            refreshed.append(candidate)
    refreshed.sort(key=lambda a: (a["index_confirmation"] != "CONFIRMED",
                                  -min(a["upside"], a["ranking_upside"]), a["spread_pct"]))
    if not refreshed:
        return False

    live = track_active(state, force=True)
    active_key = state.get("active_paper_alert")
    active = state["alerts"].get(active_key)
    prefix = ""
    if active:
        if not (live and live["bid"] > 0 and book_prices(live["bid"], live["ask"]) is not None):
            return False
        remaining = max(0, (active["target"] - live["bid"]) / live["bid"] * 100)
        exit_loss = max(0, (active["entry"] - live["bid"]) / active["entry"] * 100)
        required = max(SWITCH_MIN_UPSIDE_PCT, remaining + SWITCH_EXTRA_POINTS) + exit_loss
        refreshed = [a for a in refreshed if contract_id(a) != contract_id(active)
                     and min(a["upside"], a["ranking_upside"]) >= required]
        if not refreshed:
            return False
        prefix = (f"<b>DEEPSEEK — PAPER SWITCH</b>\n"
                  f"Suggested exit: {format_contract(active)}\n"
                  f"Current bid: {live['bid']:.2f} | Remaining upside: {remaining:.2f}%\n"
                  f"Required replacement upside: {required:.2f}%\n\n")

    best = refreshed[0]
    if datetime.now(IST).time() >= MARKET_CLOSE:
        return False
    best["alerted_at"] = datetime.now(timezone.utc).isoformat()
    send_telegram(prefix + format_alert(best))
    if active:
        active.update(status="SWITCHED", exit_reference=live["bid"],
                      resolved_at=best["alerted_at"])
    key = contract_id(best)
    alert_key = f"{key}_{best['alerted_at']}"
    state["alerts"][alert_key] = best
    state["active_paper_alert"] = alert_key
    session["sent"].append(key)
    session["ideas"] += 1
    session["last_idea_at"] = best["alerted_at"]
    save_state(state)
    return True


# ---------------------------------------------------------------------------
# MAIN SCAN (called repeatedly by live_runner.py)
# ---------------------------------------------------------------------------
def main():
    state = load_state()
    now_utc = datetime.now(timezone.utc)
    errors = []
    today = now_utc.astimezone(IST).date()
    session = state.get("observation_session")
    if not session or session["date"] != today.isoformat():
        session = {"date": today.isoformat(), "sweep": 0, "candidates": {},
                   "ideas": 0, "sent": []}
        state["observation_session"] = session
    session["sweep"] += 1
    track_active(state)

    # --- index bias ---
    index_bias = {}
    for idx in CFG["indices"]:
        try:
            expiries = listed_expiries(idx["instrument_key"])
            expiry = min((day for day in expiries if day >= today), default=None)
            if expiry is None:
                raise ValueError("no active index expiry")
            chain = fetch_dated_chain(idx["instrument_key"], expiry)
            try:
                q = fetch_spot_quote(idx["instrument_key"])
                change_pct = ((q["ltp"] - q["prev_close"]) / q["prev_close"]) * 100
            except Exception:
                change_pct = 0.0
            index_bias[idx["name"]] = compute_index_bias(chain, change_pct)
            print(f"  Index {idx['name']}: {index_bias[idx['name']]['direction']} "
                  f"(PCR {index_bias[idx['name']]['pcr']})")
        except Exception as e:
            errors.append(f"Index {idx['name']}: {e}")
    state["last_index_bias"] = index_bias

    # --- stocks ---
    try:
        stocks = nse_option_stocks(today)
    except Exception as e:
        errors.append(f"NSE stock universe: {e}")
        stocks = []
    print(f"Scanning {len(stocks)} NSE stock-option underlyings", flush=True)
    chains_loaded = 0
    recorded = 0
    for stock in stocks:
        if datetime.now(IST).time() >= MARKET_CLOSE:
            break
        track_active(state)
        try:
            expiry = stock_expiry(stock["expiries"], today)
            chain = fetch_dated_chain(stock["instrument_key"], expiry)
        except Exception as e:
            errors.append(f"{stock['symbol']}: {e}")
            continue

        chains_loaded += 1
        quoted_at = datetime.now(timezone.utc)
        spot = chain["data"][0].get("underlying_spot_price")
        if not spot or spot <= 0:
            errors.append(f"{stock['symbol']}: missing underlying spot price")
            continue
        expiry_str = expiry.isoformat()
        expiry_dt = datetime.strptime(expiry_str, "%Y-%m-%d").replace(
            hour=15, minute=30,
            tzinfo=IST)
        days_to_exp = (expiry_dt - quoted_at).total_seconds() / 86400
        years_to_exp = days_to_exp / 365.25

        atm_strikes = get_atm_strikes(chain, spot,
                                      CFG.get("atm_strikes_each_side", 1))

        for row in chain["data"]:
            strike = row["strike_price"]
            if strike not in atm_strikes:
                continue
            for side, opt_type, pricing_type in (("call_options", "CE", "call"),
                                               ("put_options", "PE", "put")):
                opt = row.get(side) or {}
                md = opt.get("market_data") or {}
                greeks = opt.get("option_greeks") or {}
                if not opt.get("instrument_key"):
                    continue

                if not is_liquid(md):
                    continue
                ltp = md.get("ltp") or 0
                if ltp <= 0:
                    continue
                iv = greeks.get("iv") or 0
                if iv <= 0:
                    continue

                fair, rho, _ = compute_fair_value_and_rho(
                    spot, strike, expiry_dt, iv, pricing_type)
                gap_pct = ((fair - ltp) / ltp) * 100

                # ── BUY-ONLY FILTER ──────────────────────────────────
                # Only undervalued options (fair > LTP) are BUY
                # candidates.  Overvalued options (gap <= 0) would
                # require selling to profit — skip them entirely.
                if gap_pct <= 0:
                    continue
                # ────────────────────────────────────────────────────

                bid = md.get("bid_price") or 0
                ask = md.get("ask_price") or 0
                spread = book_prices(bid, ask)
                if spread is None or spread > MAX_SPREAD_PCT:
                    continue
                upside = (fair - ask) / ask * 100
                if upside < CFG["min_gap_pct"] or gap_pct < CFG["min_gap_pct"]:
                    continue

                signal_dir = "BULLISH" if opt_type == "CE" else "BEARISH"

                idx = index_bias.get(stock.get("index", "Nifty 50"))
                if idx is None:
                    confirmation = "UNAVAILABLE"
                elif idx["direction"] == signal_dir:
                    confirmation = "CONFIRMED"
                elif idx["direction"] == "NEUTRAL":
                    confirmation = "NEUTRAL"
                else:
                    print(f"  CONFLICT {stock['symbol']} {strike} {opt_type}")
                    continue

                oi = md.get("oi") or 0
                prev_oi = md.get("prev_oi")
                observe(session["candidates"], {
                    "symbol": stock["symbol"],
                    "strike": strike,
                    "option_type": opt_type,
                    "instrument_key": opt["instrument_key"],
                    "expiry": expiry_str,
                    "entry": ask, "target": fair,
                    "underlying_key": stock["instrument_key"],
                    "bid": bid, "spread_pct": spread, "upside": upside,
                    "ltp": ltp, "theoretical": fair,
                    "gap_pct": round(gap_pct, 2),
                    "iv": round(iv, 2),
                    "delta": round(greeks.get("delta") or 0, 4),
                    "gamma": round(greeks.get("gamma") or 0, 6),
                    "theta": round(greeks.get("theta") or 0, 4),
                    "vega":  round(greeks.get("vega") or 0, 4),
                    "rho":   round(rho, 4),
                    "days_to_expiry":  round(days_to_exp, 2),
                    "years_to_expiry": round(years_to_exp, 4),
                    "oi": oi,
                    "oi_change": oi - prev_oi if prev_oi is not None else 0,
                    "spot": spot,
                    "signal_direction": signal_dir,
                    "index_confirmation": confirmation,
                    "status": "OPEN",
                    "alerted_at": quoted_at.isoformat(),
                }, session["sweep"])
                recorded += 1

    track_active(state)
    sent = select_alert(state, session)
    print(f"Scan complete: {chains_loaded}/{len(stocks)} stock chains loaded, "
          f"{recorded} candidates recorded, {int(sent)} ideas sent, {len(errors)} errors", flush=True)

    if errors:
        for error in errors[:5]:
            print(error, flush=True)
        last_error = session.get("last_error_at")
        if not last_error or now_utc - datetime.fromisoformat(last_error) >= timedelta(minutes=30):
            send_telegram("<b>DEEPSEEK ALERT — SYSTEM ERRORS</b>\n"
                          + "\n".join(escape(error) for error in errors[:5]))
            session["last_error_at"] = now_utc.isoformat()
    save_state(state)

if __name__ == "__main__":
    main()
