"""
Thin Upstox API wrapper.

Endpoints used:
  - GET /v2/option/chain
  - GET /v2/market-quote/ltp
  - NSE instrument master (for auto-loading underlyings)
"""

from __future__ import annotations

import collections
import gzip
import json
import threading
import time
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import requests

from config import (
    IST,
    UPSTOX_ACCESS_TOKEN,
    UNDERLYINGS_CACHE,
)

BASE = "https://api.upstox.com/v2"
BASE_V3 = "https://api.upstox.com/v3"

class _Limiter:
    """Shared limiter for every Upstox call (all threads).

    Upstox allows ~50/s, 500/min and 2000 per 30 min. We stay well under:
    MAX_PER_SEC calls per second and MAX_PER_30MIN in any rolling 30 minutes.
    After any HTTP 429 all threads pause for a cool-down.
    """

    MAX_PER_SEC = 5
    MAX_PER_30MIN = 1800
    COOLDOWN_SEC = 20

    def __init__(self):
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self._window = collections.deque()
        self._pause_until = 0.0

    def pause(self):
        with self._lock:
            self._pause_until = max(
                self._pause_until, time.time() + self.COOLDOWN_SEC
            )

    def wait(self):
        while True:
            with self._lock:
                now = time.time()
                while self._window and now - self._window[0] > 1800:
                    self._window.popleft()
                delay = max(0.0, self._pause_until - now)
                if not delay and len(self._window) >= self.MAX_PER_30MIN:
                    delay = 1800 - (now - self._window[0]) + 0.5
                if not delay:
                    slot = max(now, self._next_slot)
                    self._next_slot = slot + 1.0 / self.MAX_PER_SEC
                    self._window.append(slot)
                    delay = slot - now
                    if delay <= 0:
                        return
                    # reserved our slot; sleep outside the lock
                    break
            time.sleep(min(delay, 5))
        time.sleep(delay)


LIMITER = _Limiter()


class _LimitedSession(requests.Session):
    def request(self, method, url, **kwargs):
        LIMITER.wait()
        response = super().request(method, url, **kwargs)
        if response.status_code == 429:
            LIMITER.pause()
        return response


SESSION = _LimitedSession()
SESSION.headers.update(
    {
        "Authorization": f"Bearer {UPSTOX_ACCESS_TOKEN}",
        "Accept": "application/json",
    }
)


_EXPIRY_CACHE: dict[str, list[str]] = {}


def get_expiry_dates(instrument_key: str) -> list[str]:
    """All upcoming expiry dates (YYYY-MM-DD, sorted) for an underlying."""
    if instrument_key in _EXPIRY_CACHE:
        return _EXPIRY_CACHE[instrument_key]

    today = datetime.now(IST).date().isoformat()
    expiries: set[str] = set()
    try:
        response = SESSION.get(
            f"{BASE}/option/contract",
            params={"instrument_key": instrument_key},
            timeout=20,
        )
        response.raise_for_status()
        for row in response.json().get("data") or []:
            exp = str(row.get("expiry") or "")[:10]
            if exp and exp >= today:
                expiries.add(exp)
    except Exception as exc:
        print(f"Expiry lookup failed {instrument_key}: {exc}")

    result = sorted(expiries)
    if result:
        _EXPIRY_CACHE[instrument_key] = result
    return result


def resolve_expiry(instrument_key: str, keyword: str) -> Optional[str]:
    """Turn current_week / current_month into a real YYYY-MM-DD date."""
    if keyword and keyword[:4].isdigit():
        return keyword[:10]
    dates = get_expiry_dates(instrument_key)
    if not dates:
        return None
    if keyword == "current_month":
        month = dates[0][:7]
        return max(d for d in dates if d[:7] == month)
    if keyword == "next_week":
        return dates[1] if len(dates) > 1 else dates[0]
    return dates[0]  # current_week = nearest expiry


def get_option_chain(
    instrument_key: str,
    expiry: str,
) -> list[dict]:
    """Fetch option chain for the resolved expiry date."""
    expiry_date = resolve_expiry(instrument_key, expiry)
    if not expiry_date:
        return []

    for attempt in range(5):
        try:
            response = SESSION.get(
                f"{BASE}/option/chain",
                params={
                    "instrument_key": instrument_key,
                    "expiry_date": expiry_date,
                },
                timeout=20,
            )
            if response.status_code == 429:
                print(f"HTTP 429 (rate limit) option chain {instrument_key}")
                time.sleep(1 + attempt)
                continue
            if response.status_code in (401, 403):
                print(f"HTTP {response.status_code} option chain: token problem")
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") == "success" and payload.get("data"):
                return payload["data"]
            return []
        except requests.RequestException as exc:
            print(f"Option chain error {instrument_key} {expiry_date}: {exc}")
            time.sleep(0.5)
    return []


def fetch_ltp_map(instrument_keys: list[str]) -> dict[str, float]:
    """
    Fetch latest LTP for a batch of option instrument keys.
    Used for shadow-trade tracking (not for the initial signal).
    """
    result: dict[str, float] = {}

    for start in range(0, len(instrument_keys), 500):
        chunk = instrument_keys[start:start + 500]

        try:
            data = {}
            # v2 LTP is marked deprecated by Upstox; try v3 first, same format.
            for url in (f"{BASE_V3}/market-quote/ltp", f"{BASE}/market-quote/ltp"):
                response = SESSION.get(
                    url,
                    params={"instrument_key": ",".join(chunk)},
                    timeout=20,
                )
                if response.status_code == 429:
                    time.sleep(1)
                    response = SESSION.get(
                        url, params={"instrument_key": ",".join(chunk)},
                        timeout=20,
                    )
                if response.ok:
                    data = response.json().get("data") or {}
                    break
                print(f"LTP HTTP {response.status_code} at {url}")

            # Upstox keys the response by "NSE_FO:<trading symbol>", not by the
            # requested "NSE_FO|<token>" key; the requested key comes back in
            # each value's "instrument_token". Map on that.
            for key, value in data.items():
                if not isinstance(value, dict):
                    continue
                last_price = value.get("last_price")
                if last_price is None:
                    continue
                token = value.get("instrument_token") or key
                result[token] = float(last_price)
                result[token.replace(":", "|")] = float(last_price)

        except requests.RequestException as exc:
            print(f"LTP fetch error: {exc}")
            continue

    return result


def load_all_nse_option_underlyings() -> list[dict]:
    """
    Auto-load every NSE stock/index underlying that has CE/PE contracts.
    Downloads the Upstox NSE instrument master once per day and caches it.
    """
    cache_path = Path(UNDERLYINGS_CACHE)

    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached.get("date") == datetime.now(IST).date().isoformat() and cached.get("underlyings"):
            return cached["underlyings"]

    url = (
        "https://assets.upstox.com/market-quote/instruments/exchange/"
        "NSE.json.gz"
    )
    response = requests.get(url, timeout=90)
    response.raise_for_status()

    instruments = json.loads(gzip.decompress(response.content))
    seen: dict[str, dict] = {}

    for row in instruments:
        if row.get("instrument_type") not in ("CE", "PE"):
            continue

        underlying_key = row.get("asset_key")
        if not underlying_key:
            continue

        if not underlying_key.startswith(("NSE_INDEX|", "NSE_EQ|")):
            continue

        expiry = (
            "current_week"
            if underlying_key.startswith("NSE_INDEX|")
            else "current_month"
        )

        seen[underlying_key] = {
            "name": row.get("underlying_symbol") or underlying_key,
            "instrument_key": underlying_key,
            "expiry": expiry,
        }

    underlyings = list(seen.values())
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "date": datetime.now(IST).date().isoformat(),
                "underlyings": underlyings,
            },
            indent=2,
        )
    )
    return underlyings
