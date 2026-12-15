"""
Thin Upstox API wrapper.

Endpoints used:
  - GET /v2/option/chain
  - GET /v2/market-quote/ltp
  - NSE instrument master (for auto-loading underlyings)
"""

from __future__ import annotations

import gzip
import json
import time
from datetime import date
from pathlib import Path
from typing import Optional

import requests

from config import (
    UPSTOX_ACCESS_TOKEN,
    UNDERLYINGS_CACHE,
)

BASE = "https://api.upstox.com/v2"

SESSION = requests.Session()
SESSION.headers.update(
    {
        "Authorization": f"Bearer {UPSTOX_ACCESS_TOKEN}",
        "Accept": "application/json",
    }
)


def get_option_chain(
    instrument_key: str,
    expiry: str,
) -> list[dict]:
    """
    Fetch option chain. Upstox expects expiry as a keyword
    (current_week / current_month / next_week / etc.).
    Falls back to current_month if the requested expiry fails.
    """
    candidates = [expiry]
    if expiry != "current_month":
        candidates.append("current_month")

    for expiry_keyword in candidates:
        try:
            response = SESSION.get(
                f"{BASE}/option/chain",
                params={
                    "instrument_key": instrument_key,
                    "expiry_date": expiry_keyword,
                },
                timeout=20,
            )

            if response.status_code == 429:
                time.sleep(1)
                continue

            response.raise_for_status()
            payload = response.json()

            if payload.get("status") == "success" and payload.get("data"):
                return payload["data"]

        except requests.HTTPError:
            continue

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
            response = SESSION.get(
                f"{BASE}/market-quote/ltp",
                params={"instrument_key": ",".join(chunk)},
                timeout=20,
            )

            if response.status_code == 429:
                time.sleep(1)
                continue

            response.raise_for_status()
            data = response.json().get("data", {})

            for key, value in data.items():
                if isinstance(value, dict):
                    last_price = value.get("last_price")
                    if last_price is not None:
                        result[key] = float(last_price)

        except requests.HTTPError:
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
        if cached.get("date") == date.today().isoformat():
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
                "date": date.today().isoformat(),
                "underlyings": underlyings,
            },
            indent=2,
        )
    )
    return underlyings
