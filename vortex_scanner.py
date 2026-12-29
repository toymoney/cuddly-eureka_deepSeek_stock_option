"""
Vortex(5) + DEMA(10/35) signal scanner on 10-minute candles.

Signal (per underlying):
  1. Candle v:   Vortex VI+ crosses VI-  (BUY: VI+ above VI-, SELL: opposite),
                 optionally only if the cross happens near the 1.0 level.
  2. Candle v+1: DEMA10 crosses DEMA35 in the SAME direction.
Alert is sent when candle v+1 has closed.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from urllib.parse import quote

import numpy as np
import requests

from config import (
    DEMA_FAST,
    DEMA_SLOW,
    IST,
    MAX_WORKERS,
    VORTEX_HISTORY_DAYS,
    VORTEX_LEN,
    VORTEX_SIGNAL_VALID_MIN,
    VORTEX_STANDALONE_ALERTS,
    VORTEX_TF_MIN,
    VORTEX_ZERO_BAND,
)
from telegram_client import send_telegram
from upstox_client import SESSION

BASE_V3 = "https://api.upstox.com/v3"
_THROTTLE = threading.Semaphore(5)
_LOCK = threading.Lock()
_HISTORY: dict[str, dict] = {}
_LAST_SLOT: dict[str, int | None] = {"slot": None}
MIN_CANDLES = max(DEMA_SLOW * 3, 80)
LOOKBACK = VORTEX_SIGNAL_VALID_MIN // VORTEX_TF_MIN + 2
# latest signal per instrument_key: {"direction", "candle_time", ...}
_BIAS: dict[str, dict] = {}
# latest closed 10-min close series per instrument_key (used by MMAR model)
_SERIES: dict[str, list] = {}


# ------------------------------------------------------------
# Indicators
# ------------------------------------------------------------
def ema(x: np.ndarray, n: int) -> np.ndarray:
    alpha = 2.0 / (n + 1)
    out = np.empty_like(x, dtype=float)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def dema(x: np.ndarray, n: int) -> np.ndarray:
    e = ema(x, n)
    return 2 * e - ema(e, n)


def vortex(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int):
    """Returns (VI+, VI-) aligned to candles (NaN until n candles exist)."""
    prev_c = c[:-1]
    tr = np.maximum.reduce(
        [h[1:] - l[1:], np.abs(h[1:] - prev_c), np.abs(l[1:] - prev_c)]
    )
    vm_plus = np.abs(h[1:] - l[:-1])
    vm_minus = np.abs(l[1:] - h[:-1])
    ones = np.ones(n)

    def roll(x):
        return np.convolve(x, ones, "valid")

    with np.errstate(divide="ignore", invalid="ignore"):
        vi_plus = roll(vm_plus) / roll(tr)
        vi_minus = roll(vm_minus) / roll(tr)
    pad = np.full(n, np.nan)
    return np.concatenate([pad, vi_plus]), np.concatenate([pad, vi_minus])


def detect_signals(ts, h, l, c, lookback: int = 2) -> list[dict]:
    """Check the last `lookback` closed candles for a completed setup."""
    n = len(c)
    if n < MIN_CANDLES:
        return []

    vip, vim = vortex(h, l, c, VORTEX_LEN)
    fast = dema(c, DEMA_FAST)
    slow = dema(c, DEMA_SLOW)

    signals = []
    for j in range(n - 1, n - 1 - lookback, -1):  # candle of the DEMA cross
        v = j - 1                     # candle where the Vortex cross happened
        if v < 1:
            continue
        for direction in ("BUY", "SELL"):
            if direction == "BUY":
                dema_cross = fast[j - 1] <= slow[j - 1] and fast[j] > slow[j]
                vortex_cross = vip[v - 1] <= vim[v - 1] and vip[v] > vim[v]
            else:
                dema_cross = fast[j - 1] >= slow[j - 1] and fast[j] < slow[j]
                vortex_cross = vip[v - 1] >= vim[v - 1] and vip[v] < vim[v]

            if not (dema_cross and vortex_cross):
                continue

            level = (vip[v] + vim[v]) / 2.0
            if VORTEX_ZERO_BAND > 0 and abs(level - 1.0) > VORTEX_ZERO_BAND:
                continue

            signals.append({
                "direction": direction,
                "candle_time": ts[j],
                "vortex_time": ts[v],
                "close": float(c[j]),
                "vortex_level": float(level),
            })
    return signals


# ------------------------------------------------------------
# Candle data
# ------------------------------------------------------------
def _get_candles(url: str) -> list:
    for attempt in range(3):
        try:
            with _THROTTLE:
                resp = SESSION.get(url, timeout=20)
        except requests.RequestException as exc:
            print(f"Candle request error: {exc}")
            time.sleep(0.5)
            continue
        if resp.status_code == 429:
            time.sleep(1 + attempt)
            continue
        if resp.status_code >= 400:
            print(f"Candle HTTP {resp.status_code}: {resp.text[:120]}")
            return []
        return (resp.json().get("data") or {}).get("candles") or []
    return []


def _parse(rows: list) -> dict:
    out = {}
    for row in rows:
        ts = datetime.fromisoformat(row[0]).astimezone(IST)
        out[ts] = (float(row[2]), float(row[3]), float(row[4]))  # H, L, C
    return out


def load_closed_candles(key: str, now: datetime):
    q = quote(key, safe="")
    tf = VORTEX_TF_MIN

    if key not in _HISTORY:
        today = now.date()
        frm = today - timedelta(days=VORTEX_HISTORY_DAYS)
        to = today - timedelta(days=1)
        url = f"{BASE_V3}/historical-candle/{q}/minutes/{tf}/{to}/{frm}"
        hist = _parse(_get_candles(url))
        if hist:
            _HISTORY[key] = hist
    history = _HISTORY.get(key, {})

    url = f"{BASE_V3}/historical-candle/intraday/{q}/minutes/{tf}"
    intraday = _parse(_get_candles(url))

    merged = {**history, **intraday}
    closed = sorted(
        (ts, v) for ts, v in merged.items()
        if ts + timedelta(minutes=tf) <= now
    )
    if not closed:
        return None
    ts = [t for t, _ in closed]
    h = np.array([v[0] for _, v in closed])
    l = np.array([v[1] for _, v in closed])
    c = np.array([v[2] for _, v in closed])
    with _LOCK:
        _SERIES[key] = [(t, v[2]) for t, v in closed]
    return ts, h, l, c


# ------------------------------------------------------------
# Scan
# ------------------------------------------------------------
def get_close_series(instrument_key: str) -> list:
    """[(timestamp, close), ...] of closed 10-min candles, oldest first."""
    with _LOCK:
        return list(_SERIES.get(instrument_key, []))


def get_bias(instrument_key: str, now: datetime | None = None) -> dict | None:
    """Latest Vortex+DEMA signal if still valid, else None."""
    now = now or datetime.now(IST)
    with _LOCK:
        sig = _BIAS.get(instrument_key)
    if not sig:
        return None
    closed_at = sig["candle_time"] + timedelta(minutes=VORTEX_TF_MIN)
    if now - closed_at > timedelta(minutes=VORTEX_SIGNAL_VALID_MIN):
        return None
    return sig


def _scan_one(underlying: dict, state: dict, now: datetime) -> int:
    key = underlying["instrument_key"]
    data = load_closed_candles(key, now)
    if not data:
        return 0
    ts = data[0]
    signals = detect_signals(*data, lookback=LOOKBACK)
    if not signals:
        return 0

    latest = max(signals, key=lambda s: s["candle_time"])
    with _LOCK:
        _BIAS[key] = latest

    if not VORTEX_STANDALONE_ALERTS:
        return 0

    sent = 0
    for sig in signals:
        if len(ts) >= 2 and sig["candle_time"] < ts[-2]:
            continue  # stale; only alert on fresh signals
        dedupe = (
            f"{now.date().isoformat()}|{key}|"
            f"{sig['direction']}|{sig['candle_time'].isoformat()}"
        )
        with _LOCK:
            seen = state.setdefault("vortex_signals", {})
            if dedupe in seen:
                continue
            seen[dedupe] = now.isoformat()

        message = (
            f"VORTEX+DEMA {sig['direction']}: {underlying['name']} "
            f"@ {sig['close']:.2f} | {VORTEX_TF_MIN}m candle "
            f"{sig['candle_time']:%H:%M} IST | Vortex cross "
            f"{sig['vortex_time']:%H:%M} (level {sig['vortex_level']:.2f})"
        )
        try:
            send_telegram(message)
            sent += 1
        except Exception as exc:
            print(f"Telegram error {underlying['name']}: {exc}")
    return sent


def vortex_due(now: datetime) -> bool:
    """True once per new candle, 15s after it closes."""
    offset = (now.minute % VORTEX_TF_MIN) * 60 + now.second
    slot = (now.hour * 60 + now.minute) // VORTEX_TF_MIN
    if _LAST_SLOT["slot"] is None:
        return True  # first scan of the run: build signal state immediately
    return slot != _LAST_SLOT["slot"] and offset >= 15


def run_vortex_scan(underlyings: list[dict], state: dict) -> int:
    now = datetime.now(IST)
    _LAST_SLOT["slot"] = (now.hour * 60 + now.minute) // VORTEX_TF_MIN

    def safe(u):
        try:
            return _scan_one(u, state, now)
        except Exception as exc:
            print(f"Vortex error {u.get('name')}: {exc}")
            return 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return sum(pool.map(safe, underlyings))
