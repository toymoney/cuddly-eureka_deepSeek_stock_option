"""Shared helpers for the strategy studies: universe, Yahoo downloads, Telegram."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "studies_out"


def universe(limit: int | None = None) -> list[str]:
    """200 liquid NSE stocks (copied from bharat-intraday-scout's data/liquid_universe.json, 27 Dec 2026)."""
    data = json.loads((HERE / "data" / "liquid_universe.json").read_text(encoding="utf-8"))
    symbols = [row["symbol"] for row in data["scan_symbols"] if row.get("symbol")]
    return symbols[:limit] if limit else symbols


def yf_download(tickers: list[str], *, interval: str, period: str, batch_size: int = 25) -> dict[str, pd.DataFrame]:
    """Batch yfinance download -> {ticker: OHLCV frame}. Missing tickers are skipped."""
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        for attempt in range(3):
            try:
                raw = yf.download(tickers=batch, period=period, interval=interval, group_by="ticker",
                                  auto_adjust=True, prepost=False, threads=False, progress=False, timeout=20)
                break
            except Exception as exc:  # network hiccup: retry
                print(f"download retry {attempt + 1} for batch {i // batch_size + 1}: {exc}")
                time.sleep(3 * (attempt + 1))
        else:
            continue
        if raw is None or raw.empty:
            continue
        for t in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if t not in raw.columns.get_level_values(0):
                        continue
                    sub = raw[t]
                else:
                    sub = raw
                sub = sub[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
                sub = sub.dropna(subset=["Open", "High", "Low", "Close"])
                sub = sub[(sub.High >= sub.Low) & (sub.Close > 0)]
                if not sub.empty:
                    out[t] = sub.sort_index()
            except (KeyError, TypeError, ValueError):
                pass
        time.sleep(0.4)
    print(f"{interval}/{period}: data for {len(out)}/{len(tickers)} tickers")
    return out


def telegram_text(text: str) -> None:
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
    print(text)
    if not token or not chat:
        print("(Telegram not configured; printed only)")
        return
    for start in range(0, len(text), 3900):
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                              json={"chat_id": chat, "text": text[start:start + 3900],
                                    "disable_web_page_preview": True}, timeout=20)
            print("telegram:", r.status_code)
        except requests.RequestException as exc:
            print("telegram failed:", type(exc).__name__)


def telegram_file(path: Path, caption: str = "") -> None:
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat or not path.exists():
        return
    try:
        with path.open("rb") as fh:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendDocument",
                              data={"chat_id": chat, "caption": caption[:1000]},
                              files={"document": (path.name, fh)}, timeout=60)
        print("telegram file:", r.status_code)
    except requests.RequestException as exc:
        print("telegram file failed:", type(exc).__name__)


def r_stats(r: pd.Series) -> dict:
    """Summary of a series of per-trade R (or % returns)."""
    r = r.dropna()
    if r.empty:
        return {"n": 0}
    equity = r.cumsum()
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {
        "n": int(len(r)),
        "win_pct": round(float((r > 0).mean() * 100), 1),
        "avg": round(float(r.mean()), 3),
        "median": round(float(r.median()), 3),
        "total": round(float(r.sum()), 2),
        "profit_factor": round(float(wins / losses), 2) if losses > 0 else None,
        "max_drawdown": round(float((equity.cummax() - equity).max()), 2),
    }
