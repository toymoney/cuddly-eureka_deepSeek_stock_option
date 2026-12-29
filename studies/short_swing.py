"""1-2 day swing setups: 10-year backtest on daily candles (buy-only, delivery/BTST).

Every setup needs the stock above its 200-day average (long-term uptrend) and price >= Rs 60.
A signal is found after the close; the trade is entered the NEXT day and closed within 2 days.

  RSI2_DIP      RSI(2) < 10. Buy next open. Sell at the first close above the 5-day average,
                else at the close of day 2. 5% emergency stop.
  THREE_DOWN    3 lower closes in a row. Same entry and exits as RSI2_DIP.
  IBS_LOW       Closed lower, and in the bottom 15% of the day's range. Buy next open, sell
                that day's close (1-day hold). 5% emergency stop.
  NR7_BREAK     Narrowest range of the last 7 days, above the 50- and 200-day averages. Buy only
                if the next day trades above the NR7 high. Stop at the NR7 low, target 2x the NR7
                range, else sell at the close of day 2.
  STRONG_CLOSE  Up 2-6% on 1.5x average volume, closing in the top 10% of the range, above the
                50-day average. Buy next open; target +2.5%, stop -2%, else sell day-2 close.

Each setup is also tested only on days when Nifty is above its 50-day average ("+NIFTY_UP").
Costs: 0.25% round trip (delivery STT, charges) + 0.05% slippage each side.
Run:  python studies/short_swing.py [--limit N] [--no-telegram]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, telegram_file, telegram_text, universe, yf_download  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
COST_PCT = 0.25
SLIP = 0.0005
MIN_PRICE = 60.0


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["sma5"] = d.Close.rolling(5).mean()
    d["sma50"] = d.Close.rolling(50).mean()
    d["sma200"] = d.Close.rolling(200).mean()
    d["rsi2"] = rsi(d.Close, 2)
    rng = (d.High - d.Low)
    d["range"] = rng
    d["ibs"] = (d.Close - d.Low) / rng.replace(0, np.nan)
    d["ret"] = d.Close.pct_change() * 100
    d["vol20"] = d.Volume.rolling(20).mean().shift(1)
    base = (d.Close > d.sma200) & (d.Close >= MIN_PRICE)
    down = d.Close < d.Close.shift(1)
    d["RSI2_DIP"] = base & (d.rsi2 < 10)
    d["THREE_DOWN"] = base & down & down.shift(1, fill_value=False) & down.shift(2, fill_value=False)
    d["IBS_LOW"] = base & down & (d.ibs < 0.15)
    d["NR7_BREAK"] = base & (d.Close > d.sma50) & (d.sma50 > d.sma200) & (rng == rng.rolling(7).min()) & (rng > 0)
    d["STRONG_CLOSE"] = (base & (d.Close > d.sma50) & d.ret.between(2, 6) & (d.ibs >= 0.9)
                         & (d.Volume > 1.5 * d.vol20))
    return d


SETUPS = {
    "RSI2_DIP": {"entry": "open", "max_days": 2, "sma5_exit": True, "stop_pct": 5.0},
    "THREE_DOWN": {"entry": "open", "max_days": 2, "sma5_exit": True, "stop_pct": 5.0},
    "IBS_LOW": {"entry": "open", "max_days": 1, "sma5_exit": False, "stop_pct": 5.0},
    "NR7_BREAK": {"entry": "breakout", "max_days": 2, "sma5_exit": False},
    "STRONG_CLOSE": {"entry": "open", "max_days": 2, "sma5_exit": False, "stop_pct": 2.0, "target_pct": 2.5},
}


def simulate(d: pd.DataFrame, i: int, rule: dict) -> dict | None:
    """Trade a signal found at the close of day i. Returns None if no entry happened."""
    if i + 1 >= len(d):
        return None
    nxt = d.iloc[i + 1]
    if rule["entry"] == "breakout":
        trigger = float(d.High.iloc[i])
        if float(nxt.High) < trigger:
            return None
        raw = max(float(nxt.Open), trigger)
        stop = float(d.Low.iloc[i])
        target = raw + 2 * float(d["range"].iloc[i])
    else:
        raw = float(nxt.Open)
        stop = raw * (1 - rule["stop_pct"] / 100)
        target = raw * (1 + rule["target_pct"] / 100) if rule.get("target_pct") else None
    entry = raw * (1 + SLIP)
    exit_px, why, held = None, "TIME", 0
    for k in range(1, rule["max_days"] + 1):
        j = i + k
        if j >= len(d):
            return None  # trade not finished yet
        bar = d.iloc[j]
        o, h, low, c = float(bar.Open), float(bar.High), float(bar.Low), float(bar.Close)
        held = k
        if low <= stop:  # stop checked first (conservative)
            exit_px, why = (o if (k > 1 and o < stop) else stop), "STOP"
            break
        if target is not None and h >= target:
            exit_px, why = (o if (k > 1 and o > target) else target), "TARGET"
            break
        if rule.get("sma5_exit") and c > float(bar.sma5):
            exit_px, why = c, "ABOVE_SMA5"
            break
        if k == rule["max_days"]:
            exit_px = c
    net = (exit_px * (1 - SLIP) - entry) / entry * 100 - COST_PCT
    return {"entry_date": str(d.index[i + 1].date()), "entry": round(entry, 2),
            "exit": round(exit_px, 2), "exit_why": why, "days": held, "net_pct": round(net, 3)}


def stats(s: pd.Series, days: pd.Series | None = None) -> dict:
    s = s.dropna()
    if s.empty:
        return {"n": 0}
    wins, losses = s[s > 0].sum(), -s[s < 0].sum()
    eq = s.cumsum()
    out = {"n": int(len(s)), "win_pct": round(float((s > 0).mean() * 100), 1),
           "avg": round(float(s.mean()), 3), "median": round(float(s.median()), 3),
           "pf": round(float(wins / losses), 2) if losses > 0 else None,
           "avg_win": round(float(s[s > 0].mean()), 2) if (s > 0).any() else None,
           "avg_loss": round(float(s[s < 0].mean()), 2) if (s < 0).any() else None,
           "worst": round(float(s.min()), 2), "max_dd": round(float((eq.cummax() - eq).max()), 1)}
    if days is not None:
        out["avg_days"] = round(float(days.mean()), 2)
    return out


def run(limit: int | None, send: bool) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    today = datetime.now(IST)
    syms = universe(limit)
    data = yf_download([s + ".NS" for s in syms] + ["^NSEI"], interval="1d", period="10y")
    nifty = data.pop("^NSEI", None)
    nifty_up = pd.Series(dtype=bool)
    if nifty is not None:
        nifty_up = nifty.Close > nifty.Close.rolling(50).mean()
        nifty_up.index = pd.to_datetime(nifty_up.index).tz_localize(None).normalize()
    rows = []
    for t, raw in data.items():
        df = raw.copy()
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        d = features(df)
        for name, rule in SETUPS.items():
            busy_until = -1  # one open trade per stock per setup
            for i in np.flatnonzero(d[name].to_numpy()):
                if i < 200 or i <= busy_until:
                    continue
                res = simulate(d, int(i), rule)
                if res:
                    busy_until = int(i) + res["days"]
                    day = d.index[i]
                    rows.append({"setup": name, "symbol": t.removesuffix(".NS"), "signal_date": str(day.date()),
                                 "nifty_up": bool(nifty_up.get(day, False)), **res})
    tr = pd.DataFrame(rows)
    tr.to_csv(OUT / "short_swing_trades.csv", index=False)

    cutoff = str((today - timedelta(days=730)).date())
    span_years = 1.0
    if not tr.empty:
        sd = pd.to_datetime(tr.signal_date)
        span_years = max((sd.max() - sd.min()).days / 365.25, 0.5)
    results = {}
    for name in SETUPS:
        for flt in ("ALL", "NIFTY_UP"):
            g = tr[tr.setup == name] if not tr.empty else tr
            if flt == "NIFTY_UP" and not g.empty:
                g = g[g.nifty_up]
            key = name if flt == "ALL" else f"{name}+NIFTY_UP"
            s = stats(g.get("net_pct", pd.Series(dtype=float)), g.get("days"))
            recent = g[g.signal_date >= cutoff] if not g.empty else g
            s["per_year"] = round(s["n"] / span_years, 0) if s["n"] else 0
            s["last2y"] = stats(recent.get("net_pct", pd.Series(dtype=float)))
            s["passes"] = bool(s["n"] >= 300 and s["avg"] >= 0.3 and (s["pf"] or 0) >= 1.25
                               and s["last2y"].get("avg", -1) > 0)
            results[key] = s
    (OUT / "short_swing_summary.json").write_text(json.dumps(results, indent=2))

    ranked = sorted(results.items(), key=lambda kv: -(kv[1].get("avg") or -99))
    L = [f"⚡ 1–2 DAY SETUPS – 10-year backtest ({len(data)} stocks, after 0.35% costs)", ""]
    for key, s in ranked:
        if not s["n"]:
            continue
        mark = "✅" if s["passes"] else "❌"
        l2 = s["last2y"]
        L.append(f"{mark} {key}: {s['n']} trades (~{s['per_year']:.0f}/yr) | win {s['win_pct']}% | "
                 f"avg {s['avg']}% per trade | PF {s['pf']} | hold {s.get('avg_days')}d")
        L.append(f"    avg win {s['avg_win']}% / avg loss {s['avg_loss']}% | last 2y: avg {l2.get('avg')}% "
                 f"win {l2.get('win_pct')}% ({l2.get('n')})")
    good = [k for k, s in ranked if s["passes"]]
    L += ["", ("PASS (avg ≥0.3%, PF ≥1.25, 300+ trades, still positive in last 2 years): " + ", ".join(good))
          if good else "No setup passed the bar (avg ≥0.3%/trade, PF ≥1.25, positive last 2 years)."]
    L.append("Buy-only, delivery/BTST. Today's 200 stocks only, so results lean optimistic. Research only.")
    text = "\n".join(L)
    if send:
        telegram_text(text)
        telegram_file(OUT / "short_swing_summary.json", "1-2 day setups – full stats")
    else:
        print(text)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-telegram", action="store_true")
    a = p.parse_args()
    run(a.limit, not a.no_telegram)
