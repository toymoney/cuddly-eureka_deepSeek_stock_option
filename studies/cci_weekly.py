"""Weekly CCI breakout: multi-year backtest + weekly scan with Telegram alerts.

CCI(20) on weekly candles: typical price TP = (H+L+C)/3,
CCI = (TP - SMA20(TP)) / (0.015 * mean absolute deviation of TP over 20 weeks).

Signals, judged on a COMPLETED weekly candle:
  CCI100       weekly CCI crosses up through +100 (previous week <= 100, this week > 100)
  CCI100_HIGH  CCI100 and the weekly close is above the highest high of the previous 20 weeks
  CCI_REVERSAL weekly CCI crosses up through 0 after being below -100 within the last 8 weeks

Backtest: buy at the NEXT week's open. Reports returns after 4, 8 and 13 weeks, the same
windows for Nifty 50 (excess return), every stock-week as a "buy anything" baseline, and a
rule exit: sell at the first weekly close with CCI < 0 or below the signal week's low (max 26 weeks).

Run:  python studies/cci_weekly.py backtest|scan [--limit N] [--no-telegram]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, telegram_file, telegram_text, universe, yf_download  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
HORIZONS = (4, 8, 13)
MIN_PRICE = 60.0
SIGNALS = ("CCI100", "CCI100_HIGH", "CCI_REVERSAL")


def cci(df: pd.DataFrame, n: int = 20) -> pd.Series:
    tp = (df.High + df.Low + df.Close) / 3.0
    sma = tp.rolling(n).mean()
    mad = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma) / (0.015 * mad.replace(0, np.nan))


def completed_weeks(df: pd.DataFrame, today: datetime) -> pd.DataFrame:
    """Drop the current week's candle unless that week's trading is over (Fri 15:30 IST passed)."""
    if df.empty:
        return df
    idx = pd.to_datetime(df.index)
    idx = idx.tz_localize(None) if idx.tz is not None else idx
    df = df.copy()
    df.index = idx
    week_start = df.index[-1].normalize() - pd.Timedelta(days=df.index[-1].weekday())
    week_over = datetime.combine((week_start + pd.Timedelta(days=4)).date(),
                                 datetime.min.time(), IST) + timedelta(hours=15, minutes=30)
    return df if today >= week_over else df.iloc[:-1]


def signals(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["CCI"] = cci(d)
    prev = d.CCI.shift(1)
    high20 = d.High.shift(1).rolling(20).max()
    was_oversold = (d.CCI.shift(1).rolling(8).min() < -100)
    d["CCI100"] = (prev <= 100) & (d.CCI > 100)
    d["CCI100_HIGH"] = d.CCI100 & (d.Close > high20)
    d["CCI_REVERSAL"] = (prev <= 0) & (d.CCI > 0) & was_oversold
    d["HIGH20"] = high20
    d["liquid"] = d.Close >= MIN_PRICE
    return d


def forward(d: pd.DataFrame, i: int, nifty: pd.Series) -> dict:
    """Outcome of buying at the open of week i+1 after a signal on week i."""
    if i + 1 >= len(d):
        return {}
    entry = float(d.Open.iloc[i + 1])
    entry_date = d.index[i + 1]
    out = {"entry_date": str(entry_date.date()), "entry": round(entry, 2)}
    n_entry = nifty.asof(entry_date - pd.Timedelta(days=1)) if not nifty.empty else np.nan
    for h in HORIZONS:
        j = i + h
        if j < len(d):
            ret = float(d.Close.iloc[j]) / entry - 1
            out[f"ret_{h}w"] = round(ret * 100, 2)
            n_exit = nifty.asof(d.index[j]) if not nifty.empty else np.nan
            if np.isfinite(n_entry) and np.isfinite(n_exit) and n_entry > 0:
                out[f"excess_{h}w"] = round((ret - (n_exit / n_entry - 1)) * 100, 2)
    stop = float(d.Low.iloc[i])
    for j in range(i + 1, min(i + 27, len(d))):
        c = float(d.Close.iloc[j])
        if c < stop or d.CCI.iloc[j] < 0 or j == i + 26:
            out["rule_ret"] = round((c / entry - 1) * 100, 2)
            out["rule_weeks"] = j - i
            out["rule_exit"] = "STOP" if c < stop else ("CCI<0" if d.CCI.iloc[j] < 0 else "26W")
            break
    return out


def pct_stats(s: pd.Series) -> dict:
    s = s.dropna()
    if s.empty:
        return {"n": 0}
    return {"n": int(len(s)), "win_pct": round(float((s > 0).mean() * 100), 1),
            "avg": round(float(s.mean()), 2), "median": round(float(s.median()), 2)}


def load(limit: int | None, period: str):
    today = datetime.now(IST)
    syms = universe(limit)
    data = yf_download([s + ".NS" for s in syms] + ["^NSEI"], interval="1wk", period=period)
    nifty_df = data.pop("^NSEI", pd.DataFrame())
    nifty = completed_weeks(nifty_df, today).Close if not nifty_df.empty else pd.Series(dtype=float)
    frames = {t.removesuffix(".NS"): signals(completed_weeks(f, today)) for t, f in data.items()}
    return today, frames, nifty


def backtest(limit: int | None, send: bool) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    today, frames, nifty = load(limit, "10y")
    rows, base = [], []
    for sym, d in frames.items():
        if len(d) < 60:
            continue
        for i in range(40, len(d) - 1):
            if not d.liquid.iloc[i] or not np.isfinite(d.CCI.iloc[i]):
                continue
            fwd = None
            for name in SIGNALS:
                if d[name].iloc[i]:
                    fwd = fwd or forward(d, i, nifty)
                    if fwd:
                        rows.append({"symbol": sym, "signal": name, "week": str(d.index[i].date()),
                                     "close": round(float(d.Close.iloc[i]), 2),
                                     "cci": round(float(d.CCI.iloc[i]), 1), **fwd})
            if i % 4 == 0:  # baseline: buy any liquid stock-week (sampled monthly to keep it fast)
                b = forward(d, i, nifty)
                if b:
                    base.append(b)
    sig, bl = pd.DataFrame(rows), pd.DataFrame(base)
    sig.to_csv(OUT / "cci_weekly_signals.csv", index=False)
    two_years_ago = str((today - timedelta(days=730)).date())
    summary = {"stocks": len(frames), "baseline": {}, "signals": {}}
    for h in HORIZONS:
        summary["baseline"][f"{h}w"] = pct_stats(bl.get(f"ret_{h}w", pd.Series(dtype=float)))
    summary["baseline"]["rule"] = pct_stats(bl.get("rule_ret", pd.Series(dtype=float)))
    for name in SIGNALS:
        g = sig[sig.signal == name] if not sig.empty else sig
        s = {}
        for h in HORIZONS:
            s[f"{h}w"] = pct_stats(g.get(f"ret_{h}w", pd.Series(dtype=float)))
            s[f"{h}w_excess_vs_nifty"] = pct_stats(g.get(f"excess_{h}w", pd.Series(dtype=float)))
        s["rule_exit"] = pct_stats(g.get("rule_ret", pd.Series(dtype=float)))
        recent = g[g.week >= two_years_ago] if not g.empty else g
        s["last_2y_8w"] = pct_stats(recent.get("ret_8w", pd.Series(dtype=float)))
        if not g.empty:
            years = max((pd.to_datetime(g.week).max() - pd.to_datetime(g.week).min()).days / 365.25, 0.5)
            s["signals_per_year"] = round(len(g) / years, 1)
        summary["signals"][name] = s
    (OUT / "cci_weekly_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "cci_weekly_stats_short.json").write_text(json.dumps(
        {k: {"8w": v["8w"], "excess8": v["8w_excess_vs_nifty"], "rule": v["rule_exit"]}
         for k, v in summary["signals"].items()}))

    b8 = summary["baseline"]["8w"]
    lines = [f"Weekly CCI breakout - 10-year backtest ({summary['stocks']} stocks, buy next week's open)",
             f"Baseline, any stock-week: 8w avg {b8.get('avg')}%, win {b8.get('win_pct')}%", ""]
    for name, s in summary["signals"].items():
        e8 = s["8w_excess_vs_nifty"]
        lines.append(f"{name}: {s['8w'].get('n', 0)} signals (~{s.get('signals_per_year', 0)}/yr)")
        for h in HORIZONS:
            x = s[f"{h}w"]
            if x.get("n"):
                lines.append(f"  {h}w: avg {x['avg']}% | median {x['median']}% | win {x['win_pct']}%")
        if e8.get("n"):
            lines.append(f"  vs Nifty 8w: avg excess {e8['avg']}% | beat Nifty {e8['win_pct']}%")
        r = s["rule_exit"]
        if r.get("n"):
            lines.append(f"  Rule exit (CCI<0 / below signal low): avg {r['avg']}% | win {r['win_pct']}%")
        l2 = s["last_2y_8w"]
        if l2.get("n"):
            lines.append(f"  Last 2 years, 8w: avg {l2['avg']}% | win {l2['win_pct']}% ({l2['n']})")
        edge = (s["8w"].get("avg") or 0) - (b8.get("avg") or 0)
        lines.append(f"  Edge over baseline (8w): {edge:+.2f}%")
        lines.append("")
    lines.append("Caveat: today's 200 liquid stocks only (survivorship bias flatters results). Research only.")
    text = "\n".join(lines)
    if send:
        telegram_text(text)
        telegram_file(OUT / "cci_weekly_signals.csv", "Weekly CCI backtest signals")
    else:
        print(text)
    return summary


MAX_STOP_PCT = float(os.getenv("CCI_MAX_STOP_PCT", "12"))


def _fmt_price(x: float) -> str:
    return f"{x:,.0f}" if x >= 1000 else f"{x:,.2f}".rstrip("0").rstrip(".")


def scan(limit: int | None, send: bool) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    today, frames, _ = load(limit, "2y")
    hits, watch = [], []
    week_end = None
    for sym, d in frames.items():
        if len(d) < 41 or not d.liquid.iloc[-1] or not np.isfinite(d.CCI.iloc[-1]):
            continue
        week_end = week_end or (d.index[-1] + pd.Timedelta(days=4)).strftime("%d %b %Y")
        last = d.iloc[-1]
        kinds = [n for n in SIGNALS if bool(last[n])]
        if kinds:
            close, stop = float(last.Close), float(last.Low)
            hits.append({"symbol": sym, "signals": kinds, "close": round(close, 2),
                         "cci": round(float(last.CCI), 1), "prev_cci": round(float(d.CCI.iloc[-2]), 1),
                         "high20": round(float(last.HIGH20), 2), "stop": round(stop, 2),
                         "stop_pct": round((close - stop) / close * 100, 1)})
        elif 70 <= last.CCI <= 100 and last.CCI > d.CCI.iloc[-2]:
            watch.append((sym, round(float(last.CCI), 1)))
    pd.DataFrame(hits).to_csv(OUT / "cci_weekly_scan.csv", index=False)

    strong = sorted([h for h in hits if "CCI100_HIGH" in h["signals"]], key=lambda h: h["stop_pct"])
    buy = [h for h in strong if h["stop_pct"] <= MAX_STOP_PCT]
    wide = [h for h in strong if h["stop_pct"] > MAX_STOP_PCT]
    weak = [h for h in hits if "CCI100_HIGH" not in h["signals"]]

    stats_file = OUT / "cci_weekly_stats_short.json"
    stats = json.loads(stats_file.read_text()) if stats_file.exists() else {}
    st = stats.get("CCI100_HIGH", {})

    L = [f"📈 WEEKLY CCI BREAKOUT – week ending {week_end}",
         "How to use: buy Monday at the open (CNC/delivery). Hold for weeks.",
         "Sell next Monday if a Friday close is below the Stop, or weekly CCI turns negative.",
         ""]
    if buy:
        L.append(f"✅ BUY ({len(buy)})")
        for i, h in enumerate(buy, 1):
            L.append(f"{i}. {h['symbol']} – Buy ~₹{_fmt_price(h['close'])} | Stop ₹{_fmt_price(h['stop'])} "
                     f"(risk {h['stop_pct']}%)")
    else:
        L.append("✅ BUY: none this week")
    if wide:
        L += ["", f"⚠️ SKIP – strong, but stop is more than {MAX_STOP_PCT:.0f}% away"]
        for h in wide:
            L.append(f"• {h['symbol']} – ₹{_fmt_price(h['close'])} | Stop ₹{_fmt_price(h['stop'])} "
                     f"(risk {h['stop_pct']}%)")
    if weak:
        L += ["", "👀 WATCH ONLY – weaker signal (no 20-week high): " + ", ".join(h["symbol"] for h in weak)]
    if watch:
        watch.sort(key=lambda x: -x[1])
        L += ["", "🔜 Close to a breakout: " + ", ".join(s for s, _ in watch[:10])]
    if st.get("8w", {}).get("n"):
        r = st.get("rule", {})
        L += ["", f"📊 Past 10 years ({st['8w']['n']} BUY-type signals): about {round((r.get('win_pct') or 0) / 10)} in 10 "
                  f"trades ended in profit; average {r.get('avg')}% per trade with the sell rule. "
                  "Few big winners pay for many small losses – take every trade, don't average down."]
    L.append("Research only, not advice.")
    text = "\n".join(L)
    if send:
        telegram_text(text)
    else:
        print(text)
    return hits


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["backtest", "scan", "both"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-telegram", action="store_true")
    a = p.parse_args()
    if a.task in ("backtest", "both"):
        backtest(a.limit, not a.no_telegram)
    elif a.task == "scan":
        backtest(a.limit, False)  # refresh the stats line quietly before the weekly scan
    if a.task in ("scan", "both"):
        scan(a.limit, not a.no_telegram)
