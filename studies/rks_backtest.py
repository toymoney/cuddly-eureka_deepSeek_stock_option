"""Walk-forward backtest of the RKS-IntraDayScanner live rules.

Replays every 5-minute slot (09:50-15:15 IST) of the last ~60 sessions that Yahoo
keeps for 5-minute candles, calls the scanner's own evaluate_live() with only the
candles that were complete at that moment, and simulates each alert:

* entry at the NEXT 5-minute candle's open, with adverse slippage
* scanner's own stop and target; stop wins if both are touched in one candle
* square-off at the close of the 15:15 candle
* one trade per stock per day; costs = 2 x (slippage + fees) from the scanner config

Run:  python studies/rks_backtest.py [--limit N] [--no-telegram]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, time as clocktime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rks_rules as R  # noqa: E402
from common import OUT, r_stats, telegram_file, telegram_text, universe, yf_download  # noqa: E402

LAST_ENTRY_SLOT = clocktime(15, 15)
SQUARE_OFF_BAR = clocktime(15, 15)


def slots(session):
    t = datetime.combine(session, clocktime(9, 50), R.IST)
    end = datetime.combine(session, LAST_ENTRY_SLOT, R.IST)
    while t <= end:
        yield t + timedelta(seconds=15)
        t += timedelta(minutes=5)


def simulate(day: pd.DataFrame, signal_bar: pd.Timestamp, side: str, sl: float, tgt: float,
             cfg: R.Config) -> dict | None:
    after = day[(day.index > signal_bar) & (day.index.time <= SQUARE_OFF_BAR)]
    if after.empty:
        return None
    slip, fee = cfg.slippage_bps / 1e4, cfg.fees_bps / 1e4
    up = side == "LONG"
    raw_open = float(after.Open.iloc[0])
    entry = raw_open * (1 + slip) if up else raw_open * (1 - slip)
    risk = (entry - sl) if up else (sl - entry)
    if risk <= 0 or (up and entry >= tgt) or (not up and entry <= tgt):
        return {"skipped": "gapped past stop/target"}
    exit_px, outcome, exit_time = None, "TIME", after.index[-1]
    for ts, bar in after.iterrows():
        o, h, low, c = float(bar.Open), float(bar.High), float(bar.Low), float(bar.Close)
        if up:
            if low <= sl:
                exit_px, outcome = (o if o < sl else sl), "SL"
            elif h >= tgt:
                exit_px, outcome = (o if o > tgt else tgt), "TARGET"
        else:
            if h >= sl:
                exit_px, outcome = (o if o > sl else sl), "SL"
            elif low <= tgt:
                exit_px, outcome = (o if o < tgt else tgt), "TARGET"
        if exit_px is not None:
            exit_time = ts
            break
    if exit_px is None:
        exit_px = float(after.Close.iloc[-1])
    exit_px = exit_px * (1 - slip) if up else exit_px * (1 + slip)
    gross = (exit_px - entry) if up else (entry - exit_px)
    r = gross / risk - (2 * fee * entry) / risk
    return {"entry": round(entry, 2), "exit": round(exit_px, 2), "outcome": outcome,
            "exit_time": exit_time.isoformat(), "risk_pct": round(risk / entry * 100, 3),
            "R": round(r, 3), "pct": round((gross / entry - 2 * fee) * 100, 3)}


def volume_ok_bars(win: pd.DataFrame, session, margin: float = 0.95) -> set:
    """Bar starts on `session` where BOTH volume gates of the RKS rules can pass.

    evaluate_live() rejects unless cumulative time-matched RVOL >= min_rvol and the signal
    candle's same-slot RVOL >= 1.15. Checking these cheaply first (with a 5% margin so we
    never skip a slot the rules would accept) avoids most slow full evaluations.
    """
    vol = win.Volume.copy()
    frame = pd.DataFrame({"v": vol.values, "d": win.index.date, "t": win.index.time}, index=win.index)
    piv = frame.pivot_table(index="d", columns="t", values="v", aggfunc="sum")
    if session not in piv.index:
        return set()
    prior = piv[piv.index < session].tail(8)
    today = piv.loc[session]
    slot_med = prior.where(prior > 0).median()
    slot_cnt = (prior > 0).sum()
    cum_prior = prior.fillna(0).cumsum(axis=1)
    cum_med = cum_prior.where(cum_prior > 0).median()
    cum_today = today.fillna(0).cumsum()
    ok = set()
    for t in today.index:
        if slot_cnt.get(t, 0) < 3 or not (slot_med.get(t, 0) > 0) or not (cum_med.get(t, 0) > 0):
            continue
        if today[t] / slot_med[t] >= 1.15 * margin and cum_today[t] / cum_med[t] >= R.Config().min_rvol * margin:
            ok.add(t)
    return ok


def run(limit: int | None, send: bool) -> dict:
    cfg = R.Config()
    OUT.mkdir(parents=True, exist_ok=True)
    symbols = universe(limit)
    tickers = [s + ".NS" for s in symbols]
    daily = yf_download(tickers, interval="1d", period="2y")
    intraday = yf_download(tickers + ["^NSEI"], interval="5m", period="60d")
    vix = yf_download(["^INDIAVIX"], interval="1d", period="1y").get("^INDIAVIX")
    if "^NSEI" not in intraday:
        raise SystemExit("No Nifty 5m data - cannot run")
    nifty = R.to_ist(intraday.pop("^NSEI"))
    stocks = {t: R.to_ist(f) for t, f in intraday.items() if t in daily}
    sessions = sorted(set(nifty.index.date))
    vix_dates = pd.Index(pd.to_datetime(vix.index).date) if vix is not None else None

    trades, skipped, directional_slots, evaluations = [], 0, 0, 0
    all_slots, vix_slots, aligned_stock_days = 0, 0, 0
    for si in range(4, len(sessions)):
        session = sessions[si]
        start = sessions[max(0, si - 10)]
        n_win = nifty[(nifty.index.date >= start) & (nifty.index.date <= session)]
        vix_before = vix[vix_dates < session] if vix is not None else None
        open_at = datetime.combine(session, clocktime(9, 20), R.IST)
        feats, wins, vol_ok = {}, {}, {}
        for t, frame in stocks.items():
            f = R.daily_features(daily[t], open_at, cfg)
            if f is None:
                continue
            long_ok = f["ema20"] > f["ema50"] > f["ema200"] and f["slope20"] > 0
            short_ok = f["ema20"] < f["ema50"] < f["ema200"] and f["slope20"] < 0
            if long_ok or short_ok:
                feats[t] = (f, "BULLISH" if long_ok else "BEARISH")
                wins[t] = frame[(frame.index.date >= start) & (frame.index.date <= session)]
                vol_ok[t] = volume_ok_bars(wins[t], session)
        aligned_stock_days += len(feats)
        traded = set()
        for at in slots(session):
            ctx = R.market_context(n_win, vix_before, at, cfg)
            all_slots += 1
            vix_slots += bool(ctx["vix_restricted"])
            if ctx["vix_restricted"] or ctx["market_direction"] not in ("BULLISH", "BEARISH"):
                continue
            directional_slots += 1
            signal_bar = (at.replace(second=0) - timedelta(minutes=5)).time()
            for t, (f, need) in feats.items():
                if t in traded or need != ctx["market_direction"] or signal_bar not in vol_ok[t]:
                    continue
                evaluations += 1
                rows = R.evaluate_live(t, f, wins[t], ctx, at, cfg)
                for row in rows[:1]:
                    day = wins[t][wins[t].index.date == session]
                    sig_bar = pd.Timestamp(row["bar_time_ist"])
                    res = simulate(day, sig_bar, row["side"], row["sl"], row["target"], cfg)
                    if res is None:
                        continue
                    if "skipped" in res:
                        skipped += 1
                        continue
                    traded.add(t)
                    trades.append({"date": str(session), "signal_bar": row["bar_time_ist"],
                                   "symbol": row["symbol"], "side": row["side"], "setup": row["setup"],
                                   "score": row["score"], "planned_sl": row["sl"],
                                   "planned_target": row["target"], "planned_rr": row["net_rr"], **res})
        print(f"{session}: trades so far {len(trades)}")

    df = pd.DataFrame(trades)
    df.to_csv(OUT / "rks_backtest_trades.csv", index=False)
    tested = sessions[4:]
    summary = {"sessions": len(tested), "from": str(tested[0]) if tested else None,
               "to": str(tested[-1]) if tested else None, "stocks": len(stocks),
               "all_slots": all_slots, "vix_blocked_slots": vix_slots, "directional_slots": directional_slots,
               "trend_aligned_stock_days": aligned_stock_days, "evaluations": evaluations,
               "skipped_gaps": skipped, "overall": r_stats(df.R) if not df.empty else {"n": 0}}
    if not df.empty:
        summary["by_setup"] = {k: r_stats(g.R) for k, g in df.groupby("setup")}
        summary["by_side"] = {k: r_stats(g.R) for k, g in df.groupby("side")}
        summary["outcomes"] = df.outcome.value_counts().to_dict()
        summary["trade_days"] = int(df.date.nunique())
    (OUT / "rks_backtest_summary.json").write_text(json.dumps(summary, indent=2))

    o = summary["overall"]
    lines = [f"RKS intraday rules - backtest ({summary['from']} to {summary['to']}, "
             f"{summary['sessions']} sessions, {summary['stocks']} stocks)",
             f"Filter funnel: Nifty trending in {directional_slots}/{all_slots} 5-min slots "
             f"(VIX blocked {vix_slots}); daily-trend-aligned stock-days {aligned_stock_days}; "
             f"full rule checks {evaluations}"]
    if o["n"] == 0:
        lines.append("No trades triggered - the filters never lined up in this period.")
    else:
        lines += [f"Trades {o['n']} on {summary['trade_days']} days | Win {o['win_pct']}% | "
                  f"Avg {o['avg']}R | Total {o['total']}R | PF {o['profit_factor']} | MaxDD {o['max_drawdown']}R",
                  "Outcomes: " + ", ".join(f"{k} {v}" for k, v in summary["outcomes"].items()),
                  "By setup:"]
        for k, s in summary["by_setup"].items():
            lines.append(f"  {k}: {s['n']} trades, win {s['win_pct']}%, avg {s['avg']}R")
        for k, s in summary["by_side"].items():
            lines.append(f"  {k}: {s['n']} trades, win {s['win_pct']}%, avg {s['avg']}R")
        verdict = ("PASSES first check (avg >= +0.15R after costs) - still needs more data"
                   if o["avg"] >= 0.15 and o["n"] >= 30 else
                   "Too few trades to judge" if o["n"] < 30 else
                   "FAILS - no edge after costs")
        lines.append("Verdict: " + verdict)
    lines.append("Costs: 5 bps slippage + 3 bps fees each side. Entry next candle open. Research only.")
    text = "\n".join(lines)
    if send:
        telegram_text(text)
        telegram_file(OUT / "rks_backtest_trades.csv", "RKS backtest trades")
    else:
        print(text)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-telegram", action="store_true")
    a = p.parse_args()
    run(a.limit, not a.no_telegram)
