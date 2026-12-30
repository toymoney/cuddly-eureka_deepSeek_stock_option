"""Backtest of (1) the ITrap v3 Pine indicator and (2) the Supertrend(10,1.7) 10-min flip + volume rule
on the 200-stock universe, using Yahoo's ~60 days of 5-minute candles.

Results -> Telegram (short summary + the full .md and .csv files) and studies_out/ (run artifact).
Research only: 60 days, today's liquid stocks, Yahoo candles.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, telegram_file, telegram_text, universe, yf_download  # noqa: E402
import itrap_backtest as IB  # noqa: E402


def headline(tr: pd.DataFrame, p: IB.P, name: str, final_col: str, stop_lbl: str) -> list[str]:
    lines = [f"\n{name}"]
    for side in ("BUY", "SELL"):
        s = tr[tr.side == side]
        sub = s[s[final_col]] if final_col in s else s
        lines.append(f"{side}: {len(sub)} trades")
        for t in (1.0, 1.5, 2.0):
            st = IB.stats(sub, "scriptSL", t, p.cost_pct)
            if st:
                lines.append(f"  T{t}% ({stop_lbl}): win {st['win%']}% loss {st['loss%']}% eod {st['eod%']}% "
                             f"R:R {st['R:R']} net/trade {st['net_pnl%']}%")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    syms = universe(a.limit)
    raw = yf_download([s + ".NS" for s in syms], interval="5m", period="60d")
    data = {}
    for t, df in raw.items():
        df = df.reset_index()
        df = df.rename(columns={df.columns[0]: "timestamp"})
        try:
            d = IB._norm(df)
            if len(d) > 300:
                data[t.replace(".NS", "")] = d
        except Exception as e:  # noqa
            print("skip", t, e)
    print(f"usable symbols: {len(data)}")
    OUT.mkdir(parents=True, exist_ok=True)
    p = IB.P()
    msg = [f"ITrap v3 + Supertrend study — {len(data)} stocks, Yahoo 5m ~60 days, entry at signal close, "
           f"exit target/stop/15:15, cost {p.cost_pct}%"]

    tr = IB.run(data, p)
    if not tr.empty:
        print(IB.report(tr, p, str(OUT)))
        tr["final"] = tr.layer >= 4
        tr["daily"] = tr.layer >= 2
        msg += headline(tr, p, "ITrap — CHART SIGNAL (all filters)", "final", "script SL")
        msg += headline(tr, p, "ITrap — up to daily filter (no VWAP/absorb)", "daily", "script SL")
    else:
        msg.append("\nITrap: no signals")

    st = IB.run_st(data, p)
    if not st.empty:
        print(IB.report_st(st, p, str(OUT)))
        msg += headline(st, p, "Supertrend 10m flip + vol2>vol1", "vol_ok", "ST line")
        st["all"] = True
        msg += headline(st, p, "Supertrend 10m flip, any volume", "all", "ST line")
    else:
        msg.append("\nSupertrend: no signals")

    telegram_text("\n".join(msg))
    for f in ("summary.md", "st_summary.md", "signals.csv", "st_signals.csv"):
        telegram_file(OUT / f, f)


if __name__ == "__main__":
    main()
