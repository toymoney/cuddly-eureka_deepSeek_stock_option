"""Supertrend(10,1.7) on 10-min candles: flip candle, then candle 2 — traded WITH the flip and REVERSED
(short on a BUY flip / buy on a SELL flip). 200 stocks, Yahoo ~60 days of 5-min data.
Results -> Telegram + run log + studies_out/. Research only."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, telegram_file, telegram_text, universe, yf_download  # noqa: E402
import itrap_backtest as IB  # noqa: E402


def lines(st, p, title):
    out = [f"\n{title}"]
    for side in ("BUY", "SELL"):
        s = st[st.side == side]
        for lbl, sub in (("vol2>vol1", s[s.vol_ok]), ("any vol", s)):
            out.append(f"Trade {side} ({lbl}) n={len(sub)}")
            for t in (1.0, 1.5, 2.0):
                x = IB.stats(sub, "scriptSL", t, p.cost_pct)
                if x:
                    out.append(f"  T{t}%: win {x['win%']}% loss {x['loss%']}% eod {x['eod%']}% R:R {x['R:R']} net {x['net_pnl%']}%")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    raw = yf_download([s + ".NS" for s in universe(a.limit)], interval="5m", period="60d")
    data = {}
    for t, df in raw.items():
        df = df.reset_index()
        df = df.rename(columns={df.columns[0]: "timestamp"})
        d = IB._norm(df)
        if len(d) > 300:
            data[t.replace(".NS", "")] = d
    OUT.mkdir(parents=True, exist_ok=True)
    p = IB.P()
    msg = [f"Supertrend(10,1.7) 10m study — {len(data)} stocks, ~60 days, entry candle-2 close, stop = ST-line distance, cost {p.cost_pct}%"]
    for inv, tag, title in ((False, "", "NORMAL (with the flip)"), (True, "_reversed", "REVERSED (against the flip)")):
        st = IB.run_st(data, p, invert=inv)
        print(IB.report_st(st, p, str(OUT), tag))
        msg += lines(st, p, title)
    telegram_text("\n".join(msg))
    for f in ("st_summary.md", "st_summary_reversed.md"):
        telegram_file(OUT / f, f)


if __name__ == "__main__":
    main()
