"""Supertrend(10, 1.7) flip + candle-2 volume rule on 1-, 5- and 10-min candles, traded WITH the flip and
REVERSED. 200 stocks. Yahoo keeps ~60 days of 5-min and ~30 days of 1-min candles.
Results -> Telegram + run log + studies_out/. Research only."""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, telegram_file, telegram_text, universe, yf_download  # noqa: E402
import itrap_backtest as IB  # noqa: E402

PERIOD, MULT = 10, 1.7   # Supertrend settings (ATR length 10, multiplier 1.7)


def yf_1m(tickers: list[str], days: int = 29) -> dict[str, pd.DataFrame]:
    """Yahoo allows 1-min data for the last ~30 days, max 7 days per request -> fetch in windows."""
    import yfinance as yf
    end = dt.datetime.now(dt.timezone.utc)
    windows = []
    start = end - dt.timedelta(days=days)
    while start < end:
        w_end = min(start + dt.timedelta(days=7), end)
        windows.append((start, w_end))
        start = w_end
    parts: dict[str, list] = {}
    for i in range(0, len(tickers), 25):
        batch = tickers[i:i + 25]
        for ws, we in windows:
            for attempt in range(3):
                try:
                    raw = yf.download(tickers=batch, start=ws, end=we, interval="1m", group_by="ticker",
                                      auto_adjust=True, prepost=False, threads=False, progress=False, timeout=20)
                    break
                except Exception as exc:  # noqa
                    print("1m retry", attempt + 1, exc)
                    time.sleep(3 * (attempt + 1))
            else:
                continue
            if raw is None or raw.empty:
                continue
            for t in batch:
                try:
                    sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                    sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                    if not sub.empty:
                        parts.setdefault(t, []).append(sub)
                except (KeyError, TypeError):
                    pass
            time.sleep(0.4)
    out = {t: pd.concat(v).sort_index().loc[lambda x: ~x.index.duplicated()] for t, v in parts.items()}
    print(f"1m: data for {len(out)}/{len(tickers)} tickers")
    return out


def prep(raw):
    data = {}
    for t, df in raw.items():
        df = df.reset_index()
        df = df.rename(columns={df.columns[0]: "timestamp"})
        d = IB._norm(df)
        if len(d) > 300:
            data[t.replace(".NS", "")] = d
    return data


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
    ap.add_argument("--tf", default="1,5,10", help="timeframes in minutes, e.g. 1,5,10")
    a = ap.parse_args()
    tfs = [int(x) for x in a.tf.split(",") if x.strip()]
    tickers = [s + ".NS" for s in universe(a.limit)]
    d5 = prep(yf_download(tickers, interval="5m", period="60d")) if any(t >= 5 for t in tfs) else {}
    d1 = prep(yf_1m(tickers)) if 1 in tfs else {}
    OUT.mkdir(parents=True, exist_ok=True)
    p = IB.P()
    for tf in tfs:
        data = d1 if tf == 1 else d5
        if not data:
            continue
        days = len({x for d in data.values() for x in d.index.normalize()})
        msg = [f"Supertrend({PERIOD},{MULT}) on {tf}-min — {len(data)} stocks, {days} days, entry candle-2 close, "
               f"stop = ST-line distance, exit target/stop/15:15, cost {p.cost_pct}%"]
        for inv, tag, title in ((False, f"_{tf}m", "NORMAL (with the flip)"), (True, f"_{tf}m_reversed", "REVERSED (against the flip)")):
            st = IB.run_st(data, p, period=PERIOD, mult=MULT, invert=inv, tf=tf)
            if st.empty:
                msg.append(f"\n{title}: no signals")
                continue
            print(IB.report_st(st, p, str(OUT), tag, tf))
            msg += lines(st, p, title)
        telegram_text("\n".join(msg))
        for f in (f"st_summary_{tf}m.md", f"st_summary_{tf}m_reversed.md"):
            telegram_file(OUT / f, f)


if __name__ == "__main__":
    main()
