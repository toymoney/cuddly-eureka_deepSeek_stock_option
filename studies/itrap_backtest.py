#!/usr/bin/env python3
"""
ITrap v3 (Institutional Trap BUY/SELL) — Python scanner + backtester
=====================================================================
Faithful port of the Pine v5 script "Institutional Trap [BUY/SELL] v3 — Smart Money"
(with LunqFX absorb display gate and VWAP BUY filter), plus a backtester that answers:

  * How many BUY / SELL signals fired in the past data?
  * Win rate (accuracy) for 0.5 / 1 / 1.5 / 2 / 3 % targets
  * With the script's own stop (BUY: low*0.997, SELL: high*1.003) and fixed 0.5 % / 1 % stops
  * Reward:risk ratio, average % profit per trade, expectancy (gross and after costs)
  * Which filter layer adds accuracy (raw trap -> location -> daily -> VWAP -> absorb)
  * Which patterns (time, volume, VWAP distance, gap, stop size, trap type...) lift accuracy

Entry = CLOSE of the signal candle (i.e. you buy/sell at the same time the label prints).
Exit  = first of target / stop / 15:15 bar close (intraday, no carry).
If target and stop are both touched inside the same 5-min candle, it is counted as a LOSS
(conservative — we cannot know which came first).

DATA
----
Option A (recommended): a folder (or .zip) of 5-minute CSV files, one file per symbol
   e.g. data/RELIANCE.csv. Columns are auto-detected: timestamp/date/datetime, open, high,
   low, close, volume. Upstox candle dumps work as-is.
Option B: --yf SYMBOL1,SYMBOL2 ...  pulls the last ~60 days of 5m data from Yahoo
   (pip install yfinance). Only 60 days, so use A for real conclusions.

USAGE
-----
  python itrap_backtest.py --data ./upstox_5min            # folder of CSVs
  python itrap_backtest.py --data upstox_5min.zip
  python itrap_backtest.py --yf RELIANCE,TCS,INFY
  python itrap_backtest.py --data ./upstox_5min --no-daily  # toggle Pine inputs
  python itrap_backtest.py --selftest                       # synthetic data smoke test
  python itrap_backtest.py --data ./upstox_5min --strategy st   # only the Supertrend 10m rule

STRATEGY 2 (Supertrend): 5-min data is merged into 10-min candles from 09:15. Supertrend(10, 1.7)
flips on candle 1; if candle 2 (same trend) has higher volume than candle 1, enter in the flip
direction at candle 2's close. Stop = Supertrend line (plus fixed 0.5 % / 1 %).

OUTPUT (folder ./itrap_out)
  signals.csv        every signal at every filter layer, with outcomes per target/stop
  summary.md         the accuracy tables + pattern findings
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Inputs (same defaults as the Pine script)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class P:
    swingLen: int = 7
    volLen: int = 20
    volMult: float = 1.8
    climaxBars: int = 50
    wickPct: float = 35.0
    closeStrength: float = 60.0
    bodyMaxPct: float = 50.0
    dayLowPct: float = 1.5
    dayHighPct: float = 1.5
    multiDayLow: int = 3
    dailyConfirm: bool = True
    absFilter: bool = True
    lqAbsMult: float = 1.8
    lqAbsBody: float = 0.35
    buyBelowVwap: bool = True
    # backtest settings
    targets: tuple = (0.5, 1.0, 1.5, 2.0, 3.0)
    fixed_stops: tuple = (0.5, 1.0)
    exit_time: str = "15:15"
    cost_pct: float = 0.10  # round-trip charges+slippage, % of price (Zerodha intraday approx)
    min_bucket: int = 15


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

COLS = {
    "timestamp": ["timestamp", "datetime", "date", "time", "date_time", "ts"],
    "open": ["open", "o"],
    "high": ["high", "h"],
    "low": ["low", "l"],
    "close": ["close", "c", "ltp"],
    "volume": ["volume", "vol", "v"],
}


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c.lower().strip(): c for c in df.columns}
    out = {}
    for k, names in COLS.items():
        for n in names:
            if n in lower:
                out[k] = df[lower[n]]
                break
    if len(out) < 6:
        # headerless Upstox style: ts, o, h, l, c, v, [oi]
        if df.shape[1] >= 6:
            df2 = df.iloc[:, :6].copy()
            df2.columns = ["timestamp", "open", "high", "low", "close", "volume"]
            out = {c: df2[c] for c in df2.columns}
        else:
            raise ValueError(f"cannot find OHLCV columns in {list(df.columns)}")
    d = pd.DataFrame(out)
    raw_ts = d["timestamp"]
    if pd.api.types.is_numeric_dtype(raw_ts):          # epoch seconds / ms
        unit = "ms" if raw_ts.astype(float).median() > 1e11 else "s"
        ts = pd.to_datetime(raw_ts, unit=unit, utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    else:
        s_ = raw_ts.astype(str)
        has_tz = s_.str.contains(r"(?:[+-]\d{2}:?\d{2}|Z)$", regex=True).mean() > 0.5
        if has_tz:   # e.g. Upstox "2025-06-02T09:15:00+05:30"
            ts = pd.to_datetime(s_, errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        else:        # naive timestamps are taken as already in IST
            ts = pd.to_datetime(s_, errors="coerce")
            if getattr(ts.dt, "tz", None) is not None:
                ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d["timestamp"] = ts
    for c in ["open", "high", "low", "close", "volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna().sort_values("timestamp").drop_duplicates("timestamp")
    t = d["timestamp"].dt.time
    d = d[(t >= pd.Timestamp("09:15").time()) & (t <= pd.Timestamp("15:30").time())]
    return d.set_index("timestamp")


def _maybe_resample_5m(d: pd.DataFrame) -> pd.DataFrame:
    step = d.index.to_series().diff().dt.total_seconds().median()
    if step and step < 300:  # 1-min data -> 5-min
        d = d.resample("5min", origin="start_day", offset="15min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return d


def load_folder(path: str) -> dict[str, pd.DataFrame]:
    data = {}
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.lower().endswith(".csv"):
                    sym = os.path.splitext(os.path.basename(n))[0]
                    try:
                        raw = pd.read_csv(io.BytesIO(z.read(n)))
                        data[sym] = _maybe_resample_5m(_norm(raw))
                    except Exception as e:  # noqa
                        print(f"skip {n}: {e}")
    else:
        for root, _, files in os.walk(path):
            for f in files:
                if f.lower().endswith((".csv", ".parquet")):
                    sym = os.path.splitext(f)[0]
                    fp = os.path.join(root, f)
                    try:
                        raw = pd.read_parquet(fp) if f.endswith(".parquet") else pd.read_csv(fp)
                        if "timestamp" not in [c.lower() for c in raw.columns] and isinstance(raw.index, pd.DatetimeIndex):
                            raw = raw.reset_index()
                        data[sym] = _maybe_resample_5m(_norm(raw))
                    except Exception as e:  # noqa
                        print(f"skip {f}: {e}")
    return {k: v for k, v in data.items() if len(v) > 300}


def load_yf(symbols: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf  # type: ignore
    data = {}
    for s in symbols:
        t = s if s.endswith((".NS", ".BO")) else s + ".NS"
        df = yf.download(t, period="60d", interval="5m", progress=False, auto_adjust=False)
        if df is None or df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index().rename(columns={"Datetime": "timestamp"})
        data[s] = _norm(df)
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Indicator helpers (Pine equivalents)
# ─────────────────────────────────────────────────────────────────────────────

def pivots(h: pd.Series, l: pd.Series, L: int):
    """ta.pivothigh/ta.pivotlow(L, L): value appears L bars AFTER the pivot bar (confirmed)."""
    lh = h.shift(1).rolling(L).max()
    rh = h[::-1].shift(1).rolling(L).max()[::-1]
    ph = h.where((h > lh) & (h >= rh)).shift(L)
    ll = l.shift(1).rolling(L).min()
    rl = l[::-1].shift(1).rolling(L).min()[::-1]
    pl = l.where((l < ll) & (l <= rl)).shift(L)
    return ph, pl


def rma(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(alpha=1.0 / n, adjust=False).mean()


def body_pct(o, h, l, c):
    r = h - l
    return np.where(r == 0, 0.0, (c - o).abs() / r.replace(0, np.nan) * 100)


def lw_pct(o, h, l, c):
    r = h - l
    return np.where(r == 0, 0.0, (np.minimum(o, c) - l) / r.replace(0, np.nan) * 100)


def uw_pct(o, h, l, c):
    r = h - l
    return np.where(r == 0, 0.0, (h - np.maximum(o, c)) / r.replace(0, np.nan) * 100)


def close_str(h, l, c):
    r = h - l
    return np.where(r == 0, 50.0, (c - l) / r.replace(0, np.nan) * 100)


# ─────────────────────────────────────────────────────────────────────────────
# Signal engine (port of Pine sections 3-9B)
# ─────────────────────────────────────────────────────────────────────────────

def compute(df: pd.DataFrame, p: P) -> pd.DataFrame:
    d = df.copy()
    o, h, l, c, v = d.open, d.high, d.low, d.close, d.volume
    d["date"] = d.index.normalize()

    # ── SECTION 3: daily data. request.security(..., lookahead_off) on historical bars shows the
    # PREVIOUS completed daily bar during the day and switches to today's bar on its last candle.
    day = d.groupby("date").agg(d_o=("open", "first"), d_h=("high", "max"), d_l=("low", "min"),
                                d_c=("close", "last"), d_v=("volume", "sum"))
    day["d_avgVol"] = day.d_v.rolling(p.volLen).mean()
    dph, dpl = pivots(day.d_h, day.d_l, p.swingLen)
    day["d_swLow"] = dpl.ffill()
    day["d_swHigh"] = dph.ffill()
    day["d_lowestLow"] = day.d_l.rolling(p.multiDayLow + 1).min()
    day["d_highestHigh"] = day.d_h.rolling(p.multiDayLow + 1).max()
    prev = day.shift(1)
    dcols = list(day.columns)
    m_prev = prev.reindex(d.date).set_axis(d.index)
    m_cur = day.reindex(d.date).set_axis(d.index)
    is_last = d.date.ne(d.date.shift(-1))
    for col in dcols:
        d[col] = np.where(is_last, m_cur[col], m_prev[col])
    d["prev_day_close"] = m_prev["d_c"].values

    d_body = body_pct(d.d_o, d.d_h, d.d_l, d.d_c)
    d_volSpike = d.d_v >= d.d_avgVol * p.volMult
    d_bull, d_bear = d.d_c > d.d_o, d.d_c < d.d_o
    d_bullAbsorb = d_volSpike & (d_body <= p.bodyMaxPct) & d_bull
    d_bearAbsorb = d_volSpike & (d_body <= p.bodyMaxPct) & d_bear
    dl1, dh1 = d.d_l.shift(1), d.d_h.shift(1)
    d_bearTrap = d.d_swLow.notna() & (dl1 < d.d_swLow) & (d.d_c > d.d_swLow) & d_bull
    d_bullTrap = d.d_swHigh.notna() & (dh1 > d.d_swHigh) & (d.d_c < d.d_swHigh) & d_bear
    d_nearLow = d.d_swLow.notna() & (d.d_l <= d.d_swLow * 1.008)
    d_nearHigh = d.d_swHigh.notna() & (d.d_h >= d.d_swHigh * 0.992)
    d["d_bullBias"] = d_bullAbsorb | d_bearTrap | (d_nearLow & d_bull & d_volSpike)
    d["d_bearBias"] = d_bearAbsorb | d_bullTrap | (d_nearHigh & d_bear & d_volSpike)
    d["d_atStructLow"] = d.d_l <= d.d_lowestLow * 1.002
    d["d_atStructHigh"] = d.d_h >= d.d_highestHigh * 0.998

    # ── SECTION 4: running session low/high
    g = d.groupby("date")
    d["sessLow"] = g.low.cummin()
    d["sessHigh"] = g.high.cummax()

    # ── SECTION 5: 5m pivots (continuous across days, like Pine)
    ph, pl = pivots(h, l, p.swingLen)
    swH, swL = ph.ffill(), pl.ffill()

    # ── SECTION 6
    avgVol = v.rolling(p.volLen).mean()
    avgRng = (h - l).rolling(p.volLen).mean()
    d["avgVol"] = avgVol
    d["isClimax"] = v >= v.rolling(p.climaxBars).max()

    # ── SECTION 7
    d["bearTrapBuy"] = swL.notna() & (l.shift(1) < swL) & (v.shift(1) >= avgVol * p.volMult) & (c > swL) & (c > o)
    d["bullTrapSell"] = swH.notna() & (h.shift(1) > swH) & (v.shift(1) >= avgVol * p.volMult) & (c < swH) & (c < o)
    cs = close_str(h, l, c)
    bp = body_pct(o, h, l, c)
    d["closeStr"] = cs
    d["absorptionBuy"] = ((v >= avgVol * p.volMult) & (lw_pct(o, h, l, c) >= p.wickPct) & (bp <= p.bodyMaxPct)
                          & (c > o) & (cs >= p.closeStrength) & ((h - l) >= avgRng * 0.5))
    d["absorptionSell"] = ((v >= avgVol * p.volMult) & (uw_pct(o, h, l, c) >= p.wickPct) & (bp <= p.bodyMaxPct)
                           & (c < o) & (cs <= 100 - p.closeStrength) & ((h - l) >= avgRng * 0.5))

    # ── SECTION 8 / 8B
    d["atSessLow"] = l <= d.sessLow * (1 + p.dayLowPct / 100)
    d["atSessHigh"] = h >= d.sessHigh * (1 - p.dayHighPct / 100)
    hlc3 = (h + l + c) / 3
    pv = hlc3 * v
    d["vwap"] = pv.groupby(d.date).cumsum() / v.groupby(d.date).cumsum().replace(0, np.nan)
    d["highBelowVwap"] = d.vwap.notna() & (h < d.vwap)

    # ── SECTION 9 (layered so we can see what each filter does)
    rawB = (d.bearTrapBuy | d.absorptionBuy) & d.isClimax
    rawS = (d.bullTrapSell | d.absorptionSell) & d.isClimax
    netB, netS = rawB & ~rawS, rawS & ~rawB
    locB, locS = netB & d.atSessLow, netS & d.atSessHigh
    dB = (d.d_bullBias | d.d_atStructLow) if p.dailyConfirm else True
    dS = (d.d_bearBias | d.d_atStructHigh) if p.dailyConfirm else True
    dB = pd.Series(dB, index=d.index).fillna(False).astype(bool)
    dS = pd.Series(dS, index=d.index).fillna(False).astype(bool)
    vw = d.highBelowVwap if p.buyBelowVwap else True
    BUY = locB & dB & vw
    SELL = locS & dS

    # ── SECTION 9B LunqFX absorb
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = rma(tr, 14)
    d["atr"] = atr
    d["lqAbsorb"] = (v > v.rolling(20).mean() * p.lqAbsMult) & ((c - o).abs() < atr * p.lqAbsBody)

    d["B0_raw"], d["S0_raw"] = netB, netS
    d["B1_loc"], d["S1_loc"] = locB, locS
    d["B2_daily"], d["S2_daily"] = locB & dB, locS & dS
    d["B3_vwap"], d["S3_vwap"] = BUY, SELL
    d["B4_FINAL"] = BUY & d.lqAbsorb if p.absFilter else BUY
    d["S4_FINAL"] = SELL & d.lqAbsorb if p.absFilter else SELL
    return d


LAYERS_B = ["B0_raw", "B1_loc", "B2_daily", "B3_vwap", "B4_FINAL"]
LAYERS_S = ["S0_raw", "S1_loc", "S2_daily", "S3_vwap", "S4_FINAL"]
LAYER_NAME = {
    "0_raw": "Trap/absorption + climax volume",
    "1_loc": "+ at session low/high",
    "2_daily": "+ daily confirmation",
    "3_vwap": "+ VWAP (BUY only)",
    "4_FINAL": "+ LunqFX absorb = chart signal",
}


# ─────────────────────────────────────────────────────────────────────────────
# Trade simulation
# ─────────────────────────────────────────────────────────────────────────────

def simulate(d: pd.DataFrame, i: int, side: int, p: P, day_end_idx: int) -> dict:
    """side=+1 BUY, -1 SELL. Entry at close of bar i."""
    H, L, C = d.high.values, d.low.values, d.close.values
    ep = C[i]
    out = {"entry": ep}
    stop_script = d.low.values[i] * 0.997 if side > 0 else d.high.values[i] * 1.003
    stops = {"scriptSL": abs(ep - stop_script) / ep * 100}
    for fs in p.fixed_stops:
        stops[f"SL{fs}"] = fs
    out["scriptSL_pct"] = stops["scriptSL"]
    j0, j1 = i + 1, day_end_idx + 1
    if j0 >= j1:
        out["no_bars"] = True
        return out
    hh, ll, cc = H[j0:j1], L[j0:j1], C[j0:j1]
    fav = (hh - ep) / ep * 100 if side > 0 else (ep - ll) / ep * 100   # favourable excursion per bar
    adv = (ep - ll) / ep * 100 if side > 0 else (hh - ep) / ep * 100   # adverse excursion per bar
    out["MFE"] = float(np.max(fav))
    out["MAE"] = float(np.max(adv))
    out["EOD_pct"] = float((cc[-1] - ep) / ep * 100 * side)
    for sname, sl in stops.items():
        hit_sl = adv >= sl
        first_sl = np.argmax(hit_sl) if hit_sl.any() else 10**9
        for t in p.targets:
            hit_t = fav >= t
            first_t = np.argmax(hit_t) if hit_t.any() else 10**9
            if first_t == 10**9 and first_sl == 10**9:
                res, pnl = "eod", out["EOD_pct"]
            elif first_t < first_sl:
                res, pnl = "win", t
            else:  # stop first, or same bar (conservative)
                res, pnl = "loss", -sl
            out[f"{sname}_T{t}_res"] = res
            out[f"{sname}_T{t}_pnl"] = pnl
    return out


def run(data: dict[str, pd.DataFrame], p: P) -> pd.DataFrame:
    rows = []
    ex_t = pd.Timestamp(p.exit_time).time()
    for sym, df in data.items():
        d = compute(df, p)
        times = d.index.time
        dates = d.date.values
        n = len(d)
        # index of last bar <= exit_time for each date
        last_idx = {}
        for k in range(n):
            if times[k] <= ex_t:
                last_idx[dates[k]] = k
        flags_b = d[LAYERS_B].values
        flags_s = d[LAYERS_S].values
        anyb, anys = flags_b[:, 0], flags_s[:, 0]
        for i in np.where(anyb | anys)[0]:
            if times[i] > ex_t or i < 60:  # skip warmup and after exit time
                continue
            side = 1 if anyb[i] else -1
            fl = flags_b[i] if side > 0 else flags_s[i]
            r = d.iloc[i]
            rec = {
                "symbol": sym, "time": d.index[i], "side": "BUY" if side > 0 else "SELL",
                "layer": int(np.max(np.where(fl)[0])),  # deepest layer passed (layers are nested)
                "type": ("Trap" if (r.bearTrapBuy if side > 0 else r.bullTrapSell) else "Absorption"),
                "hour": d.index[i].strftime("%H:%M"),
                "volx": r.volume / r.avgVol if r.avgVol else np.nan,
                "vwap_dist_pct": (r.close - r.vwap) / r.vwap * 100 if r.vwap else np.nan,
                "gap_pct": (d.open.values[d.date.values == dates[i]][0] - r.prev_day_close) / r.prev_day_close * 100
                if r.prev_day_close else np.nan,
                "day_chg_pct": (r.close - r.prev_day_close) / r.prev_day_close * 100 if r.prev_day_close else np.nan,
                "range_atr": (r.high - r.low) / r.atr if r.atr else np.nan,
                "closeStr": r.closeStr,
                "lqAbsorb": bool(r.lqAbsorb),
                "dailyBias": bool(r.d_bullBias if side > 0 else r.d_bearBias),
                "structLowHigh": bool(r.d_atStructLow if side > 0 else r.d_atStructHigh),
                "price": r.close,
            }
            rec.update(simulate(d, i, side, p, last_idx.get(dates[i], i)))
            rows.append(rec)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def stats(sub: pd.DataFrame, sname: str, t: float, cost: float) -> dict:
    res, pnl = sub[f"{sname}_T{t}_res"], sub[f"{sname}_T{t}_pnl"]
    n = len(sub)
    if n == 0:
        return {}
    win = (res == "win").mean() * 100
    loss = (res == "loss").mean() * 100
    eod = (res == "eod").mean() * 100
    risk = sub["scriptSL_pct"].mean() if sname == "scriptSL" else float(sname[2:])
    return {"n": n, "win%": round(win, 1), "loss%": round(loss, 1), "eod%": round(eod, 1),
            "avg_risk%": round(risk, 2), "R:R": f"1:{t / risk:.2f}" if risk else "-",
            "avg_pnl%": round(pnl.mean(), 3), "net_pnl%": round(pnl.mean() - cost, 3),
            "total_net%": round((pnl - cost).sum(), 1)}


def md_table(rows: list[dict], first: str) -> str:
    if not rows:
        return "_no trades_\n"
    keys = list(rows[0].keys())
    s = "| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(r.get(k, "")) for k in keys) + " |\n"
    return s


def bucket_report(sub: pd.DataFrame, sname: str, t: float, p: P) -> list[dict]:
    feats = {
        "hour": sub.hour.str[:2] + ":00",
        "type": sub.type,
        "volx": pd.cut(sub.volx, [0, 2, 3, 5, 10, 1e9], labels=["<2x", "2-3x", "3-5x", "5-10x", ">10x"]),
        "vwap_dist": pd.cut(sub.vwap_dist_pct, [-1e9, -2, -1, -0.5, 0, 0.5, 1, 2, 1e9]),
        "stop_size": pd.cut(sub.scriptSL_pct, [0, 0.4, 0.7, 1.0, 1.5, 1e9], labels=["<0.4%", "0.4-0.7", "0.7-1", "1-1.5", ">1.5"]),
        "gap": pd.cut(sub.gap_pct, [-1e9, -2, -0.5, 0.5, 2, 1e9], labels=["gap<-2", "-2..-0.5", "flat", "0.5..2", "gap>2"]),
        "day_chg": pd.cut(sub.day_chg_pct, [-1e9, -3, -1.5, 0, 1.5, 3, 1e9]),
        "range_atr": pd.cut(sub.range_atr, [0, 1, 1.5, 2.5, 1e9], labels=["<1", "1-1.5", "1.5-2.5", ">2.5"]),
        "lqAbsorb": sub.lqAbsorb, "dailyBias": sub.dailyBias, "structLowHigh": sub.structLowHigh,
    }
    base = (sub[f"{sname}_T{t}_res"] == "win").mean() * 100
    out = []
    for f, ser in feats.items():
        for val, g in sub.groupby(ser.astype(str), observed=True):
            if len(g) < p.min_bucket or val == "nan":
                continue
            w = (g[f"{sname}_T{t}_res"] == "win").mean() * 100
            out.append({"feature": f, "value": val, "n": len(g), "win%": round(w, 1),
                        "lift": round(w - base, 1), "net_pnl%": round(g[f"{sname}_T{t}_pnl"].mean() - p.cost_pct, 3)})
    return sorted(out, key=lambda r: -r["lift"])


def report(tr: pd.DataFrame, p: P, outdir: str) -> str:
    os.makedirs(outdir, exist_ok=True)
    tr.to_csv(os.path.join(outdir, "signals.csv"), index=False)
    L = ["# ITrap v3 backtest\n",
         f"Symbols: {tr.symbol.nunique()}  |  Period: {tr.time.min()} → {tr.time.max()}  |  "
         f"Entry: signal-candle close  |  Exit: target / stop / {p.exit_time}  |  Cost: {p.cost_pct}% round trip\n"]
    for side, layers in (("BUY", LAYERS_B), ("SELL", LAYERS_S)):
        s = tr[tr.side == side]
        L.append(f"\n## {side}\n\n### Signals per filter layer (target 1%, script stop)\n")
        rows = []
        for k, ln in enumerate(layers):
            sub = s[s.layer >= k]
            st = stats(sub, "scriptSL", 1.0, p.cost_pct)
            rows.append({"layer": LAYER_NAME[ln[1:]], **st} if st else {"layer": LAYER_NAME[ln[1:]], "n": 0})
        L.append(md_table(rows, "layer"))
        final = s[s.layer >= 4]
        for lbl, sub in (("CHART SIGNAL (all filters)", final), ("After daily filter (layer 2+)", s[s.layer >= 2])):
            L.append(f"\n### {lbl} — targets × stops\n")
            rows = []
            for sname in ["scriptSL"] + [f"SL{x}" for x in p.fixed_stops]:
                for t in p.targets:
                    st = stats(sub, sname, t, p.cost_pct)
                    if st:
                        rows.append({"stop": sname, "target%": t, **st})
            L.append(md_table(rows, "stop"))
            if len(sub):
                L.append(f"\nMFE median {sub.MFE.median():.2f}% | MAE median {sub.MAE.median():.2f}% | "
                         f"held-to-EOD avg {sub.EOD_pct.mean():.2f}%\n")
        pool = s[s.layer >= 2] if len(s[s.layer >= 2]) >= 3 * p.min_bucket else s
        L.append(f"\n### Patterns that change accuracy ({side}, 1% target, script stop, pool n={len(pool)})\n")
        br = bucket_report(pool, "scriptSL", 1.0, p)
        shown = br if len(br) <= 20 else br[:12] + [{"feature": "…", "value": "", "n": "", "win%": "", "lift": "", "net_pnl%": ""}] + br[-8:]
        L.append(md_table(shown, "feature"))
    txt = "\n".join(L)
    with open(os.path.join(outdir, "summary.md"), "w") as f:
        f.write(txt)
    return txt


# ─────────────────────────────────────────────────────────────────────────────
# Self-test on synthetic data (only proves the code runs — numbers mean nothing)
# ─────────────────────────────────────────────────────────────────────────────

def synthetic(n_days=120, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-01", periods=n_days)
    rows, px = [], 1000.0
    for dday in days:
        for k in range(75):
            ts = dday + pd.Timedelta(hours=9, minutes=15 + 5 * k)
            r = rng.normal(0, 0.0025)
            o = px
            c = px * (1 + r)
            hi = max(o, c) * (1 + abs(rng.normal(0, 0.0015)))
            lo = min(o, c) * (1 - abs(rng.normal(0, 0.0015)))
            vol = rng.lognormal(10, 0.5) * (8 if rng.random() < 0.02 else 1) * (2 if k < 6 or k > 68 else 1)
            if rng.random() < 0.01:  # stop-hunt wick
                lo *= 0.992
            rows.append((ts, o, hi, lo, c, vol))
            px = c
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])


# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY 2 ▸ Supertrend(10, 1.7) flip on 10-min + volume confirmation
#   Candle 1 = candle on which Supertrend flips (closes across the line).
#   Candle 2 = next candle. If vol(candle 2) > vol(candle 1) -> trade in flip direction
#   at the CLOSE of candle 2 (volume is only known once candle 2 has closed).
# ─────────────────────────────────────────────────────────────────────────────

def to_10m(d: pd.DataFrame, minutes: int = 10) -> pd.DataFrame:
    """Merge candles into `minutes` bars anchored at 09:15 each day (5 -> 10 etc.)."""
    step = d.index.to_series().diff().dt.total_seconds().median() / 60
    if step and abs(step - minutes) < 0.5:
        return d[["open", "high", "low", "close", "volume"]]
    out = []
    for _, g in d.groupby(d.index.normalize()):
        r = g.resample(f"{minutes}min", origin=g.index[0].normalize() + pd.Timedelta("9h15min"),
                       label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        out.append(r)
    return pd.concat(out) if out else d.iloc[:0]


def supertrend(h, l, c, period=10, mult=1.7):
    """TradingView ta.supertrend (ATR = RMA). Returns (line, dir) with dir=+1 up / -1 down."""
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = rma(tr, period).values
    hl2 = ((h + l) / 2).values
    C = c.values
    n = len(C)
    up = hl2 - mult * atr
    dn = hl2 + mult * atr
    fu, fd = up.copy(), dn.copy()
    dr = np.ones(n, dtype=int)
    line = np.full(n, np.nan)
    for i in range(1, n):
        fu[i] = up[i] if (up[i] > fu[i - 1] or C[i - 1] < fu[i - 1]) else fu[i - 1]
        fd[i] = dn[i] if (dn[i] < fd[i - 1] or C[i - 1] > fd[i - 1]) else fd[i - 1]
        if dr[i - 1] == -1 and C[i] > fd[i - 1]:
            dr[i] = 1
        elif dr[i - 1] == 1 and C[i] < fu[i - 1]:
            dr[i] = -1
        else:
            dr[i] = dr[i - 1]
        line[i] = fu[i] if dr[i] == 1 else fd[i]
    return pd.Series(line, index=c.index), pd.Series(dr, index=c.index)


def run_st(data: dict[str, pd.DataFrame], p: P, period=10, mult=1.7, last_entry="15:00", invert=False, tf: int = 10) -> pd.DataFrame:
    """invert=True trades AGAINST the flip (short on a BUY flip, buy on a SELL flip); stop = same % distance as the ST line."""
    rows = []
    ex_t, le_t = pd.Timestamp(p.exit_time).time(), pd.Timestamp(last_entry).time()
    for sym, df5 in data.items():
        d = to_10m(df5, tf)
        if len(d) < 50:
            continue
        line, dr = supertrend(d.high, d.low, d.close, period, mult)
        d["date"] = d.index.normalize()
        hlc3 = (d.high + d.low + d.close) / 3
        d["vwap"] = (hlc3 * d.volume).groupby(d.date).cumsum() / d.volume.groupby(d.date).cumsum()
        tr = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
        atr = rma(tr, 14).values
        avgv = d.volume.rolling(20).mean().values
        dayclose = d.groupby("date").close.last().shift(1)
        dayopen = d.groupby("date").open.first()
        O, H, L, C, V = (d[c].values for c in ["open", "high", "low", "close", "volume"])
        T, D, DR, LN = d.index, d.date.values, dr.values, line.values
        n = len(d)
        for k in range(30, n - 1):
            if DR[k] == DR[k - 1]:
                continue                       # candle k is the flip ("crossed") candle
            e = k + 1                          # candle 2
            if D[e] != D[k] or T[e].time() > le_t or DR[e] != DR[k]:
                continue                       # must be same day, before last entry, still same trend
            flip = int(DR[k])
            side = -flip if invert else flip
            vol_ok = V[e] > V[k]
            ep = C[e]
            # forward bars same day up to exit time
            j = e + 1
            fwd = []
            while j < n and D[j] == D[e] and T[j].time() <= ex_t:
                fwd.append(j)
                j += 1
            rec = {"symbol": sym, "time": T[e], "flip_time": T[k], "side": "BUY" if side > 0 else "SELL", "flip": "BUY" if flip > 0 else "SELL",
                   "vol_ok": vol_ok, "vol_ratio": V[e] / V[k] if V[k] else np.nan,
                   "flip_volx": V[k] / avgv[k] if avgv[k] else np.nan,
                   "c2_same_color": bool((C[e] > O[e]) if flip > 0 else (C[e] < O[e])),
                   "flip_body_atr": abs(C[k] - O[k]) / atr[k] if atr[k] else np.nan,
                   "hour": T[e].strftime("%H:%M"),
                   "vwap_side": bool((ep > d.vwap.values[e]) if flip > 0 else (ep < d.vwap.values[e])),
                   "st_dist_pct": abs(ep - LN[e]) / ep * 100,
                   "gap_pct": (dayopen.get(D[e], np.nan) - dayclose.get(D[e], np.nan)) / dayclose.get(D[e], np.nan) * 100,
                   "day_chg_pct": (ep - dayclose.get(D[e], np.nan)) / dayclose.get(D[e], np.nan) * 100,
                   "entry": ep, "scriptSL_pct": abs(ep - LN[e]) / ep * 100}
            if not fwd:
                continue
            hh, ll, cc, dd = H[fwd], L[fwd], C[fwd], DR[fwd]
            fav = (hh - ep) / ep * 100 if side > 0 else (ep - ll) / ep * 100
            adv = (ep - ll) / ep * 100 if side > 0 else (hh - ep) / ep * 100
            rec["MFE"], rec["MAE"] = float(fav.max()), float(adv.max())
            rec["EOD_pct"] = float((cc[-1] - ep) / ep * 100 * side)
            flipback = np.where(dd != flip)[0]   # exit when Supertrend flips back
            fb = flipback[0] if len(flipback) else len(fwd) - 1
            rec["flipExit_pct"] = float((cc[fb] - ep) / ep * 100 * side)   # pure Supertrend exit
            stops = {"scriptSL": rec["scriptSL_pct"]}
            for fs in p.fixed_stops:
                stops[f"SL{fs}"] = fs
            for sname, sl in stops.items():
                hit_sl = adv >= sl
                fsl = np.argmax(hit_sl) if hit_sl.any() else 10**9
                for t in p.targets:
                    hit_t = fav >= t
                    ft = np.argmax(hit_t) if hit_t.any() else 10**9
                    if ft == 10**9 and fsl == 10**9:
                        res, pnl = "eod", rec["EOD_pct"]
                    elif ft < fsl:
                        res, pnl = "win", t
                    else:
                        res, pnl = "loss", -sl
                    rec[f"{sname}_T{t}_res"], rec[f"{sname}_T{t}_pnl"] = res, pnl
            rows.append(rec)
    return pd.DataFrame(rows)


def report_st(tr: pd.DataFrame, p: P, outdir: str, tag: str = "", tf: int = 10) -> str:
    os.makedirs(outdir, exist_ok=True)
    tr.to_csv(os.path.join(outdir, f"st_signals{tag}.csv"), index=False)
    title = "REVERSED (trade against the flip)" if tag else "normal (trade with the flip)"
    L = [f"# Supertrend(10,1.7) {tf}-min flip + volume backtest — {title}\n",
         f"Symbols: {tr.symbol.nunique()} | Period: {tr.time.min()} → {tr.time.max()} | Entry: close of candle 2 | "
         f"Stop 'scriptSL' = Supertrend line | Exit: target/stop/{p.exit_time} | Cost {p.cost_pct}%\n"]
    for side in ("BUY", "SELL"):
        s = tr[tr.side == side]
        L.append(f"\n## Trade {side}" + (f" (on {'SELL' if side == 'BUY' else 'BUY'} flip)" if tag else "") + "\n\n### Volume rule ON vs OFF (target 1%, Supertrend-line stop)\n")
        rows = []
        for lbl, sub in (("all flips", s), ("vol2 > vol1 (your rule)", s[s.vol_ok]), ("vol2 <= vol1", s[~s.vol_ok])):
            st = stats(sub, "scriptSL", 1.0, p.cost_pct)
            rows.append({"group": lbl, **st} if st else {"group": lbl, "n": 0})
        L.append(md_table(rows, "group"))
        sub = s[s.vol_ok]
        L.append("\n### Your rule — targets × stops\n")
        rows = []
        for sname in ["scriptSL"] + [f"SL{x}" for x in p.fixed_stops]:
            for t in p.targets:
                st = stats(sub, sname, t, p.cost_pct)
                if st:
                    rows.append({"stop": "ST line" if sname == "scriptSL" else sname, "target%": t, **st})
        L.append(md_table(rows, "stop"))
        if len(sub):
            L.append(f"\nMFE median {sub.MFE.median():.2f}% | MAE median {sub.MAE.median():.2f}% | "
                     f"hold-till-EOD avg {sub.EOD_pct.mean():.2f}% | exit-on-opposite-flip avg {sub.flipExit_pct.mean():.2f}% "
                     f"(win {(sub.flipExit_pct > 0).mean()*100:.0f}%)\n")
            feats = {
                "hour": sub.hour.str[:2] + ":00",
                "vol_ratio": pd.cut(sub.vol_ratio, [1, 1.3, 1.7, 2.5, 1e9], labels=["1-1.3x", "1.3-1.7x", "1.7-2.5x", ">2.5x"]),
                "flip_volx": pd.cut(sub.flip_volx, [0, 1, 2, 3, 1e9], labels=["<1x avg", "1-2x", "2-3x", ">3x"]),
                "c2_same_color": sub.c2_same_color, "vwap_side": sub.vwap_side,
                "st_dist": pd.cut(sub.st_dist_pct, [0, 0.4, 0.7, 1.0, 1.5, 1e9], labels=["<0.4%", "0.4-0.7", "0.7-1", "1-1.5", ">1.5"]),
                "flip_body_atr": pd.cut(sub.flip_body_atr, [0, 0.5, 1, 1.5, 1e9], labels=["<0.5", "0.5-1", "1-1.5", ">1.5"]),
                "gap": pd.cut(sub.gap_pct, [-1e9, -1, -0.3, 0.3, 1, 1e9], labels=["<-1", "-1..-0.3", "flat", "0.3..1", ">1"]),
                "day_chg": pd.cut(sub.day_chg_pct, [-1e9, -2, -1, 0, 1, 2, 1e9]),
            }
            base = (sub["scriptSL_T1.0_res"] == "win").mean() * 100
            out = []
            for f, ser in feats.items():
                for val, g in sub.groupby(ser.astype(str), observed=True):
                    if len(g) < p.min_bucket or val == "nan":
                        continue
                    w = (g["scriptSL_T1.0_res"] == "win").mean() * 100
                    out.append({"feature": f, "value": val, "n": len(g), "win%": round(w, 1), "lift": round(w - base, 1),
                                "net_pnl%": round(g["scriptSL_T1.0_pnl"].mean() - p.cost_pct, 3)})
            out.sort(key=lambda r: -r["lift"])
            L.append(f"\n### Patterns ({side}, 1% target, ST-line stop, base win {base:.1f}%)\n")
            L.append(md_table(out, "feature"))
    txt = "\n".join(L)
    with open(os.path.join(outdir, f"st_summary{tag}.md"), "w") as f:
        f.write(txt)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="folder or .zip of 5-min CSVs (one per symbol)")
    ap.add_argument("--yf", help="comma list of NSE symbols to pull 60d of 5m data from Yahoo")
    ap.add_argument("--out", default="itrap_out")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-daily", action="store_true")
    ap.add_argument("--no-absorb", action="store_true")
    ap.add_argument("--no-vwap", action="store_true")
    ap.add_argument("--cost", type=float, default=0.10)
    ap.add_argument("--strategy", choices=["itrap", "st", "both"], default="both",
                    help="itrap = Pine ITrap v3, st = Supertrend 10m flip + volume, both = run both")
    ap.add_argument("--st-period", type=int, default=10)
    ap.add_argument("--st-mult", type=float, default=1.7)
    a = ap.parse_args()
    p = P(dailyConfirm=not a.no_daily, absFilter=not a.no_absorb, buyBelowVwap=not a.no_vwap, cost_pct=a.cost)

    if a.selftest:
        data = {f"SYN{k}": _norm(synthetic(seed=k)) for k in range(25)}
    elif a.data:
        data = load_folder(a.data)
    elif a.yf:
        data = load_yf([s.strip() for s in a.yf.split(",") if s.strip()])
    else:
        ap.error("give --data, --yf or --selftest")
    print(f"loaded {len(data)} symbols")
    if a.strategy in ("itrap", "both"):
        tr = run(data, p)
        if tr.empty:
            print("ITrap: no signals at all")
        else:
            print(report(tr, p, a.out))
            print(f"\nwritten: {a.out}/summary.md and {a.out}/signals.csv")
    if a.strategy in ("st", "both"):
        st = run_st(data, p, a.st_period, a.st_mult)
        if st.empty:
            print("Supertrend: no signals")
        else:
            print(report_st(st, p, a.out))
            print(f"\nwritten: {a.out}/st_summary.md and {a.out}/st_signals.csv")


if __name__ == "__main__":
    main()
