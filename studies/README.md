# Strategy studies

Separate from this repo's circuit tracker: these scripts never commit state and run in their own workflow,
**Strategy Studies** (`.github/workflows/strategy-studies.yml`). Results go to Telegram, with a copy
saved as a run artifact (`studies_out/`).

| Task (Actions → Strategy Studies → Run workflow) | What it does | When |
|---|---|---|
| `cci-scan` | Weekly CCI(20) breakout scan on the 200-stock universe, plus stocks near a breakout | Automatic every Saturday 08:47 IST |
| `cci-backtest` | 10 years of weekly data: returns after each signal type vs Nifty and vs buying any stock | On demand |
| `short-swing` | 10-year test of five 1–2 day buy setups (RSI2 dip, 3 down days, IBS, NR7 breakout, strong close) after delivery costs | On demand |
| `rks-backtest` | Replays the RKS-IntraDayScanner live rules on every 5-min slot of the last ~60 sessions | On demand (about 1 hour) |

## Weekly CCI signals
- **CCI100**: weekly CCI crosses up through +100
- **CCI100_HIGH**: CCI100, and the weekly close is above the previous 20-week high (stricter)
- **CCI_REVERSAL**: weekly CCI crosses up through 0 after being below −100 within 8 weeks

## RKS backtest rules
`rks_rules.py` is the RKS scanner's own code, with two fixes: the hard-coded Telegram
fallbacks are removed, and Nifty direction no longer reads NEUTRAL forever because Yahoo gives the
index zero volume. Trades enter at the next 5-min candle's open, use the scanner's stop and target
(stop first if both hit in one candle), square off at the 15:15 candle close, and pay
5 bps slippage + 3 bps fees per side.

Universe: `studies/data/liquid_universe.json`, the 200 liquid stocks from bharat-intraday-scout.

Limits: Yahoo keeps only ~60 days of 5-min candles, and both studies use today's 200 liquid
stocks, so results lean optimistic. Research only.
