# NSE Option Chain Gap Monitor

Monitors NSE index and stock option chains via Upstox, works out a fair
price for each option from several pricing models that are **calibrated to
the live chain**, and sends a Telegram buy alert when an option's ask is at
least `MIN_PRICE_DIFF_PCT` (default 10%) below that fair price and enough
models agree. Alerts are gated by the Vortex(5)+DEMA(10/35) 10-minute signal
(CE on BUY, PE on SELL).

No AI model is called: "DeepSeek" in the repo name is only a name.

## Models

| Model | How it gets its parameters |
|---|---|
| DOTS | Option-implied forward from put-call parity (call/put mids near ATM). All models price off this forward. |
| BS (smile) | Black-Scholes on a cubic smile fitted to the whole chain, not the option's own IV |
| Heston | Stochastic volatility, fitted to the chain every scan |
| Merton | Jump diffusion (with jump compensator), fitted to the chain every scan |
| Bates | Heston + jumps, fitted to the chain every scan |
| MMAR | Realized volatility of the underlying's 10-min returns, scaled to expiry with its Hurst exponent. Uses no option prices: the "volatility gap" view |
| Ensemble | Weighted mean of the models that fit (weights in config / workflow) |

Heston, Merton and Bates are priced with the Lewis (2001) Fourier formula,
checked against independent integration and Monte Carlo to < 0.01 points.
Time to expiry is counted to the minute (expiry 15:30 IST).

Each model is fitted with a robust loss in units of the bid-ask half-spread,
so one mispriced quote cannot bend the fit. A model is used for an
underlying only if it fits the quotes nearest ATM within `CAL_MAX_RMSE`
half-spreads. An alert needs at least `MIN_VALID_MODELS` usable models, at
least `MIN_MODELS_AGREE` of them `AGREE_MARGIN_PCT` (5%) or more above the
ask, and a gap of `CHAIN_GAP_MIN_PCT` from the chain-fitted models alone
(BS smile, Heston, Merton, Bates). MMAR can confirm a gap but not create
one, and its volatility is capped at `MMAR_MAX_IV_RATIO` (1.5x) the ATM
implied volatility. Target = the chain-fitted fair value.

## Daily pick (at least one alert a day)

If no alert has gone out by `DAILY_PICK_TIME` (default 13:30 IST), the bot
sends the option with the biggest gap below fair value from the latest scan
(majority of models above the ask), marked 📌 Daily pick. If no underlying
has an active Vortex signal at that moment, it scans the `watchlist.json`
names without the Vortex filter. If no option anywhere is below fair value,
it says so instead of forcing a buy. Turn off with `DAILY_PICK_ENABLED=false`.

## Tracking

Each alert is a shadow trade: entry at the ask, target = fair value,
SL = entry - `SHADOW_SL_PCT`. Prices are checked every minute; anything
still open is closed at the end of the day. The Telegram EOD summary shows
hits, SLs, average move, the day's biggest gap and how many chains each
model could fit. Fits are saved to `state/calibration.json`.

## Paper trades

`paper.py` "buys" every alert, 1 lot, at the real ask right after the alert and
"sells" at the real bid: target 25% (`PAPER_TARGET_PCT`), SL 10%
(`PAPER_SL_PCT`), charges included. The alert's own target is followed on the
same trades for comparison. On expiry day there are no new trades from 14:00 and
open ones close by 14:45. Normal alerts and Daily picks are counted separately
in one evening message; results are in `state/paper.json`. No real orders.

## Setup

1. Telegram bot: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.
2. Upstox Analytics Token (read-only) as `UPSTOX_ACCESS_TOKEN`.
3. Add the three secrets to the GitHub repo. Actions runs 09:05-15:15 IST.

`calibrate.py` is an optional check that prints the fits for one chain.
