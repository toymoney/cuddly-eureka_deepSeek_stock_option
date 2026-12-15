# NSE Option Chain Alert System

Monitors NSE index and stock option chains via Upstox, computes a
multi-model ensemble theoretical price, and sends Telegram alerts when
an option appears underpriced by at least 10%.

## Models

| Model | Role |
|---|---|
| Black-Scholes | Baseline using market IV |
| Heston | Stochastic volatility |
| Merton | Jump diffusion |
| Bates | Heston + jumps |
| MMAR surrogate | Hurst-scaled volatility |
| DOTS | Put-call parity spot correction |
| Ensemble | Weighted combination |

## Setup

1. Create a Telegram bot and get `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
2. Get an Upstox **Analytics Token** (read-only, 1-year validity) from
   the Upstox developer portal.
3. Add the three secrets to your GitHub repo.
4. Push the code. Actions runs every 5 minutes, 08:30–15:25 IST.
5. `monitor.py` enforces 09:05 start and 15:15 EOD cutoff.

## Calibration

Run `calibrate.py` weekly to refresh Heston / Merton / Bates parameters:

```bash
python calibrate.py --underlying "NSE_INDEX|Nifty 50" --expiry current_week
