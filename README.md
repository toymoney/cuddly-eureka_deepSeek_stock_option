# NSE Option‑Chain Mispricing Alert System

> **Informational only — NOT investment advice.**
> This tool computes Black‑Scholes theoretical values and compares them with live
> NSE option‑chain prices, cross‑verifies signals against the Nifty 50 and Nifty
> Bank indices, tracks every alert to resolution, and delivers everything to
> Telegram. Option trading involves substantial risk. The authors accept no
> liability for financial losses arising from the use of this software.

---

## What it does

1. Fetches the option chain (nearest + next expiry) for configured stocks and for
   the Nifty 50 / Nifty Bank indices from the **Upstox v2 API**.
2. Computes a **Black‑Scholes fair value** for every strike using that strike’s
   own implied volatility, the configured risk‑free rate, and dividend yield.
3. Flags any strike where `|theoretical − LTP| / LTP ≥ min_gap_pct` (default 5%),
   after filtering out illiquid quotes.
4. Cross‑checks each signal against the **index trend** (spot direction + PCR +
   OI build‑up). Sends the alert only if the index **confirms** or is **neutral**;
   suppresses and logs conflicts.
5. Sends a fixed‑format **DEEPSEEK ALERT** message to Telegram.
6. Persists every alert in `state.json` and, on later runs, checks whether the
   target was reached (HIT / MISS / OPEN) and sends a follow‑up.
7. Suggests a **paper‑only reverse trade** when delta and time‑to‑expiry make the
   target statistically unlikely.
8. Fails loudly — if the Upstox call fails or the token has expired, a Telegram
   error message is sent.

---

## Project structure

```
nse-options-alert/
├── .github/
│   └── workflows/
│       └── option-alert.yml    # cron schedule + manual trigger
├── main.py                     # all logic
├── config.yaml                 # thresholds & instrument keys
├── requirements.txt            # pinned dependencies
├── README.md                   # this file
└── state.json                  # auto‑generated, cached between runs
```

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Upstox account + **Analytics Token** | Read‑only, valid 1 year — ideal for CI |
| Telegram bot + chat ID | Created via @BotFather |
| GitHub repository with Actions enabled | Free tier is sufficient |

---

## Setup

### 1. Upstox Analytics Token

1. Go to <https://account.upstox.com/developer/apps>.
2. Open the **Analytics** tab → **Generate Token**.
3. Copy the token. It is read‑only and valid for one year.
4. Save it — you’ll paste it into a GitHub secret in step 3.

> The Analytics token is used **instead of** the OAuth access token precisely
> because it does not expire daily, which makes unattended GitHub Actions runs
> reliable.

### 2. Telegram bot

1. In Telegram, message **@BotFather** → `/newbot` → choose a name and a username
   ending in `bot`.
2. BotFather returns a **bot token** such as `123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ`.
3. Start a chat with your new bot and send it any message (e.g. `hi`).
4. Retrieve your **chat ID**:

   ```bash
   curl "https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates"
   ```

   Look for `"chat":{"id":123456789,...}` — that integer is your chat ID.

### 3. GitHub repository secrets

In your repo: **Settings → Secrets and variables → Actions → New repository secret**.

| Secret name            | Value                         |
|------------------------|-------------------------------|
| `UPSTOX_ACCESS_TOKEN`  | The Analytics token from step 1 |
| `TELEGRAM_BOT_TOKEN`   | The bot token from step 2     |
| `TELEGRAM_CHAT_ID`     | Your numeric chat ID          |

Never commit these to the repo — they are read purely from environment variables.

### 4. Deploy

1. Copy `main.py`, `config.yaml`, `requirements.txt`, `README.md` and
   `.github/workflows/option-alert.yml` into the repository.
2. Commit and push.
3. GitHub Actions runs automatically every 15 minutes during NSE market hours
   (**03:45–10:00 UTC**, Mon–Fri). You can also trigger a run manually:
   **Actions → NSE Option Alert → Run workflow**.

### 5. Local testing (optional)

```bash
export UPSTOX_ACCESS_TOKEN="your_token"
export TELEGRAM_BOT_TOKEN="your_bot_token"
export TELEGRAM_CHAT_ID="your_chat_id"

pip install -r requirements.txt
python main.py
```

---

## Configuration (`config.yaml`)

| Key | Default | Meaning |
|-----|---------|---------|
| `risk_free_rate` | `0.065` | Annualised risk‑free rate used in Black‑Scholes |
| `dividend_yield` | `0.012` | Continuous dividend yield (set `0` for indices) |
| `min_gap_pct` | `5.0` | Minimum `|gap|` % to fire an alert |
| `max_bid_ask_spread_pct` | `5.0` | Spread above this (% of mid) ⇒ illiquid, skipped |
| `index_spot_move_threshold_pct` | `0.2` | Spot move above this counts as directional |
| `index_pcr_bullish` | `1.2` | PCR above this + OI build‑up ⇒ bullish |
| `index_pcr_bearish` | `0.8` | PCR below this + OI build‑up ⇒ bearish |
| `reverse_trade_min_delta` | `0.15` | Delta below this ⇒ target unlikely |
| `reverse_trade_max_days` | `3.0` | Days to expiry below this ⇒ time‑decay risk |
| `indices` | Nifty 50, Nifty Bank | Instruments used for cross‑verification |
| `stocks` | HDFCBANK, RELIANCE | Instruments whose chains are scanned |

Instrument keys for stocks can be looked up from the Upstox instrument master
(endpoint: `GET /v2/market/instruments`). Index keys are fixed:
`NSE_INDEX|Nifty 50`, `NSE_INDEX|Nifty Bank`.

---

## Alert format

Every Telegram message begins with **`DEEPSEEK ALERT`** and follows this fixed
template:

```
DEEPSEEK ALERT
Symbol: HDFCBANK | Strike: 1700 | Type: CE
LTP: 75.00 | Theoretical: 100.00 | Gap: 33.33%
IV: 22.50% | Delta: 0.4812 | Gamma: 0.002145
Theta: -4.1230 | Vega: 8.4567 | Rho: 3.2100
Days to expiry: 6.25 | Years: 0.0171
OI: 123456 | OI change: 4521
Spot: 1695.40
Signal: BULLISH | Index confirmation: CONFIRMED
```

Follow‑up messages use the same header (`DEEPSEEK ALERT – TARGET HIT` /
`DEEPSEEK ALERT – PAPER REVERSE TRADE SUGGESTION` /
`DEEPSEEK ALERT – SYSTEM ERRORS`) so the channel stays scannable.

---

## How the cross‑verification works

For each index, the system computes:

- **Spot direction** — move of spot vs. previous close greater than
  `index_spot_move_threshold_pct`.
- **Option‑chain bias** — put‑call ratio plus the sign of net OI change.

A signal is **CONFIRMED** when the index direction matches the stock signal
direction; it is **NEUTRAL** when the index is neutral; it is **CONFLICT** (and
suppressed) when it points the other way.

---

## State & outcome tracking

`state.json` is written after every run and cached via `actions/cache` so it
survives between workflow executions. Each alert stores:

- entry price (LTP at alert time)
- target (theoretical value)
- timestamp
- status — `OPEN` / `HIT` / `MISS`

On every subsequent run the system re‑quotes the instrument. When
`current LTP ≥ target`, the alert is flipped to `HIT` and a follow‑up Telegram
message is sent. Alerts that never hit remain `OPEN`.

If you want a permanent audit trail, the optional last step of the workflow
commits `state.json` back to the repo.

---

## Failure handling

- A `401` from Upstox raises `RuntimeError("UPSTOX_TOKEN_EXPIRED")`.
- Any other Upstox or Telegram failure is collected into an `errors` list and
  sent to Telegram as a **SYSTEM ERRORS** message.
- The GitHub Actions job fails loudly on Python exceptions so the run is red
  in the Actions UI.

---

## Pinned dependencies (`requirements.txt`)

```
requests==2.31.0
PyYAML==6.0.1
numpy==1.26.2
scipy==1.11.4
```

---

## Disclaimer

This software is provided **for informational purposes only** and does **not**
constitute investment advice or a recommendation to buy or sell any security.
Derivatives trading carries a high level of risk and may not be suitable for all
investors. You are solely responsible for your own investment decisions. The
authors disclaim any and all liability for any loss or damage arising from the
use of this software.
