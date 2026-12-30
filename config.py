"""
Central configuration. All values are read from environment variables
with sensible defaults. Do not hard-code secrets here.
"""

import os
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

# Secrets / required
UPSTOX_ACCESS_TOKEN = os.environ["UPSTOX_ACCESS_TOKEN"]
TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

# Strategy parameters
RISK_FREE_RATE = float(os.getenv("RISK_FREE_RATE", "0.065"))
MIN_PRICE_DIFF_PCT = float(os.getenv("MIN_PRICE_DIFF_PCT", "0.10"))
SHADOW_SL_PCT = float(os.getenv("SHADOW_SL_PCT", "0.10"))

USE_ALL_UNDERLYINGS = (
    os.getenv("USE_ALL_NSE_OPTION_UNDERLYINGS", "false").lower() == "true"
)

# Liquidity filters (skip stale/illiquid contracts)
MIN_BID_ASK_SPREAD_PCT = float(os.getenv("MIN_BID_ASK_SPREAD_PCT", "0.10"))
MIN_VOLUME = float(os.getenv("MIN_VOLUME", "100"))
MIN_OI = float(os.getenv("MIN_OI", "1000"))

# Concurrency
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "8"))

# Ensemble weights. bs = smile-fitted Black-Scholes, heston/merton/bates =
# calibrated to the live chain, mmar = realized-vol + Hurst forecast.
DEFAULT_WEIGHTS = {
    "bs": float(os.getenv("WEIGHT_BS", "0.15")),
    "heston": float(os.getenv("WEIGHT_HESTON", "0.25")),
    "merton": float(os.getenv("WEIGHT_MERTON", "0.20")),
    "bates": float(os.getenv("WEIGHT_BATES", "0.25")),
    "mmar": float(os.getenv("WEIGHT_MMAR", "0.15")),
}

# Live calibration to each option chain
CAL_MAX_STRIKES = int(os.getenv("CAL_MAX_STRIKES", "30"))      # nearest strikes used
CAL_MIN_QUOTES = int(os.getenv("CAL_MIN_QUOTES", "6"))         # else skip chain
CAL_MAX_SPREAD_PCT = float(os.getenv("CAL_MAX_SPREAD_PCT", "0.30"))
CAL_MIN_MID = float(os.getenv("CAL_MIN_MID", "0.5"))
# A model is used only if it fits the chain within this many half-spreads (RMS)
CAL_MAX_RMSE = float(os.getenv("CAL_MAX_RMSE", "3.0"))
CAL_REFIT_MIN = int(os.getenv("CAL_REFIT_MIN", "0"))  # 0 = refit every scan

# Gap signal: buy when ensemble fair value is above the ASK by MIN_PRICE_DIFF_PCT
# and at least MIN_MODELS_AGREE valid models also price it above the ask.
MIN_MODELS_AGREE = int(os.getenv("MIN_MODELS_AGREE", "3"))
# A model counts as agreeing only if it is this far above the ask
AGREE_MARGIN_PCT = float(os.getenv("AGREE_MARGIN_PCT", "0.05"))
# Gap required from the chain-fitted models alone (BS smile, Heston, Merton,
# Bates). MMAR may confirm a gap but cannot create one.
CHAIN_GAP_MIN_PCT = float(os.getenv("CHAIN_GAP_MIN_PCT",
                                    os.getenv("MIN_PRICE_DIFF_PCT", "0.10")))
# Cap MMAR's realized-vol forecast at this multiple of ATM implied vol
MMAR_MAX_IV_RATIO = float(os.getenv("MMAR_MAX_IV_RATIO", "1.5"))
MIN_VALID_MODELS = int(os.getenv("MIN_VALID_MODELS", "3"))
MIN_MINUTES_TO_EXPIRY = int(os.getenv("MIN_MINUTES_TO_EXPIRY", "30"))
# At least one alert a day: if nothing crossed the trigger by this time (IST),
# send the best-gap option of that moment, labelled "Daily pick".
DAILY_PICK_ENABLED = os.getenv("DAILY_PICK_ENABLED", "true").lower() == "true"
DAILY_PICK_TIME = os.getenv("DAILY_PICK_TIME", "13:30")
STRIKES_EACH_SIDE = int(os.getenv("STRIKES_EACH_SIDE", "1"))   # ATM +/- n

# Market hours (IST)
MARKET_OPEN = (9, 5)
MARKET_CLOSE = (15, 15)

# File paths
STATE_DIR = "state"
ALERTS_STATE = f"{STATE_DIR}/alerts.json"
CALIBRATION_STATE = f"{STATE_DIR}/calibration.json"   # latest fits per underlying
ENSEMBLE_WEIGHTS = f"{STATE_DIR}/ensemble_weights.json"
UNDERLYINGS_CACHE = f"{STATE_DIR}/underlyings.json"

# Vortex + DEMA signal scanner (10-min candles)
VORTEX_ENABLED = os.getenv("VORTEX_ENABLED", "true").lower() == "true"
VORTEX_LEN = int(os.getenv("VORTEX_LEN", "5"))
DEMA_FAST = int(os.getenv("DEMA_FAST", "10"))
DEMA_SLOW = int(os.getenv("DEMA_SLOW", "35"))
VORTEX_TF_MIN = int(os.getenv("VORTEX_TF_MIN", "10"))
VORTEX_HISTORY_DAYS = int(os.getenv("VORTEX_HISTORY_DAYS", "12"))
# Vortex cross must happen within +/- band of the 1.0 level. 0 disables.
VORTEX_ZERO_BAND = float(os.getenv("VORTEX_ZERO_BAND", "0.10"))

# Merge: option alerts only fire when the underlying's Vortex+DEMA signal agrees
# (CE needs a BUY signal, PE needs a SELL signal).
OPTION_REQUIRE_VORTEX = os.getenv("OPTION_REQUIRE_VORTEX", "true").lower() == "true"
# How long a Vortex+DEMA signal keeps allowing option alerts (minutes)
VORTEX_SIGNAL_VALID_MIN = int(os.getenv("VORTEX_SIGNAL_VALID_MIN", "30"))
# Also send the standalone "VORTEX+DEMA BUY/SELL" Telegram message
VORTEX_STANDALONE_ALERTS = os.getenv("VORTEX_STANDALONE_ALERTS", "false").lower() == "true"

# Full option-chain scan interval. Upstox allows ~2000 standard API calls per
# 30 min; 224 chains + candles every minute exceeds that and returns HTTP 429.
# Open-trade target/SL tracking still runs every SCAN_INTERVAL_SEC.
OPTION_SCAN_INTERVAL_SEC = int(os.getenv("OPTION_SCAN_INTERVAL_SEC", "600"))
