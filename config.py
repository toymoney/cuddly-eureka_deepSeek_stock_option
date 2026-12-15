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
DOTS_THRESHOLD = float(os.getenv("DOTS_THRESHOLD", "0.005"))

USE_ALL_UNDERLYINGS = (
    os.getenv("USE_ALL_NSE_OPTION_UNDERLYINGS", "false").lower() == "true"
)

# Liquidity filters (skip stale/illiquid contracts)
MIN_BID_ASK_SPREAD_PCT = float(os.getenv("MIN_BID_ASK_SPREAD_PCT", "0.10"))
MIN_VOLUME = float(os.getenv("MIN_VOLUME", "100"))
MIN_OI = float(os.getenv("MIN_OI", "1000"))

# Concurrency
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "8"))

# Heston/Bates numerical integration params for live monitor
# (lower than calibration defaults for speed)
HESTON_U_MAX = float(os.getenv("HESTON_U_MAX", "60.0"))
HESTON_N_U = int(os.getenv("HESTON_N_U", "200"))

# Default ensemble weights (overridden by state file if it exists)
DEFAULT_WEIGHTS = {
    "bs": float(os.getenv("WEIGHT_BS", "0.15")),
    "heston": float(os.getenv("WEIGHT_HESTON", "0.25")),
    "merton": float(os.getenv("WEIGHT_MERTON", "0.20")),
    "bates": float(os.getenv("WEIGHT_BATES", "0.25")),
    "mmar": float(os.getenv("WEIGHT_MMAR", "0.15")),
}

# Market hours (IST)
MARKET_OPEN = (9, 5)
MARKET_CLOSE = (15, 15)

# File paths
STATE_DIR = "state"
ALERTS_STATE = f"{STATE_DIR}/alerts.json"
CALIBRATION_HESTON = f"{STATE_DIR}/heston_params.json"
CALIBRATION_MERTON = f"{STATE_DIR}/merton_params.json"
CALIBRATION_BATES = f"{STATE_DIR}/bates_params.json"
CALIBRATION_HURST = f"{STATE_DIR}/hurst_cache.json"
ENSEMBLE_WEIGHTS = f"{STATE_DIR}/ensemble_weights.json"
UNDERLYINGS_CACHE = f"{STATE_DIR}/underlyings.json"

# Default model parameters (used if calibration file is absent)
DEFAULT_HESTON = {
    "v0": 0.04,
    "kappa": 2.0,
    "theta": 0.04,
    "sigma": 0.3,
    "rho": -0.7,
}

DEFAULT_MERTON = {
    "lam": 0.1,
    "mu_j": -0.1,
    "sigma_j": 0.15,
}

DEFAULT_BATES = {**DEFAULT_HESTON, **DEFAULT_MERTON}

DEFAULT_HURST = 0.5
