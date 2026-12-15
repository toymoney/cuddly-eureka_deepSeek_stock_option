"""
State persistence for shadow trades and calibration data.
All files live under state/ and are committed by the GitHub Action.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import (
    ALERTS_STATE,
    CALIBRATION_BATES,
    CALIBRATION_HESTON,
    CALIBRATION_MERTON,
    CALIBRATION_HURST,
    ENSEMBLE_WEIGHTS,
    DEFAULT_HESTON,
    DEFAULT_MERTON,
    DEFAULT_BATES,
    DEFAULT_WEIGHTS,
    DEFAULT_HURST,
)


# ------------------------------------------------------------
# Alerts / shadow trades
# ------------------------------------------------------------
def load_alerts_state() -> dict:
    path = Path(ALERTS_STATE)
    if path.exists():
        return json.loads(path.read_text())
    return {
        "alerts": {},
        "last_eod_summary_date": None,
    }


def save_alerts_state(state: dict) -> None:
    path = Path(ALERTS_STATE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, default=str))


# ------------------------------------------------------------
# Calibration loaders with fallbacks
# ------------------------------------------------------------
def _load_json(path: str, default: dict) -> dict:
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return default
    return default


def load_heston_params() -> dict:
    return _load_json(CALIBRATION_HESTON, DEFAULT_HESTON)


def load_merton_params() -> dict:
    return _load_json(CALIBRATION_MERTON, DEFAULT_MERTON)


def load_bates_params() -> dict:
    return _load_json(CALIBRATION_BATES, DEFAULT_BATES)


def load_hurst_cache() -> dict[str, float]:
    """Returns {underlying_key: hurst}."""
    return _load_json(CALIBRATION_HURST, {})


def load_ensemble_weights() -> dict[str, float]:
    return _load_json(ENSEMBLE_WEIGHTS, DEFAULT_WEIGHTS)


def get_hurst(underlying_key: str) -> float:
    cache = load_hurst_cache()
    return float(cache.get(underlying_key, DEFAULT_HURST))
