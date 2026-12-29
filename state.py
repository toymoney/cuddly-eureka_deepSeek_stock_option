"""
State persistence for shadow trades and live calibration results.
All files live under state/ and are committed by the GitHub Action.
"""

from __future__ import annotations

import json
from pathlib import Path

from config import (
    ALERTS_STATE,
    CALIBRATION_STATE,
    DEFAULT_WEIGHTS,
    ENSEMBLE_WEIGHTS,
)

# Alerts created by the old (uncalibrated) pricing code. Their tracking never
# worked, so they are closed out once and kept only as history.
OLD_MODEL_STATUS = "UNTRACKED_OLD_MODEL"


def load_alerts_state() -> dict:
    path = Path(ALERTS_STATE)
    if path.exists():
        state = json.loads(path.read_text())
    else:
        state = {"alerts": {}, "last_eod_summary_date": None}
    state.setdefault("alerts", {})
    state.setdefault("gap_stats", {})
    if not state.get("model_version"):
        for trade in state["alerts"].values():
            if trade.get("status") == "OPEN":
                trade["status"] = OLD_MODEL_STATUS
        state["model_version"] = 2
    return state


def save_alerts_state(state: dict) -> None:
    path = Path(ALERTS_STATE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, default=str))


def _load_json(path: str, default):
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return default
    return default


def load_calibration_state() -> dict:
    """{underlying_key: {"time": iso, "fits": {model: {...}}, ...}}"""
    return _load_json(CALIBRATION_STATE, {})


def save_calibration_state(data: dict) -> None:
    path = Path(CALIBRATION_STATE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str))


def load_ensemble_weights() -> dict[str, float]:
    return _load_json(ENSEMBLE_WEIGHTS, DEFAULT_WEIGHTS)
