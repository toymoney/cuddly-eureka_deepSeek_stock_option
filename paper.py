"""
Paper trades for every alert (normal and Daily pick). Sends no orders.

Each alert is "bought" once, 1 lot, at the real ask right after the alert, and
"sold" at the real bid. The same trade is followed with two targets:
  main - PAPER_TARGET_PCT above the buy price (default 25%)
  fair - the alert's own target (the models' fair value)
Both use a PAPER_SL_PCT stop-loss (default 10%). Runs in its own thread with
its own connection, so it cannot slow down or stop the alerts. Results go to
state/paper.json and one evening Telegram message.
"""

from __future__ import annotations

import json
import os
import queue
import threading
from datetime import datetime, time as dtime
from pathlib import Path

import requests

from config import IST, STATE_DIR, UPSTOX_ACCESS_TOKEN
from telegram_client import send_telegram

BASE = "https://api.upstox.com/v2"
ENABLED = os.getenv("PAPER_ENABLED", "true").lower() == "true"
TARGET_PCT = float(os.getenv("PAPER_TARGET_PCT", "0.25"))
SL_PCT = float(os.getenv("PAPER_SL_PCT", "0.10"))
POLL_SEC = float(os.getenv("PAPER_POLL_SEC", "10"))
SQUARE_OFF = dtime(15, 12)
EXPIRY_LAST_ENTRY = dtime(14, 0)     # expiry day: no new trade from here on
EXPIRY_SQUARE_OFF = dtime(14, 44)    # expiry day: out by 2:45
JUDGE_AFTER = 30
LEGS = ("main", "fair")


def charges(buy: float, sell: float, qty: int, brokerage: float = 0.0) -> float:
    """Approximate rupees for one buy and one sell of an NSE option."""
    b, s = buy * qty, sell * qty
    exchange, sebi, brok = 0.0003553 * (b + s), 0.000001 * (b + s), 2 * brokerage
    return (brok + exchange + sebi) * 1.18 + 0.0015 * s + 0.00003 * b


def net(trade: dict, leg: str, brokerage: float = 0.0) -> float:
    x = trade["legs"][leg]["exit"]
    return ((x - trade["fill"]) * trade["lot"]
            - charges(trade["fill"], x, trade["lot"], brokerage))


def must_exit(now: datetime, expiry: str) -> bool:
    return now.time() >= (EXPIRY_SQUARE_OFF if now.date().isoformat() == expiry
                          else SQUARE_OFF)


class Paper:
    def __init__(self, path: str = f"{STATE_DIR}/paper.json", clock=None,
                 quotes=None, lot_size=None, send=send_telegram):
        self.path = Path(path)
        self.clock = clock or (lambda: datetime.now(IST))
        self.quotes = quotes or self._quotes
        self.lot_size = lot_size or self._lot_size
        self.send = send
        self.inbox: queue.Queue = queue.Queue()
        self.stopping = threading.Event()
        self.thread: threading.Thread | None = None
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {UPSTOX_ACCESS_TOKEN}",
            "Accept": "application/json"})
        self.data = {"trades": [], "last_summary": None}
        if self.path.exists():
            self.data.update(json.loads(self.path.read_text()))

    # ---------- called by monitor.py ----------
    def enter(self, trade: dict, kind: str) -> None:
        """Hand an alert over; returns at once and never raises."""
        try:
            if ENABLED:
                self.inbox.put((dict(trade), kind))
        except Exception as exc:
            print(f"Paper: {type(exc).__name__}")

    def start(self) -> None:
        if ENABLED:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def stop(self) -> None:
        self.stopping.set()
        if self.thread:
            self.thread.join(timeout=60)
            self.thread = None

    def finish(self) -> None:
        """End of day: close what is open and send one summary."""
        if not ENABLED:
            return
        try:
            self.stop()
            self.step()
            today = self.clock().date().isoformat()
            if self.data["last_summary"] != today:
                self.send(self.summary(today))
                self.data["last_summary"] = today
                self.save()
        except Exception as exc:
            print(f"Paper summary failed: {type(exc).__name__}")

    # ---------- own thread ----------
    def _run(self) -> None:
        while not self.stopping.is_set():
            first = None
            try:
                first = self.inbox.get(timeout=POLL_SEC)
            except queue.Empty:
                pass
            try:
                if first:
                    self._buy(*first)
                self.step()
            except Exception as exc:
                print(f"Paper check failed: {type(exc).__name__}")

    def step(self) -> None:
        while True:
            try:
                self._buy(*self.inbox.get_nowait())
            except queue.Empty:
                break
        self._manage()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)

    def open_trades(self) -> list[dict]:
        return [t for t in self.data["trades"] if t["status"] == "OPEN"]

    def _buy(self, alert: dict, kind: str) -> None:
        now = self.clock()
        row = {"day": now.date().isoformat(), "at": now.strftime("%H:%M:%S"),
               "kind": kind, "name": alert["display"],
               "key": alert["instrument_key"], "expiry": alert["expiry"],
               "gap_pct": alert.get("difference_pct"),
               "alert_price": alert["entry"], "status": "NOT_TAKEN"}
        self.data["trades"].append(row)
        try:
            expiring = row["day"] == row["expiry"]
            if must_exit(now, row["expiry"]) or (
                    expiring and now.time() >= EXPIRY_LAST_ENTRY):
                row["reason"] = "too late in the day"
                return
            bid, ask = self.quotes([row["key"]]).get(row["key"], (0, 0))
            if bid <= 0 or ask <= 0:
                row["reason"] = "no live price"
                return
            lot = self.lot_size(alert["underlying_key"], row["expiry"], row["key"])
            if not lot:
                row["reason"] = "lot size not found"
                return
            row.update(status="OPEN", fill=ask, lot=lot,
                       sl=round(ask * (1 - SL_PCT), 2),
                       legs={"main": {"target": round(ask * (1 + TARGET_PCT), 2)},
                             "fair": {"target": alert["target"]}})
            if alert["target"] <= ask:       # already past the old target
                row["legs"]["fair"].update(exit=None, how="NO_ROOM")
        except Exception as exc:
            row["reason"] = f"fault ({type(exc).__name__})"
        finally:
            self.save()

    def _manage(self) -> None:
        rows = self.open_trades()
        if not rows:
            return
        now = self.clock()
        today = now.date().isoformat()
        for t in [t for t in rows if t["day"] != today]:
            t["status"] = "UNVERIFIED"       # bot was not running at the close
            self.save()
        rows = [t for t in rows if t["day"] == today]
        if not rows:
            return
        live = self.quotes(sorted({t["key"] for t in rows}))
        for t in rows:
            bid = live.get(t["key"], (0, 0))[0]
            if bid <= 0:
                continue
            for leg in LEGS:
                x = t["legs"][leg]
                if "how" in x:
                    continue
                if bid >= x["target"]:
                    x.update(exit=x["target"], how="TARGET")
                elif bid <= t["sl"]:
                    x.update(exit=bid, how="SL")
                elif must_exit(now, t["expiry"]):
                    x.update(exit=bid, how="TIME")
                if "how" in x:
                    x["time"] = now.strftime("%H:%M:%S")
            if all("how" in t["legs"][leg] for leg in LEGS):
                t["status"] = "DONE"
        self.save()

    # ---------- Upstox ----------
    def _quotes(self, keys: list[str]) -> dict[str, tuple[float, float]]:
        r = self.session.get(f"{BASE}/market-quote/quotes",
                             params={"instrument_key": ",".join(keys)}, timeout=10)
        r.raise_for_status()
        out = {}
        for v in (r.json().get("data") or {}).values():
            depth = v.get("depth") or {}
            best = [float(((depth.get(s) or [{}])[0]).get("price") or 0)
                    for s in ("buy", "sell")]
            out[v.get("instrument_token")] = tuple(best)
        return out

    def _lot_size(self, underlying_key: str, expiry: str, key: str) -> int:
        r = self.session.get(f"{BASE}/option/contract",
                             params={"instrument_key": underlying_key,
                                     "expiry_date": expiry}, timeout=20)
        r.raise_for_status()
        for c in r.json().get("data") or []:
            if c.get("instrument_key") == key:
                return int(c.get("lot_size") or 0)
        return 0

    # ---------- evening message ----------
    @staticmethod
    def _line(label: str, trades: list[dict], leg: str = "main") -> str:
        ts = [t for t in trades if t["legs"][leg]["exit"] is not None]
        if not ts:
            return f"{label}: none yet"
        how = [t["legs"][leg]["how"] for t in ts]
        rs = [net(t, leg) for t in ts]
        pct = [r / (t["fill"] * t["lot"]) * 100 for r, t in zip(rs, ts)]
        return (f"{label}: {len(ts)} trades | target {how.count('TARGET')}, "
                f"SL {how.count('SL')}, time {how.count('TIME')} | "
                f"avg {sum(pct) / len(pct):+.1f}% | Rs {sum(rs):+.0f}")

    def summary(self, today: str) -> str:
        rows = self.data["trades"]
        mine = [t for t in rows if t["day"] == today]
        done = [t for t in rows if t["status"] == "DONE"]
        lines = [f"PAPER TRADES | option model alerts | {today}",
                 f"Target {TARGET_PCT * 100:g}%, SL {SL_PCT * 100:g}%, 1 lot each, "
                 "real buy and sell prices, after charges. No real orders.", ""]
        for t in mine[:25]:
            tag = "📌 " if t["kind"] == "daily" else ""
            if t["status"] == "DONE":
                x, rs = t["legs"]["main"], net(t, "main")
                lines.append(
                    f"- {tag}{t['name']} | {t['fill']:.2f} -> {x['exit']:.2f} | "
                    f"{x['how']} | Rs {rs:+.0f} "
                    f"({rs / (t['fill'] * t['lot']) * 100:+.1f}%)")
            elif t["status"] == "NOT_TAKEN":
                lines.append(f"- {tag}{t['name']} | not taken: {t.get('reason')}")
            else:
                lines.append(f"- {tag}{t['name']} | {t['fill']:.2f} | "
                             "closing price not found, left out")
        if len(mine) > 25:
            lines.append(f"... and {len(mine) - 25} more")
        if not mine:
            lines.append("No alerts today.")
        normal = [t for t in done if t["kind"] == "normal"]
        daily = [t for t in done if t["kind"] == "daily"]
        lines += ["", "SINCE START", self._line("Normal alerts", normal),
                  self._line("📌 Daily picks", daily)]
        if done:
            fee = {k: sum(net(t, "main", 20) for t in v)
                   for k, v in (("normal", normal), ("daily", daily))}
            lines += ["", "Same trades with the alert's own target:",
                      self._line("Normal alerts", normal, "fair"),
                      self._line("📌 Daily picks", daily, "fair"), "",
                      f"If brokerage is Rs 20 per order: normal Rs {fee['normal']:+.0f}, "
                      f"daily Rs {fee['daily']:+.0f}"]
        lines.append(f"Normal alerts so far: {len(normal)} of {JUDGE_AFTER} "
                     "needed to judge.")
        return "\n".join(lines)
