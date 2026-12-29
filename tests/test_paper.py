import os
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

for k in ("UPSTOX_ACCESS_TOKEN", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
    os.environ.setdefault(k, "x")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import IST  # noqa: E402
from paper import Paper, charges  # noqa: E402


class PaperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now = datetime(2026, 12, 30, 11, 0, tzinfo=IST)
        self.q, self.sent, self.lot = (99.5, 100.0), [], 65
        self.p = self.make()

    def make(self):
        return Paper(self.tmp.name + "/paper.json", clock=lambda: self.now,
                     quotes=lambda keys: {k: self.q for k in keys},
                     lot_size=lambda *a: self.lot, send=self.sent.append)

    def alert(self, target=112.0, expiry="2027-01-05"):
        return {"display": "NIFTY 25000 CE", "instrument_key": "K", "expiry": expiry,
                "underlying_key": "U", "entry": 99.0, "target": target,
                "difference_pct": 12.0}

    def at(self, bid, **t):
        self.now = self.now.replace(**t)
        self.q = (bid, bid + .5)
        self.p.step()

    def test_both_targets_followed(self):
        self.p.enter(self.alert(), "normal"); self.p.step()
        t = self.p.data["trades"][0]
        self.assertEqual((t["fill"], t["sl"], t["legs"]["main"]["target"]), (100, 90, 125))
        self.at(113); self.assertEqual(t["legs"]["fair"]["how"], "TARGET"); self.assertEqual(t["status"], "OPEN")
        self.at(89); self.assertEqual((t["legs"]["main"]["how"], t["legs"]["main"]["exit"], t["status"]), ("SL", 89, "DONE"))
        self.assertEqual(t["legs"]["fair"]["exit"], 112)

    def test_target_25(self):
        self.p.enter(self.alert(), "daily"); self.p.step(); self.at(126)
        self.assertEqual(self.p.data["trades"][0]["legs"]["main"], {"target": 125.0, "exit": 125.0, "how": "TARGET", "time": "11:00:00"})

    def test_closed_at_end_of_day_and_one_summary(self):
        self.p.enter(self.alert(), "normal"); self.p.enter(self.alert(), "daily"); self.p.step()
        self.now = self.now.replace(hour=15, minute=15); self.q = (105., 106.)
        self.p.finish(); self.p.finish()
        self.assertEqual(len(self.sent), 1); x = self.sent[0]
        rs = 5 * 65 - charges(100, 105, 65)
        self.assertIn(f"100.00 -> 105.00 | TIME | Rs {rs:+.0f}", x)
        self.assertIn("Normal alerts: 1 trades | target 0, SL 0, time 1", x)
        self.assertIn("📌 Daily picks: 1 trades", x); self.assertIn("1 of 30", x)

    def test_expiry_day(self):
        self.now = self.now.replace(hour=13, minute=59)
        self.p.enter(self.alert(expiry="2026-12-30"), "normal"); self.p.step()
        self.at(101, hour=14, minute=43); self.assertEqual(len(self.p.open_trades()), 1)
        self.p.enter(self.alert(expiry="2026-12-30"), "normal")
        self.at(101, minute=44); self.assertEqual([t["status"] for t in self.p.data["trades"]], ["DONE", "NOT_TAKEN"])

    def test_second_window_continues_and_old_day_is_left_out(self):
        self.p.enter(self.alert(), "normal"); self.p.step()
        self.p = self.make(); self.assertEqual(len(self.p.open_trades()), 1)
        self.at(100, day=31); self.assertEqual(self.p.data["trades"][0]["status"], "UNVERIFIED")
        self.p.finish(); self.assertIn("No alerts today.", self.sent[0]); self.assertIn("Normal alerts: none yet", self.sent[0])

    def test_no_price_no_lot_and_passed_target(self):
        self.q = (0, 0); self.p.enter(self.alert(), "normal"); self.p.step()
        self.q = (99.5, 100); self.lot = 0; self.p.enter(self.alert(), "normal"); self.p.step()
        self.assertEqual([t["reason"] for t in self.p.data["trades"]], ["no live price", "lot size not found"])
        self.lot = 65; self.p.enter(self.alert(target=100), "normal"); self.p.step(); self.at(126)
        self.assertEqual(self.p.data["trades"][2]["status"], "DONE")
        self.now = self.now.replace(hour=15, minute=15); self.p.finish(); self.assertIn("own target:\nNormal alerts: none yet", self.sent[0])

    def test_thread_survives_errors_and_buys_quickly(self):
        def bad(keys): raise OSError
        good, self.p.quotes = self.p.quotes, bad
        self.p.start(); self.p.enter(self.alert(), "normal"); time.sleep(.3)
        self.assertEqual(self.p.data["trades"][0]["reason"], "fault (OSError)")
        self.p.quotes = good; self.p.enter(self.alert(), "normal"); time.sleep(.3)
        self.assertEqual(self.p.data["trades"][1]["status"], "OPEN")
        import paper; paper.POLL_SEC = .1; self.p.enter(self.alert(), "normal"); self.p.stop()
        self.assertIsNone(self.p.thread)


if __name__ == "__main__":
    unittest.main()
