"""
Continuous live-market runner.
Starts at 09:15 IST, loops every POLL_INTERVAL seconds until 15:30 IST,
then exits. Designed to run inside a single GitHub Actions job.
"""
import time
import sys
from datetime import datetime, time as dtime

try:
    import pytz
except ImportError:
    sys.exit("Run: pip install pytz")

# Import the existing scanner
from main import main as run_once, CFG

IST = pytz.timezone("Asia/Kolkata")
MARKET_OPEN  = dtime(9, 15)
MARKET_CLOSE = dtime(15, 30)
POLL_INTERVAL = CFG.get("live_poll_interval_seconds", 30)


def is_market_open(now: datetime) -> bool:
    if now.weekday() >= 5:           # Sat / Sun
        return False
    return MARKET_OPEN <= now.time() <= MARKET_CLOSE


def main():
    print(f"Live runner started at {datetime.now(IST).isoformat()}")
    print(f"Polling every {POLL_INTERVAL}s during {MARKET_OPEN}–{MARKET_CLOSE} IST")

    while True:
        now = datetime.now(IST)

        if not is_market_open(now):
            if now.time() > MARKET_CLOSE:
                print("Market closed — exiting live runner.")
                return
            print(f"Pre-market / closed ({now.strftime('%H:%M:%S IST')}) — waiting 60s")
            time.sleep(60)
            continue

        try:
            run_once()                     # ← your existing scanner
        except Exception as e:
            print(f"Scan error at {now.strftime('%H:%M:%S IST')}: {e}")

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
