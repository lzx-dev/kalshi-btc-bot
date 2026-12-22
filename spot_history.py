"""Download Coinbase's BTC-USD price for every second of the last few days.

The collector only samples the price every 5 seconds. Coinbase's public trade
history goes back much further and needs no key; this pages through it and
keeps the last trade price of each second in `data/spot_seconds.sqlite`.
maker_research.py uses it to measure how much a slow reaction costs.

    python spot_history.py --days 7

It can be stopped and restarted: it carries on where it left off. A later run
only fetches what is newer than the prices already stored.
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from collector import get_json

TRADES_URL = "https://api.exchange.coinbase.com/products/BTC-USD/trades"
PAUSE = 0.15    # seconds between requests, well inside Coinbase's public limit

log = logging.getLogger("spot_history")

SCHEMA = """
CREATE TABLE IF NOT EXISTS spot_seconds (
    ts        INTEGER PRIMARY KEY,   -- start of the second
    price     REAL NOT NULL,         -- last trade in that second
    last_time REAL NOT NULL          -- exact time of that trade
);
CREATE TABLE IF NOT EXISTS progress (name TEXT PRIMARY KEY, value INTEGER);
"""


def _epoch(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def page(after: int | None) -> list[dict]:
    """Up to 1000 trades older than trade id `after`, newest first."""
    return get_json(TRADES_URL, {"limit": 1000, **({"after": after} if after else {})}, retries=6, timeout=30)


def store(db: sqlite3.Connection, trades: list[dict], start: float) -> None:
    rows: dict[int, tuple[float, float]] = {}
    for t in trades:
        when = _epoch(t["time"])
        if when >= start and (int(when) not in rows or when > rows[int(when)][1]):
            rows[int(when)] = (float(t["price"]), when)
    db.executemany(
        "INSERT INTO spot_seconds VALUES (?, ?, ?) ON CONFLICT(ts) DO UPDATE SET price = excluded.price, "
        "last_time = excluded.last_time WHERE excluded.last_time > spot_seconds.last_time",
        [(ts, price, when) for ts, (price, when) in rows.items()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default="data/spot_seconds.sqlite")
    parser.add_argument("--days", type=float, default=7.0, help="how far back to go (default 7)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db)
    db.executescript(SCHEMA)
    saved = dict(db.execute("SELECT name, value FROM progress"))
    if "after" in saved and "stop" in saved:      # an earlier run was interrupted: finish it
        after, start = saved["after"], float(saved["stop"])
    else:
        after, start = None, time.time() - args.days * 86400
        oldest, newest = db.execute("SELECT min(ts), max(ts) FROM spot_seconds").fetchone()
        if oldest is not None and oldest <= start + 3600:
            start = float(newest)     # the older part is already stored
        db.execute("INSERT OR REPLACE INTO progress VALUES ('stop', ?)", (int(start),))
    pages = 0
    while True:
        trades = page(after)
        if not trades:
            break
        store(db, trades, start)
        after = trades[-1]["trade_id"]
        db.execute("INSERT OR REPLACE INTO progress VALUES ('after', ?)", (after,))
        pages += 1
        if pages % 25 == 0:
            db.commit()
            log.info("%d pages, back to %s", pages, trades[-1]["time"])
        if _epoch(trades[-1]["time"]) < start:
            break
        time.sleep(PAUSE)
    db.execute("DELETE FROM progress")
    db.commit()
    count, first, last = db.execute("SELECT count(*), min(ts), max(ts) FROM spot_seconds").fetchone()
    log.info("done: %d seconds with a price, %s to %s", count,
             datetime.fromtimestamp(first, timezone.utc).isoformat() if first else "-",
             datetime.fromtimestamp(last, timezone.utc).isoformat() if last else "-")
    db.close()


if __name__ == "__main__":
    main()
