"""Download every trade of settled Kalshi BTC 15-minute markets, summarised per second.

Kalshi's public API keeps the full trade list of old markets (checked back five
weeks) and needs no API key. A market has tens of thousands of trades, so they
are not stored one by one: for each second this keeps how much traded and the
lowest and highest price, separately for takers who bought YES and takers who
bought NO. That is what maker_sim.py needs to decide whether a resting order
of ours would have been filled.

    python trades.py --days 7              # the last week, newest market first
    python trades.py --days 7 --follow     # the same, then keep up with new markets

Markets already downloaded are skipped, so it can be stopped and restarted.
It reads Kalshi's rate-limit headers and leaves part of the allowance unused,
so the collector on the same machine is not slowed down.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

from collector import KALSHI_BASE, USER_AGENT, _num

SETTLE_DELAY = 180        # seconds after the close before a market's trades are fetched
FOLLOW_EVERY = 300        # seconds between checks for newly settled markets
REFILL_PER_SECOND = 200.0  # Kalshi's public allowance refills at about this many tokens a second

log = logging.getLogger("trades")

SCHEMA = """
CREATE TABLE IF NOT EXISTS trade_markets (
    ticker          TEXT PRIMARY KEY,
    close_ts        INTEGER NOT NULL,
    official_volume REAL,      -- contracts, as Kalshi reports for the market
    trades          INTEGER,   -- trades downloaded
    contracts       REAL,      -- contracts in those trades
    fetched_ts      REAL
);
-- Prices are always the YES price in dollars. "yes_" columns are takers who bought YES
-- (they took a resting offer); "no_" columns are takers who bought NO (they hit a resting YES bid).
CREATE TABLE IF NOT EXISTS trade_seconds (
    ticker     TEXT NOT NULL,
    ts         INTEGER NOT NULL,
    yes_volume REAL NOT NULL, yes_low REAL, yes_high REAL,
    no_volume  REAL NOT NULL, no_low REAL, no_high REAL,
    PRIMARY KEY (ticker, ts)
) WITHOUT ROWID;
"""


def _epoch(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


class Fetcher:
    """GET with pacing: stays `reserve` tokens away from Kalshi's rate limit and waits out refusals."""

    def __init__(self, reserve: float) -> None:
        self.reserve = reserve

    def get(self, url: str, params: dict) -> dict:
        request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}",
                                         headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        delay = 2.0
        for attempt in range(8):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    body = json.load(response)
                    remaining = _num(response.headers.get("x-ratelimit-remaining"))
                    if remaining is not None and remaining < self.reserve:
                        time.sleep((self.reserve - remaining) / REFILL_PER_SECOND)
                    return body
            except urllib.error.HTTPError as err:
                if err.code != 429 and err.code < 500:
                    raise
                delay = max(delay, (_num(err.headers.get("x-ratelimit-reset")) or 0.0) + 1.0)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
                log.warning("%s, retrying", err)
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
        raise RuntimeError(f"gave up on {url}")


def summarise(trades: list[dict]) -> tuple[dict[int, list], float]:
    """Per-second totals of a list of Kalshi trades, and the contracts they add up to.

    Returns {second: [yes_volume, yes_low, yes_high, no_volume, no_low, no_high]}.
    """
    seconds: dict[int, list] = {}
    total = 0.0
    for t in trades:
        count, price = _num(t.get("count_fp")), _num(t.get("yes_price_dollars"))
        side = t.get("taker_outcome_side") or t.get("taker_side")
        if not count or price is None or not t.get("created_time"):
            continue
        total += count
        if t.get("is_block_trade") or side not in ("yes", "no"):
            continue   # privately negotiated: it never met the order book
        row = seconds.setdefault(int(_epoch(t["created_time"])), [0.0, None, None, 0.0, None, None])
        at = 0 if side == "yes" else 3
        row[at] += count
        row[at + 1] = price if row[at + 1] is None else min(row[at + 1], price)
        row[at + 2] = price if row[at + 2] is None else max(row[at + 2], price)
    return seconds, total


def settled_markets(fetch: Fetcher, series: str, start_ts: int, end_ts: int) -> list[tuple[str, int, float | None]]:
    """(ticker, close time, official volume) of settled markets that closed in [start_ts, end_ts], newest first."""
    out, cursor = [], ""
    while True:
        params = {"series_ticker": series, "status": "settled", "limit": 1000,
                  "min_close_ts": start_ts, "max_close_ts": end_ts}
        if cursor:
            params["cursor"] = cursor
        page = fetch.get(f"{KALSHI_BASE}/markets", params)
        for m in page.get("markets", []):
            if m.get("result") in ("yes", "no") and m.get("close_time"):
                out.append((m["ticker"], int(_epoch(m["close_time"])), _num(m.get("volume_fp"))))
        cursor = page.get("cursor") or ""
        if not cursor or not page.get("markets"):
            return sorted(out, key=lambda m: -m[1])


def fetch_market(fetch: Fetcher, db: sqlite3.Connection, ticker: str, close_ts: int, volume: float | None) -> None:
    trades, cursor = [], ""
    while True:
        params = {"ticker": ticker, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        page = fetch.get(f"{KALSHI_BASE}/markets/trades", params)
        trades.extend(page.get("trades", []))
        cursor = page.get("cursor") or ""
        if not cursor or not page.get("trades"):
            break
    unique = list({t.get("trade_id") or id(t): t for t in trades}.values())
    seconds, contracts = summarise(unique)
    with db:   # one transaction: a market is either complete or absent
        db.execute("DELETE FROM trade_seconds WHERE ticker = ?", (ticker,))
        db.executemany("INSERT INTO trade_seconds VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       [(ticker, ts, *row) for ts, row in seconds.items()])
        db.execute("INSERT OR REPLACE INTO trade_markets VALUES (?, ?, ?, ?, ?, ?)",
                   (ticker, close_ts, volume, len(unique), contracts, time.time()))
    share = f"{100 * contracts / volume:.1f}% of official volume" if volume else "official volume unknown"
    log.info("%s: %d trades, %.0f contracts (%s)", ticker, len(unique), contracts, share)


def run_once(fetch: Fetcher, db: sqlite3.Connection, series: str, days: float, limit: int | None) -> int:
    now = int(time.time())
    have = {t for (t,) in db.execute("SELECT ticker FROM trade_markets")}
    todo = [m for m in settled_markets(fetch, series, now - int(days * 86400), now - SETTLE_DELAY) if m[0] not in have]
    if todo:
        log.info("%d markets to download", len(todo))
    for ticker, close_ts, volume in todo[:limit]:
        fetch_market(fetch, db, ticker, close_ts, volume)
    return len(todo[:limit])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default="data/trades.sqlite")
    parser.add_argument("--series", default="KXBTC15M")
    parser.add_argument("--days", type=float, default=7.0, help="how far back to go (default 7)")
    parser.add_argument("--limit", type=int, help="stop after this many markets")
    parser.add_argument("--follow", action="store_true", help="keep running and fetch each market after it settles")
    parser.add_argument("--reserve", type=float, default=300.0,
                        help="rate-limit tokens to leave unused, out of 600 (default 300)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db)
    db.executescript(SCHEMA)
    fetch = Fetcher(args.reserve)
    while True:
        try:
            run_once(fetch, db, args.series, args.days, args.limit)
        except Exception as err:  # noqa: BLE001 - in follow mode a failed round is retried at the next one
            if not args.follow:
                raise
            log.error("round failed: %s", err)
        if not args.follow:
            break
        time.sleep(FOLLOW_EVERY)
    db.close()


if __name__ == "__main__":
    main()
