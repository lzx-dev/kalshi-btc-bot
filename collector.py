"""Read-only data collector for Kalshi BTC markets.

Logs, to a local SQLite file:
  * market metadata and results for one Kalshi series (default: KXBTC15M)
  * top-of-book quotes and order book depth for every open market
  * the Coinbase BTC-USD spot price, as a reference feed

It uses public endpoints only. No API key is needed and no orders are placed.
Standard library only, Python 3.10+.

    python collector.py                      # run until Ctrl+C
    python collector.py --interval 10 --series KXBTC15M --duration 3600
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
from datetime import datetime, timezone
from pathlib import Path

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
COINBASE_TICKER = "https://api.exchange.coinbase.com/products/BTC-USD/ticker"
USER_AGENT = "kalshi-btc-collector/0.1"

log = logging.getLogger("collector")

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    ticker           TEXT PRIMARY KEY,
    event_ticker     TEXT,
    title            TEXT,
    open_time        TEXT,
    close_time       TEXT,
    floor_strike     REAL,
    strike_type      TEXT,
    rules_primary    TEXT,
    status           TEXT,
    result           TEXT,
    expiration_value REAL,
    updated_ts       REAL
);
CREATE TABLE IF NOT EXISTS quotes (
    ts            REAL NOT NULL,
    ticker        TEXT NOT NULL,
    yes_bid       REAL,
    yes_ask       REAL,
    yes_bid_size  REAL,
    yes_ask_size  REAL,
    last_price    REAL,
    volume        REAL,
    open_interest REAL
);
CREATE INDEX IF NOT EXISTS quotes_ticker_ts ON quotes (ticker, ts);
CREATE TABLE IF NOT EXISTS orderbooks (
    ts       REAL NOT NULL,
    ticker   TEXT NOT NULL,
    yes_bids TEXT,  -- JSON [[price, size], ...], ascending price
    no_bids  TEXT   -- JSON [[price, size], ...]; a NO bid at p is a YES ask at 1-p
);
CREATE INDEX IF NOT EXISTS orderbooks_ticker_ts ON orderbooks (ticker, ts);
CREATE TABLE IF NOT EXISTS spot (
    ts          REAL NOT NULL,
    source      TEXT NOT NULL,
    bid         REAL,
    ask         REAL,
    price       REAL,
    exchange_ts TEXT
);
CREATE INDEX IF NOT EXISTS spot_ts ON spot (ts);
"""


def _num(value) -> float | None:
    """Kalshi sends prices and sizes as strings; empty means unknown."""
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def get_json(url: str, params: dict | None = None, retries: int = 4, timeout: float = 10.0):
    """GET a JSON document, backing off on rate limits and transient errors."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    delay = 1.0
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            retryable = err.code == 429 or err.code >= 500
            if not retryable or attempt == retries:
                raise
            log.warning("HTTP %s from %s, retrying in %.0fs", err.code, url.split("?")[0], delay)
        except (urllib.error.URLError, TimeoutError) as err:
            if attempt == retries:
                raise
            log.warning("%s from %s, retrying in %.0fs", err, url.split("?")[0], delay)
        time.sleep(delay)
        delay *= 2


def fetch_markets(series: str, status: str, limit: int = 100, max_pages: int = 5) -> list[dict]:
    markets, cursor = [], ""
    for _ in range(max_pages):
        params = {"series_ticker": series, "status": status, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        page = get_json(f"{KALSHI_BASE}/markets", params)
        markets.extend(page.get("markets", []))
        cursor = page.get("cursor") or ""
        if not cursor:
            break
    return markets


def upsert_market(db: sqlite3.Connection, m: dict, now: float) -> None:
    db.execute(
        """
        INSERT INTO markets (ticker, event_ticker, title, open_time, close_time, floor_strike,
                             strike_type, rules_primary, status, result, expiration_value, updated_ts)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (ticker) DO UPDATE SET
            status = excluded.status,
            result = excluded.result,
            floor_strike = excluded.floor_strike,
            expiration_value = excluded.expiration_value,
            updated_ts = excluded.updated_ts
        """,
        (
            m["ticker"], m.get("event_ticker"), m.get("title"), m.get("open_time"), m.get("close_time"),
            _num(m.get("floor_strike")), m.get("strike_type"), m.get("rules_primary"), m.get("status"),
            m.get("result") or None, _num(m.get("expiration_value")), now,
        ),
    )


def record_quote(db: sqlite3.Connection, m: dict, now: float) -> None:
    db.execute(
        "INSERT INTO quotes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            now, m["ticker"], _num(m.get("yes_bid_dollars")), _num(m.get("yes_ask_dollars")),
            _num(m.get("yes_bid_size_fp")), _num(m.get("yes_ask_size_fp")), _num(m.get("last_price_dollars")),
            _num(m.get("volume_fp")), _num(m.get("open_interest_fp")),
        ),
    )


def record_orderbook(db: sqlite3.Connection, ticker: str, depth: int, now: float, retries: int = 4) -> None:
    book = get_json(f"{KALSHI_BASE}/markets/{ticker}/orderbook", {"depth": depth}, retries=retries, timeout=5.0)
    book = book.get("orderbook_fp") or {}
    db.execute(
        "INSERT INTO orderbooks VALUES (?, ?, ?, ?)",
        (now, ticker, json.dumps(book.get("yes_dollars") or []), json.dumps(book.get("no_dollars") or [])),
    )


def record_spot(db: sqlite3.Connection, now: float) -> None:
    t = get_json(COINBASE_TICKER)
    db.execute(
        "INSERT INTO spot VALUES (?, ?, ?, ?, ?, ?)",
        (now, "coinbase", _num(t.get("bid")), _num(t.get("ask")), _num(t.get("price")), t.get("time")),
    )


def collect_books(db: sqlite3.Connection, tickers: list[str], depth: int) -> None:
    """An extra order book snapshot between full cycles, stamped with the time of the request."""
    for ticker in tickers:
        try:
            record_orderbook(db, ticker, depth, time.time(), retries=0)
        except Exception as err:  # noqa: BLE001 - the next snapshot is a second away
            log.warning("order book for %s failed: %s", ticker, err)
    db.commit()


def collect_once(db: sqlite3.Connection, series: str, depth: int, refresh_settled: bool) -> list[str]:
    """One polling cycle; returns the open tickers. Each feed fails independently so one outage doesn't stop the rest."""
    now = time.time()
    try:
        record_spot(db, now)
    except Exception as err:  # noqa: BLE001 - keep collecting whatever still works
        log.error("spot price failed: %s", err)

    open_markets: list[dict] = []
    try:
        open_markets = fetch_markets(series, "open")
    except Exception as err:  # noqa: BLE001
        log.error("market list failed: %s", err)

    for m in open_markets:
        upsert_market(db, m, now)
        record_quote(db, m, now)
        try:
            record_orderbook(db, m["ticker"], depth, time.time())
        except Exception as err:  # noqa: BLE001
            log.error("order book for %s failed: %s", m["ticker"], err)

    if refresh_settled:
        try:
            for m in fetch_markets(series, "settled", limit=20, max_pages=1):
                upsert_market(db, m, now)
        except Exception as err:  # noqa: BLE001
            log.error("settled markets failed: %s", err)

    db.commit()
    return [m["ticker"] for m in open_markets]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", default="KXBTC15M", help="Kalshi series ticker (default: KXBTC15M)")
    parser.add_argument("--interval", type=float, default=5.0, help="seconds between polls (default: 5)")
    parser.add_argument("--book-interval", type=float, default=1.0,
                        help="seconds between order book snapshots (default: 1; set to --interval for one per poll)")
    parser.add_argument("--depth", type=int, default=10, help="order book levels per side (default: 10)")
    parser.add_argument("--db", default="data/kalshi_btc.sqlite", help="SQLite file to write")
    parser.add_argument("--duration", type=float, default=0, help="stop after this many seconds (0 = run forever)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db)
    db.executescript(SCHEMA)

    log.info("collecting %s every %.0fs, order books every %.0fs, into %s (Ctrl+C to stop)",
             args.series, args.interval, min(args.book_interval, args.interval), args.db)
    started = time.monotonic()
    last_settled = float("-inf")
    try:
        while True:
            cycle_start = time.monotonic()
            refresh_settled = cycle_start - last_settled >= 60
            if refresh_settled:
                last_settled = cycle_start
            tickers = collect_once(db, args.series, args.depth, refresh_settled)
            log.info("%s open market(s) logged at %s", len(tickers), datetime.now(timezone.utc).strftime("%H:%M:%S UTC"))
            if args.duration and time.monotonic() - started >= args.duration:
                break
            # Order books again every --book-interval until the next full cycle is due.
            due = cycle_start + args.book_interval
            while tickers and args.book_interval > 0 and due < cycle_start + args.interval - 0.2:
                time.sleep(max(0.0, due - time.monotonic()))
                collect_books(db, tickers, args.depth)
                due += args.book_interval
            time.sleep(max(0.0, args.interval - (time.monotonic() - cycle_start)))
    except KeyboardInterrupt:
        log.info("stopped")
    finally:
        db.commit()
        db.close()


if __name__ == "__main__":
    main()
