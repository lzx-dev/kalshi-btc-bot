"""Download history for backtesting: past Kalshi markets and BTC minute prices.

Writes to a separate SQLite file (default data/history.sqlite):
  * hist_markets  - every settled market in the series: strike, times, result
  * hist_candles  - Kalshi's 1-minute candles per market (YES bid/ask/trade price)
  * btc_candles   - Coinbase BTC-USD 1-minute candles, as the reference price

Public endpoints only, no API key. Safe to re-run: it only fetches what is missing.

    python backfill.py --days 30
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from collector import KALSHI_BASE, _num, get_json

COINBASE_CANDLES = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
log = logging.getLogger("backfill")

SCHEMA = """
CREATE TABLE IF NOT EXISTS hist_markets (
    ticker           TEXT PRIMARY KEY,
    open_ts          INTEGER NOT NULL,
    close_ts         INTEGER NOT NULL,
    strike           REAL,
    strike_type      TEXT,
    result           TEXT,
    expiration_value REAL,
    volume           REAL,
    candles_done     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS hist_markets_close ON hist_markets (close_ts);
CREATE TABLE IF NOT EXISTS hist_candles (
    ticker     TEXT NOT NULL,
    end_ts     INTEGER NOT NULL,   -- the minute this candle ends
    yes_bid    REAL,               -- best YES bid at the end of the minute
    yes_ask    REAL,               -- best YES ask at the end of the minute
    price      REAL,               -- last traded YES price in the minute
    price_low  REAL,
    price_high REAL,
    volume     REAL,
    PRIMARY KEY (ticker, end_ts)
);
CREATE TABLE IF NOT EXISTS btc_candles (
    ts     INTEGER PRIMARY KEY,    -- start of the minute
    open   REAL, high REAL, low REAL, close REAL, volume REAL
);
"""


def _ts(iso: str) -> int:
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())


def fetch_settled_markets(db: sqlite3.Connection, series: str, start_ts: int, end_ts: int) -> int:
    """Page through settled markets that closed inside [start_ts, end_ts]."""
    added, cursor = 0, ""
    while True:
        params = {"series_ticker": series, "status": "settled", "limit": 1000,
                  "min_close_ts": start_ts, "max_close_ts": end_ts}
        if cursor:
            params["cursor"] = cursor
        page = get_json(f"{KALSHI_BASE}/markets", params, timeout=30)
        for m in page.get("markets", []):
            if m.get("result") not in ("yes", "no"):
                continue
            cur = db.execute(
                "INSERT OR IGNORE INTO hist_markets "
                "(ticker, open_ts, close_ts, strike, strike_type, result, expiration_value, volume) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (m["ticker"], _ts(m["open_time"]), _ts(m["close_time"]), _num(m.get("floor_strike")),
                 m.get("strike_type"), m["result"], _num(m.get("expiration_value")), _num(m.get("volume_fp"))),
            )
            added += cur.rowcount
        db.commit()
        cursor = page.get("cursor") or ""
        if not cursor or not page.get("markets"):
            return added
        time.sleep(0.3)


def _candle_batches(todo: list[tuple], max_candles: int = 9000, max_tickers: int = 50):
    """Group markets so that tickers x minutes-in-window stays under Kalshi's 10,000 candle cap."""
    batch: list[tuple] = []
    for row in todo:
        trial = batch + [row]
        minutes = (max(c for _, _, c in trial) - min(o for _, o, _ in trial)) // 60 + 1
        if batch and (len(trial) * minutes > max_candles or len(trial) > max_tickers):
            yield batch
            batch = [row]
        else:
            batch = trial
    if batch:
        yield batch


def fetch_market_candles(db: sqlite3.Connection) -> int:
    """Fetch 1-minute candles for markets that don't have them yet, a batch at a time."""
    todo = db.execute(
        "SELECT ticker, open_ts, close_ts FROM hist_markets WHERE candles_done = 0 ORDER BY close_ts"
    ).fetchall()
    done, last_logged = 0, 0
    for batch in _candle_batches(todo):
        params = {
            "market_tickers": ",".join(t for t, _, _ in batch),
            "start_ts": min(o for _, o, _ in batch),
            "end_ts": max(c for _, _, c in batch),
            "period_interval": 1,
        }
        data = get_json(f"{KALSHI_BASE}/markets/candlesticks", params, timeout=30)
        for entry in data.get("markets", []):
            ticker = entry["market_ticker"]
            for c in entry.get("candlesticks", []):
                price, bid, ask = c.get("price") or {}, c.get("yes_bid") or {}, c.get("yes_ask") or {}
                db.execute(
                    "INSERT OR REPLACE INTO hist_candles VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (ticker, c["end_period_ts"], _num(bid.get("close_dollars")), _num(ask.get("close_dollars")),
                     _num(price.get("close_dollars")), _num(price.get("low_dollars")),
                     _num(price.get("high_dollars")), _num(c.get("volume_fp"))),
                )
        db.executemany("UPDATE hist_markets SET candles_done = 1 WHERE ticker = ?", [(t,) for t, _, _ in batch])
        db.commit()
        done += len(batch)
        if done - last_logged >= 500 or done == len(todo):
            log.info("market candles: %s / %s markets", done, len(todo))
            last_logged = done
        time.sleep(0.4)
    return done


def fetch_btc_candles(db: sqlite3.Connection, start_ts: int, end_ts: int) -> int:
    """Fill gaps in the Coinbase 1-minute BTC candles. Coinbase returns at most 300 per request."""
    have = {row[0] for row in db.execute(
        "SELECT ts FROM btc_candles WHERE ts BETWEEN ? AND ?", (start_ts, end_ts))}
    added, chunk = 0, 300 * 60
    for lo in range(start_ts - start_ts % 60, end_ts, chunk):
        hi = min(lo + chunk, end_ts)
        if all(t in have for t in range(lo, hi, 60)):
            continue
        params = {
            "granularity": 60,
            "start": datetime.fromtimestamp(lo, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": datetime.fromtimestamp(hi - 1, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        rows = get_json(COINBASE_CANDLES, params, timeout=30)
        # Coinbase row order: time, low, high, open, close, volume
        db.executemany(
            "INSERT OR REPLACE INTO btc_candles (ts, low, high, open, close, volume) VALUES (?, ?, ?, ?, ?, ?)",
            [tuple(r[:6]) for r in rows],
        )
        db.commit()
        added += len(rows)
        time.sleep(0.25)
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", default="KXBTC15M")
    parser.add_argument("--days", type=float, default=30, help="how many days back to download (default: 30)")
    parser.add_argument("--db", default="data/history.sqlite")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db)
    db.executescript(SCHEMA)

    end_ts = int(time.time())
    start_ts = end_ts - int(args.days * 86400)

    log.info("settled markets: %s new", fetch_settled_markets(db, args.series, start_ts, end_ts))
    fetch_market_candles(db)
    # Start two hours early so the volatility estimate has data for the first market.
    log.info("BTC minute candles: %s fetched", fetch_btc_candles(db, start_ts - 7200, end_ts))

    markets = db.execute("SELECT count(*), min(close_ts), max(close_ts) FROM hist_markets").fetchone()
    log.info(
        "history now holds %s markets from %s to %s, %s market candles, %s BTC candles",
        markets[0],
        datetime.fromtimestamp(markets[1], timezone.utc).strftime("%Y-%m-%d") if markets[1] else "-",
        datetime.fromtimestamp(markets[2], timezone.utc).strftime("%Y-%m-%d") if markets[2] else "-",
        db.execute("SELECT count(*) FROM hist_candles").fetchone()[0],
        db.execute("SELECT count(*) FROM btc_candles").fetchone()[0],
    )
    db.close()


if __name__ == "__main__":
    main()
