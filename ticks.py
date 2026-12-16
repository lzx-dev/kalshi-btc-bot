"""Import a day of tick-level Kalshi data into a compact per-second SQLite file.

Reads the layout used by the OutcomeTick sample/archives
(data/kalshi/{orderbook,trades,index,markets}/...) and writes data/ticks.sqlite:

  tick_markets  strike, open/close time, result and settlement value per market
  tick_book     the order book once a second while a market is open: best YES bid
                and ask, their sizes, and the contracts resting within 5 cents
  tick_trades   trades summed per second: volume and average price by aggressor side
  tick_index    the BRTI settlement index once a second, with its 60-second average

The order book file holds every single change (tens of millions of lines a day),
so this replays it and keeps only the state at each second boundary. Third-party
data: treat it as untrusted input and check it against Kalshi's own records
(tick_analysis.py does that).

    python ticks.py /path/to/kalshi-data-samples --series KXBTC15M
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import logging
import sqlite3
import time
from pathlib import Path

log = logging.getLogger("ticks")

DEPTH_BAND = 50   # tenths of a cent: count contracts within 5 cents of the best price

SCHEMA = """
CREATE TABLE IF NOT EXISTS tick_markets (
    ticker TEXT PRIMARY KEY, open_ts INTEGER, close_ts INTEGER,
    strike REAL, result TEXT, expiration_value REAL
);
CREATE TABLE IF NOT EXISTS tick_book (
    ticker TEXT NOT NULL, ts INTEGER NOT NULL,
    yes_bid REAL, yes_ask REAL, bid_size REAL, ask_size REAL, bid_depth REAL, ask_depth REAL,
    PRIMARY KEY (ticker, ts)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS tick_trades (
    ticker TEXT NOT NULL, ts INTEGER NOT NULL,
    buy_volume REAL, buy_price REAL, sell_volume REAL, sell_price REAL, low REAL, high REAL, last REAL,
    PRIMARY KEY (ticker, ts)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS tick_index (
    ts INTEGER PRIMARY KEY, value REAL, avg_60s REAL
);
"""


def _one(root: Path, pattern: str) -> list[str]:
    return sorted(glob.glob(str(root / pattern)))


def import_markets(db: sqlite3.Connection, root: Path, series: str) -> dict[str, tuple[int, int]]:
    windows: dict[str, tuple[int, int]] = {}
    for path in _one(root, "data/kalshi/markets/*.jsonl.gz"):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                m = json.loads(line)
                if m.get("series_ticker") != series:
                    continue
                open_ts, close_ts = m["open_ms"] // 1000, m["close_ms"] // 1000
                windows[m["ticker"]] = (open_ts, close_ts)
                db.execute(
                    "INSERT OR REPLACE INTO tick_markets VALUES (?, ?, ?, ?, ?, ?)",
                    (m["ticker"], open_ts, close_ts, float(m["floor_strike"]) if m.get("floor_strike") else None,
                     m.get("result"), float(m["expiration_value"]) if m.get("expiration_value") else None),
                )
    db.commit()
    return windows


def import_index(db: sqlite3.Connection, root: Path, index: str = "BRTI") -> int:
    rows = 0
    for path in _one(root, f"data/kalshi/index/{index}/*.jsonl.gz"):
        with gzip.open(path, "rt") as fh:
            batch = []
            for line in fh:
                r = json.loads(line)
                batch.append((r["source_ts_ms"] // 1000, float(r["value"]),
                              float(r["avg_60s"]) if r.get("avg_60s") else None))
            db.executemany("INSERT OR REPLACE INTO tick_index VALUES (?, ?, ?)", batch)
            rows += len(batch)
    db.commit()
    return rows


def import_trades(db: sqlite3.Connection, root: Path, series: str) -> int:
    """Sum trades per second, split by who crossed the spread.

    buy_*: a taker bought YES (lifted the offer). sell_*: a taker bought NO (hit the YES bid).
    Prices are YES prices, volume-weighted within the second.
    """
    seconds: dict[tuple[str, int], list[float]] = {}
    lines = 0
    for path in _one(root, f"data/kalshi/trades/{series}/*.jsonl.gz"):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                # Only the leading fields are needed; slicing before the bulky payload keeps this fast.
                head = json.loads(line[:line.index(',"recv_ms"')] + "}")
                key = (head["ticker"], head["created_ms"] // 1000)
                price, count = float(head["yes_price"]), float(head["count"])
                agg = seconds.get(key)
                if agg is None:   # buy volume, buy value, sell volume, sell value, low, high, last
                    agg = seconds[key] = [0.0, 0.0, 0.0, 0.0, price, price, price]
                side = 0 if head["taker_side"] == "yes" else 2
                agg[side] += count
                agg[side + 1] += count * price
                if price < agg[4]:
                    agg[4] = price
                if price > agg[5]:
                    agg[5] = price
                agg[6] = price
                lines += 1
    db.executemany(
        "INSERT OR REPLACE INTO tick_trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(t, ts, a[0], a[1] / a[0] if a[0] else None, a[2], a[3] / a[2] if a[2] else None, a[4], a[5], a[6])
         for (t, ts), a in seconds.items()])
    db.commit()
    return lines


class Book:
    """Resting bids on each side, keyed by price in tenths of a cent."""

    __slots__ = ("yes", "no", "next_ts", "ready")

    def __init__(self) -> None:
        self.yes: dict[int, float] = {}
        self.no: dict[int, float] = {}
        self.next_ts = 0
        self.ready = False   # true once a snapshot has given us the whole book

    def row(self) -> tuple:
        if not self.ready or not self.yes or not self.no:
            return (None, None, None, None, None, None)
        bid, top_no = max(self.yes), max(self.no)
        ask = 1000 - top_no
        bid_depth = sum(q for p, q in self.yes.items() if p > bid - DEPTH_BAND)
        ask_depth = sum(q for p, q in self.no.items() if p > top_no - DEPTH_BAND)
        return (bid / 1000, ask / 1000, self.yes[bid], self.no[top_no], bid_depth, ask_depth)


def book_gaps(root: Path) -> list[int]:
    """Start times (ms) of the moments the vendor's order-book feed dropped out."""
    starts = []
    for path in _one(root, "data/kalshi/gaps/*.jsonl.gz"):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                gap = json.loads(line)
                if gap.get("stream") == "book":
                    starts.append(int(gap["from_ms"]))
    return sorted(starts)


def import_orderbook(db: sqlite3.Connection, root: Path, series: str, windows: dict[str, tuple[int, int]]) -> int:
    """Replay every book change and store the book as it stood at the start of each second.

    A book is trusted only between a snapshot and the next feed drop-out. Seconds outside
    that (a market whose build-up is in the previous day's file, or the stretch after a
    drop-out until the next snapshot) are stored as empty rows, never carried forward.
    """
    books: dict[str, Book] = {}
    out: list[tuple] = []
    gaps = book_gaps(root)
    next_gap = gaps.pop(0) if gaps else None
    lines, started = 0, time.monotonic()

    def emit_until(ticker: str, book: Book, second: int) -> None:
        """Write the current book for every second boundary up to `second` not yet written."""
        open_ts, close_ts = windows[ticker]
        ts = max(book.next_ts, open_ts)
        last = min(second, close_ts)
        if ts <= last:
            row = book.row()
            out.extend((ticker, t, *row) for t in range(ts, last + 1))
        book.next_ts = max(book.next_ts, second + 1)

    for path in _one(root, f"data/kalshi/orderbook/{series}/*.jsonl.gz"):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                lines += 1
                # Line shape: {"ticker":"...","type":"delta","seq":N,"ts_ms":N,"recv_ms":N,"payload":{...}}
                end = line.index('"', 11)
                ticker = line[11:end]
                if ticker not in windows:
                    continue
                book = books.get(ticker)
                if book is None:
                    book = books[ticker] = Book()
                i = line.index('"recv_ms":', end) + 10
                recv_ms = int(line[i:line.index(",", i)])
                second = recv_ms // 1000
                if next_gap is not None and recv_ms > next_gap:
                    for name, other in books.items():   # changes were missed: stop trusting every book
                        emit_until(name, other, next_gap // 1000)
                        other.ready = False
                    next_gap = gaps.pop(0) if gaps else None
                if second >= book.next_ts:
                    emit_until(ticker, book, second)   # the book as it stood when this second began
                if line.startswith('"delta"', end + 9):
                    if not book.ready:
                        continue
                    i = line.index('"price_dollars":"', i) + 17
                    price = round(float(line[i:line.index('"', i)]) * 1000)
                    i = line.index('"delta_fp":"', i) + 12
                    j = line.index('"', i)
                    qty = float(line[i:j])
                    side = book.yes if line.startswith('yes', line.index('"side":"', j) + 8) else book.no
                    new = side.get(price, 0.0) + qty
                    if new > 1e-6:
                        side[price] = new
                    else:
                        side.pop(price, None)
                else:   # snapshot: replaces the whole book (an empty one just before a market opens)
                    msg = json.loads(line)["payload"]["msg"]
                    book.yes = {round(float(p) * 1000): float(q) for p, q in msg.get("yes_dollars_fp", [])}
                    book.no = {round(float(p) * 1000): float(q) for p, q in msg.get("no_dollars_fp", [])}
                    book.ready = True
                if len(out) >= 50_000:
                    db.executemany("INSERT OR REPLACE INTO tick_book VALUES (?, ?, ?, ?, ?, ?, ?, ?)", out)
                    db.commit()
                    out.clear()
                if lines % 10_000_000 == 0:
                    log.info("order book: %s million lines, %.0fs", lines // 1_000_000, time.monotonic() - started)
    for ticker, book in books.items():
        emit_until(ticker, book, windows[ticker][1])
    db.executemany("INSERT OR REPLACE INTO tick_book VALUES (?, ?, ?, ?, ?, ?, ?, ?)", out)
    db.commit()
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="folder that contains data/kalshi/...")
    parser.add_argument("--series", default="KXBTC15M")
    parser.add_argument("--db", default="data/ticks.sqlite")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(args.root)
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db)
    db.executescript(SCHEMA)

    windows = import_markets(db, root, args.series)
    log.info("markets: %s", len(windows))
    log.info("index rows: %s", import_index(db, root))
    log.info("trades: %s", import_trades(db, root, args.series))
    log.info("order book lines: %s", import_orderbook(db, root, args.series, windows))
    log.info("book seconds stored: %s", db.execute("SELECT count(*) FROM tick_book").fetchone()[0])
    db.close()


if __name__ == "__main__":
    main()
