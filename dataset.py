"""Turn the downloaded history into one row per market per minute, ready for the model."""

from __future__ import annotations

import sqlite3
import statistics
from dataclasses import dataclass

from model import ewma_volatility, fair_probability

VOL_WINDOW_MINUTES = 120
BASIS_WINDOW_MARKETS = 8


@dataclass
class Minute:
    """What was knowable about one market at one minute boundary, plus how it ended."""
    ticker: str
    close_ts: int
    ts: int                 # decision time (a minute boundary inside the market)
    seconds_left: int
    strike: float
    spot: float             # Coinbase close moved onto the index's scale
    vol: float              # per square-root second, before any scaling
    yes_bid: float | None
    yes_ask: float | None
    next_bid: float | None  # quotes one minute later, for delayed-fill tests
    next_ask: float | None
    next_low: float | None  # lowest / highest YES trade in the following minute
    next_high: float | None
    outcome: int            # 1 if the market resolved YES

    def probability(self, vol_scale: float = 1.0) -> float:
        return fair_probability(self.spot, self.strike, self.seconds_left, self.vol * vol_scale)


def load_minutes(db_path: str) -> list[Minute]:
    db = sqlite3.connect(db_path)
    btc = dict(db.execute("SELECT ts, close FROM btc_candles"))
    typical = {ts: (o + h + l + c) / 4.0 for ts, o, h, l, c in
               db.execute("SELECT ts, open, high, low, close FROM btc_candles")}
    markets = db.execute(
        "SELECT ticker, open_ts, close_ts, strike, result FROM hist_markets "
        "WHERE strike IS NOT NULL AND result IN ('yes', 'no') ORDER BY close_ts"
    ).fetchall()
    candles: dict[str, dict[int, tuple]] = {}
    for ticker, end_ts, bid, ask, low, high in db.execute(
            "SELECT ticker, end_ts, yes_bid, yes_ask, price_low, price_high FROM hist_candles"):
        candles.setdefault(ticker, {})[end_ts] = (bid, ask, low, high)
    db.close()

    rows: list[Minute] = []
    recent_basis: list[float] = []
    for ticker, open_ts, close_ts, strike, result in markets:
        # The strike is the index's average over the minute before the open. Comparing it
        # with Coinbase's price for that same minute gives the gap between the two sources.
        anchor = typical.get(open_ts - 60)
        if anchor is not None:
            recent_basis.append(strike - anchor)
            del recent_basis[:-BASIS_WINDOW_MARKETS]
        if not recent_basis:
            continue
        basis = statistics.median(recent_basis)
        book = candles.get(ticker, {})

        for ts in range(open_ts + 60, close_ts, 60):
            closes = [btc[t] for t in range(ts - 60 * (VOL_WINDOW_MINUTES + 1), ts, 60) if t in btc]
            if (ts - 60) not in btc or len(closes) < VOL_WINDOW_MINUTES // 2:
                continue
            vol = ewma_volatility(closes)
            if not vol:
                continue
            bid, ask, _, _ = book.get(ts, (None, None, None, None))
            nbid, nask, nlow, nhigh = book.get(ts + 60, (None, None, None, None))
            rows.append(Minute(
                ticker=ticker, close_ts=close_ts, ts=ts, seconds_left=close_ts - ts, strike=strike,
                spot=btc[ts - 60] + basis, vol=vol, yes_bid=bid, yes_ask=ask,
                next_bid=nbid, next_ask=nask, next_low=nlow, next_high=nhigh,
                outcome=1 if result == "yes" else 0,
            ))
    return rows


def quoted(row: Minute) -> bool:
    """True when the market showed a real two-sided quote (not the empty-book placeholders)."""
    return (row.yes_bid is not None and row.yes_ask is not None
            and 0.0 < row.yes_bid < row.yes_ask < 1.0 and row.yes_ask - row.yes_bid <= 0.10)


def split_by_time(rows: list[Minute], train_fraction: float = 0.7) -> tuple[list[Minute], list[Minute]]:
    """Earlier markets for fitting, later markets for an honest test."""
    closes = sorted({r.close_ts for r in rows})
    cutoff = closes[int(len(closes) * train_fraction)]
    return [r for r in rows if r.close_ts < cutoff], [r for r in rows if r.close_ts >= cutoff]
