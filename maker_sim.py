"""Simulate quoting on both sides of a market with resting orders (market making).

The strategy copies what the consistently profitable Polymarket traders do: never
take a price. Keep a small buy order for YES a few cents below fair value and a
small buy order for NO a few cents below its fair value, re-price them as fair
value moves, and hold whatever fills until the market settles. A YES and a NO
bought for less than $1 together lock in a profit; only the unmatched part of the
position is at risk, and that part is capped. Makers pay no fee on this series.

Three data sources, with different ways of deciding whether an order was filled:

  --ticks      one day of tick data (ticks.py). An order counts as filled only when
               a trade printed strictly through its price, so anyone resting at
               that price was certainly filled. Orders are re-priced every --step
               seconds.
  --history    the minute history (backfill.py). Orders are re-priced once a minute and
               count as filled when that minute's trade range went strictly through
               their price. Slow re-pricing, but certain fills and many more markets.
  --collector  the live collector's 5-second snapshots. There are no trades, so an
               order counts as filled when the next snapshot shows the market has
               moved through its price ("sure": the other side's best quote reached
               it; "likely": every competing order at that price or better is gone).
               Fills that happened and bounced back inside 5 seconds are missed,
               which makes this view pessimistic. Add --trades (from trades.py) to
               judge fills from the real trades between snapshots instead: an order
               counts as filled when a taker traded strictly through its price.

Profit is counted per market and the t-stat treats each market as one observation.

    python maker_sim.py --ticks data/ticks.sqlite
    python maker_sim.py --history data/history.sqlite
    python maker_sim.py --collector data/kalshi_btc.sqlite --trades data/trades.sqlite
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sqlite3
import statistics
from dataclasses import dataclass, field
from datetime import datetime

from model import ewma_volatility, fair_probability

CLIP = 10                 # contracts per fill
CAP = 100                 # largest one-sided position per market (YES held minus NO held, or the reverse)
OFFSETS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12]
QUOTE_FROM = 30           # seconds after the open before quoting starts
QUOTE_UNTIL = 60          # orders must be gone this many seconds before the close
MAX_SPREAD = 0.10
VOL_WINDOW_MINUTES = 120
MIN_VOL_MINUTES = 30
BASIS_WINDOW_MARKETS = 8


@dataclass
class Path:
    """One market as a sequence of decision points."""
    ticker: str
    close_ts: float
    outcome: int
    step: float                                  # seconds between decision points (orders rest this long)
    ts: list = field(default_factory=list)       # time of each decision point
    bid: list = field(default_factory=list)      # best YES bid / ask seen at that point (None if no clean quote)
    ask: list = field(default_factory=list)
    fair: list = field(default_factory=list)     # model probability knowable at that point
    low: list = field(default_factory=list)      # lowest / highest trade before the next point (None if unknown)
    high: list = field(default_factory=list)

    def mid(self, i: int) -> float | None:
        return (self.bid[i] + self.ask[i]) / 2.0 if self.bid[i] is not None else None


@dataclass
class Fill:
    side: str        # "yes": our YES bid was hit; "no": our NO bid was hit (we sold YES at `price`)
    price: float     # YES price of the fill
    edge: float      # how far inside fair value we bought, in dollars per contract
    markout: float | None   # same position valued at the mid-price a minute later, per contract


# ---------- loading ----------

def load_ticks(path: str, step: int) -> list[Path]:
    from tick_analysis import load   # reuses the per-second book and the index-based fair value

    markets, _ = load(path)
    db = sqlite3.connect(path)
    out = []
    for m in markets:
        prints = {ts - m.open_ts: (low, high) for ts, low, high in db.execute(
            "SELECT ts, low, high FROM tick_trades WHERE ticker = ?", (m.ticker,))}
        p = Path(m.ticker, m.close_ts, m.outcome, step)
        for i in range(0, len(m.bid), step):
            clean = m.mid(i) is not None
            window = [prints[s] for s in range(i, i + step) if s in prints]
            p.ts.append(m.open_ts + i)
            p.bid.append(m.bid[i] if clean else None)
            p.ask.append(m.ask[i] if clean else None)
            p.fair.append(m.fair[i])
            p.low.append(min(w[0] for w in window) if window else None)
            p.high.append(max(w[1] for w in window) if window else None)
        if sum(b is not None for b in p.bid) > len(p.bid) * 0.6 and sum(f is not None for f in p.fair) > len(p.fair) * 0.6:
            out.append(p)
    db.close()
    return out


def _epoch(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def trade_ranges(seconds: dict[int, tuple], times: list[float], step: float) -> tuple[list, list]:
    """What takers did while each snapshot's orders were resting.

    seconds: {second: (lowest YES price at which takers sold YES, highest at which takers bought YES)}.
    Orders placed at snapshot i rest until snapshot i+1. Only whole seconds inside that span count,
    which also leaves a fraction of a second for our order to reach the exchange.
    """
    lows, highs = [], []
    for i, start in enumerate(times):
        end = times[i + 1] if i + 1 < len(times) and times[i + 1] - start <= 2.5 * step else start + step
        low = high = None
        for second in range(math.ceil(start), math.floor(end)):
            sold, bought = seconds.get(second, (None, None))
            if sold is not None and (low is None or sold < low):
                low = sold
            if bought is not None and (high is None or bought > high):
                high = bought
        lows.append(low)
        highs.append(high)
    return lows, highs


def best_prices(yes_bids: list, no_bids: list) -> tuple[float | None, float | None]:
    """Best YES bid and YES ask from an order book; a NO bid at p is a YES offer at 1 - p."""
    bid = max((float(level[0]) for level in yes_bids), default=None)
    no_bid = max((float(level[0]) for level in no_bids), default=None)
    return bid, None if no_bid is None else round(1.0 - no_bid, 4)


def load_collector(path: str, trades: str | None = None, step: float = 5.0) -> list[Path]:
    """The collector's order book snapshots, one every `step` seconds; with `trades` (from trades.py), also
    the real trades between them. The collector has taken a snapshot every second since 22 December 2026
    and every 5 seconds before that."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tdb = sqlite3.connect(f"file:{trades}?mode=ro", uri=True) if trades else None
    have_trades = {t for (t,) in tdb.execute("SELECT ticker FROM trade_markets")} if tdb else set()
    spot = db.execute("SELECT ts, price FROM spot WHERE price IS NOT NULL ORDER BY ts").fetchall()
    spot_ts = [t for t, _ in spot]

    def spot_at(ts: float, max_age: float = 20.0) -> float | None:
        i = bisect.bisect_right(spot_ts, ts) - 1
        return spot[i][1] if i >= 0 and ts - spot_ts[i] <= max_age else None

    vol_cache: dict[int, float | None] = {}

    def vol_at(ts: float) -> float | None:
        minute = int(ts) - int(ts) % 60
        if minute not in vol_cache:
            closes = [c for c in (spot_at(t, 30.0) for t in range(minute - 60 * VOL_WINDOW_MINUTES, minute + 1, 60))
                      if c is not None]
            vol_cache[minute] = ewma_volatility(closes) if len(closes) > MIN_VOL_MINUTES else None
        return vol_cache[minute]

    out, recent_basis = [], []
    for ticker, open_time, close_time, strike, result in db.execute(
            "SELECT ticker, open_time, close_time, floor_strike, result FROM markets "
            "WHERE floor_strike IS NOT NULL AND open_time IS NOT NULL AND close_time IS NOT NULL ORDER BY close_time"):
        open_ts, close_ts = _epoch(open_time), _epoch(close_time)
        # The strike is the settlement index averaged over the minute before the open; comparing it
        # with Coinbase over the same minute gives the gap between the two price sources.
        lo, hi = bisect.bisect_left(spot_ts, open_ts - 60), bisect.bisect_left(spot_ts, open_ts)
        if hi - lo >= 6:
            recent_basis.append(strike - sum(p for _, p in spot[lo:hi]) / (hi - lo))
            del recent_basis[:-BASIS_WINDOW_MARKETS]
        if result not in ("yes", "no") or not recent_basis or (tdb and ticker not in have_trades):
            continue
        basis = statistics.median(recent_basis)
        p = Path(ticker, close_ts, 1 if result == "yes" else 0, step)
        # Best prices come from the order book snapshots. The quote in Kalshi's market list (the
        # collector's "quotes" table) can be half a minute old, which is far too stale for this.
        for ts, yes_bids, no_bids in db.execute(
                "SELECT ts, yes_bids, no_bids FROM orderbooks WHERE ticker = ? AND ts >= ? AND ts <= ? ORDER BY ts",
                (ticker, open_ts, close_ts)):
            if p.ts and ts - p.ts[-1] < step - 0.5:
                continue      # denser than asked for
            bid, ask = best_prices(json.loads(yes_bids), json.loads(no_bids))
            clean = bid is not None and ask is not None and 0.0 < bid < ask < 1.0 and ask - bid <= MAX_SPREAD
            price, vol, left = spot_at(ts), vol_at(ts), close_ts - ts
            p.ts.append(ts)
            p.bid.append(bid if clean else None)
            p.ask.append(ask if clean else None)
            p.fair.append(fair_probability(price + basis, strike, left, vol) if price and vol and left > 0 else None)
            p.low.append(None)
            p.high.append(None)
        if len(p.ts) > 500 / step and sum(f is not None for f in p.fair) > len(p.fair) * 0.6:
            if tdb:
                seconds = {ts: (sold, bought) for ts, sold, bought in tdb.execute(
                    "SELECT ts, no_low, yes_high FROM trade_seconds WHERE ticker = ?", (ticker,))}
                p.low, p.high = trade_ranges(seconds, p.ts, p.step)
            out.append(p)
    db.close()
    if tdb:
        tdb.close()
    return out


def load_history(path: str) -> list[Path]:
    """Minute history from backfill.py: orders rest for a whole minute, fills from that minute's trade range."""
    from dataset import load_minutes, quoted

    out: dict[str, Path] = {}
    for m in load_minutes(path):
        p = out.get(m.ticker)
        if p is None:
            p = out[m.ticker] = Path(m.ticker, m.close_ts, m.outcome, 60.0)
        clean = quoted(m)
        p.ts.append(m.ts)
        p.bid.append(m.yes_bid if clean else None)
        p.ask.append(m.yes_ask if clean else None)
        p.fair.append(m.probability())
        p.low.append(m.next_low)
        p.high.append(m.next_high)
    return sorted((p for p in out.values() if len(p.ts) >= 8), key=lambda p: p.close_ts)


# ---------- simulation ----------

def quote_prices(middle: float, offset: float, bid: float, ask: float) -> tuple[float, float]:
    """Our YES bid and YES offer `offset` either side of `middle`, on the cent grid, never crossing the market.

    The offer is a resting bid for NO at one minus its price.
    """
    eps = 1e-9
    buy = min(math.floor((middle - offset) * 100 + eps) / 100, round(ask - 0.01, 2))
    sell = max(math.ceil((middle + offset) * 100 - eps) / 100, round(bid + 0.01, 2))
    return buy, sell


def guarded_quote_prices(fair: float, offset: float, bid: float, ask: float) -> tuple[float, float]:
    """Like quote_prices, but `offset` away from both our fair value and the market's mid-price.

    The model alone never moves an order closer to the market: we buy only below both estimates
    and sell only above both.
    """
    mid = (bid + ask) / 2.0
    return quote_prices(min(fair, mid), offset, bid, ask)[0], quote_prices(max(fair, mid), offset, bid, ask)[1]


def simulate(paths: list[Path], offset: float, center: str, rule: str) -> list[list[Fill]]:
    """Fills per market for quotes `offset` either side of fair value (or of the market mid).

    rule: "trade"  a trade printed strictly through our price (tick data)
          "touch"  a trade printed at our price or through it, assuming we were first in line (tick data)
          "sure"   the next snapshot's opposite best quote has reached our price
          "likely" the next snapshot's same-side best quote is worse than our price
    """
    eps = 1e-9
    results = []
    for p in paths:
        fills, held_yes, held_no = [], 0, 0
        n = len(p.ts)
        for i in range(n):
            left = p.close_ts - p.ts[i]
            # Orders rest until the next re-pricing, and must be gone before the settlement minute starts.
            if left > 900 - QUOTE_FROM or left - p.step < QUOTE_UNTIL or p.bid[i] is None or p.fair[i] is None:
                continue
            mid = p.mid(i)
            if center == "both":
                buy, sell = guarded_quote_prices(p.fair[i], offset, p.bid[i], p.ask[i])
            else:
                buy, sell = quote_prices(p.fair[i] if center == "fair" else mid, offset, p.bid[i], p.ask[i])

            if rule in ("trade", "touch"):
                low, high = p.low[i], p.high[i]
                slack = eps if rule == "touch" else -eps
                bought = low is not None and low <= buy + slack
                sold = high is not None and high >= sell - slack
            else:
                # No trades recorded: judge from the next snapshot, unless there is a gap in the data.
                if i + 1 >= n or p.ts[i + 1] - p.ts[i] > 2.5 * p.step or p.bid[i + 1] is None:
                    continue
                next_bid, next_ask = p.bid[i + 1], p.ask[i + 1]
                if rule == "sure":
                    bought, sold = next_ask <= buy + eps, next_bid >= sell - eps
                else:
                    bought, sold = next_bid < buy - eps, next_ask > sell + eps

            later = None
            j = bisect.bisect_left(p.ts, p.ts[i] + 60)
            if j < n and p.bid[j] is not None and p.ts[j] - p.ts[i] < 75:
                later = p.mid(j)
            # A YES and a NO together always pay $1, so only the unmatched part is at risk.
            if bought and 0.02 <= buy <= 0.98 and held_yes - held_no < CAP:
                held_yes += CLIP
                fills.append(Fill("yes", buy, p.fair[i] - buy, None if later is None else later - buy))
            if sold and 0.02 <= sell <= 0.98 and held_no - held_yes < CAP:
                held_no += CLIP
                fills.append(Fill("no", sell, sell - p.fair[i], None if later is None else sell - later))
        results.append(fills)
    return results


def profit(fill: Fill, outcome: int) -> float:
    """Dollars for one fill of CLIP contracts held to settlement."""
    each = outcome - fill.price if fill.side == "yes" else fill.price - outcome
    return each * CLIP


def t_stat(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
    return mean / (sd / math.sqrt(n)) if sd else 0.0


def report(paths: list[Path], center: str, rule: str) -> None:
    print(f"   {'quote':>6}{'fills':>8}{'edge at fill':>14}{'1 min later':>13}{'at settlement':>15}{'profit $':>10}{'t-stat':>8}"
          f"{'pair cost':>11}{'locked in $':>13}{'t-stat':>8}{'open risk $':>13}")
    for offset in OFFSETS:
        per_market = simulate(paths, offset, center, rule)
        pnls = [sum(profit(f, p.outcome) for f in fills) for p, fills in zip(paths, per_market)]
        fills = [f for group in per_market for f in group]
        if not fills:
            print(f"   {offset * 100:>5.0f}c{0:>8}")
            continue
        marks = [f.markout for f in fills if f.markout is not None]
        pairs = pair_cost = 0.0
        locked = []     # per market: profit already fixed by holding a YES and a NO together
        for group in per_market:
            yes = [f.price for f in group if f.side == "yes"]
            no = [1 - f.price for f in group if f.side == "no"]
            matched = min(len(yes), len(no))
            cost = sum(yes) / len(yes) + sum(no) / len(no) if matched else 0.0
            pairs += matched
            pair_cost += matched * cost
            locked.append(matched * CLIP * (1.0 - cost))
        print(f"   {offset * 100:>5.0f}c{len(fills):>8}{sum(f.edge for f in fills) / len(fills) * 100:>13.2f}c"
              f"{(sum(marks) / len(marks) * 100 if marks else float('nan')):>12.2f}c"
              f"{sum(pnls) / (len(fills) * CLIP) * 100:>14.2f}c{sum(pnls):>10.2f}{t_stat(pnls):>8.2f}"
              f"{(pair_cost / pairs if pairs else float('nan')):>11.3f}{sum(locked):>13.2f}{t_stat(locked):>8.2f}"
              f"{sum(pnls) - sum(locked):>13.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ticks", help="tick database from ticks.py")
    source.add_argument("--collector", help="the live collector's database")
    source.add_argument("--history", help="minute history from backfill.py (orders re-priced once a minute)")
    parser.add_argument("--step", type=int, default=5, help="seconds between re-pricing, not for --history (default 5)")
    parser.add_argument("--trades", help="with --collector: trade database from trades.py, for real fills")
    args = parser.parse_args()

    if args.ticks:
        paths = load_ticks(args.ticks, args.step)
        rules = [("trade", "a trade printed through our price (certain fill)"),
                 ("touch", "a trade printed at our price, assuming we were first in line (optimistic)")]
        groups = [("all markets", paths)]
        print(f"{len(paths)} markets from tick data, orders re-priced every {args.step} seconds")
    elif args.history:
        paths = load_history(args.history)
        rules = [("trade", "a trade printed through our price during the following minute (certain fill)")]
        cut = int(len(paths) * 0.7)
        groups = [("all markets", paths), ("earlier 70% of markets", paths[:cut]), ("later 30% of markets", paths[cut:])]
        print(f"{len(paths)} markets from minute history, orders re-priced once a minute")
    else:
        paths = load_collector(args.collector, args.trades, float(args.step))
        if args.trades:
            rules = [("trade", "a taker traded through our price before the next snapshot (certain fill)"),
                     ("touch", "a taker traded at our price, assuming we were first in line (optimistic)")]
        else:
            rules = [("sure", "the market moved through our price by the next snapshot (certain fill)"),
                     ("likely", "competing orders at our price were gone by the next snapshot (probable fill)")]
        cut = int(len(paths) * 0.6)
        groups = [("all markets", paths), ("earlier 60% of markets", paths[:cut]), ("later 40% of markets", paths[cut:])]
        print(f"{len(paths)} settled markets from the collector's order books, orders re-priced every {args.step} seconds"
              + (" and real trades" if args.trades else ""))
    print(f"{CLIP} contracts per fill, one-sided position capped at {CAP} per market, held to settlement, no maker fee\n")

    for center, title in (("fair", "Quotes placed around our model's fair value"),
                          ("both", "Quotes placed outside both our fair value and the market's mid-price"),
                          ("mid", "Quotes placed around the market's own mid-price (no model)")):
        print(title)
        for rule, meaning in rules:
            for label, group in groups:
                if center == "mid" and label != "all markets":
                    continue
                print(f" Fill when {meaning}; {label} ({len(group)})")
                report(group, center, rule)
        print()
    print("quote: distance of each order from the centre. edge at fill: how far below fair value we bought.")
    print("1 min later / at settlement: average result per contract, in cents. pair cost: average price paid for")
    print("one YES plus one NO where both sides filled; a pair always pays $1. locked in: profit already fixed by")
    print("those pairs. open risk: result of the unmatched contracts, which depends on how each market ended.")
    print("A t-stat above about 2 suggests the result is unlikely to be luck.")


if __name__ == "__main__":
    main()
