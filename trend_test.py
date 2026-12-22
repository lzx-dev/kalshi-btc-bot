"""Does following a big move pay, as a taker, after fees?

The idea: trade rarely. Wait until the market's own price (or Bitcoin) has made
a large move in one direction, then buy that direction at the price on offer,
paying the taker fee, and hold. This tests it on the per-second trades from
trades.py.

Signal    the YES price moved at least X cents over the last L seconds (or, with
          --spot-seconds, Bitcoin moved at least X percent over the last L seconds)
Entry     the next second, at the middle of the range of prices takers on our
          side paid in that second, plus Kalshi's taker fee
Exit      held to settlement (one trade per market), or sold as a taker after 1
          or 5 minutes, again paying the fee (then the rule may trade again)
Verdict   per-market results; t-stat over all markets and over the earlier 60%
          and later 40% separately. A rule counts only if it is above 2 overall
          and still clearly positive on the later markets.

    python trend_test.py --trades data/trades.sqlite --collector data/kalshi_btc.sqlite \\
        --history data/history.sqlite --spot-seconds data/spot_seconds.sqlite
"""

from __future__ import annotations

import argparse
import bisect
import sqlite3
from dataclasses import dataclass, field

from maker_sim import t_stat
from model import taker_fee

FIRST_ENTRY = 60      # no entries in the first minute...
LAST_ENTRY = 90       # ...or with less than this many seconds left
LOOKBACKS = [15, 30, 60, 120]
MOVES = [0.05, 0.10, 0.15, 0.20]
BTC_LOOKBACKS = [60, 180, 300]
BTC_MOVES = [0.0015, 0.0020, 0.0030, 0.0040]
HOLDS = [None, 60, 300]   # None = to settlement


@dataclass
class Market:
    ticker: str
    close_ts: int
    outcome: int
    mid: list = field(default_factory=list)    # per second from the open: price takers were trading around
    buy: list = field(default_factory=list)    # typical price takers paid for YES in that second (None if none)
    sell: list = field(default_factory=list)   # typical price takers received for YES in that second


def fee(price: float) -> float:
    """Taker fee per contract, in dollars, for an order of 100 contracts."""
    return taker_fee(100, price) / 100.0


def load(trades: str, results: dict[str, int]) -> list[Market]:
    db = sqlite3.connect(f"file:{trades}?mode=ro", uri=True)
    out = []
    for ticker, close_ts in db.execute("SELECT ticker, close_ts FROM trade_markets ORDER BY close_ts"):
        if ticker not in results:
            continue
        m = Market(ticker, close_ts, results[ticker])
        seconds = {ts: row for ts, *row in db.execute(
            "SELECT ts, yes_low, yes_high, no_low, no_high FROM trade_seconds WHERE ticker = ?", (ticker,))}
        last = None
        for ts in range(close_ts - 900, close_ts):
            yes_low, yes_high, no_low, no_high = seconds.get(ts, (None, None, None, None))
            # Takers buy at the offer and sell at the bid, so the two sides bracket the mid-price.
            if yes_low is not None and no_high is not None:
                last = (yes_low + no_high) / 2.0
            elif yes_low is not None:
                last = yes_low - 0.005
            elif no_high is not None:
                last = no_high + 0.005
            m.mid.append(last)
            m.buy.append(None if yes_low is None else (yes_low + yes_high) / 2.0)
            m.sell.append(None if no_low is None else (no_low + no_high) / 2.0)
        if sum(x is not None for x in m.mid) > 600:
            out.append(m)
    db.close()
    return out


def fill(m: Market, second: int, side: int) -> tuple[int, float] | None:
    """Second and price at which a taker order sent after `second` trades (side +1 buys YES, -1 sells YES)."""
    book = m.buy if side > 0 else m.sell
    for s in range(second + 1, min(second + 4, 900)):
        if book[s] is not None:
            return s, book[s]
    return None


def run(markets: list[Market], signal, hold: int | None, follow: int = 1) -> tuple[int, int, float, list[float]]:
    """signal(m, second) -> +1 / -1 / 0. Returns trades, markets traded, average cost of a trade, per-market P&L."""
    per_market, trades, cost = [], 0, 0.0
    for m in markets:
        total, s = 0.0, FIRST_ENTRY
        while s < 900 - LAST_ENTRY:
            direction = signal(m, s) * follow
            entry = fill(m, s, direction) if direction else None
            if entry is None:
                s += 1
                continue
            at, price = entry
            paid = fee(price)
            closing = None if hold is None or at + hold >= 899 else fill(m, at + hold, -direction)
            if closing is None:       # held to settlement
                result = (m.outcome - price) * direction - paid
                s = 900
            else:
                out_at, out_price = closing
                result = (out_price - price) * direction - paid - fee(out_price)
                s = out_at + 1
            total += result
            trades += 1
            cost += paid
        per_market.append(total)
    traded = sum(1 for x in per_market if x != 0.0)
    return trades, traded, cost / trades if trades else 0.0, per_market


def price_signal(lookback: int, move: float):
    def signal(m: Market, s: int) -> int:
        now, then = m.mid[s], m.mid[s - lookback] if s >= lookback else None
        if now is None or then is None or not 0.03 <= now <= 0.97:
            return 0
        return 1 if now - then >= move else -1 if then - now >= move else 0
    return signal


def btc_signal(prices: dict[int, float], lookback: int, move: float):
    def signal(m: Market, s: int) -> int:
        ts = m.close_ts - 900 + s
        now, then = prices.get(ts - 1), prices.get(ts - 1 - lookback)
        if not now or not then or m.mid[s] is None or not 0.03 <= m.mid[s] <= 0.97:
            return 0
        change = now / then - 1.0
        return 1 if change >= move else -1 if change <= -move else 0
    return signal


def table(title: str, markets: list[Market], rules: list[tuple[str, callable]]) -> None:
    cut = int(len(markets) * 0.6)
    print(title)
    print(f"   {'rule':<34}{'exit':>12}{'trades':>8}{'markets':>9}{'fee':>7}{'c/trade':>9}{'total $':>9}{'t':>7}"
          f"{'early t':>9}{'late t':>8}{'fade t':>8}")
    for name, signal in rules:
        for hold in HOLDS:
            trades, traded, cost, pnl = run(markets, signal, hold)
            if trades < 20:
                continue
            fade = run(markets, signal, hold, follow=-1)[3]
            label = "settlement" if hold is None else f"after {hold}s"
            print(f"   {name:<34}{label:>12}{trades:>8}{traded:>9}{cost * 100:>6.2f}c{sum(pnl) / trades * 100:>8.2f}c"
                  f"{sum(pnl) * 100:>9.0f}{t_stat(pnl):>7.2f}{t_stat(pnl[:cut]):>9.2f}{t_stat(pnl[cut:]):>8.2f}"
                  f"{t_stat(fade):>8.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades", default="data/trades.sqlite")
    parser.add_argument("--collector", help="collector database, for market results")
    parser.add_argument("--history", help="backfill database, for market results")
    parser.add_argument("--spot-seconds", help="per-second Coinbase prices, to test Bitcoin moves as the signal")
    args = parser.parse_args()

    results: dict[str, int] = {}
    for path, query in ((args.history, "SELECT ticker, result FROM hist_markets"),
                        (args.collector, "SELECT ticker, result FROM markets")):
        if path:
            db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            results.update({t: 1 if r == "yes" else 0 for t, r in db.execute(query) if r in ("yes", "no")})
            db.close()
    markets = load(args.trades, results)
    cut = int(len(markets) * 0.6)
    print(f"{len(markets)} markets with trades and a result (earlier {cut}, later {len(markets) - cut})")
    print("100 contracts per trade; c/trade is the average result per contract after fees; total $ is for 100 contracts.")
    print("fade t: the t-stat of doing the opposite, also after fees.\n")

    table("1. Follow a large move in the market's own price",
          markets, [(f"{move * 100:.0f}c move in {lookback}s", price_signal(lookback, move))
                    for lookback in LOOKBACKS for move in MOVES])
    if args.spot_seconds:
        db = sqlite3.connect(f"file:{args.spot_seconds}?mode=ro", uri=True)
        prices = dict(db.execute("SELECT ts, price FROM spot_seconds"))
        db.close()
        seconds = sorted(prices)
        filled = {}     # carry the last price forward over seconds without a trade (at most 5 s)
        for ts in range(seconds[0], seconds[-1] + 1):
            i = bisect.bisect_right(seconds, ts) - 1
            if ts - seconds[i] <= 5:
                filled[ts] = prices[seconds[i]]
        covered = [m for m in markets if m.close_ts - 1300 in filled and m.close_ts - 60 in filled]
        table(f"\n2. Follow a large move in Bitcoin ({len(covered)} markets with per-second prices)",
              covered, [(f"BTC {move * 100:.2f}% in {lookback}s", btc_signal(filled, lookback, move))
                        for lookback in BTC_LOOKBACKS for move in BTC_MOVES])
    print("\nWith this many rules, a few will show t above 2 by luck. Look for a whole neighbourhood of rules")
    print("that agree, on the earlier and the later markets alike.")


if __name__ == "__main__":
    main()
