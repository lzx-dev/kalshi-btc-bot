"""Second-by-second tests on one day of tick data imported by ticks.py.

The minute-level history cannot say whether a faster bot would find an edge. This
script uses a day of full order-book data to ask:

  1. Does the (third-party) sample agree with Kalshi's own records?
  2. How far is Coinbase's price from the BRTI index the markets settle on?
  3. With the real index, second by second, does the model beat the market price?
  4. Does Kalshi's price lag the index, or lead it?
  5. Would buying when model and market disagree have made money after fees,
     reacting within about 1, 2 or 3 seconds?
  6. Do order-book imbalance or recent trade flow predict the next move?
  7. Who made money: the traders crossing the spread, or the ones quoting?

One day is about 95 markets. Treat every number here as a first look, not proof.

    python tick_analysis.py --ticks data/ticks.sqlite --history data/history.sqlite
"""

from __future__ import annotations

import argparse
import math
import sqlite3
from dataclasses import dataclass, field

from evaluate import brier
from model import (SETTLEMENT_WINDOW, TAKER_FEE_RATE, ewma_volatility, fair_probability,
                   fair_probability_in_window, taker_fee)

CONTRACTS = 100
VOL_WINDOW_MINUTES = 120
MIN_VOL_MINUTES = 30
WINDOW = int(SETTLEMENT_WINDOW)
MAX_SPREAD = 0.10


@dataclass
class Market:
    ticker: str
    open_ts: int
    close_ts: int
    strike: float
    outcome: int
    expiration_value: float | None
    # One entry per second from open to close; index i is the book at open_ts + i exactly.
    bid: list = field(default_factory=list)
    ask: list = field(default_factory=list)
    bid_size: list = field(default_factory=list)
    ask_size: list = field(default_factory=list)
    bid_depth: list = field(default_factory=list)
    ask_depth: list = field(default_factory=list)
    fair: list = field(default_factory=list)      # model probability knowable at that instant
    trades: dict = field(default_factory=dict)    # second -> (buy_vol, buy_price, sell_vol, sell_price)

    def mid(self, i: int) -> float | None:
        if 0 <= i < len(self.bid):
            bid, ask = self.bid[i], self.ask[i]
            if bid is not None and ask is not None and 0.0 < bid < ask < 1.0 and ask - bid <= MAX_SPREAD:
                return (bid + ask) / 2.0
        return None


def load_index(db: sqlite3.Connection) -> dict[int, float]:
    """BRTI by second, with gaps of up to five seconds filled with the last value."""
    index = dict(db.execute("SELECT ts, value FROM tick_index ORDER BY ts"))
    if not index:
        return index
    last_seen, last_ts = None, None
    for ts in range(min(index), max(index) + 1):
        if ts in index:
            last_seen, last_ts = index[ts], ts
        elif last_seen is not None and ts - last_ts <= 5:
            index[ts] = last_seen
    return index


def volatility_by_minute(index: dict[int, float]) -> dict[int, float]:
    """Volatility estimate available at each minute boundary, from the index's own minute closes."""
    vols = {}
    first, last = min(index), max(index)
    for minute in range(first - first % 60 + 60, last + 1, 60):
        closes = [index[t] for t in range(minute - 60 * VOL_WINDOW_MINUTES, minute + 1, 60) if t in index]
        if len(closes) > MIN_VOL_MINUTES:
            vol = ewma_volatility(closes)
            if vol:
                vols[minute] = vol
    return vols


def fair_series(market: Market, index: dict[int, float], vols: dict[int, float]) -> list:
    """Model probability at each second, using only index prices published before it.

    The index price stamped second T reaches a subscriber just after T, so a decision
    at T sees prices up to T-1 (the newest is then almost a second old). The settlement
    value averages the 60 prices stamped close-60 .. close-1.
    """
    window_start = market.close_ts - WINDOW
    out = []
    for ts in range(market.open_ts, market.close_ts + 1):
        known = ts - 1
        spot, vol = index.get(known), vols.get(known - known % 60)
        if spot is None or vol is None:
            out.append(None)
        elif known < window_start:
            out.append(fair_probability(spot, market.strike, market.close_ts - known, vol))
        else:
            seen = [index[t] for t in range(window_start, known + 1) if t in index]
            if len(seen) != known - window_start + 1:
                out.append(None)
            else:
                out.append(fair_probability_in_window(spot, market.strike, sum(seen), len(seen), vol))
    return out


def load(path: str) -> tuple[list[Market], dict[int, float]]:
    db = sqlite3.connect(path)
    index = load_index(db)
    vols = volatility_by_minute(index)
    markets = []
    for ticker, open_ts, close_ts, strike, result, expiration in db.execute(
            "SELECT ticker, open_ts, close_ts, strike, result, expiration_value FROM tick_markets "
            "WHERE strike IS NOT NULL AND result IN ('yes', 'no') ORDER BY close_ts"):
        m = Market(ticker, open_ts, close_ts, strike, 1 if result == "yes" else 0, expiration)
        rows = {ts: rest for ts, *rest in db.execute(
            "SELECT ts, yes_bid, yes_ask, bid_size, ask_size, bid_depth, ask_depth FROM tick_book WHERE ticker = ?",
            (ticker,))}
        blank = (None,) * 6
        for ts in range(open_ts, close_ts + 1):
            bid, ask, bid_size, ask_size, bid_depth, ask_depth = rows.get(ts, blank)
            m.bid.append(bid), m.ask.append(ask), m.bid_size.append(bid_size)
            m.ask_size.append(ask_size), m.bid_depth.append(bid_depth), m.ask_depth.append(ask_depth)
        m.trades = {ts - open_ts: rest for ts, *rest in db.execute(
            "SELECT ts, buy_volume, buy_price, sell_volume, sell_price FROM tick_trades WHERE ticker = ?", (ticker,))}
        m.fair = fair_series(m, index, vols)
        markets.append(m)
    db.close()
    return markets, index


# ---------- small statistics helpers ----------

def corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx, syy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else float("nan")


def t_stat(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return mean / (sd / math.sqrt(n)) if sd else 0.0


def fee_each(price: float) -> float:
    return taker_fee(CONTRACTS, price) / CONTRACTS


# ---------- 1. does the sample agree with Kalshi's own records? ----------

def verify(markets: list[Market], index: dict[int, float], history: str) -> None:
    print("1. Sample checked against Kalshi's official records")
    try:
        db = sqlite3.connect(f"file:{history}?mode=ro", uri=True)
        official = {t: rest for t, *rest in db.execute(
            "SELECT ticker, strike, result, expiration_value, volume FROM hist_markets")}
    except sqlite3.Error:
        print("   (no history database found - run backfill.py first to enable this check)\n")
        return
    matched = [m for m in markets if m.ticker in official]
    strikes = sum(abs(m.strike - official[m.ticker][0]) < 0.011 for m in matched)
    results = sum((official[m.ticker][1] == "yes") == bool(m.outcome) for m in matched)
    settles = sum(m.expiration_value is not None and official[m.ticker][2] is not None
                  and abs(m.expiration_value - official[m.ticker][2]) < 0.011 for m in matched)
    print(f"   markets found in both: {len(matched)} of {len(markets)}")
    print(f"   same strike: {strikes}   same result: {results}   same settlement value: {settles}")

    # The index itself: averaging the sample's 60 one-second prices should reproduce each settlement.
    errors = []
    for m in matched:
        stamps = [index.get(t) for t in range(m.close_ts - WINDOW, m.close_ts)]
        if all(v is not None for v in stamps) and official[m.ticker][2] is not None:
            errors.append(abs(sum(stamps) / WINDOW - official[m.ticker][2]))
    if errors:
        print(f"   settlement rebuilt from the sample's index: {sum(e < 0.011 for e in errors)} of {len(errors)} "
              f"exact, largest miss ${max(errors):.2f}")

    # Quotes: Kalshi's one-minute candles record the bid and ask at the end of each minute.
    exact = close = total = 0
    for m in matched:
        for end_ts, bid, ask in db.execute(
                "SELECT end_ts, yes_bid, yes_ask FROM hist_candles WHERE ticker = ?", (m.ticker,)):
            i = end_ts - m.open_ts
            if bid is None or ask is None or not 0 < i < len(m.bid) or m.bid[i] is None:
                continue
            total += 1
            gap = max(abs(m.bid[i] - bid), abs(m.ask[i] - ask))
            exact += gap < 0.0011
            close += gap < 0.0101
    if total:
        print(f"   minute-end quotes: {total} compared, {exact / total:.0%} identical, {close / total:.0%} within 1 cent")

    volumes = [(sum(v[0] + v[2] for v in m.trades.values()), official[m.ticker][3])
               for m in matched if official[m.ticker][3]]
    if volumes:
        ratio = sum(a for a, _ in volumes) / sum(b for _, b in volumes)
        print(f"   traded volume in the sample vs official: {ratio:.1%}")
    db.close()
    print()


# ---------- 2. Coinbase vs the settlement index ----------

def coinbase_gap(index: dict[int, float], history: str) -> None:
    print("2. Coinbase price vs the BRTI index (same instants, once a minute)")
    try:
        db = sqlite3.connect(f"file:{history}?mode=ro", uri=True)
        candles = db.execute("SELECT ts, close FROM btc_candles WHERE ts BETWEEN ? AND ? ORDER BY ts",
                             (min(index), max(index))).fetchall()
        db.close()
    except sqlite3.Error:
        candles = []
    pairs = [(close, index[ts + 60]) for ts, close in candles if ts + 60 in index]
    if len(pairs) < 100:
        print("   (needs the BTC candles from backfill.py for the same day)\n")
        return
    gaps = [b - c for c, b in pairs]
    mean = sum(gaps) / len(gaps)
    sd = math.sqrt(sum((g - mean) ** 2 for g in gaps) / (len(gaps) - 1))
    moves = [abs(pairs[i][1] - pairs[i - 1][1]) for i in range(1, len(pairs))]
    wobble = [abs(gaps[i] - gaps[i - 1]) for i in range(1, len(gaps))]
    print(f"   index minus Coinbase: average ${mean:+.2f}, wobbling by ${sd:.2f} around that")
    print(f"   minute-to-minute change of that gap: ${sum(wobble) / len(wobble):.2f} "
          f"(a typical one-minute BTC move that day: ${sum(moves) / len(moves):.2f})\n")


# ---------- 3. second-by-second accuracy ----------

def accuracy(markets: list[Market]) -> None:
    print("3. Forecast accuracy, every second (Brier score, lower is better)")
    buckets = [("whole market", 0, 900), ("10-15 min left", 600, 900), ("5-10 min left", 300, 599),
               ("1-5 min left", 60, 299), ("last minute", 1, 59)]
    print(f"   {'when':<16}{'seconds':>9}{'model':>9}{'market':>9}{'avg gap':>9}")
    for name, lo, hi in buckets:
        model, market, gaps = [], [], []
        for m in markets:
            for i in range(len(m.fair)):
                left = m.close_ts - m.open_ts - i
                mid = m.mid(i)
                if lo <= left <= hi and mid is not None and m.fair[i] is not None:
                    model.append((m.fair[i], m.outcome))
                    market.append((mid, m.outcome))
                    gaps.append(abs(m.fair[i] - mid))
        if model:
            print(f"   {name:<16}{len(model):>9}{brier(model):>9.4f}{brier(market):>9.4f}"
                  f"{sum(gaps) / len(gaps) * 100:>8.1f}c")
    print()


# ---------- 4. who moves first ----------

def lead_lag(markets: list[Market]) -> None:
    print("4. Who moves first? Each one-second move of the index (as a change in fair value),")
    print("   compared with the Kalshi price move in the seconds around it")
    print(f"   {'Kalshi price moved':<28}{'correlation':>12}")
    labels = {-2: "2 seconds earlier", -1: "1 second earlier", 0: "in the same second",
              1: "1 second later", 2: "2 seconds later", 3: "3 seconds later"}
    for shift, label in labels.items():
        xs, ys = [], []
        for m in markets:
            # fair[i] uses the index stamped open+i-1, so fair[i] - fair[i-1] is the index's
            # move during the second that ends at open+i-1.
            for i in range(60, len(m.fair) - 60):
                f0, f1 = m.fair[i - 1], m.fair[i]
                m0, m1 = m.mid(i - 2 + shift), m.mid(i - 1 + shift)
                if None in (f0, f1, m0, m1):
                    continue
                xs.append(f1 - f0), ys.append(m1 - m0)
        print(f"   {label:<28}{corr(xs, ys):>12.3f}")
    print("   Does a model-market gap close? Share of the gap the Kalshi price covers afterwards:")
    for k in (1, 5, 10, 30, 60):
        xs, ys = [], []
        for m in markets:
            for i in range(60, len(m.fair) - 60 - k, 5):
                if m.fair[i] is not None and m.mid(i) is not None and m.mid(i + k) is not None:
                    xs.append(m.fair[i] - m.mid(i)), ys.append(m.mid(i + k) - m.mid(i))
        print(f"   after {k:>2} sec: {slope(xs, ys):>6.1%} of the gap (correlation {corr(xs, ys):.3f})")
    print()


# ---------- 5. trading the gap ----------

def signal(m: Market, i: int, margin: float) -> str | None:
    p = m.fair[i]
    if p is None or m.mid(i) is None:
        return None
    edge_yes = p - m.ask[i] - fee_each(m.ask[i])
    edge_no = (1 - p) - (1 - m.bid[i]) - fee_each(1 - m.bid[i])
    if max(edge_yes, edge_no) < margin:
        return None
    return "yes" if edge_yes >= edge_no else "no"


def fill(m: Market, i: int, j: int, side: str) -> float | None:
    """Price paid at second j for an order priced off second i's quote, or None if it would not fill.

    The order is a limit at the price we saw; it fills only if that price (or better) is
    still there with enough size when the order arrives.
    """
    if m.mid(j) is None:
        return None
    if side == "yes":
        return m.ask[j] if m.ask[j] <= m.ask[i] + 1e-9 and m.ask_size[j] >= CONTRACTS else None
    return 1 - m.bid[j] if m.bid[j] >= m.bid[i] - 1e-9 and m.bid_size[j] >= CONTRACTS else None


def trade_gap(markets: list[Market], margin: float, delay: int, hold: int | None) -> tuple[int, list[float], float]:
    """Returns (trades, profit per market in dollars, fees). hold=None keeps to settlement."""
    count, fees, per_market = 0, 0.0, []
    for m in markets:
        n, i, pnl, traded = len(m.fair), 30, 0.0, False
        while i < n - 5 - delay:
            side = signal(m, i, margin)
            price = fill(m, i, i + delay, side) if side else None
            if price is None:
                i += 1
                continue
            fee = taker_fee(CONTRACTS, price)
            if hold is None:
                won = (m.outcome == 1) == (side == "yes")
                pnl += (1.0 if won else 0.0) * CONTRACTS - price * CONTRACTS - fee
                count, fees, traded = count + 1, fees + fee, True
                break
            out = i + delay + hold
            if out >= n or m.mid(out) is None:
                i += 1
                continue
            exit_price = m.bid[out] if side == "yes" else 1 - m.ask[out]
            exit_fee = taker_fee(CONTRACTS, exit_price)
            pnl += (exit_price - price) * CONTRACTS - fee - exit_fee
            count, fees, traded = count + 1, fees + fee + exit_fee, True
            i = out + 1
        if traded:
            per_market.append(pnl)
    return count, per_market, fees


def gap_trading(markets: list[Market]) -> None:
    print(f"5. Buying when the model disagrees with the quote ({CONTRACTS} contracts, fees included)")
    header = f"   {'reaction':<10}{'trades':>7}{'profit $':>10}{'fees $':>9}{'c/contract':>12}{'t-stat':>8}"
    for title, hold in (("held to settlement, one trade per market", None), ("sold again after 10 seconds", 10)):
        for margin in (0.02, 0.05):
            print(f"   {title}; required edge {margin * 100:.0f}c after fees")
            print(header)
            for delay in (0, 1, 2):
                count, per_market, fees = trade_gap(markets, margin, delay, hold)
                total = sum(per_market)
                each = total / (count * CONTRACTS) * 100 if count else 0.0
                print(f"   {'~' + str(delay + 1) + ' sec':<10}{count:>7}{total:>10.2f}{fees:>9.2f}{each:>12.2f}{t_stat(per_market):>8.2f}")
    print("   Reaction is the time from an index price being published to our order reaching Kalshi.")
    print("   t-stats treat each market as one observation.\n")


# ---------- 6. order-book and trade-flow signals ----------

def book_signals(markets: list[Market]) -> None:
    print("6. Do the order book or recent trades predict the next move of the Kalshi price?")

    def imbalance(a, b):
        return (a - b) / (a + b) if a is not None and b is not None and a + b > 0 else None

    signals = {
        "size at best price": lambda m, i: imbalance(m.bid_size[i], m.ask_size[i]),
        "size within 5c": lambda m, i: imbalance(m.bid_depth[i], m.ask_depth[i]),
        "last 10s trade flow": lambda m, i: imbalance(
            sum(m.trades[j][0] for j in range(i - 10, i) if j in m.trades),
            sum(m.trades[j][2] for j in range(i - 10, i) if j in m.trades)),
    }
    spreads, costs = [], []
    print(f"   {'signal':<22}{'ahead':>7}{'corr':>8}{'weakest fifth':>15}{'strongest fifth':>17}")
    for name, fn in signals.items():
        for k in (5, 30):
            xs, ys = [], []
            for m in markets:
                for i in range(60, len(m.fair) - 60 - k, 5):
                    mid, later = m.mid(i), m.mid(i + k)
                    x = fn(m, i) if mid is not None and later is not None else None
                    if x is None:
                        continue
                    xs.append(x), ys.append(later - mid)
                    if k == 5 and name == "size at best price":
                        spreads.append(m.ask[i] - m.bid[i])
                        costs.append((m.ask[i] - m.bid[i]) / 2 + TAKER_FEE_RATE * mid * (1 - mid))
            order = sorted(range(len(xs)), key=xs.__getitem__)
            fifth = len(order) // 5
            low = sum(ys[j] for j in order[:fifth]) / fifth * 100
            high = sum(ys[j] for j in order[-fifth:]) / fifth * 100
            print(f"   {name:<22}{str(k) + 's':>7}{corr(xs, ys):>8.3f}{low:>14.2f}c{high:>16.2f}c")
    print(f"   For scale: average spread {sum(spreads) / len(spreads) * 100:.2f}c; crossing it and paying the fee "
          f"costs about {sum(costs) / len(costs) * 100:.2f}c per contract each way.\n")


# ---------- 7. who made money ----------

def who_profits(markets: list[Market]) -> None:
    print("7. Who made money that day? Every trade, from the side that crossed the spread")
    volume = paid = fees = to_settle = 0.0
    marks = {1: [0.0, 0.0], 10: [0.0, 0.0], 60: [0.0, 0.0]}
    per_market = []
    for m in markets:
        market_pnl = 0.0
        for i, (buy_vol, buy_price, sell_vol, sell_price) in m.trades.items():
            if not 0 <= i < len(m.fair):
                continue
            mid = m.mid(i)
            for vol, price, sign in ((buy_vol, buy_price, 1), (sell_vol, sell_price, -1)):
                if not vol:
                    continue
                volume += vol
                fees += TAKER_FEE_RATE * price * (1 - price) * vol
                gain = sign * (m.outcome - price) * vol
                to_settle += gain
                market_pnl += gain - TAKER_FEE_RATE * price * (1 - price) * vol
                if mid is not None:
                    paid += sign * (price - mid) * vol
                    for k, acc in marks.items():
                        later = m.mid(i + k)
                        if later is not None:
                            acc[0] += sign * (later - price) * vol
                            acc[1] += vol
        per_market.append(market_pnl)
    if not volume:
        print("   (no trades)\n")
        return
    cents = 100.0 / volume
    print(f"   contracts traded: {volume:,.0f}")
    print(f"   paid to cross the spread: {paid * cents:.2f}c per contract (vs the mid-price just before)")
    for k, (total, vol) in marks.items():
        if vol:
            print(f"   position worth {total / vol * 100:+.2f}c per contract {k} sec later (before fees)")
    print(f"   held to settlement: {to_settle * cents:+.2f}c per contract before fees, "
          f"{(to_settle - fees) * cents:+.2f}c after the {fees * cents:.2f}c fee")
    print(f"   all spread-crossers together: ${to_settle - fees:,.0f} on the day "
          f"(t-stat across markets {t_stat(per_market):.2f})")
    print("   The traders quoting prices earned the mirror image, before fees, and pay no fee.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticks", default="data/ticks.sqlite")
    parser.add_argument("--history", default="data/history.sqlite")
    args = parser.parse_args()

    markets, index = load(args.ticks)
    usable = [m for m in markets if sum(m.mid(i) is not None for i in range(len(m.bid))) > 600
              and sum(p is not None for p in m.fair) > 600]
    print(f"{len(markets)} markets in the sample, {len(usable)} with a full order book and enough index history\n")
    verify(markets, index, args.history)
    coinbase_gap(index, args.history)
    accuracy(usable)
    lead_lag(usable)
    gap_trading(usable)
    book_signals(usable)
    who_profits(usable)


if __name__ == "__main__":
    main()
