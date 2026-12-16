"""Backtest simple trading rules on the downloaded history, with Kalshi's fees.

Three ways of trading the same signal (model fair price vs market price) are compared:

  taker, instant   buy at the quoted ask the moment the signal appears (optimistic:
                   assumes we see the quote and trade before it moves)
  taker, delayed   same signal, but filled at the quote one minute later (pessimistic)
  maker            rest a limit order below fair value for one minute; it counts as
                   filled only if a trade printed strictly through our price. Makers
                   pay no fee on this series, but fills tend to come when the market
                   is moving against the order.

Each market is traded at most once and the position is held to settlement. Results
are reported for the later 30% of markets, which the model's fit never saw.

    python backtest.py --margin 0.03
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

from dataset import Minute, load_minutes, quoted, split_by_time
from evaluate import fit_vol_scale
from model import taker_fee

CONTRACTS = 100


@dataclass
class Trade:
    ticker: str
    close_ts: int
    side: str        # "yes" or "no"
    price: float     # price paid per contract for that side
    fee: float       # dollars for the whole trade
    won: bool

    @property
    def pnl(self) -> float:
        return (1.0 if self.won else 0.0) * CONTRACTS - self.price * CONTRACTS - self.fee


def _fee_per_contract(price: float) -> float:
    return taker_fee(CONTRACTS, price) / CONTRACTS


def taker_trades(rows: list[Minute], scale: float, margin: float, delayed: bool) -> list[Trade]:
    trades, traded = [], set()
    for r in rows:
        if r.ticker in traded or not quoted(r) or r.seconds_left < 120:
            continue
        p = r.probability(scale)
        edge_yes = p - r.yes_ask - _fee_per_contract(r.yes_ask)
        edge_no = (1 - p) - (1 - r.yes_bid) - _fee_per_contract(1 - r.yes_bid)
        if max(edge_yes, edge_no) < margin:
            continue
        side = "yes" if edge_yes >= edge_no else "no"
        if delayed:
            if r.next_bid is None or r.next_ask is None or not (0 < r.next_bid < r.next_ask < 1):
                continue
            price = r.next_ask if side == "yes" else 1 - r.next_bid
        else:
            price = r.yes_ask if side == "yes" else 1 - r.yes_bid
        traded.add(r.ticker)
        trades.append(Trade(r.ticker, r.close_ts, side, price, taker_fee(CONTRACTS, price),
                            won=(r.outcome == 1) == (side == "yes")))
    return trades


def maker_trades(rows: list[Minute], scale: float, margin: float) -> list[Trade]:
    trades, traded = [], set()
    for r in rows:
        if r.ticker in traded or not quoted(r) or r.seconds_left < 180:
            continue
        if r.next_low is None or r.next_high is None:
            continue
        p = r.probability(scale)
        # Rest a YES bid below fair value and a YES offer above it, without crossing the book.
        bid = min(math.floor((p - margin) * 100) / 100, r.yes_ask - 0.01)
        offer = max(math.ceil((p + margin) * 100) / 100, r.yes_bid + 0.01)
        if 0.02 <= bid <= 0.98 and r.next_low < bid - 1e-9:
            traded.add(r.ticker)
            trades.append(Trade(r.ticker, r.close_ts, "yes", bid, 0.0, won=r.outcome == 1))
        elif 0.02 <= offer <= 0.98 and r.next_high > offer + 1e-9:
            traded.add(r.ticker)
            trades.append(Trade(r.ticker, r.close_ts, "no", 1 - offer, 0.0, won=r.outcome == 0))
    return trades


def summarize(name: str, trades: list[Trade], markets: int) -> str:
    if not trades:
        return f"  {name:<16}{0:>7}"
    pnls = [t.pnl for t in trades]
    total, n = sum(pnls), len(pnls)
    mean = total / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in pnls) / (n - 1)) if n > 1 else 0.0
    t_stat = mean / (sd / math.sqrt(n)) if sd else 0.0
    peak = running = drawdown = 0.0
    for x in pnls:
        running += x
        peak = max(peak, running)
        drawdown = max(drawdown, peak - running)
    fees = sum(t.fee for t in trades)
    return (f"  {name:<16}{n:>7}{n / markets:>8.0%}{sum(t.won for t in trades) / n:>8.0%}"
            f"{total:>11.2f}{fees:>9.2f}{mean / CONTRACTS * 100:>12.2f}{t_stat:>8.2f}{drawdown:>10.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default="data/history.sqlite")
    parser.add_argument("--margin", type=float, nargs="+", default=[0.02, 0.04, 0.06, 0.08],
                        help="required edge per contract in dollars, after fees (default: 0.02 0.04 0.06 0.08)")
    args = parser.parse_args()

    train, test = split_by_time(load_minutes(args.db))
    scale = fit_vol_scale([r for r in train if quoted(r)])
    markets = len({r.ticker for r in test})
    print(f"backtest on {markets} markets the model never saw, {CONTRACTS} contracts per trade, volatility scale {scale:.2f}\n")

    header = (f"  {'strategy':<16}{'trades':>7}{'traded':>8}{'won':>8}{'profit $':>11}{'fees $':>9}"
              f"{'c/contract':>12}{'t-stat':>8}{'max dd $':>10}")
    for margin in args.margin:
        print(f"required edge {margin * 100:.0f} cents per contract")
        print(header)
        print(summarize("taker, instant", taker_trades(test, scale, margin, delayed=False), markets))
        print(summarize("taker, delayed", taker_trades(test, scale, margin, delayed=True), markets))
        print(summarize("maker", maker_trades(test, scale, margin), markets))
        print()
    print("c/contract is average profit in cents per contract after fees. A t-stat above about 2")
    print("suggests the result is unlikely to be luck; below that, treat it as noise.")


if __name__ == "__main__":
    main()
