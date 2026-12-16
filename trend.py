"""Two more ideas tested on the downloaded history, with the same rules as backtest.py.

  1. A trend model. The baseline assumes BTC has no direction. Here the recent move
     is allowed to continue (or reverse): the expected drift over the time left is a
     fraction `carry` of the pace of the last few minutes. The look-back and the
     fraction are chosen on the earlier 70% of markets and scored on the later 30%.

  2. "Wait for a special situation". Instead of trading whenever model and market
     disagree, watch every market and act only when something unusual happens: a
     volatility spike, a sudden jump, a large disagreement late in the market, or a
     heavy favourite. Thresholds are fixed in advance, not tuned to the test set.

Every rule is judged the same way: profit after fees on markets it was not fitted
on, with a t-stat. Several rules are tried, so one of them clearing 2 by luck is
not unlikely - a rule should also be profitable on the earlier markets.

    python trend.py
"""

from __future__ import annotations

import argparse
import math
import sqlite3
from dataclasses import dataclass
from typing import Callable

from backtest import CONTRACTS, Trade, summarize
from dataset import Minute, load_minutes, quoted, split_by_time
from evaluate import brier, fit_vol_scale, log_loss
from model import effective_seconds, normal_cdf, taker_fee

LOOKBACKS = [1, 3, 5, 15]                                   # minutes of recent BTC move
CARRIES = [-0.5, -0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5]


@dataclass
class Row:
    """A market-minute plus what had just happened before it."""
    base: Minute
    moves: dict[int, float]      # log return of BTC over the last N minutes
    short_vol: float | None      # volatility of the last five minutes, per square-root second
    prev_mid: float | None       # Kalshi mid-price one minute earlier

    @property
    def mid(self) -> float:
        return (self.base.yes_bid + self.base.yes_ask) / 2.0

    def probability(self, scale: float, lookback: int = 1, carry: float = 0.0) -> float:
        b = self.base
        spread = b.vol * scale * math.sqrt(effective_seconds(b.seconds_left))
        drift = carry * self.moves[lookback] * b.seconds_left / (60.0 * lookback)
        return normal_cdf((math.log(b.spot / b.strike) + drift) / spread)


def load_rows(db_path: str) -> list[Row]:
    db = sqlite3.connect(db_path)
    btc = dict(db.execute("SELECT ts, close FROM btc_candles"))
    db.close()
    rows, last_mid = [], {}
    for m in load_minutes(db_path):
        if not quoted(m):
            continue
        now = m.ts - 60                      # start of the newest finished BTC minute
        moves = {}
        for n in LOOKBACKS:
            past = btc.get(now - 60 * n)
            if past:
                moves[n] = math.log(btc[now] / past)
        if len(moves) < len(LOOKBACKS):
            continue
        recent = [btc.get(now - 60 * k) for k in range(6)]
        short_vol = None
        if all(recent):
            short_vol = math.sqrt(sum(math.log(recent[k] / recent[k + 1]) ** 2 for k in range(5)) / 5 / 60.0)
        row = Row(m, moves, short_vol, last_mid.get((m.ticker, m.ts - 60)))
        last_mid[(m.ticker, m.ts)] = row.mid
        rows.append(row)
    return rows


def split(rows: list[Row]) -> tuple[list[Row], list[Row]]:
    train, _ = split_by_time([r.base for r in rows])
    cutoff = max(m.close_ts for m in train)
    return [r for r in rows if r.base.close_ts <= cutoff], [r for r in rows if r.base.close_ts > cutoff]


# ---------- 1. trend model ----------

def trend_model(train: list[Row], test: list[Row], scale: float) -> tuple[int, float]:
    def score(rows, lookback, carry):
        return log_loss([(r.probability(scale, lookback, carry), r.base.outcome) for r in rows])

    print("1. Trend model: does the recent BTC move carry on (positive) or reverse (negative)?")
    print("   Best setting per look-back, chosen on the earlier markets:")
    print(f"   {'look-back':<12}{'best carry':>11}{'log loss, earlier':>19}{'log loss, later':>17}")
    best = (1, 0.0, score(train, 1, 0.0))
    for lookback in LOOKBACKS:
        carry = min(CARRIES, key=lambda c: score(train, lookback, c))
        fitted = score(train, lookback, carry)
        print(f"   {str(lookback) + ' min':<12}{carry:>+11.2f}{fitted:>19.4f}{score(test, lookback, carry):>17.4f}")
        if fitted < best[2]:
            best = (lookback, carry, fitted)
    lookback, carry, _ = best

    print(f"\n   Chosen: last {lookback} min, carry {carry:+.2f}. Accuracy on the later markets (lower is better):")
    print(f"   {'forecast':<28}{'Brier':>8}{'log loss':>10}")
    forecasts = [
        ("model without trend", [(r.probability(scale), r.base.outcome) for r in test]),
        ("model with trend", [(r.probability(scale, lookback, carry), r.base.outcome) for r in test]),
        ("Kalshi market price", [(r.mid, r.base.outcome) for r in test]),
    ]
    for name, pairs in forecasts:
        print(f"   {name:<28}{brier(pairs):>8.4f}{log_loss(pairs):>10.4f}")

    # Does the Kalshi price itself trend? If its last move predicted the result beyond
    # the current price, the price would be slow to adjust.
    followers = [(r.mid - r.prev_mid, r.base.outcome - r.mid) for r in test if r.prev_mid is not None]
    n = len(followers)
    mx, my = sum(x for x, _ in followers) / n, sum(y for _, y in followers) / n
    sxx = sum((x - mx) ** 2 for x, _ in followers)
    beta = sum((x - mx) * (y - my) for x, y in followers) / sxx
    resid = math.sqrt(sum((y - my - beta * (x - mx)) ** 2 for x, y in followers) / (n - 2))
    print(f"\n   Kalshi's own price trend: after the price rose 1c in a minute, the result came in "
          f"{beta:+.2f}c versus the new price")
    print(f"   (t-stat {beta / (resid / math.sqrt(sxx)):.2f}, treating minutes as independent, which flatters it)\n")
    return lookback, carry


# ---------- trading helpers ----------

Rule = Callable[[Row], "str | None"]


def run_rule(rows: list[Row], rule: Rule, delayed: bool = True) -> list[Trade]:
    """One trade per market, the first time the rule fires; held to settlement.

    delayed=True fills at the quote one minute after the signal, the realistic case
    for minute data. delayed=False fills at the quote that produced the signal.
    """
    trades, traded = [], set()
    for r in rows:
        b = r.base
        if b.ticker in traded or b.seconds_left < 120:
            continue
        side = rule(r)
        if side is None:
            continue
        if delayed:
            if b.next_bid is None or b.next_ask is None or not 0 < b.next_bid < b.next_ask < 1:
                continue
            price = b.next_ask if side == "yes" else 1 - b.next_bid
        else:
            price = b.yes_ask if side == "yes" else 1 - b.yes_bid
        traded.add(b.ticker)
        trades.append(Trade(b.ticker, b.close_ts, side, price, taker_fee(CONTRACTS, price),
                            won=(b.outcome == 1) == (side == "yes")))
    return trades


def gap_rule(prob: Callable[[Row], float], margin: float, when: Callable[[Row], bool] = lambda r: True) -> Rule:
    """Buy the side the forecast says is underpriced by at least `margin` after fees."""
    def rule(r: Row) -> str | None:
        if not when(r):
            return None
        p, b = prob(r), r.base
        edge_yes = p - b.yes_ask - taker_fee(CONTRACTS, b.yes_ask) / CONTRACTS
        edge_no = b.yes_bid - p - taker_fee(CONTRACTS, 1 - b.yes_bid) / CONTRACTS
        if max(edge_yes, edge_no) < margin:
            return None
        return "yes" if edge_yes >= edge_no else "no"
    return rule


def report(title: str, rules: list[tuple[str, Rule]], train: list[Row], test: list[Row]) -> None:
    print(title)
    header = (f"   {'rule':<34}{'markets':>9}{'trades':>8}{'won':>6}{'profit $':>10}{'c/contract':>12}{'t-stat':>8}")
    for label, rows in (("earlier markets (rules were chosen knowing these)", train), ("later markets (unseen)", test)):
        markets = len({r.base.ticker for r in rows})
        print(f"   {label}")
        print(header)
        for name, rule in rules:
            trades = run_rule(rows, rule)
            if not trades:
                print(f"   {name:<34}{markets:>9}{0:>8}")
                continue
            pnls = [t.pnl for t in trades]
            n, total = len(pnls), sum(pnls)
            mean = total / n
            sd = math.sqrt(sum((x - mean) ** 2 for x in pnls) / (n - 1)) if n > 1 else 0.0
            t = mean / (sd / math.sqrt(n)) if sd else 0.0
            print(f"   {name:<34}{markets:>9}{n:>8}{sum(t_.won for t_ in trades) / n:>6.0%}{total:>10.2f}"
                  f"{mean / CONTRACTS * 100:>12.2f}{t:>8.2f}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default="data/history.sqlite")
    args = parser.parse_args()

    rows = load_rows(args.db)
    train, test = split(rows)
    scale = fit_vol_scale([r.base for r in train])
    print(f"{len({r.base.ticker for r in rows})} markets; fitted on {len({r.base.ticker for r in train})} earlier, "
          f"tested on {len({r.base.ticker for r in test})} later; {CONTRACTS} contracts per trade, fees included\n")

    lookback, carry = trend_model(train, test, scale)

    def plain(r: Row) -> float:
        return r.probability(scale)

    def trending(r: Row) -> float:
        return r.probability(scale, lookback, carry)

    report("2. Trading the trend model's disagreement with the quote (filled one minute later)",
           [(f"no trend, edge {m * 100:.0f}c", gap_rule(plain, m)) for m in (0.04, 0.08)]
           + [(f"with trend, edge {m * 100:.0f}c", gap_rule(trending, m)) for m in (0.04, 0.08)],
           train, test)

    def spike(r: Row) -> bool:          # the last five minutes were at least twice as wild as usual
        return r.short_vol is not None and r.short_vol >= 2.0 * r.base.vol

    def calm(r: Row) -> bool:
        return r.short_vol is not None and r.short_vol <= 0.5 * r.base.vol

    def jump(r: Row) -> float:          # last minute's move in units of a normal one-minute move
        return r.moves[1] / (r.base.vol * math.sqrt(60.0))

    def late(r: Row) -> bool:
        return 120 <= r.base.seconds_left <= 300

    def follow_jump(r: Row) -> str | None:
        return ("yes" if jump(r) > 0 else "no") if abs(jump(r)) >= 2.5 else None

    def fade_jump(r: Row) -> str | None:
        return ("no" if jump(r) > 0 else "yes") if abs(jump(r)) >= 2.5 else None

    def favourite(r: Row) -> str | None:
        if late(r) and r.mid >= 0.85:
            return "yes"
        if late(r) and r.mid <= 0.15:
            return "no"
        return None

    def longshot(r: Row) -> str | None:
        side = favourite(r)
        return None if side is None else ("no" if side == "yes" else "yes")

    report("3. Waiting for special situations (filled one minute after the signal)", [
        ("volatility spike + 4c edge", gap_rule(plain, 0.04, spike)),
        ("very calm market + 4c edge", gap_rule(plain, 0.04, calm)),
        ("sudden jump: follow it", follow_jump),
        ("sudden jump: bet on a reversal", fade_jump),
        ("last 2-5 min + 6c edge", gap_rule(plain, 0.06, late)),
        ("last 2-5 min: back the favourite", favourite),
        ("last 2-5 min: back the longshot", longshot),
    ], train, test)

    print("c/contract is average profit in cents per contract after fees. To count, a rule needs a")
    print("t-stat above about 2 on the later markets and a profit on the earlier ones as well.")


if __name__ == "__main__":
    main()
