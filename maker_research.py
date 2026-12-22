"""Why the market-making simulation loses, and whether simple changes fix it.

Uses the collector's 5-second order books and the real trades from trades.py
(the same inputs maker_sim.py --collector --trades uses), plus the log of the
live test when there is one.

  1. Fill check: for each order the live test placed, did real trades print at
     or through its price while it rested, and was it filled? This says which of
     the simulator's two fill rules is closer to the truth.
  2. Where the losses come from: the baseline strategy's fills split by time
     left, by how model and market disagreed, by the move just before the fill
     and by whether the fill added to the open position.
  3. Variants: smaller position cap, quotes shifted against the open position,
     standing aside after fast moves, blending the model with the market price,
     quoting only part of the 15 minutes.
  4. Speed (needs --spot-seconds from spot_history.py): the same baseline with
     fair value computed from a Coinbase price that is 0, 1, 2 ... seconds old
     when the orders go out.

To keep the comparison honest the variants were fixed before looking at results;
choose on the earlier 60% of markets and confirm on the later 40%.

    python maker_research.py --collector data/kalshi_btc.sqlite --trades data/trades.sqlite \\
        --live data/live_maker.sqlite --spot-seconds data/spot_seconds.sqlite
"""

from __future__ import annotations

import argparse
import bisect
import copy
import math
import sqlite3
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone

from maker_sim import BASIS_WINDOW_MARKETS, CLIP, QUOTE_FROM, VOL_WINDOW_MINUTES, Path, load_collector, quote_prices, t_stat
from model import ewma_volatility, fair_probability

EPS = 1e-9


@dataclass
class Variant:
    name: str
    offset: float = 0.03      # distance of each order from the centre
    weight: float = 1.0       # centre = weight * our fair value + (1 - weight) * market mid
    guard: bool = False       # buy below both fair value and mid, sell above both
    cap: int = 10             # largest unmatched position, in fills
    skew: float = 0.0         # dollars the centre moves away from each unmatched fill we hold
    pause: float = 0.0        # stand aside when the mid moved more than this in the last 15 seconds
    earliest: float = 900.0   # quote only with at most this many seconds left
    latest: float = 60.0      # orders are gone this many seconds before the close
    max_gap: float = 1.0      # stand aside when fair value and mid differ by more than this


@dataclass
class SimFill:
    side: str                 # "yes" or "no"
    price: float              # YES price
    left: float               # seconds to the close
    gap: float                # fair - mid, signed so that positive means the model agreed with our trade
    move: float               # mid change over the 15 seconds before, positive = towards our order
    adds: bool                # the fill increased the unmatched position
    markout: float | None     # per contract, against the mid a minute later
    result: float             # per contract, at settlement


def simulate(paths: list[Path], v: Variant, rule: str) -> list[list[SimFill]]:
    slack = EPS if rule == "touch" else -EPS
    out = []
    for p in paths:
        fills, net, n = [], 0, len(p.ts)     # net: YES fills minus NO fills
        for i in range(n):
            left = p.close_ts - p.ts[i]
            if left > min(900 - QUOTE_FROM, v.earliest) or left - p.step < v.latest:
                continue
            if p.bid[i] is None or p.fair[i] is None:
                continue
            mid, fair = p.mid(i), p.fair[i]
            if abs(fair - mid) > v.max_gap:
                continue
            before = p.mid(i - 3) if i >= 3 and p.ts[i] - p.ts[i - 3] < 25 else None
            if v.pause and (before is None or abs(mid - before) > v.pause):
                continue
            low_centre = high_centre = v.weight * fair + (1 - v.weight) * mid
            if v.guard:
                low_centre, high_centre = min(fair, mid), max(fair, mid)
            shift = v.skew * net
            buy = quote_prices(low_centre - shift, v.offset, p.bid[i], p.ask[i])[0]
            sell = quote_prices(high_centre - shift, v.offset, p.bid[i], p.ask[i])[1]
            bought = p.low[i] is not None and p.low[i] <= buy + slack and 0.02 <= buy <= 0.98 and net < v.cap
            sold = p.high[i] is not None and p.high[i] >= sell - slack and 0.02 <= sell <= 0.98
            if not (bought or sold):
                continue
            later = None
            j = bisect.bisect_left(p.ts, p.ts[i] + 60)
            if j < n and p.bid[j] is not None and p.ts[j] - p.ts[i] < 75:
                later = p.mid(j)
            move = 0.0 if before is None else mid - before
            if bought:
                fills.append(SimFill("yes", buy, left, fair - mid, -move, net >= 0,
                                     None if later is None else later - buy, p.outcome - buy))
                net += 1
            if sold and -net < v.cap:
                fills.append(SimFill("no", sell, left, mid - fair, move, net <= 0,
                                     None if later is None else sell - later, sell - p.outcome))
                net -= 1
        out.append(fills)
    return out


def summary(per_market: list[list[SimFill]]) -> tuple[int, float, float, float, float]:
    """fills, result per contract (cents), markout (cents), profit $, t-stat across markets."""
    pnls = [sum(f.result for f in fills) * CLIP for fills in per_market]
    fills = [f for group in per_market for f in group]
    marks = [f.markout for f in fills if f.markout is not None]
    count = len(fills)
    return (count, sum(pnls) / (count * CLIP) * 100 if count else 0.0,
            sum(marks) / len(marks) * 100 if marks else 0.0, sum(pnls), t_stat(pnls))


# ---------- 1. fill check against the live test ----------

def fill_check(live_path: str, trades_path: str) -> None:
    print("1. Fill check: what happened to the orders of the live test")
    live = sqlite3.connect(f"file:{live_path}?mode=ro", uri=True)
    tdb = sqlite3.connect(f"file:{trades_path}?mode=ro", uri=True)
    ended = {oid: ts for oid, ts in live.execute(
        "SELECT order_id, min(ts) FROM actions WHERE mode = 'live' AND action = 'cancel' AND order_id != '' GROUP BY 1")}
    filled = {oid: ts for oid, ts in live.execute("SELECT order_id, min(ts) FROM fills GROUP BY 1")}
    have = {t for (t,) in tdb.execute("SELECT ticker FROM trade_markets")}
    seconds: dict[str, dict[int, tuple]] = {}
    counts: dict[tuple[str, bool], int] = {}
    missing = 0
    for ts, ticker, side, price, oid in live.execute(
            "SELECT ts, ticker, side, price, order_id FROM actions WHERE mode = 'live' AND action = 'place' AND order_id != ''"):
        end = filled.get(oid) or ended.get(oid)
        if ticker not in have or end is None:
            missing += 1
            continue
        if ticker not in seconds:
            seconds[ticker] = {s: (sold, bought) for s, sold, bought in tdb.execute(
                "SELECT ts, no_low, yes_high FROM trade_seconds WHERE ticker = ?", (ticker,))}
        kind = "no trade at our price"
        for second in range(math.floor(ts), math.floor(end) + 1):     # includes the partly covered first and last second
            sold, bought = seconds[ticker].get(second, (None, None))
            at = sold if side == "bid" else bought
            if at is None:
                continue
            beyond = at < price - EPS if side == "bid" else at > price + EPS
            reached = abs(at - price) <= EPS
            if beyond:
                kind = "traded through our price"
            elif reached and kind != "traded through our price":
                kind = "traded at our price only"
        counts[(kind, oid in filled)] = counts.get((kind, oid in filled), 0) + 1
    if not counts:
        print(f"   no live orders with downloaded trades yet ({missing} orders waiting for trade data)\n")
        return
    print(f"   {'while the order rested, takers...':<36}{'orders':>8}{'filled':>8}{'share filled':>14}")
    for kind in ("traded through our price", "traded at our price only", "no trade at our price"):
        yes, no = counts.get((kind, True), 0), counts.get((kind, False), 0)
        share = f"{100 * yes / (yes + no):.0f}%" if yes + no else "-"
        print(f"   {kind:<36}{yes + no:>8}{yes:>8}{share:>14}")
    print(f"   ({missing} orders left out: no trade data yet, or neither cancelled nor filled)")
    print("   The simulator's certain rule fills only the first row; its optimistic rule fills the first two.\n")


# ---------- 2. where the losses come from ----------

def breakdown(paths: list[Path]) -> None:
    base = Variant("baseline")
    fills = [f for group in simulate(paths, base, "trade") for f in group]
    print(f"2. Where the baseline's losses come from (3c either side of fair value, certain fills, {len(fills)} fills)")
    print("   cents per contract; 'a minute later' is far less noisy than 'at settlement'")

    def table(title: str, groups: list[tuple[str, callable]]) -> None:
        print(f"   {title}")
        for label, test in groups:
            chosen = [f for f in fills if test(f)]
            marks = [f.markout for f in chosen if f.markout is not None]
            if not chosen:
                continue
            print(f"     {label:<44}{len(chosen):>7} fills{sum(marks) / max(len(marks), 1) * 100:>8.2f}c a minute later"
                  f"{sum(f.result for f in chosen) / len(chosen) * 100:>8.2f}c at settlement")

    table("time left when filled", [
        ("more than 10 minutes", lambda f: f.left > 600),
        ("5 to 10 minutes", lambda f: 300 < f.left <= 600),
        ("1 to 5 minutes", lambda f: f.left <= 300)])
    table("our model against the market's mid-price", [
        ("model liked the trade 3c+ more than market", lambda f: f.gap >= 0.03),
        ("model liked it 1c to 3c more", lambda f: 0.01 <= f.gap < 0.03),
        ("within 1c", lambda f: abs(f.gap) < 0.01),
        ("model liked it less than the market", lambda f: f.gap <= -0.01)])
    table("market move in the 15 seconds before the fill", [
        ("moved 3c+ towards our order (falling knife)", lambda f: f.move >= 0.03),
        ("moved 1c to 3c towards our order", lambda f: 0.01 <= f.move < 0.03),
        ("flat (under 1c)", lambda f: abs(f.move) < 0.01),
        ("moved away from our order", lambda f: f.move <= -0.01)])
    table("effect on the open position", [
        ("added to the unmatched position", lambda f: f.adds),
        ("completed a pair", lambda f: not f.adds)])
    print()


# ---------- 3. variants ----------

VARIANTS = [
    Variant("baseline: 3c around fair value, cap 10"),
    Variant("2c", offset=0.02),
    Variant("5c", offset=0.05),
    Variant("cap 5", cap=5),
    Variant("cap 2", cap=2),
    Variant("cap 1 (always alternate sides)", cap=1),
    Variant("shift 0.5c per open fill", skew=0.005),
    Variant("shift 1c per open fill", skew=0.01),
    Variant("shift 2c per open fill", skew=0.02),
    Variant("shift 1c per open fill, cap 5", skew=0.01, cap=5),
    Variant("pause after a 2c move in 15s", pause=0.02),
    Variant("pause after a 4c move in 15s", pause=0.04),
    Variant("centre half model, half market", weight=0.5),
    Variant("centre quarter model", weight=0.25),
    Variant("outside both model and market", guard=True),
    Variant("only when model and market within 3c", max_gap=0.03),
    Variant("first 10 minutes only", latest=300.0),
    Variant("last 5 minutes only", earliest=300.0),
    Variant("shift 1c + pause 2c", skew=0.01, pause=0.02),
    Variant("shift 1c + pause 2c + half model", skew=0.01, pause=0.02, weight=0.5),
    Variant("shift 2c + pause 2c + cap 5, 5c", skew=0.02, pause=0.02, cap=5, offset=0.05),
]


def variants(paths: list[Path]) -> None:
    cut = int(len(paths) * 0.6)
    print(f"3. Variants ({len(paths)} markets; earlier {cut}, later {len(paths) - cut}); profit in $ for 10 contracts per fill")
    print(f"   {'':<40}{'-------- certain fills --------':>44}{'---- optimistic fills ----':>30}")
    print(f"   {'variant':<40}{'fills':>7}{'c/contract':>11}{'1 min':>8}{'all $':>9}{'t':>6}{'early t':>8}{'late t':>7}"
          f"{'all $':>10}{'t':>6}{'late t':>7}")
    for v in VARIANTS:
        sure = simulate(paths, v, "trade")
        hope = simulate(paths, v, "touch")
        count, each, mark, total, t = summary(sure)
        _, _, _, total_hope, t_hope = summary(hope)
        print(f"   {v.name:<40}{count:>7}{each:>10.2f}c{mark:>7.2f}c{total:>9.0f}{t:>6.2f}"
              f"{summary(sure[:cut])[4]:>8.2f}{summary(sure[cut:])[4]:>7.2f}"
              f"{total_hope:>10.0f}{t_hope:>6.2f}{summary(hope[cut:])[4]:>7.2f}")
    print("\n   A variant counts only if its certain-fill t-stat is above 2 on all markets and stays clearly positive")
    print("   on the later markets. With this many variants tried, one or two will look good by luck alone.")


# ---------- day by day ----------

def by_day(paths: list[Path]) -> None:
    """How much the baseline's result moves from one day to the next (days in UTC)."""
    print("\nDay by day: baseline, 3c either side of fair value; profit in $ for 10 contracts per fill")
    print(f"   {'day':<12}{'markets':>8}{'fills':>7}{'1 min':>8}{'certain $':>11}{'t':>6}{'optimistic $':>14}{'t':>6}")
    days: dict[str, list[Path]] = {}
    for p in paths:
        days.setdefault(datetime.fromtimestamp(p.close_ts - 1, timezone.utc).strftime("%Y-%m-%d"), []).append(p)
    totals = []
    for day, group in sorted(days.items()):
        count, _, mark, total, t = summary(simulate(group, Variant("day"), "trade"))
        _, _, _, total_hope, t_hope = summary(simulate(group, Variant("day"), "touch"))
        totals.append(total / len(group))
        print(f"   {day:<12}{len(group):>8}{count:>7}{mark:>7.2f}c{total:>11.0f}{t:>6.2f}{total_hope:>14.0f}{t_hope:>6.2f}")
    if len(totals) > 2:
        print(f"   per market and day, certain fills: mean ${statistics.mean(totals):.2f}, "
              f"spread between days (sd) ${statistics.stdev(totals):.2f}")


# ---------- 4. speed ----------

def refair(paths: list[Path], collector: str, prices: dict[int, float], lag: int) -> list[Path]:
    """The same markets with fair value from per-second Coinbase prices that are `lag` extra seconds old.

    A decision at time t uses the last trade of the newest complete second before t, minus `lag` seconds.
    """
    seconds = sorted(prices)

    def at(second: int, max_age: int = 20) -> float | None:
        i = bisect.bisect_right(seconds, second) - 1
        return prices[seconds[i]] if i >= 0 and second - seconds[i] <= max_age else None

    vols: dict[int, float | None] = {}

    def vol(minute: int) -> float | None:
        if minute not in vols:
            closes = [c for c in (at(t - 1, 30) for t in range(minute - 60 * VOL_WINDOW_MINUTES, minute + 1, 60))
                      if c is not None]
            vols[minute] = ewma_volatility(closes) if len(closes) > 30 else None
        return vols[minute]

    db = sqlite3.connect(f"file:{collector}?mode=ro", uri=True)
    info = {ticker: (datetime.fromisoformat(opened.replace("Z", "+00:00")).timestamp(), strike)
            for ticker, opened, strike in db.execute(
                "SELECT ticker, open_time, floor_strike FROM markets WHERE floor_strike IS NOT NULL AND open_time IS NOT NULL")}
    db.close()
    out, recent = [], []
    for p in paths:    # already in time order
        opened, strike = info[p.ticker]
        before = [prices[s] for s in range(int(opened) - 60, int(opened)) if s in prices]
        if len(before) >= 30:
            recent.append(strike - sum(before) / len(before))
            del recent[:-BASIS_WINDOW_MARKETS]
        q = copy.copy(p)
        q.fair = []
        basis = statistics.median(recent) if recent else None
        for ts, old in zip(p.ts, p.fair):
            known = math.floor(ts) - 1 - lag
            price, v = at(known), vol(int(ts) - int(ts) % 60)
            usable = old is not None and basis is not None and price is not None and v
            q.fair.append(fair_probability(price + basis, strike, p.close_ts - ts, v) if usable else None)
        out.append(q)
    return out


def speed(paths: list[Path], collector: str, spot_path: str) -> None:
    db = sqlite3.connect(f"file:{spot_path}?mode=ro", uri=True)
    prices = dict(db.execute("SELECT ts, price FROM spot_seconds"))
    db.close()
    first, last = min(prices), max(prices)
    covered = [p for p in paths if first <= p.ts[0] - 3600 and last >= p.close_ts - 60]
    cut = int(len(covered) * 0.6)
    print(f"\n4. Speed: how old the Coinbase price is when orders go out ({len(covered)} markets with per-second prices)")
    print("   baseline strategy; profit in $ for 10 contracts per fill")
    print(f"   {'price age':<34}{'quote':>6}{'fills':>7}{'1 min':>8}{'all $':>9}{'t':>6}{'early t':>8}{'late t':>7}"
          f"{'optimistic $':>14}{'t':>6}{'late t':>7}")

    def rows(label: str, group: list[Path]) -> None:
        for offset in (0.01, 0.03, 0.05):
            v = Variant("speed", offset=offset)
            sure, hope = simulate(group, v, "trade"), simulate(group, v, "touch")
            count, _, mark, total, t = summary(sure)
            _, _, _, total_hope, t_hope = summary(hope)
            print(f"   {label:<34}{offset * 100:>5.0f}c{count:>7}{mark:>7.2f}c{total:>9.0f}{t:>6.2f}"
                  f"{summary(sure[:cut])[4]:>8.2f}{summary(sure[cut:])[4]:>7.2f}{total_hope:>14.0f}{t_hope:>6.2f}"
                  f"{summary(hope[cut:])[4]:>7.2f}")

    rows("collector's own 5-second sample", covered)
    for lag in (0, 1, 2, 3, 5):
        rows(f"per-second price, {lag}s extra delay", refair(covered, collector, prices, lag))
    print("   If speed is what matters, results should fall steadily as the delay grows.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collector", default="data/kalshi_btc.sqlite")
    parser.add_argument("--trades", default="data/trades.sqlite")
    parser.add_argument("--live", help="log of the live test (data/live_maker.sqlite)")
    parser.add_argument("--spot-seconds", help="per-second Coinbase prices from spot_history.py")
    args = parser.parse_args()

    if args.live:
        fill_check(args.live, args.trades)
    paths = load_collector(args.collector, args.trades)
    breakdown(paths)
    variants(paths)
    by_day(paths)
    if args.spot_seconds:
        speed(paths, args.collector, args.spot_seconds)


if __name__ == "__main__":
    main()
