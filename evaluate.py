"""Score the fair-price model against how past markets actually resolved.

Answers two questions on history downloaded by backfill.py:
  1. Calibration - when the model says 70%, does YES happen about 70% of the time?
  2. Skill - is the model's forecast better or worse than Kalshi's own market price?

The volatility scale is fitted on the earlier 70% of markets and everything is
reported on the later 30%, which the fit never saw.

    python evaluate.py
"""

from __future__ import annotations

import argparse
import math

from dataset import Minute, load_minutes, quoted, split_by_time

VOL_SCALES = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0]


def log_loss(pairs: list[tuple[float, int]]) -> float:
    eps = 1e-4
    return -sum(math.log(min(max(p, eps), 1 - eps)) if y else math.log(min(max(1 - p, eps), 1 - eps))
                for p, y in pairs) / len(pairs)


def brier(pairs: list[tuple[float, int]]) -> float:
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def fit_vol_scale(rows: list[Minute]) -> float:
    """Pick the volatility multiplier that makes the model's probabilities most accurate."""
    return min(VOL_SCALES, key=lambda k: log_loss([(r.probability(k), r.outcome) for r in rows]))


def calibration_table(pairs: list[tuple[float, int]], buckets: int = 10) -> list[tuple[str, int, float, float]]:
    table = []
    for b in range(buckets):
        lo, hi = b / buckets, (b + 1) / buckets
        group = [(p, y) for p, y in pairs if lo <= p < hi or (b == buckets - 1 and p == 1.0)]
        if group:
            table.append((f"{lo:.0%}-{hi:.0%}", len(group),
                          sum(p for p, _ in group) / len(group), sum(y for _, y in group) / len(group)))
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default="data/history.sqlite")
    args = parser.parse_args()

    rows = [r for r in load_minutes(args.db) if quoted(r)]
    train, test = split_by_time(rows)
    scale = fit_vol_scale(train)
    print(f"{len({r.ticker for r in rows})} markets, {len(rows)} market-minutes with a real quote")
    print(f"fit on {len({r.ticker for r in train})} earlier markets, tested on {len({r.ticker for r in test})} later ones")
    print(f"fitted volatility scale: {scale:.2f} (1.00 means the raw estimate was already right)\n")

    model = [(r.probability(scale), r.outcome) for r in test]
    raw = [(r.probability(1.0), r.outcome) for r in test]
    market = [((r.yes_bid + r.yes_ask) / 2, r.outcome) for r in test]
    coin = [(0.5, r.outcome) for r in test]

    print("Forecast accuracy on the test markets (lower is better)")
    print(f"  {'forecast':<28}{'Brier':>8}{'log loss':>10}")
    for name, pairs in [("always 50%", coin), ("model, raw volatility", raw),
                        ("model, fitted volatility", model), ("Kalshi market price", market)]:
        print(f"  {name:<28}{brier(pairs):>8.4f}{log_loss(pairs):>10.4f}")

    print("\nCalibration of the fitted model on the test markets")
    print(f"  {'model says':<12}{'minutes':>8}{'avg forecast':>14}{'YES happened':>14}")
    for label, n, avg_p, freq in calibration_table(model):
        print(f"  {label:<12}{n:>8}{avg_p:>14.1%}{freq:>14.1%}")

    print("\nAccuracy by time left (Brier score, test markets)")
    print(f"  {'minutes left':<14}{'model':>8}{'market':>8}")
    for lo, hi in [(11, 14), (6, 10), (3, 5), (1, 2)]:
        idx = [i for i, r in enumerate(test) if lo * 60 <= r.seconds_left <= hi * 60]
        if idx:
            print(f"  {f'{lo}-{hi}':<14}{brier([model[i] for i in idx]):>8.4f}{brier([market[i] for i in idx]):>8.4f}")

    gaps = [abs(m[0] - k[0]) for m, k in zip(model, market)]
    print(f"\nAverage gap between model and market price: {sum(gaps) / len(gaps) * 100:.1f} cents")


if __name__ == "__main__":
    main()
