import random
import unittest

import maker_sim
from maker_research import Variant, simulate
from maker_sim import CLIP, Path, profit


def random_market(rng, n=170):
    mid, bids, asks, fairs, lows, highs = 0.5, [], [], [], [], []
    for _ in range(n):
        mid = min(0.9, max(0.1, mid + rng.uniform(-0.03, 0.03)))
        bid = round(mid - 0.005, 2)
        bids.append(bid)
        asks.append(round(bid + 0.01, 2))
        fairs.append(mid + rng.uniform(-0.04, 0.04))
        lows.append(round(bid - rng.choice([0, 0, 0.01, 0.03, 0.06]), 2) if rng.random() < 0.8 else None)
        highs.append(round(bid + 0.01 + rng.choice([0, 0, 0.01, 0.03, 0.06]), 2) if rng.random() < 0.8 else None)
    return Path("TEST", close_ts=900.0, outcome=rng.choice([0, 1]), step=5.0, ts=[20.0 + 5 * i for i in range(n)],
                bid=bids, ask=asks, fair=fairs, low=lows, high=highs)


class ResearchSimTest(unittest.TestCase):
    def test_baseline_matches_the_main_simulator(self):
        rng = random.Random(7)
        paths = [random_market(rng) for _ in range(40)]
        for rule in ("trade", "touch"):
            for offset in (0.01, 0.03, 0.05):
                old = maker_sim.simulate(paths, offset, "fair", rule)
                new = simulate(paths, Variant("baseline", offset=offset), rule)
                self.assertGreater(sum(len(g) for g in old), 100)
                for p, a, b in zip(paths, old, new):
                    self.assertEqual([(f.side, f.price) for f in a], [(f.side, f.price) for f in b])
                    self.assertAlmostEqual(sum(profit(f, p.outcome) for f in a), sum(f.result for f in b) * CLIP)

    def test_guard_and_mid_weight_match_the_main_simulator(self):
        rng = random.Random(11)
        paths = [random_market(rng) for _ in range(20)]
        for center, variant in (("both", Variant("g", guard=True)), ("mid", Variant("m", weight=0.0))):
            old = maker_sim.simulate(paths, 0.03, center, "trade")
            new = simulate(paths, variant, "trade")
            for a, b in zip(old, new):
                self.assertEqual([(f.side, f.price) for f in a], [(f.side, f.price) for f in b])

    def test_cap_one_alternates_sides(self):
        rng = random.Random(3)
        for fills in simulate([random_market(rng) for _ in range(10)], Variant("c", cap=1), "touch"):
            net = 0
            for f in fills:
                net += 1 if f.side == "yes" else -1
                self.assertLessEqual(abs(net), 1)

    def test_shift_moves_quotes_away_from_the_side_we_hold(self):
        # Flat market at 49/51, fair 50%: after one YES fill at 47c, a 2c shift lowers the next bid to 45c.
        n = 4
        market = Path("T", close_ts=900.0, outcome=1, step=5.0, ts=[100.0 + 5 * i for i in range(n)],
                      bid=[0.49] * n, ask=[0.51] * n, fair=[0.50] * n, low=[0.46, 0.46, 0.44, None], high=[None] * n)
        prices = [f.price for f in simulate([market], Variant("s", skew=0.02), "trade")[0]]
        self.assertEqual(prices, [0.47, 0.45])


if __name__ == "__main__":
    unittest.main()
