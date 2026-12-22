import unittest

from maker_sim import CLIP, Path, profit, simulate


def flat_market(lows, highs, outcome=1):
    """A market quoted 49/51 with fair value 50%, one decision point every 5 seconds."""
    n = len(lows)
    return Path("TEST", close_ts=900.0, outcome=outcome, step=5.0,
                ts=[100.0 + 5 * i for i in range(n)], bid=[0.49] * n, ask=[0.51] * n, fair=[0.50] * n,
                low=list(lows), high=list(highs))


class MakerSimTest(unittest.TestCase):
    def test_bid_fills_only_when_a_trade_prints_through_it(self):
        # Quoting 3c from fair: YES bid at 47c, YES offer at 53c.
        at_price = simulate([flat_market([0.47], [0.50])], 0.03, "fair", "trade")[0]
        through = simulate([flat_market([0.46], [0.50])], 0.03, "fair", "trade")[0]
        self.assertEqual(at_price, [])
        self.assertEqual([(f.side, f.price) for f in through], [("yes", 0.47)])

    def test_touch_rule_counts_a_trade_at_our_price(self):
        fills = simulate([flat_market([0.47], [0.50])], 0.03, "fair", "touch")[0]
        self.assertEqual([(f.side, f.price) for f in fills], [("yes", 0.47)])

    def test_both_sides_lock_in_the_gap(self):
        market = flat_market([0.46, 0.50], [0.50, 0.54], outcome=0)
        fills = simulate([market], 0.03, "fair", "trade")[0]
        self.assertEqual(sorted(f.side for f in fills), ["no", "yes"])
        # Bought YES at 47c and NO at 47c (sold YES at 53c): 6c per pair whatever the result.
        self.assertAlmostEqual(sum(profit(f, 0) for f in fills), 0.06 * CLIP)
        self.assertAlmostEqual(sum(profit(f, 1) for f in fills), 0.06 * CLIP)

    def test_one_sided_position_is_capped(self):
        market = flat_market([0.40] * 30, [0.50] * 30)
        fills = simulate([market], 0.03, "fair", "trade")[0]
        self.assertEqual(len(fills), 10)   # 10 fills of 10 contracts reach the cap of 100

    def test_snapshot_rule_needs_the_market_to_move_through(self):
        market = flat_market([None, None], [None, None])
        market.bid[1], market.ask[1] = 0.45, 0.47     # next snapshot: the offer has come down to our bid
        fills = simulate([market], 0.03, "fair", "sure")[0]
        self.assertEqual([(f.side, f.price) for f in fills], [("yes", 0.47)])


if __name__ == "__main__":
    unittest.main()
