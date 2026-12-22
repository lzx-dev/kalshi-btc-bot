import unittest

from maker_sim import best_prices, trade_ranges
from trades import summarise


def trade(second, price, count, side, block=False):
    return {"created_time": f"2026-12-09T00:00:{second:02d}.250000Z", "yes_price_dollars": f"{price:.4f}",
            "count_fp": f"{count:.2f}", "taker_outcome_side": side, "is_block_trade": block, "trade_id": object()}


class SummariseTest(unittest.TestCase):
    def test_sides_are_kept_apart_within_a_second(self):
        seconds, total = summarise([trade(5, 0.52, 10, "yes"), trade(5, 0.54, 5, "yes"),
                                    trade(5, 0.50, 7, "no"), trade(6, 0.49, 1, "no")])
        first = min(seconds)
        self.assertEqual(seconds[first], [15.0, 0.52, 0.54, 7.0, 0.50, 0.50])
        self.assertEqual(seconds[first + 1], [0.0, None, None, 1.0, 0.49, 0.49])
        self.assertEqual(total, 23.0)

    def test_block_trades_count_as_volume_but_not_as_prices(self):
        seconds, total = summarise([trade(5, 0.10, 1000, "yes", block=True)])
        self.assertEqual(seconds, {})
        self.assertEqual(total, 1000.0)


class BestPricesTest(unittest.TestCase):
    def test_best_bid_and_ask_from_an_order_book(self):
        yes_bids = [["0.2900", "10247.39"], ["0.3000", "9983.51"], ["0.3100", "3005.47"]]
        no_bids = [["0.6600", "5672.89"], ["0.6700", "6648.53"], ["0.6800", "12940.78"]]
        self.assertEqual(best_prices(yes_bids, no_bids), (0.31, 0.32))
        self.assertEqual(best_prices([], no_bids), (None, 0.32))


class TradeRangesTest(unittest.TestCase):
    def test_only_whole_seconds_between_snapshots_count(self):
        # Snapshots at 100.3 and 105.3: our orders are live during seconds 101 to 104.
        seconds = {100: (0.40, 0.60), 101: (0.47, None), 104: (None, 0.53), 105: (0.30, 0.70)}
        lows, highs = trade_ranges(seconds, [100.3, 105.3], 5.0)
        self.assertEqual((lows[0], highs[0]), (0.47, 0.53))

    def test_a_gap_in_snapshots_does_not_stretch_the_order(self):
        seconds = {130: (0.30, 0.70)}
        lows, highs = trade_ranges(seconds, [100.0, 160.0], 5.0)
        self.assertEqual((lows[0], highs[0]), (None, None))


if __name__ == "__main__":
    unittest.main()
