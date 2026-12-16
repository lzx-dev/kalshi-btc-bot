import math
import unittest

from model import (effective_seconds, ewma_volatility, fair_probability,
                   fair_probability_in_window, taker_fee)


class FairProbabilityTest(unittest.TestCase):
    def test_at_the_strike_is_a_coin_flip(self):
        self.assertAlmostEqual(fair_probability(50_000, 50_000, 600, 1e-4), 0.5)

    def test_above_strike_is_more_likely_and_symmetric(self):
        up = fair_probability(50_100, 50_000, 300, 1e-4)
        down = fair_probability(50_000 ** 2 / 50_100, 50_000, 300, 1e-4)
        self.assertGreater(up, 0.5)
        self.assertAlmostEqual(up + down, 1.0)

    def test_less_time_means_more_certainty(self):
        self.assertGreater(fair_probability(50_050, 50_000, 120, 1e-4),
                           fair_probability(50_050, 50_000, 840, 1e-4))

    def test_no_time_left_is_decided(self):
        self.assertEqual(fair_probability(50_001, 50_000, 0, 1e-4), 1.0)
        self.assertEqual(fair_probability(49_999, 50_000, 0, 1e-4), 0.0)

    def test_worked_example(self):
        # $30 above the strike, 5 minutes left, BTC moving about $15 a minute.
        vol = 15 / 44_400 / math.sqrt(60)
        self.assertAlmostEqual(fair_probability(44_430, 44_400, 300, vol), 0.83, places=2)



class InWindowTest(unittest.TestCase):
    def test_everything_observed_is_decided(self):
        self.assertEqual(fair_probability_in_window(50_000, 50_000, 60 * 50_001, 60, 1e-4), 1.0)
        self.assertEqual(fair_probability_in_window(50_000, 50_000, 60 * 49_999, 60, 1e-4), 0.0)

    def test_prices_already_banked_shift_the_odds(self):
        # 30 prices at 50,100 are in; the last 30 only need to average 49,900.
        banked = fair_probability_in_window(50_000, 50_000, 30 * 50_100, 30, 1e-4)
        behind = fair_probability_in_window(50_000, 50_000, 30 * 49_900, 30, 1e-4)
        self.assertGreater(banked, 0.9)
        self.assertAlmostEqual(banked + behind, 1.0, places=3)

    def test_nothing_observed_matches_the_start_of_the_window(self):
        early = fair_probability_in_window(50_020, 50_000, 0.0, 0, 1e-4)
        self.assertAlmostEqual(early, fair_probability(50_020, 50_000, 60, 1e-4), places=2)

class EffectiveSecondsTest(unittest.TestCase):
    def test_settlement_average_removes_forty_seconds(self):
        self.assertEqual(effective_seconds(900), 860)
        self.assertEqual(effective_seconds(60), 20)

    def test_continuous_and_shrinking_in_the_last_minute(self):
        self.assertAlmostEqual(effective_seconds(59.999), 20, places=2)
        self.assertLess(effective_seconds(30), effective_seconds(45))
        self.assertEqual(effective_seconds(0), 0)


class VolatilityTest(unittest.TestCase):
    def test_constant_returns_recover_their_size(self):
        closes = [100.0]
        for i in range(60):
            closes.append(closes[-1] * math.exp(0.001 if i % 2 else -0.001))
        self.assertAlmostEqual(ewma_volatility(closes), 0.001 / math.sqrt(60), places=9)

    def test_too_little_data(self):
        self.assertIsNone(ewma_volatility([100.0] * 5))


class FeeTest(unittest.TestCase):
    def test_fee_peaks_at_fifty_cents_and_rounds_up(self):
        self.assertEqual(taker_fee(100, 0.50), 1.75)
        self.assertEqual(taker_fee(1, 0.50), 0.02)
        self.assertLess(taker_fee(100, 0.05), taker_fee(100, 0.50))


if __name__ == "__main__":
    unittest.main()
