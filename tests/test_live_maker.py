import base64
import unittest

from live_maker import Limits, allowed_sides, choose_quotes


class RiskTest(unittest.TestCase):
    def test_unmatched_position_is_capped(self):
        limits = Limits(clip=1, net_cap=5, side_cap=10)
        self.assertEqual(allowed_sides(0, 0, limits), (True, True))
        self.assertEqual(allowed_sides(5, 0, limits), (False, True))    # 5 YES unmatched: only NO may be bought
        self.assertEqual(allowed_sides(2, 7, limits), (True, False))

    def test_each_side_is_capped_even_when_matched(self):
        limits = Limits(clip=1, net_cap=5, side_cap=10)
        self.assertEqual(allowed_sides(10, 10, limits), (False, False))
        self.assertEqual(allowed_sides(10, 8, limits), (False, True))


class QuoteTest(unittest.TestCase):
    def quotes(self, fair=0.50, bid=0.49, ask=0.51, left=600.0, elapsed=300.0, center="both"):
        return choose_quotes(fair, bid, ask, 0.03, left, elapsed, 5.0, center)

    def test_quotes_sit_either_side_of_fair_value(self):
        self.assertEqual(self.quotes()[:2], (0.47, 0.53))

    def test_model_alone_never_moves_an_order_closer_to_the_market(self):
        # Model says 56%, market 49/51. Around fair value alone we would bid 50c, the best bid in the market.
        self.assertEqual(self.quotes(fair=0.56, center="fair")[:2], (0.50, 0.59))
        # Guarded: buy 3c under the lower estimate (the market's 50c), sell 3c over the higher (our 56c).
        self.assertEqual(self.quotes(fair=0.56)[:2], (0.47, 0.59))
        self.assertEqual(self.quotes(fair=0.44)[:2], (0.41, 0.53))

    def test_never_crosses_the_market(self):
        buy, sell, _ = self.quotes(fair=0.60, bid=0.49, ask=0.51)
        self.assertLess(buy, 0.51)
        self.assertGreater(sell, 0.49)

    def test_stands_aside_near_the_open_and_the_close(self):
        self.assertEqual(self.quotes(elapsed=10.0)[:2], (None, None))
        self.assertEqual(self.quotes(left=64.0)[:2], (None, None))     # an order placed now would rest into the last minute
        self.assertNotEqual(self.quotes(left=66.0)[:2], (None, None))

    def test_stands_aside_without_a_clean_market_or_when_the_model_disagrees(self):
        self.assertEqual(self.quotes(fair=None)[:2], (None, None))
        self.assertEqual(self.quotes(bid=None)[:2], (None, None))
        self.assertEqual(self.quotes(bid=0.30, ask=0.60)[:2], (None, None))
        self.assertEqual(self.quotes(fair=0.80)[:2], (None, None))

    def test_no_orders_at_extreme_prices(self):
        buy, sell, _ = self.quotes(fair=0.04, bid=0.03, ask=0.05)
        self.assertIsNone(buy)
        self.assertEqual(sell, 0.07)


class SigningTest(unittest.TestCase):
    """Signs with keys generated on the spot; no real key is involved."""

    def setUp(self):
        try:
            import cryptography  # noqa: F401
        except ImportError:
            self.skipTest("cryptography is not installed")

    def signer(self, key):
        import tempfile
        from cryptography.hazmat.primitives import serialization
        from live_maker import Signer

        with tempfile.NamedTemporaryFile(suffix=".pem") as f:
            f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
            f.flush()
            return Signer("test-key-id", f.name)

    def test_rsa_signature_covers_time_method_and_path_without_query(self):
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding, rsa

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        headers = self.signer(key).headers("GET", "/trade-api/v2/portfolio/fills?ticker=X")
        message = (headers["KALSHI-ACCESS-TIMESTAMP"] + "GET/trade-api/v2/portfolio/fills").encode()
        key.public_key().verify(base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"]), message,
                                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
                                hashes.SHA256())
        self.assertEqual(headers["KALSHI-ACCESS-KEY"], "test-key-id")
        self.assertEqual(len(headers["KALSHI-ACCESS-TIMESTAMP"]), 13)   # milliseconds

    def test_ed25519_keys_work_too(self):
        from cryptography.hazmat.primitives.asymmetric import ed25519

        key = ed25519.Ed25519PrivateKey.generate()
        headers = self.signer(key).headers("POST", "/trade-api/v2/portfolio/events/orders")
        message = (headers["KALSHI-ACCESS-TIMESTAMP"] + "POST/trade-api/v2/portfolio/events/orders").encode()
        key.public_key().verify(base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"]), message)


if __name__ == "__main__":
    unittest.main()
