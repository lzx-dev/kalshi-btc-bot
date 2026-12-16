"""Fair-price model for Kalshi's "BTC up in the next 15 minutes?" markets.

A market resolves YES when the 60-second average of the BRTI index just before
the close is at or above the strike (the same average taken just before the open).

The baseline treats BTC as a driftless random walk: given the current price, the
strike, the time left and how volatile BTC has been, it returns the probability
of finishing at or above the strike. Everything here is a pure function.
"""

from __future__ import annotations

import math

SETTLEMENT_WINDOW = 60.0   # seconds of prices averaged into the settlement value
TAKER_FEE_RATE = 0.07      # Kalshi "quadratic" fee: 0.07 x contracts x p x (1 - p), takers only


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def effective_seconds(seconds_left: float) -> float:
    """Random-walk time that still matters, allowing for the settlement average.

    Averaging the last 60 one-second prices removes two thirds of that minute's
    variance, so with more than a minute left the effective time is (left - 40s).
    Inside the last minute part of the average is already fixed; this function
    then returns the variance-equivalent time of the part still to come.
    """
    w = SETTLEMENT_WINDOW
    if seconds_left >= w:
        return seconds_left - w + w / 3.0
    if seconds_left <= 0:
        return 0.0
    return seconds_left ** 3 / (3.0 * w * w)


def fair_probability(spot: float, strike: float, seconds_left: float, vol_per_sqrt_sec: float) -> float:
    """Probability that the settlement value ends at or above the strike.

    spot: current BTC price on the settlement index's scale
    vol_per_sqrt_sec: standard deviation of log returns per square-root second
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("prices must be positive")
    spread = vol_per_sqrt_sec * math.sqrt(effective_seconds(seconds_left))
    if spread <= 0:
        return 1.0 if spot >= strike else 0.0
    return normal_cdf(math.log(spot / strike) / spread)


def fair_probability_in_window(spot: float, strike: float, observed_sum: float, observed_count: int,
                               vol_per_sqrt_sec: float) -> float:
    """Same probability once the settlement minute has started and part of the average is known.

    observed_sum / observed_count: total and number of the one-second index prices already
    published inside the 60-second settlement window. The remaining prices must average
    at least (60 x strike - observed_sum) / remaining for the market to resolve YES.
    """
    remaining = int(SETTLEMENT_WINDOW) - observed_count
    if remaining <= 0:
        return 1.0 if observed_sum / SETTLEMENT_WINDOW >= strike else 0.0
    needed = (SETTLEMENT_WINDOW * strike - observed_sum) / remaining
    if needed <= 0:
        return 1.0
    # Variance of the average of the next `remaining` random-walk prices, in seconds.
    n = remaining
    spread = vol_per_sqrt_sec * math.sqrt((n + 1) * (2 * n + 1) / (6.0 * n))
    if spread <= 0:
        return 1.0 if spot >= needed else 0.0
    return normal_cdf(math.log(spot / needed) / spread)


def ewma_volatility(closes: list[float], step_seconds: float = 60.0, halflife_steps: float = 30.0) -> float | None:
    """Volatility per square-root second from evenly spaced closes, recent moves weighted more.

    closes: oldest first. Returns None when there are too few prices to estimate from.
    """
    if len(closes) < 10:
        return None
    decay = 0.5 ** (1.0 / halflife_steps)
    weighted, total, weight = 0.0, 0.0, 1.0
    for prev, cur in zip(reversed(closes[:-1]), reversed(closes[1:])):   # newest return first
        if prev > 0 and cur > 0:
            r = math.log(cur / prev)
            weighted += weight * r * r
            total += weight
        weight *= decay
    if total <= 0:
        return None
    return math.sqrt(weighted / total / step_seconds)


def taker_fee(contracts: float, price: float) -> float:
    """Kalshi's fee in dollars for taking `contracts` at `price`, rounded up to the cent."""
    return math.ceil(TAKER_FEE_RATE * contracts * price * (1.0 - price) * 100.0 - 1e-9) / 100.0
