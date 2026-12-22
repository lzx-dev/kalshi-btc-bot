"""Quote both sides of the current Kalshi BTC 15-minute market with tiny resting orders.

This is the live version of maker_sim.py, built for a small, supervised test: it
keeps one resting buy order for YES below fair value and one for NO, re-prices
them every few seconds, and holds whatever fills until the market settles.

DRY RUN IS THE DEFAULT. Without --live it places nothing: it only works out the
orders it would have placed and logs them, using public data and no API key.

Live mode trades real money and is deliberately awkward to start:
  * it needs --live, an API key id and a private key file that you put on the machine;
  * it asks you to type LIVE at a terminal, so it cannot be started unattended;
  * orders are post-only (they never take a price) and expire on their own a minute
    before the market closes, even if this program has stopped;
  * it stops when the account is down by --max-loss, when the balance is below
    --min-balance, after --hours, or when a file named STOP appears next to the log;
  * on any exit it cancels its resting orders.

    python live_maker.py                       # dry run
    export KALSHI_API_KEY_ID=...               # live: set these yourself, never in chat
    export KALSHI_PRIVATE_KEY_FILE=~/.kalshi/private_key.pem
    pip install -r requirements-live.txt       # live mode signs requests with the cryptography package
    python live_maker.py --live --hours 24 --max-loss 10

The live order code follows Kalshi's published API but has not been run against
a real account. Watch the first minutes and check the orders on kalshi.com.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import signal
import sqlite3
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from collector import COINBASE_TICKER, USER_AGENT, _num, get_json
from maker_sim import best_prices, guarded_quote_prices, quote_prices
from model import ewma_volatility, fair_probability

PROD_HOST = "https://api.elections.kalshi.com"
DEMO_HOST = "https://demo-api.kalshi.co"
API_PREFIX = "/trade-api/v2"
COINBASE_CANDLES = "https://api.exchange.coinbase.com/products/BTC-USD/candles"

QUOTE_FROM = 30           # seconds after the open before quoting starts
QUOTE_UNTIL = 60          # orders are gone this many seconds before the close
MIN_PRICE, MAX_PRICE = 0.05, 0.95
MAX_SPREAD = 0.10
MAX_DISAGREEMENT = 0.15   # if model and market differ by more than this, something is wrong: stand aside
MAX_SPOT_AGE = 15.0
VOL_WINDOW_MINUTES = 120
BASIS_WINDOW_MARKETS = 8

log = logging.getLogger("live_maker")

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    ts REAL, ticker TEXT, seconds_left REAL, spot REAL, basis REAL, vol REAL, fair REAL,
    bid REAL, ask REAL, buy_price REAL, sell_price REAL, yes_held REAL, no_held REAL, note TEXT
);
CREATE TABLE IF NOT EXISTS actions (
    ts REAL, mode TEXT, ticker TEXT, action TEXT, side TEXT, price REAL, count REAL, order_id TEXT, note TEXT
);
CREATE TABLE IF NOT EXISTS fills (
    fill_id TEXT PRIMARY KEY, ts REAL, ticker TEXT, order_id TEXT, book_side TEXT,
    yes_price REAL, count REAL, is_taker INTEGER, fee REAL
);
CREATE TABLE IF NOT EXISTS balances (ts REAL, available REAL, portfolio REAL);
"""


@dataclass
class Limits:
    clip: float = 1.0          # contracts per order
    net_cap: float = 5.0       # largest unmatched position per market (YES minus NO, or the reverse)
    side_cap: float = 10.0     # most contracts bought on one side of one market
    max_loss: float = 10.0     # stop when the account is down this many dollars
    min_balance: float = 5.0   # stop when less than this is available


def allowed_sides(yes_held: float, no_held: float, limits: Limits) -> tuple[bool, bool]:
    """Whether we may still buy YES / buy NO in this market."""
    buy_yes = yes_held - no_held + limits.clip <= limits.net_cap and yes_held + limits.clip <= limits.side_cap
    buy_no = no_held - yes_held + limits.clip <= limits.net_cap and no_held + limits.clip <= limits.side_cap
    return buy_yes, buy_no


def choose_quotes(fair: float | None, bid: float | None, ask: float | None, offset: float,
                  seconds_left: float, elapsed: float, interval: float,
                  center: str = "both") -> tuple[float | None, float | None, str]:
    """Prices for our YES bid and YES offer (None = no order on that side), and why if we stand aside."""
    if elapsed < QUOTE_FROM:
        return None, None, "market just opened"
    if seconds_left - interval < QUOTE_UNTIL:
        return None, None, "too close to the close"
    if fair is None:
        return None, None, "no fair value"
    if bid is None or ask is None or not 0.0 < bid < ask < 1.0 or ask - bid > MAX_SPREAD:
        return None, None, "no clean market quote"
    if abs(fair - (bid + ask) / 2.0) > MAX_DISAGREEMENT:
        return None, None, "model and market too far apart"
    buy, sell = (guarded_quote_prices if center == "both" else quote_prices)(fair, offset, bid, ask)
    return (buy if MIN_PRICE <= buy <= MAX_PRICE else None,
            sell if MIN_PRICE <= sell <= MAX_PRICE else None, "")


# ---------- reference prices ----------

class Reference:
    """BTC price, volatility and the Coinbase-to-index gap, refreshed as needed."""

    def __init__(self) -> None:
        self.minutes: dict[int, tuple[float, float, float, float]] = {}   # minute start -> open, high, low, close
        self.loaded_minute = 0
        self.vol: float | None = None
        self.basis: float | None = None
        self.basis_for = ""

    def refresh_minutes(self, now: float) -> None:
        minute = int(now) - int(now) % 60
        if minute == self.loaded_minute:
            return
        rows = get_json(COINBASE_CANDLES, {"granularity": 60})   # newest first: time, low, high, open, close, volume
        self.minutes = {int(r[0]): (r[3], r[2], r[1], r[4]) for r in rows}
        closes = [self.minutes[t][3] for t in range(minute - 60 * (VOL_WINDOW_MINUTES + 1), minute, 60)
                  if t in self.minutes]
        self.vol = ewma_volatility(closes) if len(closes) >= VOL_WINDOW_MINUTES // 2 else None
        self.loaded_minute = minute

    def refresh_basis(self, host: str, series: str, market: dict) -> None:
        """The strike is the index averaged over the minute before the open; compare with Coinbase then."""
        if market["ticker"] == self.basis_for:
            return
        page = get_json(f"{host}{API_PREFIX}/markets", {"series_ticker": series, "status": "settled", "limit": 12})
        gaps = []
        for m in [market] + page.get("markets", []):
            strike, opened = _num(m.get("floor_strike")), m.get("open_time")
            candle = self.minutes.get(int(_epoch(opened)) - 60) if opened else None
            if strike and candle:
                gaps.append(strike - sum(candle) / 4.0)
        self.basis = statistics.median(gaps[:BASIS_WINDOW_MARKETS]) if gaps else None
        self.basis_for = market["ticker"]

    @staticmethod
    def spot() -> float | None:
        t = get_json(COINBASE_TICKER, retries=1)
        age = time.time() - _epoch(t["time"]) if t.get("time") else 0.0
        return _num(t.get("price")) if age <= MAX_SPOT_AGE else None


def _epoch(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


# ---------- Kalshi account access (live mode only) ----------

class Signer:
    """Signs requests with the account's private key (RSA-PSS or Ed25519), as Kalshi requires."""

    def __init__(self, key_id: str, key_file: str) -> None:
        from cryptography.hazmat.primitives import serialization   # only needed for live trading

        self.key_id = key_id
        self.key = serialization.load_pem_private_key(Path(key_file).expanduser().read_bytes(), password=None)

    def headers(self, method: str, path: str) -> dict[str, str]:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ed25519, padding

        stamp = str(int(time.time() * 1000))
        message = f"{stamp}{method}{path.split('?')[0]}".encode()
        if isinstance(self.key, ed25519.Ed25519PrivateKey):
            signature = self.key.sign(message)
        else:
            signature = self.key.sign(
                message, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
                hashes.SHA256())
        return {"KALSHI-ACCESS-KEY": self.key_id, "KALSHI-ACCESS-TIMESTAMP": stamp,
                "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode()}


class Account:
    def __init__(self, host: str, signer: Signer) -> None:
        self.host, self.signer = host, signer

    def call(self, method: str, path: str, params: dict | None = None, body: dict | None = None) -> dict:
        full = API_PREFIX + path
        url = self.host + full + ("?" + urllib.parse.urlencode(params) if params else "")
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json", **self.signer.headers(method, full)}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                text = response.read()
                return json.loads(text) if text else {}
        except urllib.error.HTTPError as err:
            detail = err.read().decode(errors="replace")[:300]
            raise RuntimeError(f"Kalshi answered {err.code} to {method} {path}: {detail}") from None

    def money(self) -> tuple[float, float]:
        b = self.call("GET", "/portfolio/balance")
        return float(b["balance_dollars"]), float(b.get("portfolio_value_dollars") or 0.0)

    def fills(self, ticker: str) -> list[dict]:
        return self.call("GET", "/portfolio/fills", {"ticker": ticker, "limit": 1000}).get("fills", [])

    def positions(self, ticker: str) -> list[dict]:
        return self.call("GET", "/portfolio/positions", {"ticker": ticker}).get("market_positions", [])

    def resting(self) -> list[dict]:
        return self.call("GET", "/portfolio/orders", {"status": "resting", "limit": 200}).get("orders", [])

    def place(self, ticker: str, side: str, price: float, count: float, expires: int) -> str:
        """side: "bid" buys YES at price; "ask" sells YES at price, which is buying NO at 1 - price."""
        reply = self.call("POST", "/portfolio/events/orders", body={
            "ticker": ticker, "side": side, "count": f"{count:.2f}", "price": f"{price:.4f}",
            "time_in_force": "good_till_canceled", "expiration_time": expires,
            "post_only": True, "self_trade_prevention_type": "taker_at_cross",
        })
        return reply["order_id"]

    def cancel(self, order_id: str, ticker: str) -> None:
        self.call("DELETE", f"/portfolio/events/orders/{order_id}", {"market_ticker": ticker})


# ---------- the loop ----------

class Maker:
    def __init__(self, args: argparse.Namespace, account: Account | None) -> None:
        self.args, self.account = args, account
        self.mode = "live" if account else "dry"
        self.host = DEMO_HOST if args.demo else PROD_HOST
        self.limits = Limits(args.clip, args.net_cap, args.side_cap, args.max_loss, args.min_balance)
        self.reference = Reference()
        Path(args.db).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(args.db)
        self.db.executescript(SCHEMA)
        self.stop_file = Path(args.db).parent / "STOP"
        self.orders: dict[str, dict] = {}        # side -> {"id", "price", "ticker"}
        self.placed: dict[str, str] = {}         # order id -> side, for every order this run has placed
        self.start_total: float | None = None
        self.stopping = ""

    def act(self, ticker: str, action: str, side: str, price: float | None, order_id: str = "", note: str = "") -> None:
        self.db.execute("INSERT INTO actions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (time.time(), self.mode, ticker, action, side, price, self.limits.clip, order_id, note))
        log.info("%s %s %s %s%s", self.mode, action, side, "" if price is None else f"{price:.2f}", f" ({note})" if note else "")

    def cancel(self, side: str, why: str) -> None:
        order = self.orders.pop(side, None)
        if not order:
            return
        if self.account:
            try:
                self.account.cancel(order["id"], order["ticker"])
            except RuntimeError as err:      # usually: already filled or expired
                why = f"{why}; {err}"
        self.act(order["ticker"], "cancel", side, order["price"], order["id"], why)

    def cancel_everything(self, why: str) -> None:
        for side in list(self.orders):
            self.cancel(side, why)
        if self.account:
            try:
                for o in self.account.resting():
                    ticker = o.get("ticker") or o.get("market_ticker") or ""
                    if ticker.startswith(self.args.series):
                        self.account.cancel(o["order_id"], ticker)
                        self.act(ticker, "cancel", "?", None, o["order_id"], why + " (sweep)")
            except RuntimeError as err:
                log.error("could not sweep resting orders: %s. CHECK kalshi.com AND CANCEL BY HAND.", err)

    def holdings(self, ticker: str) -> tuple[float, float]:
        """Contracts of YES and NO bought in this market so far; also logs new fills."""
        if not self.account:
            return 0.0, 0.0
        yes = no = 0.0
        filled_by_order: dict[str, float] = {}
        for f in self.account.fills(ticker):
            count = float(f["count_fp"])
            # Our own record of which order was which is certain; Kalshi's label is the fallback.
            if (self.placed.get(f["order_id"]) or f.get("book_side")) == "bid":
                yes += count
            else:
                no += count
            if f.get("is_taker"):
                self.stopping = "one of our orders took a price, which must never happen"
            filled_by_order[f["order_id"]] = filled_by_order.get(f["order_id"], 0.0) + count
            new = self.db.execute(
                "INSERT OR IGNORE INTO fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f["fill_id"], time.time(), ticker, f["order_id"], f.get("book_side"), float(f["yes_price_dollars"]),
                 count, int(bool(f.get("is_taker"))), float(f.get("fee_cost") or 0.0))).rowcount
            if new:
                log.info("FILL %s %.2f contract(s) at %s", f.get("book_side"), count, f["yes_price_dollars"])
        for side, order in list(self.orders.items()):       # an order that filled completely is no longer resting
            if filled_by_order.get(order["id"], 0.0) >= self.limits.clip - 1e-9:
                del self.orders[side]
        # Second opinion from Kalshi's own position figure (YES and NO net out there).
        for position in self.account.positions(ticker):
            net = _num(position.get("position_fp"))
            if position.get("ticker") == ticker and net is not None and abs(net) > self.limits.net_cap + 1e-9:
                self.stopping = f"Kalshi shows a position of {net:g} in {ticker}, above the cap of {self.limits.net_cap:g}"
        return yes, no

    def money_ok(self) -> bool:
        if not self.account:
            return True
        available, portfolio = self.account.money()
        self.db.execute("INSERT INTO balances VALUES (?, ?, ?)", (time.time(), available, portfolio))
        total = available + portfolio
        if self.start_total is None:
            self.start_total = total
            log.info("starting with $%.2f available and $%.2f in positions", available, portfolio)
        if total <= self.start_total - self.limits.max_loss:
            self.stopping = f"account is down ${self.start_total - total:.2f}, the limit is ${self.limits.max_loss:.2f}"
        elif available < self.limits.min_balance:
            self.stopping = f"only ${available:.2f} available, the floor is ${self.limits.min_balance:.2f}"
        return not self.stopping

    def cycle(self) -> None:
        now = time.time()
        markets = get_json(f"{self.host}{API_PREFIX}/markets",
                           {"series_ticker": self.args.series, "status": "open", "limit": 5}).get("markets", [])
        live = [m for m in markets if m.get("close_time") and _epoch(m["open_time"]) <= now < _epoch(m["close_time"])]
        if not live:
            for side in list(self.orders):
                self.cancel(side, "no open market")
            return
        market = min(live, key=lambda m: m["close_time"])
        ticker, strike = market["ticker"], _num(market.get("floor_strike"))
        for side, order in list(self.orders.items()):
            if order["ticker"] != ticker:
                self.cancel(side, "market rolled over")

        self.reference.refresh_minutes(now)
        self.reference.refresh_basis(self.host, self.args.series, market)
        yes_held, no_held = self.holdings(ticker)
        may_yes, may_no = allowed_sides(yes_held, no_held, self.limits)
        funded = self.money_ok() and not self.stopping

        # Prices are read last, straight before the orders go out. The best bid and ask come from the
        # order book: the quote inside Kalshi's market list can be half a minute old.
        spot = self.reference.spot()
        book = get_json(f"{self.host}{API_PREFIX}/markets/{ticker}/orderbook", {"depth": 3}, retries=1)
        book = book.get("orderbook_fp") or {}
        bid, ask = best_prices(book.get("yes_dollars") or [], book.get("no_dollars") or [])
        now = time.time()
        seconds_left, elapsed = _epoch(market["close_time"]) - now, now - _epoch(market["open_time"])
        fair = None
        if spot and strike and self.reference.vol and self.reference.basis is not None and seconds_left > 0:
            fair = fair_probability(spot + self.reference.basis, strike, seconds_left, self.reference.vol)

        buy, sell, note = choose_quotes(fair, bid, ask, self.args.offset, seconds_left, elapsed, self.args.interval,
                                        self.args.center)
        if not funded:
            buy = sell = None
            note = self.stopping
        wanted = {"bid": buy if may_yes else None, "ask": sell if may_no else None}

        self.db.execute("INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (now, ticker, seconds_left, spot, self.reference.basis, self.reference.vol, fair, bid, ask,
                         wanted["bid"], wanted["ask"], yes_held, no_held, note))

        expires = int(_epoch(market["close_time"]) - QUOTE_UNTIL)
        for side, price in wanted.items():
            resting = self.orders.get(side)
            if resting and (price is None or abs(resting["price"] - price) > 1e-9):
                self.cancel(side, note or "re-price")
                resting = None
            if price is not None and resting is None:
                order_id = ""
                if self.account:
                    try:
                        order_id = self.account.place(ticker, side, price, self.limits.clip, expires)
                    except RuntimeError as err:      # for example a post-only order that would have crossed
                        self.act(ticker, "rejected", side, price, note=str(err))
                        continue
                self.orders[side] = {"id": order_id, "price": price, "ticker": ticker}
                if order_id:
                    self.placed[order_id] = side
                self.act(ticker, "place", side, price, order_id)
        self.db.commit()

    def run(self) -> None:
        deadline = time.monotonic() + self.args.hours * 3600
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        log.info("%s run on %s, quoting %.0fc outside %s, %.0f contract(s) per order", self.mode.upper(),
                 self.args.series, self.args.offset * 100,
                 "fair value and the market mid" if self.args.center == "both" else "fair value", self.limits.clip)
        try:
            if self.account:
                self.cancel_everything("left over from an earlier run")
            while time.monotonic() < deadline and not self.stopping:
                started = time.monotonic()
                if self.stop_file.exists():
                    self.stopping = f"{self.stop_file} exists"
                    break
                try:
                    self.cycle()
                except Exception as err:  # noqa: BLE001 - when in doubt, pull the orders and try again next cycle
                    log.error("cycle failed: %s", err)
                    self.cancel_everything("error")   # also sweeps orders whose confirmation never arrived
                time.sleep(max(0.0, self.args.interval - (time.monotonic() - started)))
        except KeyboardInterrupt:
            self.stopping = self.stopping or "stopped by hand"
        finally:
            log.info("stopping: %s", self.stopping or "time is up")
            self.cancel_everything("shutdown")
            self.db.commit()
            self.db.close()


def confirm_live(args: argparse.Namespace) -> None:
    if not sys.stdin.isatty():
        sys.exit("Live mode must be started by a person at a terminal.")
    where = "the DEMO exchange (play money)" if args.demo else "your REAL Kalshi account (real money)"
    print(f"\nThis will place orders on {where}.")
    print(f"  {args.clip:g} contract(s) per order, at most {args.net_cap:g} unmatched and {args.side_cap:g} per side per market")
    print(f"  stops after {args.hours:g} h, or when down ${args.max_loss:g}, or below ${args.min_balance:g} available")
    print("  This strategy has not passed its tests; you can lose the whole balance.")
    if input("Type LIVE to start, anything else to quit: ").strip() != "LIVE":
        sys.exit("Not started.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="place real orders (default: dry run)")
    parser.add_argument("--demo", action="store_true", help="use Kalshi's demo exchange instead of the real one")
    parser.add_argument("--series", default="KXBTC15M")
    parser.add_argument("--offset", type=float, default=0.03, help="distance of each order from fair value, dollars (default 0.03)")
    parser.add_argument("--center", choices=["both", "fair"], default="both",
                        help="both: orders stay --offset outside our fair value AND the market mid (default); "
                             "fair: around our fair value only")
    parser.add_argument("--interval", type=float, default=5.0, help="seconds between re-pricing (default 5)")
    parser.add_argument("--hours", type=float, default=24.0, help="stop after this many hours (default 24)")
    parser.add_argument("--clip", type=float, default=1.0, help="contracts per order (default 1)")
    parser.add_argument("--net-cap", type=float, default=5.0, help="largest unmatched position per market (default 5)")
    parser.add_argument("--side-cap", type=float, default=10.0, help="most contracts per side per market (default 10)")
    parser.add_argument("--max-loss", type=float, default=10.0, help="stop when the account is down this much (default $10)")
    parser.add_argument("--min-balance", type=float, default=5.0, help="stop below this available balance (default $5)")
    parser.add_argument("--db", default="data/live_maker.sqlite", help="where decisions, orders and fills are logged")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    account = None
    if args.live:
        key_id, key_file = os.environ.get("KALSHI_API_KEY_ID"), os.environ.get("KALSHI_PRIVATE_KEY_FILE")
        if not key_id or not key_file:
            sys.exit("Live mode needs KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_FILE in the environment.")
        confirm_live(args)
        account = Account(DEMO_HOST if args.demo else PROD_HOST, Signer(key_id, key_file))
    Maker(args, account).run()


if __name__ == "__main__":
    main()
