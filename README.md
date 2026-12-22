# kalshi-btc-bot

A trading bot for Kalshi's Bitcoin prediction markets, built in stages. Stage 1 (this code) only collects data. It places no orders and needs no API key.

## Stage 1: data collector

`collector.py` polls public endpoints and writes to `data/kalshi_btc.sqlite`:

| Table | Contents |
| --- | --- |
| `markets` | Each market's strike ("price to beat"), open and close times, rules, and its result once settled |
| `quotes` | Best YES bid and ask, sizes, last price, volume, open interest |
| `orderbooks` | Order book depth per side, as JSON |
| `spot` | Coinbase BTC-USD bid, ask and last price, as a reference feed |

Run it (Python 3.10+, no packages to install):

```bash
python collector.py                  # quotes every 5 seconds, order books every second, until Ctrl+C
python collector.py --interval 10    # slower polling
python collector.py --series KXBTCD  # a different Kalshi series
```

Notes:

- Kalshi settles these markets on the 60-second average of CF Benchmarks' BRTI index, not on the Coinbase price. The Coinbase feed is a free stand-in, close but not identical.
- Kalshi's order book lists bids only. A NO bid at price `p` is the same as a YES ask at `1 - p`.
- Unauthenticated requests are rate limited. The collector backs off and retries when it gets HTTP 429.

## Stage 2: fair-price model and backtest

| File | What it does |
| --- | --- |
| `backfill.py` | Downloads past markets, their 1-minute candles and Coinbase BTC minute prices into `data/history.sqlite` |
| `model.py` | The fair-price model: chance that BTC ends at or above the strike, plus Kalshi's fee formula |
| `dataset.py` | Lines history up into one row per market per minute |
| `evaluate.py` | Calibration and accuracy of the model, compared with Kalshi's own prices |
| `backtest.py` | Simulated trading with fees: taker (instant and delayed fills) and maker |

```bash
python backfill.py --days 30     # a few minutes; safe to re-run, it only fetches what is missing
python evaluate.py
python backtest.py
python -m unittest discover tests
```

The model is fitted on the earlier 70% of markets and judged on the later 30%. Kalshi does not publish past order books, so the backtest works from minute candles; the live collector's 5-second order books will make fills more realistic later.

## Stage 3: more ideas, and a day of tick data

| File | What it does |
| --- | --- |
| `trend.py` | Tests a trend (momentum) version of the model and "wait for a special situation" rules on the same history |
| `ticks.py` | Imports one day of tick-level data (full order book, every trade, the BRTI index each second) into `data/ticks.sqlite` |
| `tick_analysis.py` | Second-by-second tests on that day: is the sample genuine, does Kalshi lag the index, do fast trades or order-book signals pay after fees |
| `maker_sim.py` | Simulates market making: small resting orders either side of fair value, re-priced as it moves, held to settlement. Runs on the tick day (`--ticks`), the minute history (`--history`) or the collector's snapshots (`--collector`) |

```bash
python trend.py

# One free sample day (about 1.8 GB) from a third-party vendor. Keep it outside the repo.
mkdir -p ~/tickdata && cd ~/tickdata
curl -LO https://github.com/outcometick/kalshi-data-samples/releases/latest/download/kalshi-data-samples.tar.gz
tar -xzf kalshi-data-samples.tar.gz
cd ~/kalshi-btc-bot
python ticks.py ~/tickdata/kalshi-data-samples     # about 3 minutes
python tick_analysis.py
python maker_sim.py --ticks data/ticks.sqlite      # certain fills, orders re-priced every 5 seconds
python maker_sim.py --history data/history.sqlite  # certain fills, orders re-priced once a minute
```

Whether a resting order filled can only be judged from actual trades. The collector's 5-second snapshots hold no trades, and on the tick day they turned a profit into a loss, so `maker_sim.py --collector` on its own is a pessimistic view only. `trades.py` fills that gap.

## Stage 4: real trades, and a supervised live test

| File | What it does |
| --- | --- |
| `trades.py` | Downloads every trade of settled markets from Kalshi's public API (no key needed; old markets are still served) and keeps per-second totals in `data/trades.sqlite`. Runs as the `kalshi-trades` service |
| `maker_research.py` | Why the market-making simulation loses: fill check against the live test, loss breakdown, 21 variants, day by day, and the effect of stale prices |
| `spot_history.py` | Coinbase's BTC price for every second of the last days, from its public trade history |
| `trend_test.py` | Tests following a big move as a taker, after fees, on the per-second trades |
| `live_maker.py` | The live version of `maker_sim.py`. A dry run by default: it logs the orders it would place and places nothing |

```bash
python trades.py --days 7                          # about half a minute per market
python maker_sim.py --collector data/kalshi_btc.sqlite --trades data/trades.sqlite
python live_maker.py                               # dry run, logs to data/live_maker.sqlite
```

Live mode (`--live`) trades real money. It is meant for a small test that a person starts and watches: it refuses to start without a terminal and a typed confirmation, places post-only orders of one contract that expire by themselves a minute before each close, caps the position per market, stops at a loss limit, a balance floor, a time limit or when a file `data/STOP` appears, and cancels its orders on the way out. The order code follows Kalshi's published API but has not been run against a real account yet. `--demo` uses Kalshi's demo exchange (a separate account with play money).

Third-party data is treated as untrusted input: `tick_analysis.py` starts by checking it against Kalshi's own records (strikes, results, settlement values, minute quotes and volume).

## Where things stand (22 December 2026)

Nothing tested so far beats the market after costs, judged by a t-stat above 2 on markets the rule was not chosen on.

- Fair-value model against the market, as a taker: no edge (36 days of minute data, one day of tick data).
- Market making with resting orders: in a live test with one-contract orders (94 fills, two rounds) orders whose price was traded through were filled 94% of the time and lost about 0.8c each a minute later; orders that were only touched were filled 31% of the time and are where the profit is. On 559 markets with real trades the strategy loses with certain fills and is about break-even at the live fill rate. None of 21 variants fixes it; fresher prices do not either.
- Following big moves as a taker (`trend_test.py`, 777 markets): momentum is about as large as the fee, so the result is zero after costs; fading loses.
- Open question: on the one tick-data day (9 December) market making was positive when orders went live with no delay (t about 2) and lost that within two seconds of delay. Whether a bot that reacts within a second would make money cannot be told from 5-second snapshots, so the collector now stores the order book every second.

Next step, after about two weeks of one-second order books (from 5 January 2027):

```bash
python spot_history.py --days 15                      # Coinbase price for every second, about an hour
python maker_research.py --collector data/kalshi_btc.sqlite --trades data/trades.sqlite \
    --live data/live_maker.sqlite --spot-seconds data/spot_seconds.sqlite
```

Read section 5 ("Fast version"). The idea survives only if certain fills with no delay are clearly positive (t above 2), on the earlier and the later markets, and the result falls as the delay grows. Only then is it worth building an event-driven bot on Kalshi's WebSocket feed.

## Running on the server

The project runs on an Ubuntu EC2 server. The collector and the trade downloader are systemd services, so they start at boot and restart if they crash.

```bash
bash deploy/install.sh   # first-time setup: Python environment and the services
bash deploy/update.sh    # pull the latest code and restart the services whose code changed

systemctl status kalshi-collector kalshi-trades   # are they running?
journalctl -u kalshi-collector -f                 # live log (Ctrl+C to exit)
```

The data lives on the server in `data/kalshi_btc.sqlite` (snapshots) and `data/trades.sqlite` (trades). The server pulls code with a read-only deploy key and holds no GitHub login.

## Roadmap

1. Data collector (done; order books every second since 22 December 2026)
2. Pricing model and backtest, with fees (baseline, trend, special-situation and tick-data tests done; none has shown a reliable edge after fees yet)
3. Market-making simulation on real trades (in progress)
4. Supervised live test with one-contract orders (`live_maker.py`, dry run by default)

## Secrets

Nothing in the data collection or the tests needs a key. Only `live_maker.py --live` does: it reads the key ID from `KALSHI_API_KEY_ID` and the path of the private key file from `KALSHI_PRIVATE_KEY_FILE`. Keep the key file outside the repo (for example `~/.kalshi/private_key.pem`, mode 600). `.gitignore` also excludes `.env`, `*.pem` and `*.key`. Never commit or share the private key.
