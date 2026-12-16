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
python collector.py                  # every 5 seconds until Ctrl+C
python collector.py --interval 10    # slower polling
python collector.py --series KXBTCD  # a different Kalshi series
```

Notes:

- Kalshi settles these markets on the 60-second average of CF Benchmarks' BRTI index, not on the Coinbase price. The Coinbase feed is a free stand-in, close but not identical.
- Kalshi's order book lists bids only. A NO bid at price `p` is the same as a YES ask at `1 - p`.
- Unauthenticated requests are rate limited. The collector backs off and retries when it gets HTTP 429.

## Roadmap

1. Data collector (done)
2. Pricing model and backtest, with fees
3. Paper trading and risk limits
4. Live trading with small sizes

## Secrets

When live trading is added, the Kalshi key ID and private key file will be read from a local `.env`. `.gitignore` already excludes `.env`, `*.pem` and `*.key`. Never commit or share the private key.
