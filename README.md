# Nifty 500 Multi-Timeframe Signal Engine

Predict direction across the Nifty 500 on 5m, 15m, 1h and 1d bars — without a
human reading a single candlestick chart.

Every pattern a trader reads visually becomes a number: trend slope, momentum,
volatility regime, volume surge, candle geometry, strength relative to the index.
Those numbers feed a gradient-boosted classifier that emits a calibrated
probability per symbol per timeframe, and the system acts on the top ten rather
than all five hundred.

The design document is the companion to this repository; it covers the method,
the validation strategy, and the honest expectations in full.

## What this is, and is not

This is a **research instrument**. Its deliverable is a trustworthy measurement
of whether price and volume alone carry a tradeable edge in Indian equities — not
a profitable strategy, and not investment advice. It does not place orders.

The current measured answer is in [Results](#results) below, and it is sobering.

## Quick start

```bash
pip install -e ".[dev]"

nifty-signals ingest --timeframes 1d --limit 120   # download and store bars
nifty-signals coverage --timeframe 1d              # what history is on disk
nifty-signals backtest --timeframe 1d              # walk-forward the model ladder
nifty-signals train --timeframe 1d                 # fit on all stored history
nifty-signals signals --timeframe 1d --top 10      # rank the universe right now
```

Then, optionally:

```bash
uvicorn nifty_signals.service.api:app --reload     # REST: /signals/1d, /health
streamlit run src/nifty_signals/service/dashboard.py
python -c "from nifty_signals.service.scheduler import start; start()"
```

No credentials are needed. yfinance is the default provider.

## Results

Measured on 123 Nifty 500 symbols, daily bars. Training data spans Feb 2017 –
Nov 2026; the walk-forward tests 35 purged folds covering **Feb 2018 – Sep 2026**,
240k labelled observations. Signals are the top 10 by score on each bar. Costs
are the full Indian intraday schedule plus square-root slippage.

| Model | AUC | Folds AUC>0.5 | Net Sharpe | Net return/trade | Folds net-positive |
| --- | --- | --- | --- | --- | --- |
| Persistence baseline | 0.5080 | 27 / 35 | −0.68 | −0.21% | — |
| Logistic baseline (5 features) | 0.5363 | 27 / 35 | −0.72 | −0.22% | — |
| **LightGBM (66 features)** | **0.5391** | **33 / 35** | **−0.12** | **−0.04%** | **16 / 35** |

Base rate is 0.185. The result in one sentence: **the model reliably knows
something, and transaction costs reliably eat it.**

- **The discrimination is real and consistent.** LightGBM beats both baselines on
  AUC, and clears 0.5 in 33 of 35 folds. That consistency across eight years and
  several market regimes is the strongest evidence in the project that the
  features carry genuine information.
- **It is not enough to pay for itself.** Net Sharpe is −0.12 and the average
  trade loses 0.04% after costs. Only 16 of 35 folds are net-positive.
- **The gap between those two facts is the finding.** An AUC of 0.539 is a real
  edge in a domain where 0.52 is interesting — it is simply smaller than the
  ~0.27% it costs to act on it.

Per-fold returns track the market regime closely: consistently negative through
2018–19, strongly positive through the 2020–21 recovery, and mixed since. A model
whose profitability depends this much on regime is not yet a strategy.

An earlier run over only the first 16 folds (Feb 2018 – Jan 2022) reported a
positive Sharpe of +0.02. That window happened to end inside the favourable
2020–21 stretch. The full-period number above supersedes it, and the discrepancy
is itself a useful illustration of why fold count and test span belong in every
reported result.

This is reported as found. No parameter was tuned to improve it.

**What would change the verdict.** Lower turnover (a longer holding horizon), a
higher selection bar (top 3 rather than top 10), restricting to the most liquid
names where costs are nearest the 0.13% floor, or an execution style that earns
rather than pays the spread. Each is a legitimate next experiment; none has been
run, and none is claimed.

## How leakage is prevented

Everything else is worthless if these fail, so they are tests, not conventions:

1. **Indicators are trailing-only.** Hand-written in `features/indicators.py` with
   no centred windows and no backfill. A test perturbs the last bar and asserts
   every earlier feature value is unchanged.
2. **Bar timestamp ≠ bar availability.** `bar_available_at` knows a 15m bar
   opening at 10:00 is usable at 10:15, and that a daily bar stamped 05:30 is
   complete only at the 15:30 close. The multi-timeframe join merges on
   availability, so a 10:07 decision cannot read the 09:15–10:15 hourly bar.
3. **Live equals batch.** A test replays history bar by bar and asserts each
   feature matches the value computed in a full-history batch pass.
4. **Purged, embargoed walk-forward.** Training rows whose label window overlaps
   the test period are dropped, plus an embargo after it.
5. **Thresholds are chosen out-of-fit**, on a held-out calibration slice — never
   on test data, and never on rows the booster was fitted on.
6. **Entry is the next bar's open**, never the current close.
7. **Incomplete bars are dropped.** During market hours the provider will happily
   serve a partial daily bar; training or signalling on it is lookahead.

```bash
pytest tests/ -q        # 47 tests, of which 14 are leakage tests
```

## Layout

```
src/nifty_signals/
  config.py            timeframe specs, cost rates, paths
  pipeline.py          ingest -> features -> labels -> training frame
  data/
    base.py            DataProvider protocol, bar validation, sanitisation
    yfinance_provider.py   the zero-credential default adapter
    store.py           Parquet store, point-in-time universe snapshots
  features/
    indicators.py      hand-written, trailing-only indicators
    build.py           feature assembly, multi-timeframe join, availability
  labels/
    triple_barrier.py  ATR-scaled triple-barrier labels, uniqueness weights
  models/train.py      persistence + logistic baselines, calibrated LightGBM
  backtest/
    splits.py          purged, embargoed walk-forward
    costs.py           Indian intraday costs, square-root market impact
    metrics.py         AUC, precision@k, Sharpe, drawdown, calibration
    engine.py          the walk-forward runner
  service/
    guard.py           stale-data guard, NSE market hours
    inference.py       live scoring with feature attribution
    api.py             FastAPI
    dashboard.py       Streamlit
    scheduler.py       bar-close scheduling
```

## Swapping in a live broker feed

`DataProvider` is a Protocol with three methods. Implement it against Kite
Connect or Upstox, return the same contract — long format, timezone-aware in
Asia/Kolkata, timestamp denoting bar open, prices adjusted — and nothing
downstream changes. Credentials come from the environment; see `.env.example`.

This matters most for the intraday timeframes: yfinance serves roughly 60 days of
5m and 15m history, which is enough to develop features but not enough to
validate a model across market regimes.

## Known limitations

- **Survivorship bias.** Index membership snapshots accumulate from first run;
  a backtest over a period with no snapshot uses the earliest held list and logs
  a warning. The results above use today's constituent list over the full period
  and therefore carry this bias, which flatters them.
- **Universe size.** Results are on 123 symbols, not the full 500. Ingesting the
  whole index would sharpen the cross-sectional ranking the strategy depends on.
- **Price and volume only.** Blind to news, earnings and corporate events.
- **Direction, not magnitude.** No position sizing, no portfolio construction.
- **Backtest is an upper bound** on live performance, never an estimate of it.

## Disclaimer

Educational and research use. Not investment advice. Trading equities carries a
genuine risk of losing capital, and a model that backtests well can and does lose
money. Nothing here should be traded with real money without independent
validation, a meaningful paper-trading period, and risk limits set in advance.
