import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nifty_signals.config import IST


def _session_timestamps(days: int, bars_per_day: int, freq_min: int) -> pd.DatetimeIndex:
    """NSE-shaped intraday timestamps: 09:15 onwards, weekdays only."""
    stamps = []
    day = pd.Timestamp("2025-01-01", tz=IST)
    while len(stamps) < days * bars_per_day:
        if day.dayofweek < 5:
            start = day.normalize() + pd.Timedelta(hours=9, minutes=15)
            stamps.extend(start + pd.Timedelta(minutes=freq_min) * i
                          for i in range(bars_per_day))
        day += pd.Timedelta(days=1)
    return pd.DatetimeIndex(stamps[:days * bars_per_day])


def synthetic_bars(symbols=("AAA", "BBB"), timeframe="1d", n=400, seed=0) -> pd.DataFrame:
    """Deterministic OHLCV obeying the DataProvider contract."""
    rng = np.random.default_rng(seed)
    frames = []
    for s_i, sym in enumerate(symbols):
        if timeframe == "1d":
            idx = pd.bdate_range("2022-01-03", periods=n, tz=IST) \
                    + pd.Timedelta(hours=5, minutes=30)
        else:
            per_day = {"5m": 75, "15m": 25, "1h": 7}[timeframe]
            step = {"5m": 5, "15m": 15, "1h": 60}[timeframe]
            idx = _session_timestamps((n // per_day) + 2, per_day, step)[:n]
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(idx)) + s_i * 1e-5))
        spread = np.abs(rng.normal(0, 0.006, len(idx)))
        open_ = close * (1 + rng.normal(0, 0.003, len(idx)))
        high = np.maximum(open_, close) * (1 + spread)
        low = np.minimum(open_, close) * (1 - spread)
        frames.append(pd.DataFrame({
            "timestamp": idx, "symbol": sym, "open": open_, "high": high,
            "low": low, "close": close,
            "volume": rng.lognormal(12, 0.5, len(idx)),
        }))
    return (pd.concat(frames, ignore_index=True)
              .sort_values(["symbol", "timestamp"]).reset_index(drop=True))


@pytest.fixture
def daily_bars() -> pd.DataFrame:
    return synthetic_bars(timeframe="1d", n=500)


@pytest.fixture
def intraday_bars() -> dict[str, pd.DataFrame]:
    return {
        "15m": synthetic_bars(timeframe="15m", n=25 * 40, seed=1),
        "1h": synthetic_bars(timeframe="1h", n=7 * 40, seed=1),
        "1d": synthetic_bars(timeframe="1d", n=60, seed=1),
    }
