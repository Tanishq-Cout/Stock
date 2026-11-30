"""Triple-barrier labelling: the label must mean what the backtest assumes."""

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_bars
from nifty_signals.config import IST
from nifty_signals.labels import triple_barrier_labels, label_uniqueness_weights


def _frame(closes, highs=None, lows=None, opens=None, atr=1.0):
    n = len(closes)
    idx = pd.bdate_range("2025-01-01", periods=n, tz=IST)
    return pd.DataFrame({
        "timestamp": idx, "symbol": "AAA",
        "open": opens if opens is not None else closes,
        "high": highs if highs is not None else closes,
        "low": lows if lows is not None else closes,
        "close": closes, "vol_atr": atr,
    })


def test_upper_barrier_touched_first_gives_plus_one():
    # entry is the NEXT bar's open = 100; upper barrier = 100 + 1*2 = 102
    df = _frame(closes=[100, 100, 103, 103, 103, 103, 103], atr=1.0)
    out = triple_barrier_labels(df, horizon=5, atr_mult=2.0)
    assert out.loc[0, "label"] == 1.0
    assert out.loc[0, "label_entry"] == 100


def test_lower_barrier_touched_first_gives_minus_one():
    df = _frame(closes=[100, 100, 97, 97, 97, 97, 97], atr=1.0)
    out = triple_barrier_labels(df, horizon=5, atr_mult=2.0)
    assert out.loc[0, "label"] == -1.0


def test_no_barrier_touched_gives_zero():
    df = _frame(closes=[100.0] * 8, atr=1.0)
    out = triple_barrier_labels(df, horizon=5, atr_mult=2.0)
    assert out.loc[0, "label"] == 0.0
    assert abs(out.loc[0, "label_ret"]) < 1e-12


def test_both_barriers_in_one_bar_resolves_against_the_trade():
    """The intra-bar path is unknown, so the pessimistic reading is the honest one."""
    df = _frame(closes=[100, 100, 100, 100],
                highs=[100, 100, 105, 100], lows=[100, 100, 95, 100], atr=1.0)
    out = triple_barrier_labels(df, horizon=3, atr_mult=2.0)
    assert out.loc[0, "label"] == -1.0


def test_entry_is_next_bar_open_not_current_close():
    """A decision on the close of bar t can only be filled at t+1."""
    df = _frame(closes=[100, 100, 100], opens=[100, 123, 100], atr=1.0)
    out = triple_barrier_labels(df, horizon=2, atr_mult=2.0)
    assert out.loc[0, "label_entry"] == 123


def test_unresolvable_tail_rows_are_nan_not_zero():
    df = _frame(closes=[100.0] * 6, atr=1.0)
    out = triple_barrier_labels(df, horizon=5, atr_mult=2.0)
    assert np.isnan(out["label"].iloc[-1]), "last row cannot be labelled"
    assert out["label"].isna().sum() >= 1


def test_holding_period_never_exceeds_the_horizon():
    bars = synthetic_bars(symbols=("AAA", "BBB"), timeframe="1d", n=300)
    bars["vol_atr"] = bars["close"] * 0.02
    out = triple_barrier_labels(bars, horizon=5, atr_mult=1.5).dropna(subset=["label"])
    assert out["label_holding_bars"].max() <= 5
    assert out["label_holding_bars"].min() >= 1


def test_atr_scaling_makes_labels_comparable_across_volatility():
    """A fixed-percentage barrier would label the volatile symbol +1 far more
    often; an ATR-scaled barrier should not."""
    rng = np.random.default_rng(3)
    rates = []
    for vol in (0.005, 0.03):
        n = 2000
        close = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
        spread = np.abs(rng.normal(0, vol / 2, n))
        df = pd.DataFrame({
            "timestamp": pd.bdate_range("2015-01-01", periods=n, tz=IST),
            "symbol": "X", "open": close, "close": close,
            "high": close * (1 + spread), "low": close * (1 - spread),
            "vol_atr": pd.Series(close * vol * 1.2),
        })
        out = triple_barrier_labels(df, horizon=5, atr_mult=1.5).dropna(subset=["label"])
        rates.append((out["label"] == 1).mean())
    assert abs(rates[0] - rates[1]) < 0.10, (
        f"+1 rate differs too much across volatility regimes: {rates}")


def test_uniqueness_weights_shrink_overlapping_observations():
    bars = synthetic_bars(symbols=("AAA",), timeframe="1d", n=400)
    bars["vol_atr"] = bars["close"] * 0.02
    labels = triple_barrier_labels(bars, horizon=5, atr_mult=1.5).dropna(subset=["label"])
    w = label_uniqueness_weights(labels, horizon=5)
    assert np.isclose(w.mean(), 1.0, atol=1e-9), "weights are normalised to mean 1"
    assert w.min() > 0
    # Overlapping windows must not all count as fully independent.
    assert (w < 1.0).any()
