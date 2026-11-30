"""The tests that matter most.

Every other result in this project is worthless if one of these fails. They check
the three ways future information can reach a feature:

  1. an indicator reading forward within its own series
  2. a higher-timeframe join reading a bar that has not closed
  3. a live feature pass disagreeing with the batch pass it was trained on
"""

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_bars
from nifty_signals.config import IST, TIMEFRAMES
from nifty_signals.features import build_features, bar_available_at
from nifty_signals.features import indicators as ind
from nifty_signals.features.build import _single_symbol_features


# --------------------------------------------------------------- 1. indicators

@pytest.mark.parametrize("fn", [
    lambda d: ind.rsi(d["close"], 14),
    lambda d: ind.ema(d["close"], 21),
    lambda d: ind.atr(d["high"], d["low"], d["close"], 14),
    lambda d: ind.adx(d["high"], d["low"], d["close"], 14),
    lambda d: ind.money_flow_index(d["high"], d["low"], d["close"], d["volume"], 14),
    lambda d: ind.bollinger(d["close"], 20)[1],
    lambda d: ind.slope_r2(d["close"], 20)[0],
    lambda d: ind.realised_vol(d["close"], 20),
    lambda d: ind.williams_r(d["high"], d["low"], d["close"], 14),
    lambda d: ind.keltner_position(d["high"], d["low"], d["close"], 20),
])
def test_indicator_values_do_not_change_when_the_future_changes(fn):
    """Perturbing the LAST bar must leave every earlier value untouched."""
    bars = synthetic_bars(symbols=("AAA",), timeframe="1d", n=300)
    before = fn(bars).to_numpy()

    tampered = bars.copy()
    tampered.loc[tampered.index[-1], ["open", "high", "low", "close"]] *= 1.5
    tampered.loc[tampered.index[-1], "volume"] *= 10
    after = fn(tampered).to_numpy()

    np.testing.assert_allclose(before[:-1], after[:-1], equal_nan=True, rtol=1e-12)


def test_every_feature_column_is_trailing_only():
    """The same check, applied to the whole feature matrix at once."""
    bars = synthetic_bars(symbols=("AAA",), timeframe="1d", n=300)
    before = _single_symbol_features(bars, "1d")

    tampered = bars.copy()
    tampered.loc[tampered.index[-1], ["open", "high", "low", "close"]] *= 1.5
    after = _single_symbol_features(tampered, "1d")

    numeric = before.select_dtypes("number").columns
    offenders = [
        c for c in numeric
        if not np.allclose(before[c].to_numpy()[:-1], after[c].to_numpy()[:-1],
                           equal_nan=True, rtol=1e-10)
    ]
    assert offenders == [], f"these features read the future: {offenders}"


# ------------------------------------------------------- 2. multi-timeframe join

def test_parent_bars_used_have_already_closed(intraday_bars):
    """A child bar may only carry parent state that was complete at its own close.

    This is the 10:07-reads-the-10:15-hourly-bar bug, and it is the single most
    common lookahead error in retail backtests.
    """
    feat = build_features(intraday_bars["15m"], "15m",
                          parent_bars={"1h": intraday_bars["1h"],
                                       "1d": intraday_bars["1d"]})
    assert any(c.startswith("mtf_1h_") for c in feat.columns)

    parent = _single_symbol_features(
        intraday_bars["1h"][intraday_bars["1h"].symbol == "AAA"], "1h")
    parent["avail"] = bar_available_at(parent["timestamp"], "1h")

    child = feat[feat.symbol == "AAA"].copy()
    child["avail"] = bar_available_at(child["timestamp"], "15m")
    child = child.dropna(subset=["mtf_1h_mom_rsi14"])
    assert len(child) > 50, "join produced too few rows to be a meaningful test"

    for _, row in child.sample(80, random_state=0).iterrows():
        allowed = parent.loc[parent["avail"] <= row["avail"], "mom_rsi14"].dropna()
        assert len(allowed), "no completed parent bar, yet a value was joined"
        assert np.isclose(row["mtf_1h_mom_rsi14"], allowed.iloc[-1], rtol=1e-9), (
            f"child bar at {row['timestamp']} used a parent value that was not "
            f"the latest completed one")


def test_bar_availability_never_precedes_bar_close():
    ts = pd.Series(pd.to_datetime(
        ["2025-06-02 09:15", "2025-06-02 14:15", "2025-06-02 15:15"]).tz_localize(IST))
    avail_1h = bar_available_at(ts, "1h")
    assert (avail_1h >= ts).all()
    # The session's last hourly bar is truncated by the 15:30 close.
    assert avail_1h.iloc[-1] == pd.Timestamp("2025-06-02 15:30", tz=IST)
    # A daily bar is complete only at that day's close, not at its 05:30 stamp.
    daily = bar_available_at(pd.Series([pd.Timestamp("2025-06-02 05:30", tz=IST)]), "1d")
    assert daily.iloc[0] == pd.Timestamp("2025-06-02 15:30", tz=IST)


# ------------------------------------------------- 3. live vs batch agreement

def test_live_replay_matches_batch_computation(daily_bars):
    """Replaying history bar by bar must reproduce the batch feature values.

    This is what guarantees the live service and the trained model see the same
    numbers. If it fails, the model was trained on features the live path cannot
    reproduce, and backtest performance means nothing.
    """
    bars = daily_bars[daily_bars.symbol == "AAA"].reset_index(drop=True)
    batch = _single_symbol_features(bars, "1d").set_index("timestamp")

    cols = [c for c in batch.select_dtypes("number").columns]
    for cut in (300, 380, 460):
        live = _single_symbol_features(bars.iloc[:cut], "1d").set_index("timestamp")
        last = live.index[-1]
        a = batch.loc[last, cols].astype("float64")
        b = live.loc[last, cols].astype("float64")
        mismatched = [c for c in cols
                      if not np.isclose(a[c], b[c], equal_nan=True, rtol=1e-9)]
        assert mismatched == [], (
            f"at cut {cut} these features differ between live and batch: {mismatched}")
