"""The DataProvider contract, which everything downstream assumes."""

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_bars
from nifty_signals.config import IST, load_settings
from nifty_signals.data import BarStore
from nifty_signals.data.base import (DataError, plausibility_report,
                                     sanitize_bars, validate_bars)


def test_valid_bars_pass():
    df = synthetic_bars()
    assert len(validate_bars(df)) == len(df)


def test_naive_timestamps_are_rejected():
    df = synthetic_bars()
    df["timestamp"] = df["timestamp"].dt.tz_localize(None)
    with pytest.raises(DataError, match="timezone-aware"):
        validate_bars(df)


def test_wrong_timezone_is_rejected():
    df = synthetic_bars()
    df["timestamp"] = df["timestamp"].dt.tz_convert("UTC")
    with pytest.raises(DataError, match="Asia/Kolkata"):
        validate_bars(df)


def test_duplicate_bars_are_rejected():
    df = synthetic_bars()
    with pytest.raises(DataError, match="duplicate"):
        validate_bars(pd.concat([df, df.head(1)], ignore_index=True))


def test_malformed_ohlc_is_rejected_by_validate_but_dropped_by_sanitize():
    df = synthetic_bars().copy()
    df.loc[5, "high"] = df.loc[5, "low"] * 0.5     # clearly impossible
    with pytest.raises(DataError, match="violate"):
        validate_bars(df)
    clean, dropped = sanitize_bars(df)
    assert dropped == 1 and len(clean) == len(df) - 1
    validate_bars(clean)                            # now passes


def test_float_rounding_is_tolerated():
    """Providers round each field independently; that must not look malformed."""
    df = synthetic_bars().copy()
    df.loc[5, "high"] = df.loc[5, "close"] * (1 - 1e-9)
    clean, dropped = sanitize_bars(df)
    assert dropped == 0


def test_plausibility_report_flags_an_unadjusted_split():
    df = synthetic_bars(symbols=("AAA",)).copy()
    df.loc[100:, ["open", "high", "low", "close"]] /= 2   # a 1:2 split, unadjusted
    flagged = plausibility_report(df)
    assert len(flagged) == 1
    assert flagged.iloc[0]["bar_return"] < -0.4


def test_store_round_trip_and_idempotency(tmp_path):
    s = load_settings(tmp_path)
    store = BarStore(s)
    df = synthetic_bars(n=200)

    store.write(df, "1d")
    first = store.read("1d")
    assert len(first) == len(df)

    store.write(df, "1d")                      # re-ingest the same bars
    assert len(store.read("1d")) == len(df), "re-ingest must not duplicate rows"

    assert str(first["timestamp"].dt.tz) == str(IST)
    assert sorted(store.symbols("1d")) == ["AAA", "BBB"]


def test_store_merges_new_bars_without_losing_old_ones(tmp_path):
    s = load_settings(tmp_path)
    store = BarStore(s)
    df = synthetic_bars(symbols=("AAA",), n=200)
    store.write(df.iloc[:150], "1d")
    store.write(df.iloc[120:], "1d")
    out = store.read("1d")
    assert len(out) == 200
    assert out["timestamp"].is_monotonic_increasing


def test_universe_snapshot_is_point_in_time(tmp_path):
    s = load_settings(tmp_path)
    store = BarStore(s)
    old = pd.DataFrame({"symbol": ["AAA"], "company": ["A Ltd"], "sector": ["IT"]})
    new = pd.DataFrame({"symbol": ["AAA", "BBB"], "company": ["A Ltd", "B Ltd"],
                        "sector": ["IT", "Pharma"]})
    store.write_universe(old, pd.Timestamp("2024-01-01", tz=IST))
    store.write_universe(new, pd.Timestamp("2025-01-01", tz=IST))

    as_of_2024 = store.universe_asof(pd.Timestamp("2024-06-01", tz=IST))
    assert set(as_of_2024["symbol"]) == {"AAA"}, "must not see the 2025 addition"
    as_of_2025 = store.universe_asof(pd.Timestamp("2025-06-01", tz=IST))
    assert set(as_of_2025["symbol"]) == {"AAA", "BBB"}
