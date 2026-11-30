"""Costs, splits and metrics."""

import numpy as np
import pandas as pd
import pytest

from nifty_signals.backtest import CostModel, evaluate, max_drawdown, sharpe_ratio
from nifty_signals.backtest.metrics import precision_at_k, roc_auc
from nifty_signals.backtest.splits import PurgedWalkForward, splits_for_timeframe
from nifty_signals.config import CostConfig


# ------------------------------------------------------------------- costs

def test_round_trip_cost_is_in_a_plausible_range():
    """A liquid round trip should land near 0.1-0.2%, not 0.01% or 2%."""
    c = CostModel().round_trip_fraction(100_000, participation=0.0)
    assert 0.0008 < c < 0.0025, f"implausible frictionless round trip: {c:.5f}"


def test_cost_rises_with_participation():
    cm = CostModel()
    costs = [cm.round_trip_fraction(100_000, p) for p in (0.0, 0.001, 0.01, 0.05)]
    assert costs == sorted(costs)
    assert costs[-1] > 2 * costs[0], "market impact should bite on thin names"


def test_brokerage_cap_applies_on_large_orders():
    """Rs 20 per order caps the percentage rate above ~Rs 67,000 notional."""
    cm = CostModel()
    small = cm.breakdown(10_000).brokerage
    large = cm.breakdown(10_000_000).brokerage
    assert small < large
    assert large == pytest.approx(2 * CostConfig().brokerage_cap)


def test_costs_reduce_returns():
    cm = CostModel()
    gross = pd.Series([0.01, 0.02, -0.005])
    net = cm.apply(gross, notional=100_000)
    assert (net < gross).all()


# ------------------------------------------------------------------- splits

def test_folds_never_share_rows_between_train_and_test():
    ts = pd.Series(pd.date_range("2020-01-01", "2026-01-01", freq="B"))
    for f in splits_for_timeframe("1d", ts, horizon=5):
        assert not set(f.train_idx) & set(f.test_idx)


def test_purge_opens_a_gap_of_at_least_the_label_span():
    ts = pd.Series(pd.date_range("2020-01-01", "2026-01-01", freq="B"))
    for f in splits_for_timeframe("1d", ts, horizon=5):
        gap = ts.iloc[f.test_idx].min() - ts.iloc[f.train_idx].max()
        assert gap >= pd.Timedelta(days=5), f"fold {f.fold} purge gap too small: {gap}"


def test_training_always_precedes_testing():
    ts = pd.Series(pd.date_range("2020-01-01", "2026-01-01", freq="B"))
    for f in splits_for_timeframe("1d", ts, horizon=5):
        assert ts.iloc[f.train_idx].max() < ts.iloc[f.test_idx].min()


def test_expanding_window_grows():
    ts = pd.Series(pd.date_range("2020-01-01", "2026-01-01", freq="B"))
    folds = splits_for_timeframe("1d", ts, horizon=5)
    sizes = [len(f.train_idx) for f in folds]
    assert sizes == sorted(sizes), "an expanding window must not shrink"


def test_too_little_history_yields_no_folds_rather_than_a_bad_one():
    ts = pd.Series(pd.date_range("2025-01-01", periods=20, freq="B"))
    assert splits_for_timeframe("1d", ts, horizon=5) == []


# ------------------------------------------------------------------ metrics

def test_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 500))
    s = pd.Series(rng.normal(size=500) + y * 0.6)
    assert roc_auc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-9)


def test_precision_at_k_reads_the_top_of_the_ranking():
    scores = pd.Series([0.9, 0.8, 0.7, 0.1, 0.05])
    labels = pd.Series([1, 1, 0, 1, 1])
    assert precision_at_k(scores, labels, k=2) == 1.0
    assert precision_at_k(scores, labels, k=3) == pytest.approx(2 / 3)


def test_max_drawdown_is_negative_and_bounded():
    r = pd.Series([0.1, -0.5, 0.2, -0.1])
    dd = max_drawdown(r)
    assert -1.0 <= dd < 0


def test_sharpe_of_a_constant_series_is_not_a_number():
    assert np.isnan(sharpe_ratio(pd.Series([0.01] * 10)))


def test_evaluate_reports_the_expected_block():
    rng = np.random.default_rng(1)
    y = pd.Series(rng.integers(0, 2, 300))
    s = pd.Series(rng.random(300))
    out = evaluate(s, y, pd.Series(rng.normal(0, 0.01, 50)), k=10)
    for key in ("auc", "brier", "precision_at_10", "base_rate",
                "net_sharpe", "max_drawdown", "hit_rate", "n_trades"):
        assert key in out
