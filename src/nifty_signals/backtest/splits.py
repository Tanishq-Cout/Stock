"""Purged, embargoed walk-forward splitting.

Plain k-fold leaks on time series. Two observations a few bars apart share most
of their label window, so putting one in train and the other in test is close to
testing on the training set. The fix has two parts:

  purge   -- drop training rows whose label window overlaps the test period
  embargo -- drop training rows immediately AFTER the test period too, because
             their features overlap the test window's outcomes

Splits are by calendar time, not by row, so every symbol moves through the folds
together and a fold is a genuine "what would I have known then".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardSplit:
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    purged: int
    embargoed: int

    def describe(self) -> str:
        return (f"fold {self.fold}: train {self.train_start.date()}..{self.train_end.date()} "
                f"({len(self.train_idx)} rows, {self.purged} purged, "
                f"{self.embargoed} embargoed) -> "
                f"test {self.test_start.date()}..{self.test_end.date()} "
                f"({len(self.test_idx)} rows)")


class PurgedWalkForward:
    """Rolling or expanding walk-forward folds over a timestamp column."""

    def __init__(
        self,
        train_period: pd.Timedelta,
        test_period: pd.Timedelta,
        label_span: pd.Timedelta,
        embargo: pd.Timedelta | None = None,
        expanding: bool = True,
        max_folds: int | None = None,
    ) -> None:
        self.train_period = train_period
        self.test_period = test_period
        self.label_span = label_span
        self.embargo = embargo if embargo is not None else label_span
        self.expanding = expanding
        self.max_folds = max_folds

    def split(self, timestamps: pd.Series) -> list[WalkForwardSplit]:
        ts = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True))
        order = np.arange(len(ts))
        t_min, t_max = ts.min(), ts.max()

        folds: list[WalkForwardSplit] = []
        test_start = t_min + self.train_period
        fold = 0
        while test_start + self.test_period <= t_max:
            test_end = test_start + self.test_period
            train_start = t_min if self.expanding else test_start - self.train_period

            in_test = (ts >= test_start) & (ts < test_end)
            raw_train = (ts >= train_start) & (ts < test_start)

            # Purge: a training row whose label window reaches into the test
            # period has seen test-period outcomes.
            purge_from = test_start - self.label_span
            purged_mask = raw_train & (ts >= purge_from)

            # Embargo: training rows just after the test period overlap its
            # outcomes from the other side.
            after = (ts >= test_end) & (ts < test_end + self.embargo)
            embargo_mask = after  # excluded from training by construction below

            train_mask = raw_train & ~purged_mask
            if train_mask.sum() == 0 or in_test.sum() == 0:
                test_start = test_end
                fold += 1
                continue

            folds.append(WalkForwardSplit(
                fold=fold,
                train_idx=order[train_mask.to_numpy()],
                test_idx=order[in_test.to_numpy()],
                train_start=ts[train_mask].min(),
                train_end=ts[train_mask].max(),
                test_start=test_start,
                test_end=test_end,
                purged=int(purged_mask.sum()),
                embargoed=int(embargo_mask.sum()),
            ))
            fold += 1
            test_start = test_end
            if self.max_folds and len(folds) >= self.max_folds:
                break
        return folds


def splits_for_timeframe(timeframe: str, timestamps: pd.Series,
                         horizon: int, max_folds: int | None = None) -> list[WalkForwardSplit]:
    """Sensible fold geometry per timeframe, given how much history each has."""
    bar_span = {"5m": pd.Timedelta(minutes=5), "15m": pd.Timedelta(minutes=15),
                "1h": pd.Timedelta(hours=1), "1d": pd.Timedelta(days=1)}[timeframe]
    geometry = {
        "5m": (pd.Timedelta(days=14), pd.Timedelta(days=5)),
        "15m": (pd.Timedelta(days=21), pd.Timedelta(days=7)),
        "1h": (pd.Timedelta(days=180), pd.Timedelta(days=30)),
        "1d": (pd.Timedelta(days=365), pd.Timedelta(days=90)),
    }[timeframe]
    train_period, test_period = geometry
    label_span = bar_span * horizon
    return PurgedWalkForward(
        train_period=train_period,
        test_period=test_period,
        label_span=label_span,
        embargo=label_span,
        expanding=True,
        max_folds=max_folds,
    ).split(timestamps)
