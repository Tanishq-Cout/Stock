"""Models, lowest rung first.

The ladder exists so that a headline number has something to be compared against.
A 54% hit rate means nothing on its own; a 54% hit rate where a persistence model
gets 50% and a five-feature logistic regression gets 51% means something.

Every model exposes the same two methods:
    fit(X, y, sample_weight) -> self
    score_up(X) -> P(label == +1), as a calibrated probability

`score_up` is deliberately a probability and not a raw margin, because position
sizing downstream needs "68% confident" to actually mean 68%.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# The five features the logistic baseline is allowed. Chosen before any results
# were looked at, so the baseline cannot be tuned to be easy to beat.
BASELINE_FEATURES = ["mom_rsi14", "trend_ema50_ratio", "vol_atr_pct",
                     "volu_ratio20", "rs_20"]


def _binary(y: pd.Series) -> np.ndarray:
    """The task: did the upper barrier get hit first?"""
    return (pd.Series(y).to_numpy() > 0).astype(int)


class PersistenceBaseline:
    """Rung 0a: assume the last bar's direction repeats.

    Carries no parameters at all. If a gradient-boosted model with 66 features
    cannot beat this, the features are not carrying information.
    """

    name = "persistence"

    def __init__(self, **_: object) -> None:
        self.base_rate_ = 0.5
        self.holdout_scores_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series,
            sample_weight: pd.Series | None = None) -> "PersistenceBaseline":
        self.base_rate_ = float(_binary(y).mean())
        return self

    def score_up(self, X: pd.DataFrame) -> np.ndarray:
        if "mom_roc1" not in X.columns:
            return np.full(len(X), self.base_rate_)
        last = X["mom_roc1"].to_numpy(dtype="float64")
        # Nudge above / below the base rate in the direction of the last bar.
        return np.clip(self.base_rate_ + 0.10 * np.sign(np.nan_to_num(last)), 0.01, 0.99)


class LogisticBaseline:
    """Rung 0b: logistic regression on five features, standardised.

    The bar the real model has to clear. Scaler parameters are fitted on training
    data only and reused unchanged -- fitting them on the full frame would leak
    test-period distribution into training.
    """

    name = "logistic"

    def __init__(self, features: list[str] | None = None, **_: object) -> None:
        self.features = features or BASELINE_FEATURES
        self.model_ = None
        self.cols_: list[str] = []
        self.mean_: pd.Series | None = None
        self.std_: pd.Series | None = None
        self.base_rate_ = 0.5
        self.holdout_scores_: np.ndarray | None = None

    def _prep(self, X: pd.DataFrame, fit: bool) -> np.ndarray:
        cols = self.cols_ or [c for c in self.features if c in X.columns]
        sub = X[cols].astype("float64")
        if fit:
            self.cols_ = cols
            self.mean_ = sub.mean()
            self.std_ = sub.std(ddof=0).replace(0, 1.0)
        z = (sub - self.mean_) / self.std_
        return z.fillna(0.0).to_numpy()

    def fit(self, X: pd.DataFrame, y: pd.Series,
            sample_weight: pd.Series | None = None) -> "LogisticBaseline":
        from sklearn.linear_model import LogisticRegression

        yb = _binary(y)
        self.base_rate_ = float(yb.mean())
        Z = self._prep(X, fit=True)
        if len(np.unique(yb)) < 2:
            self.model_ = None
            return self
        self.model_ = LogisticRegression(max_iter=1000, C=1.0)
        self.model_.fit(Z, yb,
                        sample_weight=None if sample_weight is None
                        else np.asarray(sample_weight, dtype="float64"))
        return self

    def score_up(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            return np.full(len(X), self.base_rate_)
        return self.model_.predict_proba(self._prep(X, fit=False))[:, 1]


@dataclass
class LightGBMParams:
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = -1
    min_child_samples: int = 100
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.7
    reg_lambda: float = 1.0
    random_state: int = 7
    n_jobs: int = -1
    verbosity: int = -1


class LightGBMSignalModel:
    """Rung 1-3: gradient boosting, pooled across symbols, then calibrated.

    Pooled means one model per timeframe trained over every symbol, not 500
    models. That gives roughly 500x the training data and forces the model to
    learn patterns that generalise rather than per-symbol quirks. Symbol identity
    is excluded on purpose; sector and liquidity context enter as features.

    Calibration is isotonic regression fitted on a held-out slice taken from the
    END of the training window, so the calibrator never sees test data and never
    sees data the booster was fitted on.
    """

    name = "lightgbm"

    def __init__(self, params: LightGBMParams | None = None,
                 calibration_fraction: float = 0.2, **_: object) -> None:
        self.params = params or LightGBMParams()
        self.calibration_fraction = calibration_fraction
        self.model_ = None
        self.calibrator_ = None
        self.cols_: list[str] = []
        self.base_rate_ = 0.5
        # Scores on the calibration slice -- data the booster was NOT fitted on.
        # The signal threshold is chosen from these, never from in-fit scores.
        self.holdout_scores_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series,
            sample_weight: pd.Series | None = None) -> "LightGBMSignalModel":
        import lightgbm as lgb

        yb = _binary(y)
        self.base_rate_ = float(yb.mean())
        self.cols_ = list(X.columns)
        if len(np.unique(yb)) < 2:
            self.model_ = None
            return self

        w = (np.ones(len(X)) if sample_weight is None
             else np.asarray(sample_weight, dtype="float64"))

        # Hold out the tail of the training window for calibration. Taking it
        # from the end rather than at random keeps the split chronological.
        n = len(X)
        n_cal = int(n * self.calibration_fraction)
        if n_cal < 200 or n - n_cal < 500:
            fit_idx, cal_idx = np.arange(n), np.array([], dtype=int)
        else:
            fit_idx, cal_idx = np.arange(n - n_cal), np.arange(n - n_cal, n)

        self.model_ = lgb.LGBMClassifier(**vars(self.params))
        self.model_.fit(X.iloc[fit_idx], yb[fit_idx], sample_weight=w[fit_idx])

        if len(cal_idx) and len(np.unique(yb[cal_idx])) == 2:
            from sklearn.isotonic import IsotonicRegression

            raw = self.model_.predict_proba(X.iloc[cal_idx])[:, 1]
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip",
                                                  y_min=0.0, y_max=1.0)
            self.calibrator_.fit(raw, yb[cal_idx])
            self.holdout_scores_ = self.calibrator_.predict(raw)
        else:
            log.warning("calibration slice too small or single-class; "
                        "returning uncalibrated probabilities")
        return self

    def score_up(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            return np.full(len(X), self.base_rate_)
        raw = self.model_.predict_proba(X[self.cols_])[:, 1]
        if self.calibrator_ is None:
            return raw
        return self.calibrator_.predict(raw)

    def importances(self, top: int = 25) -> pd.Series:
        """Feature importances -- what makes a signal auditable."""
        if self.model_ is None:
            return pd.Series(dtype="float64")
        s = pd.Series(self.model_.feature_importances_,
                      index=self.model_.feature_name_)
        return s.sort_values(ascending=False).head(top)


MODEL_REGISTRY = {
    "persistence": PersistenceBaseline,
    "logistic": LogisticBaseline,
    "lightgbm": LightGBMSignalModel,
}


def build_model(name: str, **kwargs):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; options: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
