"""Walk-forward backtest runner.

One pass produces, per fold: a fitted model, out-of-sample scores, net-of-cost
trade returns for the signals that cleared the threshold, and the metric block.

Two rules are enforced here rather than left to discipline:

  * The signal threshold is fitted on the training fold's own calibration tail,
    never on the test fold. Choosing a threshold by looking at test results is
    the easiest way to manufacture an edge that does not exist.
  * Trades are entered at the NEXT bar's open (the label already assumes this)
    and costed with participation measured against the entry bar's volume.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import TIMEFRAMES, CostConfig
from ..models import build_model
from .costs import CostModel
from .metrics import evaluate
from .splits import WalkForwardSplit, splits_for_timeframe

log = logging.getLogger(__name__)

PERIODS_PER_YEAR = {"5m": 75 * 252.0, "15m": 25 * 252.0, "1h": 7 * 252.0, "1d": 252.0}


@dataclass
class FoldResult:
    fold: int
    model_name: str
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    threshold: float
    metrics: dict[str, float]
    n_train: int
    n_test: int
    predictions: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)


@dataclass
class BacktestResult:
    timeframe: str
    model_name: str
    folds: list[FoldResult]
    per_fold: pd.DataFrame
    overall: dict[str, float]
    importances: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))

    def summary(self) -> str:
        m = self.overall
        return (f"{self.timeframe}/{self.model_name}: "
                f"AUC {m.get('auc', float('nan')):.4f}  "
                f"P@10 {m.get('precision_at_10', float('nan')):.3f} "
                f"(base {m.get('base_rate', float('nan')):.3f})  "
                f"net Sharpe {m.get('net_sharpe', float('nan')):.2f}  "
                f"trades {int(m.get('n_trades', 0))}  "
                f"folds {len(self.folds)}")


def _pick_threshold(model, X_train: pd.DataFrame,
                    target_rate: float = 0.10) -> float:
    """Signal on roughly the top `target_rate` of scores, chosen out-of-fit.

    The threshold MUST come from data the model was not fitted on. Scores on
    in-fit rows are inflated -- a boosted tree partly memorises its training
    set -- so a quantile taken there does not transfer to test scores, and the
    realised signal rate drifts far from the target.

    `LightGBMSignalModel` holds back a calibration slice, so its scores on that
    slice are used. Models with no holdout fall back to training scores, which
    is acceptable for the low-capacity baselines.
    """
    holdout = getattr(model, "holdout_scores_", None)
    scores = (np.asarray(holdout, dtype="float64")
              if holdout is not None and len(holdout)
              else np.asarray(model.score_up(X_train), dtype="float64"))
    finite = scores[np.isfinite(scores)]
    if len(finite) == 0:
        return 0.5
    return float(np.quantile(finite, 1.0 - target_rate))


def run_walk_forward(
    frame: pd.DataFrame,
    feature_cols: list[str],
    timeframe: str,
    model_name: str = "lightgbm",
    *,
    notional: float = 100_000.0,
    target_signal_rate: float = 0.10,
    top_k: int = 10,
    select: str = "cross_sectional",
    max_folds: int | None = None,
    cost_config: CostConfig | None = None,
    model_kwargs: dict | None = None,
) -> BacktestResult:
    """Run purged walk-forward for one timeframe and one model.

    `frame` must carry: timestamp, symbol, label, label_ret, weight, volume,
    close, plus every column in `feature_cols`.
    """
    spec = TIMEFRAMES[timeframe]
    needed = {"timestamp", "symbol", "label", "label_ret", "volume", "close"}
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"run_walk_forward: missing columns {sorted(missing)}")

    df = frame.dropna(subset=["label", "label_ret"]).sort_values("timestamp")
    df = df.reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("no labelled rows to backtest")

    folds = splits_for_timeframe(timeframe, df["timestamp"], spec.horizon, max_folds)
    if not folds:
        raise ValueError(
            f"{timeframe}: not enough history for a single walk-forward fold "
            f"({df['timestamp'].min().date()} to {df['timestamp'].max().date()})")

    costs = CostModel(cost_config)
    weights = df["weight"] if "weight" in df.columns else pd.Series(1.0, index=df.index)

    results: list[FoldResult] = []
    all_preds: list[pd.DataFrame] = []
    last_model = None

    for split in folds:
        tr, te = split.train_idx, split.test_idx
        X_tr, X_te = df.loc[tr, feature_cols], df.loc[te, feature_cols]
        y_tr, y_te = df.loc[tr, "label"], df.loc[te, "label"]
        if y_tr.nunique() < 2 or len(te) == 0:
            continue

        model = build_model(model_name, **(model_kwargs or {}))
        model.fit(X_tr, y_tr, sample_weight=weights.loc[tr])
        last_model = model

        threshold = _pick_threshold(model, X_tr, target_signal_rate)
        scores = model.score_up(X_te)

        preds = pd.DataFrame({
            "timestamp": df.loc[te, "timestamp"].to_numpy(),
            "symbol": df.loc[te, "symbol"].to_numpy(),
            "score": scores,
            "label": y_te.to_numpy(),
            "gross_ret": df.loc[te, "label_ret"].to_numpy(),
            "volume": df.loc[te, "volume"].to_numpy(),
            "close": df.loc[te, "close"].to_numpy(),
            "fold": split.fold,
        })

        bar_value = (preds["close"] * preds["volume"]).replace(0, np.nan)
        preds["participation"] = (notional / bar_value).clip(upper=1.0).fillna(1.0)
        preds["cost"] = preds["participation"].map(
            lambda p: costs.round_trip_fraction(notional, float(p)))
        preds["net_ret"] = preds["gross_ret"] - preds["cost"]

        if select == "cross_sectional":
            # Top-k by score within each bar. Rank is unaffected by the score
            # distribution shifting, so the realised trade count stays stable.
            rank = preds.groupby("timestamp", observed=True)["score"] \
                        .rank(ascending=False, method="first")
            preds["signalled"] = rank <= top_k
        elif select == "threshold":
            preds["signalled"] = preds["score"] >= threshold
        else:
            raise ValueError(f"unknown select mode {select!r}")

        traded = preds.loc[preds["signalled"], "net_ret"]
        metrics = evaluate(preds["score"], preds["label"], traded,
                           k=top_k, periods_per_year=PERIODS_PER_YEAR[timeframe])
        # Realised signal rate against the target: if these diverge, the
        # threshold is not transferring from training to test.
        metrics["signal_rate"] = float(preds["signalled"].mean())

        results.append(FoldResult(
            fold=split.fold, model_name=model_name,
            test_start=split.test_start, test_end=split.test_end,
            threshold=threshold, metrics=metrics,
            n_train=len(tr), n_test=len(te), predictions=preds,
        ))
        all_preds.append(preds)

    if not results:
        raise ValueError("every fold was skipped; check label balance and history")

    per_fold = pd.DataFrame([{"fold": r.fold, "test_start": r.test_start,
                              "test_end": r.test_end, "threshold": r.threshold,
                              "n_train": r.n_train, "n_test": r.n_test, **r.metrics}
                             for r in results])

    pooled = pd.concat(all_preds, ignore_index=True)
    traded = pooled.loc[pooled["signalled"], "net_ret"]
    overall = evaluate(pooled["score"], pooled["label"], traded,
                       k=top_k, periods_per_year=PERIODS_PER_YEAR[timeframe])
    overall["signal_rate"] = float(pooled["signalled"].mean())
    overall["folds"] = float(len(results))
    overall["folds_auc_above_half"] = float((per_fold["auc"] > 0.5).sum())
    overall["mean_fold_auc"] = float(per_fold["auc"].mean())
    overall["std_fold_auc"] = float(per_fold["auc"].std(ddof=1)) if len(per_fold) > 1 else 0.0

    importances = (last_model.importances()
                   if hasattr(last_model, "importances") else pd.Series(dtype="float64"))

    return BacktestResult(timeframe=timeframe, model_name=model_name, folds=results,
                          per_fold=per_fold, overall=overall, importances=importances)


def compare_models(
    frame: pd.DataFrame,
    feature_cols: list[str],
    timeframe: str,
    models: tuple[str, ...] = ("persistence", "logistic", "lightgbm"),
    **kwargs,
) -> tuple[pd.DataFrame, dict[str, BacktestResult]]:
    """Run the whole ladder so the headline number has something to beat."""
    out: dict[str, BacktestResult] = {}
    rows = []
    for name in models:
        try:
            res = run_walk_forward(frame, feature_cols, timeframe, name, **kwargs)
        except Exception as exc:
            log.error("%s/%s failed: %s", timeframe, name, exc)
            continue
        out[name] = res
        rows.append({"timeframe": timeframe, "model": name, **res.overall})
    return pd.DataFrame(rows), out
