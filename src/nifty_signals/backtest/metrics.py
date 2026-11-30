"""Evaluation metrics.

Accuracy is deliberately absent. With a dominant "nothing happened" class a model
can score high accuracy by never signalling, so it is a misleading headline.
Precision at top-k is the metric that maps to how the system is actually used:
act on the ten most confident signals, ignore the other 490.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def precision_at_k(scores: pd.Series, outcomes: pd.Series, k: int = 10) -> float:
    """Share of the top-k scored rows whose outcome was positive."""
    df = pd.DataFrame({"s": scores, "y": outcomes}).dropna()
    if len(df) == 0:
        return float("nan")
    top = df.nlargest(min(k, len(df)), "s")
    return float((top["y"] > 0).mean())


def sharpe_ratio(returns: pd.Series, periods_per_year: float = 252.0) -> float:
    """Annualised Sharpe. Undefined when the series has no real dispersion.

    The zero-variance guard is relative, not `== 0`: a constant series carries
    float noise of order 1e-18, which an exact comparison misses and which then
    divides into a Sharpe of 1e16. An absurd number in a results table is worse
    than a missing one.
    """
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    scale = max(abs(r.mean()), 1e-12)
    if not np.isfinite(sd) or sd <= scale * 1e-9:
        return float("nan")
    return float(r.mean() / sd * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    r = pd.Series(returns).dropna()
    if len(r) == 0:
        return float("nan")
    equity = (1.0 + r).cumprod()
    peak = equity.cummax()
    return float((equity / peak - 1.0).min())


def hit_rate(returns: pd.Series) -> float:
    r = pd.Series(returns).dropna()
    return float((r > 0).mean()) if len(r) else float("nan")


def payoff_ratio(returns: pd.Series) -> float:
    r = pd.Series(returns).dropna()
    wins, losses = r[r > 0], r[r < 0]
    if len(wins) == 0 or len(losses) == 0:
        return float("nan")
    return float(wins.mean() / abs(losses.mean()))


def roc_auc(scores: pd.Series, labels: pd.Series) -> float:
    """AUC of a binary target. Implemented from ranks so sklearn stays optional."""
    df = pd.DataFrame({"s": scores, "y": labels}).dropna()
    y = (df["y"] > 0).to_numpy()
    if y.all() or not y.any():
        return float("nan")
    ranks = df["s"].rank(method="average").to_numpy()
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def brier_score(prob: pd.Series, labels: pd.Series) -> float:
    df = pd.DataFrame({"p": prob, "y": labels}).dropna()
    if len(df) == 0:
        return float("nan")
    return float(((df["p"] - (df["y"] > 0).astype(float)) ** 2).mean())


def calibration_table(prob: pd.Series, labels: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Predicted probability against realised frequency, for the reliability curve."""
    df = pd.DataFrame({"p": prob, "y": (pd.Series(labels) > 0).astype(float)}).dropna()
    if len(df) == 0:
        return pd.DataFrame(columns=["bin", "n", "mean_predicted", "observed"])
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    g = df.groupby("bin", observed=True).agg(
        n=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean"))
    return g.reset_index()


def evaluate(
    scores: pd.Series,
    labels: pd.Series,
    net_returns: pd.Series | None = None,
    k: int = 10,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """The metric block reported for every fold and every model."""
    out: dict[str, float] = {
        "n": float(len(pd.Series(scores).dropna())),
        "auc": roc_auc(scores, labels),
        "brier": brier_score(scores, labels),
        f"precision_at_{k}": precision_at_k(scores, labels, k),
        "base_rate": float((pd.Series(labels) > 0).mean()),
    }
    if net_returns is not None and len(pd.Series(net_returns).dropna()):
        r = pd.Series(net_returns).dropna()
        out.update({
            "net_mean_return": float(r.mean()),
            "net_sharpe": sharpe_ratio(r, periods_per_year),
            "max_drawdown": max_drawdown(r),
            "hit_rate": hit_rate(r),
            "payoff_ratio": payoff_ratio(r),
            "n_trades": float(len(r)),
        })
    return out
