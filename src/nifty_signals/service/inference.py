"""Live inference: the newest bar in, a ranked signal table out.

The feature pass here is `pipeline.latest_feature_rows`, which calls the same
`build_features` the training frame was built with. One implementation, not two.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import IST, Settings
from ..pipeline import latest_feature_rows
from .guard import DataGuard

log = logging.getLogger(__name__)


def load_model(settings: Settings, timeframe: str, model_name: str = "lightgbm"):
    path = settings.models_dir / f"{timeframe}_{model_name}.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"no trained model at {path}; run `nifty-signals train "
            f"--timeframe {timeframe} --model {model_name}` first")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _explain(row: pd.Series, importances: pd.Series, k: int = 3) -> str:
    """A short, human-readable reason for the signal.

    A signal nobody can interrogate will not be trusted, so every row carries
    the handful of features that weighed most and the value each took.
    """
    if importances is None or len(importances) == 0:
        return ""
    parts = []
    for feat in importances.index[:12]:
        if feat in row.index and pd.notna(row[feat]):
            parts.append(f"{feat}={row[feat]:.3g}")
        if len(parts) >= k:
            break
    return ", ".join(parts)


def generate_signals(
    settings: Settings,
    timeframe: str,
    model_name: str = "lightgbm",
    top_k: int = 10,
    symbols: list[str] | None = None,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Rank the universe right now. Returns an EMPTY frame if the guard refuses."""
    bundle = load_model(settings, timeframe, model_name)
    model, features = bundle["model"], bundle["features"]

    rows = latest_feature_rows(settings, timeframe, symbols)
    guard = DataGuard(timeframe)
    verdict = guard.check(rows, now)
    if not verdict.ok:
        log.error("%s", verdict)
        return pd.DataFrame()

    missing = [f for f in features if f not in rows.columns]
    for f in missing:
        rows[f] = np.nan
    if missing:
        log.warning("%d features missing at inference time: %s",
                    len(missing), ", ".join(missing[:5]))

    scores = model.score_up(rows[features])
    out = pd.DataFrame({
        "symbol": rows["symbol"].to_numpy(),
        "score": scores,
        "close": rows["close"].to_numpy(),
        "as_of": rows["timestamp"].to_numpy(),
    })
    out = out.sort_values("score", ascending=False).head(top_k).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))

    importances = getattr(model, "importances", lambda *_: pd.Series(dtype="float64"))()
    ranked_rows = rows.set_index("symbol")
    out["why"] = [_explain(ranked_rows.loc[s], importances) for s in out["symbol"]]
    out["timeframe"] = timeframe
    out["generated_at"] = pd.Timestamp.now(tz=IST)
    return out
