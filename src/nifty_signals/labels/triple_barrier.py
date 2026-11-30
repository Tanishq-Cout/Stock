"""Triple-barrier labelling with ATR-scaled barriers.

A naive "will the next bar close higher?" target is dominated by noise, ignores
magnitude, and has no notion of a stop. The triple barrier fixes all three: from
each decision bar, walk forward and record which of three barriers is touched
first.

    +1  the upper barrier, entry + k * ATR
    -1  the lower barrier, entry - k * ATR
     0  the vertical barrier, h bars later -- nothing happened in time

Scaling by ATR rather than a fixed percentage is what makes the label mean the
same thing for a quiet large-cap and a volatile small-cap.

Entry is the NEXT bar's open, not the current close. A decision made on the close
of bar t can only be filled at t+1, and labelling against the close of t would
quietly hand the model a fill it could never get.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _label_one_symbol(g: pd.DataFrame, horizon: int, atr_mult: float,
                      atr_col: str) -> pd.DataFrame:
    g = g.sort_values("timestamp").reset_index(drop=True)
    n = len(g)

    entry = g["open"].shift(-1).to_numpy(dtype="float64")   # fill at next bar's open
    atr = g[atr_col].to_numpy(dtype="float64")
    high = g["high"].to_numpy(dtype="float64")
    low = g["low"].to_numpy(dtype="float64")
    close = g["close"].to_numpy(dtype="float64")

    label = np.full(n, np.nan)
    touch_bar = np.full(n, np.nan)
    ret = np.full(n, np.nan)

    for i in range(n):
        if i + 1 >= n or not np.isfinite(entry[i]) or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        last = min(i + horizon, n - 1)
        if last <= i:
            continue
        up = entry[i] + atr_mult * atr[i]
        dn = entry[i] - atr_mult * atr[i]

        hit = 0
        at = last
        for j in range(i + 1, last + 1):
            touched_up = high[j] >= up
            touched_dn = low[j] <= dn
            if touched_up and touched_dn:
                # Both barriers inside one bar: the path is unknown, so resolve
                # against the trade rather than flatter it.
                hit, at = -1, j
                break
            if touched_up:
                hit, at = 1, j
                break
            if touched_dn:
                hit, at = -1, j
                break

        label[i] = float(hit)
        touch_bar[i] = float(at)
        exit_price = up if hit == 1 else dn if hit == -1 else close[at]
        ret[i] = exit_price / entry[i] - 1.0

    out = g[["timestamp", "symbol"]].copy()
    out["label"] = label
    out["label_entry"] = entry
    out["label_exit_idx"] = touch_bar
    out["label_ret"] = ret
    out["label_holding_bars"] = touch_bar - np.arange(n, dtype="float64")
    return out


def triple_barrier_labels(
    features: pd.DataFrame,
    horizon: int,
    atr_mult: float,
    atr_col: str = "vol_atr",
) -> pd.DataFrame:
    """Label every row of a feature frame. Returns one row per input row.

    Rows too close to the end of the series to resolve get label NaN and are
    dropped before training -- never silently labelled 0.
    """
    required = {"timestamp", "symbol", "open", "high", "low", "close", atr_col}
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"triple_barrier_labels: missing columns {sorted(missing)}")

    parts = [
        _label_one_symbol(g, horizon, atr_mult, atr_col)
        for _, g in features.groupby("symbol", observed=True, sort=True)
    ]
    if not parts:
        return features.head(0)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def label_uniqueness_weights(labels: pd.DataFrame, horizon: int) -> pd.Series:
    """Weight each observation by how much of its label window it owns alone.

    Overlapping windows mean adjacent rows share outcome information. Left
    unweighted, a cluster of near-identical observations counts as many
    independent ones and the model over-trusts it.

    Concurrency is counted per symbol over the bars each label actually spans.
    """
    weights = pd.Series(1.0, index=labels.index)

    for _, g in labels.groupby("symbol", observed=True, sort=True):
        g = g.sort_values("timestamp")
        idx = g.index.to_numpy()
        n = len(g)
        start = np.arange(n)
        span = g["label_holding_bars"].to_numpy(dtype="float64")
        span = np.where(np.isfinite(span), span, horizon)
        end = np.minimum(start + np.maximum(span, 1.0), n - 1).astype(int)

        # How many label windows cover each bar.
        concurrency = np.zeros(n + 1)
        for s, e in zip(start, end):
            concurrency[s:e + 1] += 1.0
        concurrency[concurrency == 0] = 1.0

        uniq = np.array([
            float(np.mean(1.0 / concurrency[s:e + 1])) if e >= s else 1.0
            for s, e in zip(start, end)
        ])
        weights.loc[idx] = uniq

    mean = weights.mean()
    return weights / mean if mean > 0 else weights
