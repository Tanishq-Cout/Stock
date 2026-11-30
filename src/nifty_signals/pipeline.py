"""End-to-end orchestration: ingest -> features -> labels -> training frame.

Everything the research CLI and the live service both need lives here, so the
two cannot drift apart. A feature computed one way for training and another way
for inference is the classic reason a model that backtests well fails live.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BENCHMARK, TIMEFRAMES, Settings
from .data import BarStore, YFinanceProvider
from .data.base import plausibility_report
from .features import FEATURE_COLUMNS, build_features
from .labels import label_uniqueness_weights, triple_barrier_labels

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    timeframe: str
    symbols_requested: int
    symbols_returned: int
    rows: int
    flagged: int
    seconds: float

    def __str__(self) -> str:
        return (f"{self.timeframe}: {self.rows} rows for {self.symbols_returned}"
                f"/{self.symbols_requested} symbols in {self.seconds:.0f}s"
                + (f"  [{self.flagged} implausible bars flagged]" if self.flagged else ""))


def ingest(
    settings: Settings,
    timeframes: list[str],
    symbols: list[str] | None = None,
    provider: YFinanceProvider | None = None,
    limit: int | None = None,
) -> list[IngestReport]:
    """Download and store bars, plus the benchmark and the universe snapshot."""
    provider = provider or YFinanceProvider()
    store = BarStore(settings)

    universe = provider.constituents()
    store.write_universe(universe, pd.Timestamp.now(tz="Asia/Kolkata"))
    syms = symbols or universe["symbol"].tolist()
    if limit:
        syms = syms[:limit]

    reports = []
    for tf in timeframes:
        t0 = time.time()
        bars = provider.history(syms, tf)
        bench = provider.history([BENCHMARK], tf)
        flagged = len(plausibility_report(bars))
        store.write(bars, tf)
        store.write(bench, tf)
        reports.append(IngestReport(
            timeframe=tf, symbols_requested=len(syms),
            symbols_returned=int(bars["symbol"].nunique()) if len(bars) else 0,
            rows=len(bars), flagged=flagged, seconds=time.time() - t0,
        ))
        log.info("%s", reports[-1])
    return reports


def build_training_frame(
    settings: Settings,
    timeframe: str,
    symbols: list[str] | None = None,
    *,
    min_feature_coverage: float = 0.90,
    apply_liquidity_filter: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Features joined to labels and weights, ready for the backtester.

    Returns (frame, feature_columns). Rows that cannot be labelled, or that are
    still inside an indicator's warm-up, are dropped rather than imputed.
    """
    spec = TIMEFRAMES[timeframe]
    store = BarStore(settings)

    bars = store.read(timeframe, symbols)
    bars = bars[bars["symbol"] != BENCHMARK]
    if len(bars) == 0:
        raise ValueError(f"no stored bars for {timeframe}; run ingest first")

    bench = store.read(timeframe, [BENCHMARK])
    universe = store.universe_asof()

    parent_bars = {}
    for parent_tf in spec.parents:
        pb = store.read(parent_tf, symbols)
        pb = pb[pb["symbol"] != BENCHMARK]
        if len(pb):
            parent_bars[parent_tf] = pb

    feat = build_features(bars, timeframe, parent_bars=parent_bars,
                          benchmark_bars=bench, universe=universe)
    cols = FEATURE_COLUMNS(feat)

    labels = triple_barrier_labels(feat, spec.horizon, spec.atr_mult)
    labels = labels.dropna(subset=["label"]).reset_index(drop=True)
    labels["weight"] = label_uniqueness_weights(labels, spec.horizon).to_numpy()

    frame = feat.merge(labels[["timestamp", "symbol", "label", "label_ret", "weight"]],
                       on=["timestamp", "symbol"], how="inner")

    # Drop warm-up rows: a row missing most of its features teaches nothing.
    coverage = frame[cols].notna().mean(axis=1)
    before = len(frame)
    frame = frame[coverage >= min_feature_coverage].reset_index(drop=True)
    log.info("%s: dropped %d warm-up rows below %.0f%% feature coverage",
             timeframe, before - len(frame), min_feature_coverage * 100)

    if apply_liquidity_filter and "volu_turnover" in frame.columns:
        median_turnover = (frame.groupby("symbol", observed=True)["volu_turnover"]
                                .transform("median"))
        keep = median_turnover >= settings.min_avg_turnover
        dropped = int((~keep).sum())
        if dropped:
            log.info("%s: dropped %d rows on %d illiquid symbols (median turnover "
                     "below Rs %.0f)", timeframe, dropped,
                     int(frame.loc[~keep, "symbol"].nunique()), settings.min_avg_turnover)
        frame = frame[keep].reset_index(drop=True)

    if len(frame) == 0:
        raise ValueError(f"{timeframe}: no usable rows after filtering")

    return frame, cols


def latest_feature_rows(
    settings: Settings,
    timeframe: str,
    symbols: list[str] | None = None,
    provider: YFinanceProvider | None = None,
    lookback_bars: int = 260,
) -> pd.DataFrame:
    """The newest feature row per symbol, for live inference.

    Uses the SAME `build_features` call as training. That is the whole point:
    there is one implementation of the features, not two.
    """
    provider = provider or YFinanceProvider()
    spec = TIMEFRAMES[timeframe]
    store = BarStore(settings)

    universe = store.universe_asof()
    syms = symbols or (universe["symbol"].tolist() if len(universe) else [])
    if not syms:
        raise ValueError("no symbols; run ingest first or pass symbols explicitly")

    bars = provider.latest_bars(syms, timeframe, lookback_bars)
    bench = provider.latest_bars([BENCHMARK], timeframe, lookback_bars)
    parent_bars = {
        p: provider.latest_bars(syms, p, lookback_bars) for p in spec.parents
    }
    parent_bars = {k: v for k, v in parent_bars.items() if len(v)}

    feat = build_features(bars, timeframe, parent_bars=parent_bars,
                          benchmark_bars=bench, universe=universe)
    if len(feat) == 0:
        return feat
    return (feat.sort_values("timestamp")
                .groupby("symbol", observed=True)
                .tail(1)
                .reset_index(drop=True))
