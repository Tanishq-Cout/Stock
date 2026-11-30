"""Turn OHLCV bars into the numeric feature matrix the model sees.

This module is the translation layer the project is really about: every pattern a
trader reads off a candlestick chart becomes a column here.

The no-lookahead rules (design doc, Feature Engineering) are enforced in three
places:
  1. `indicators.py` uses trailing windows only.
  2. `bar_available_at` separates a bar's timestamp from the moment it is usable.
  3. `_join_parent` merges higher timeframes as-of availability, never as-of
     timestamp -- so a 10:07 decision cannot see the 09:15-10:15 hourly bar.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import IST, MARKET_CLOSE, TIMEFRAMES
from . import indicators as ind

log = logging.getLogger(__name__)

# Parent state carried down to a child timeframe. Deliberately small: the point
# is regime context ("the daily is bullish"), not a second full feature set.
PARENT_FEATURES = ["trend_ema21_ratio", "trend_adx", "mom_rsi14",
                   "vol_atr_pct", "mom_roc5", "trend_slope20"]


def bar_available_at(ts: pd.Series, timeframe: str) -> pd.Series:
    """The instant a bar is complete and therefore usable for a decision.

    A bar's timestamp is its OPEN. Using the timestamp for a higher-timeframe
    join would let a 10:07 decision read an hourly bar that does not close until
    10:15 -- the single most common lookahead bug in retail backtests.

    Daily bars arrive stamped 05:30 IST (midnight UTC) from the provider, but a
    daily bar is only complete at the market close on its own date.
    """
    ts = pd.to_datetime(ts, utc=True).dt.tz_convert(IST)
    if timeframe == "1d":
        return ts.dt.normalize() + pd.Timedelta(hours=MARKET_CLOSE[0],
                                                minutes=MARKET_CLOSE[1])
    minutes = {"5m": 5, "15m": 15, "1h": 60}[timeframe]
    avail = ts + pd.Timedelta(minutes=minutes)
    # The session's final bar is truncated by the close: NSE's last hourly bar
    # opens 15:15 and ends at 15:30, not 16:15. Capping here keeps availability
    # exact; erring the other way would only ever make a signal later, not wrong.
    session_close = ts.dt.normalize() + pd.Timedelta(hours=MARKET_CLOSE[0],
                                                     minutes=MARKET_CLOSE[1])
    return avail.where(avail <= session_close, session_close)


# --------------------------------------------------------------------- per symbol


def _per_symbol(df: pd.DataFrame, fn) -> pd.DataFrame:
    """Apply `fn` to each symbol's slice and stack the results.

    Written as an explicit loop rather than `groupby.apply`: pandas 3 drops the
    grouping column inside apply, and every function here needs `symbol` on the
    frame it returns.
    """
    parts = [fn(g) for _, g in df.groupby("symbol", observed=True, sort=True)]
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return df.head(0)
    return pd.concat(parts, ignore_index=True)


def _single_symbol_features(g: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Compute every base feature for one symbol's bar series."""
    g = g.sort_values("timestamp").reset_index(drop=True)
    o, h, l, c, v = (g["open"], g["high"], g["low"], g["close"], g["volume"])
    out = pd.DataFrame(index=g.index)
    out["timestamp"] = g["timestamp"]
    out["symbol"] = g["symbol"]
    out["close"] = c
    out["open"] = o
    out["high"] = h
    out["low"] = l
    out["volume"] = v

    # ---- trend: where is price relative to its own means, and how cleanly
    for n in (9, 21, 50, 200):
        e = ind.ema(c, n)
        out[f"trend_ema{n}_ratio"] = c / e - 1.0
        out[f"trend_ema{n}_slope"] = e.pct_change(5)
    out["trend_ema9_21"] = ind.ema(c, 9) / ind.ema(c, 21) - 1.0
    out["trend_ema21_50"] = ind.ema(c, 21) / ind.ema(c, 50) - 1.0
    out["trend_adx"] = ind.adx(h, l, c, 14)
    au, ad = ind.aroon(h, l, 25)
    out["trend_aroon_up"], out["trend_aroon_dn"] = au, ad
    out["trend_aroon_osc"] = au - ad
    for n in (20, 50):
        sl, r2 = ind.slope_r2(c, n)
        out[f"trend_slope{n}"], out[f"trend_r2_{n}"] = sl, r2

    # ---- momentum: is the move stretched, is it accelerating
    out["mom_rsi14"] = ind.rsi(c, 14)
    out["mom_rsi7"] = ind.rsi(c, 7)
    k, d = ind.stochastic(h, l, c, 14, 3)
    out["mom_stoch_k"], out["mom_stoch_d"] = k, d
    line, sig, hist = ind.macd(c)
    out["mom_macd"] = line / c          # scale-free, so it is comparable across symbols
    out["mom_macd_signal"] = sig / c
    out["mom_macd_hist"] = hist / c
    for n in (1, 5, 10, 20, 60):
        out[f"mom_roc{n}"] = ind.roc(c, n)
    out["mom_williams_r"] = ind.williams_r(h, l, c, 14)

    # ---- volatility: regime, and whether it is expanding
    a = ind.atr(h, l, c, 14)
    out["vol_atr"] = a
    out["vol_atr_pct"] = a / c
    bw, pb = ind.bollinger(c, 20, 2.0)
    out["vol_bb_width"], out["vol_bb_pctb"] = bw, pb
    out["vol_keltner_pos"] = ind.keltner_position(h, l, c, 20, 2.0)
    rv10, rv20 = ind.realised_vol(c, 10), ind.realised_vol(c, 20)
    out["vol_rv10"], out["vol_rv20"] = rv10, rv20
    out["vol_ratio"] = rv10 / rv20.replace(0, np.nan)

    # ---- volume: is the move backed by participation
    vol_mean20 = v.rolling(20, min_periods=20).mean()
    out["volu_ratio20"] = v / vol_mean20.replace(0, np.nan)
    o_ = ind.obv(c, v)
    out["volu_obv_slope"] = o_.diff(10) / vol_mean20.replace(0, np.nan) / 10.0
    out["volu_mfi"] = ind.money_flow_index(h, l, c, v, 14)
    signed = np.sign(c.diff()).fillna(0.0) * v
    out["volu_updown"] = (signed.rolling(10, min_periods=10).sum()
                          / v.rolling(10, min_periods=10).sum().replace(0, np.nan))
    session = g["timestamp"].dt.normalize()
    if timeframe != "1d":
        vwap = ind.session_vwap(h, l, c, v, session)
        out["volu_vwap_dist"] = c / vwap - 1.0
    else:
        out["volu_vwap_dist"] = c / ind.sma(c, 20).replace(0, np.nan) - 1.0
    out["volu_turnover"] = c * v

    # ---- price structure: where price sits in its recent range
    for n in (20, 50):
        hh = h.rolling(n, min_periods=n).max()
        ll = l.rolling(n, min_periods=n).min()
        out[f"struct_dist_high{n}"] = c / hh.replace(0, np.nan) - 1.0
        out[f"struct_dist_low{n}"] = c / ll.replace(0, np.nan) - 1.0
        out[f"struct_range_pos{n}"] = (c - ll) / (hh - ll).replace(0, np.nan)
    out["struct_bars_since_high20"] = h.rolling(20, min_periods=20).apply(
        lambda w: float(len(w) - 1 - np.argmax(w)), raw=True)
    step = np.power(10.0, np.floor(np.log10(c.where(c > 0))) - 1.0)
    out["struct_round_dist"] = (c - (c / step).round() * step).abs() / c

    # ---- candle geometry: the shapes a trader names
    rng_ = (h - l).replace(0, np.nan)
    out["cndl_body_ratio"] = (c - o) / rng_
    out["cndl_upper_wick"] = (h - np.maximum(o, c)) / rng_
    out["cndl_lower_wick"] = (np.minimum(o, c) - l) / rng_
    out["cndl_range_pct"] = rng_ / c
    out["cndl_gap"] = o / c.shift(1) - 1.0
    direction = np.sign(c - o)
    same = direction.eq(direction.shift(1))
    streak = same.groupby((~same).cumsum()).cumsum() + 1
    out["cndl_consec"] = (streak * direction).fillna(0.0)
    out["cndl_body3"] = ((c - o) / rng_).rolling(3, min_periods=3).sum()

    # ---- time context: the session has structure of its own
    if timeframe != "1d":
        mins = g["timestamp"].dt.hour * 60 + g["timestamp"].dt.minute
        open_min = 9 * 60 + 15
        close_min = MARKET_CLOSE[0] * 60 + MARKET_CLOSE[1]
        out["time_since_open"] = (mins - open_min).clip(lower=0)
        out["time_to_close"] = (close_min - mins).clip(lower=0)
        out["time_first_hour"] = (out["time_since_open"] <= 60).astype("float64")
        out["time_last_hour"] = (out["time_to_close"] <= 60).astype("float64")
        out["time_is_first_bar"] = (session != session.shift(1)).astype("float64")
    out["time_dow"] = g["timestamp"].dt.dayofweek.astype("float64")

    return out


# --------------------------------------------------------------------- assembly


def _join_parent(child: pd.DataFrame, parent: pd.DataFrame,
                 child_tf: str, parent_tf: str) -> pd.DataFrame:
    """Attach the last COMPLETED parent bar's state to each child bar."""
    cols = [c for c in PARENT_FEATURES if c in parent.columns]
    if not cols:
        return child

    p = parent[["timestamp", "symbol", *cols]].copy()
    p["_avail"] = bar_available_at(p["timestamp"], parent_tf)
    p = p.drop(columns=["timestamp"]).rename(
        columns={c: f"mtf_{parent_tf}_{c}" for c in cols})

    c = child.copy()
    c["_avail"] = bar_available_at(c["timestamp"], child_tf)

    c = c.sort_values("_avail", kind="stable")
    p = p.sort_values("_avail", kind="stable")
    merged = pd.merge_asof(
        c, p, on="_avail", by="symbol",
        direction="backward", allow_exact_matches=True,
    )
    return merged.drop(columns=["_avail"])


def _add_relative_strength(feat: pd.DataFrame, bench: pd.DataFrame,
                           timeframe: str) -> pd.DataFrame:
    """Return relative to the Nifty 500 index, plus beta and correlation.

    The index bar is available at the same instant as the stock bar, so this is
    an exact-timestamp join -- no shift needed, and none applied.
    """
    if bench is None or len(bench) == 0:
        for n in (5, 20, 60):
            feat[f"rs_{n}"] = np.nan
        feat["rs_beta60"] = np.nan
        feat["rs_corr60"] = np.nan
        return feat

    b = bench.sort_values("timestamp").reset_index(drop=True)
    b_ret = b["close"].pct_change()
    bm = pd.DataFrame({"timestamp": b["timestamp"], "bench_ret": b_ret})
    for n in (5, 20, 60):
        bm[f"bench_roc{n}"] = b["close"].pct_change(n)

    feat = feat.merge(bm, on="timestamp", how="left")
    for n in (5, 20, 60):
        feat[f"rs_{n}"] = feat[f"mom_roc{n}"] - feat[f"bench_roc{n}"]

    def _beta(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values("timestamp").copy()
        r = g["close"].pct_change()
        br = g["bench_ret"]
        cov = r.rolling(60, min_periods=40).cov(br)
        var = br.rolling(60, min_periods=40).var()
        g["rs_beta60"] = cov / var.replace(0, np.nan)
        g["rs_corr60"] = r.rolling(60, min_periods=40).corr(br)
        return g

    feat = _per_symbol(feat, _beta)
    return feat.drop(columns=[c for c in feat.columns if c.startswith("bench_")])


def _add_sector_relative(feat: pd.DataFrame, universe: pd.DataFrame | None) -> pd.DataFrame:
    """Return minus the cross-sectional mean of the symbol's own sector.

    Computed within a timestamp only, so it uses no future information -- every
    input is a bar that closed at the same instant.
    """
    if universe is None or "sector" not in getattr(universe, "columns", []):
        feat["sect_rel_roc5"] = np.nan
        feat["sect_rel_roc20"] = np.nan
        return feat

    feat = feat.merge(universe[["symbol", "sector"]], on="symbol", how="left")
    for n in (5, 20):
        sector_mean = feat.groupby(["timestamp", "sector"], observed=True)[f"mom_roc{n}"] \
                          .transform("mean")
        feat[f"sect_rel_roc{n}"] = feat[f"mom_roc{n}"] - sector_mean
    return feat.drop(columns=["sector"])


def build_features(
    bars: pd.DataFrame,
    timeframe: str,
    *,
    parent_bars: dict[str, pd.DataFrame] | None = None,
    benchmark_bars: pd.DataFrame | None = None,
    universe: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Full feature matrix for one timeframe.

    `parent_bars` maps a higher timeframe name to its raw bars; each parent's own
    base features are computed, then joined on availability.
    """
    if len(bars) == 0:
        return bars.head(0)

    spec = TIMEFRAMES[timeframe]
    feat = _per_symbol(bars, lambda g: _single_symbol_features(g, timeframe))

    for parent_tf in spec.parents:
        pb = (parent_bars or {}).get(parent_tf)
        if pb is None or len(pb) == 0:
            log.warning("%s: no %s bars supplied; parent context will be missing",
                        timeframe, parent_tf)
            continue
        pfeat = _per_symbol(pb, lambda g: _single_symbol_features(g, parent_tf))
        feat = _join_parent(feat, pfeat, timeframe, parent_tf)

    bench_feat = None
    if benchmark_bars is not None and len(benchmark_bars):
        bench_feat = benchmark_bars.sort_values("timestamp").reset_index(drop=True)
    feat = _add_relative_strength(feat, bench_feat, timeframe)
    feat = _add_sector_relative(feat, universe)

    feat = feat.replace([np.inf, -np.inf], np.nan)
    return feat.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


NON_FEATURE_COLUMNS = {"timestamp", "symbol", "open", "high", "low", "close",
                       "volume", "vol_atr", "volu_turnover"}


def FEATURE_COLUMNS(df: pd.DataFrame) -> list[str]:
    """Model inputs: every numeric column that is not raw price or bookkeeping."""
    return [c for c in df.columns
            if c not in NON_FEATURE_COLUMNS
            and pd.api.types.is_numeric_dtype(df[c])]
