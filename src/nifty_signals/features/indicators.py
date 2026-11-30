"""Indicators, hand-written so the no-lookahead property stays visible.

Every function here uses only trailing windows. There is no `center=True`, no
`bfill`, and no interpolation anywhere in this file -- that is the whole point of
not pulling in a third-party indicator library. If you add a function, the rule
is: the value at index i may depend on indices <= i and nothing else.

All functions take and return plain pandas Series for a SINGLE symbol.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------- trend


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing -- the averaging RSI, ATR and ADX are defined with."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def slope_r2(s: pd.Series, n: int) -> tuple[pd.Series, pd.Series]:
    """Rolling least-squares slope of log price, and its R-squared.

    Slope is in log-return units per bar; R-squared says how cleanly the move is
    trending, which is the numeric form of "this is a clean trend, not a drift".

    Computed in closed form rather than with `rolling.apply` -- the per-window
    Python callback costs minutes across 500 symbols, this costs seconds. For a
    window ending at global index i, the local x values are 0..n-1, so
    sum(x*y) = sum(t*y) - (i-n+1)*sum(y), and every term is a rolling sum.
    """
    y = np.log(s.where(s > 0))
    t = pd.Series(np.arange(len(y), dtype="float64"), index=y.index)

    s1 = y.rolling(n, min_periods=n).sum()
    sty = (t * y).rolling(n, min_periods=n).sum()
    syy = (y * y).rolling(n, min_periods=n).sum()

    offset = t - (n - 1)          # global index of each window's first element
    x_mean = (n - 1) / 2.0
    sxx = n * (n * n - 1) / 12.0  # sum((x - x_mean)^2) for x = 0..n-1

    sxy = sty - offset * s1 - x_mean * s1
    beta = sxy / sxx

    y_mean = s1 / n
    ss_tot = syy - n * y_mean ** 2
    r2 = (beta ** 2) * sxx / ss_tot.where(ss_tot > 0)
    return beta, r2.clip(0.0, 1.0)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """Average Directional Index -- trend strength regardless of direction."""
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = true_range(high, low, close)
    atr_n = wilder(tr, n)
    plus_di = 100 * wilder(pd.Series(plus_dm, index=high.index), n) / atr_n
    minus_di = 100 * wilder(pd.Series(minus_dm, index=high.index), n) / atr_n
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return wilder(dx, n)


def aroon(high: pd.Series, low: pd.Series, n: int = 25) -> tuple[pd.Series, pd.Series]:
    """Bars since the window's high / low, scaled to 0-100."""
    up = high.rolling(n, min_periods=n).apply(
        lambda w: 100.0 * (float(np.argmax(w)) + 1) / n, raw=True)
    dn = low.rolling(n, min_periods=n).apply(
        lambda w: 100.0 * (float(np.argmin(w)) + 1) / n, raw=True)
    return up, dn


# ------------------------------------------------------------------ momentum


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = wilder(delta.clip(lower=0), n)
    loss = wilder((-delta).clip(lower=0), n)
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, sig, line - sig


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
               n: int = 14, d: int = 3) -> tuple[pd.Series, pd.Series]:
    hh = high.rolling(n, min_periods=n).max()
    ll = low.rolling(n, min_periods=n).min()
    k = 100 * (close - ll) / (hh - ll).replace(0, np.nan)
    return k, k.rolling(d, min_periods=d).mean()


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    hh = high.rolling(n, min_periods=n).max()
    ll = low.rolling(n, min_periods=n).min()
    return -100 * (hh - close) / (hh - ll).replace(0, np.nan)


def roc(close: pd.Series, n: int) -> pd.Series:
    return close.pct_change(n)


# ------------------------------------------------------------------ volatility


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev = close.shift(1)
    return pd.concat([high - low, (high - prev).abs(), (low - prev).abs()],
                     axis=1).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    return wilder(true_range(high, low, close), n)


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    upper, lower = mid + k * sd, mid - k * sd
    width = (upper - lower) / mid.replace(0, np.nan)
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    return width, pct_b


def keltner_position(high: pd.Series, low: pd.Series, close: pd.Series,
                     n: int = 20, k: float = 2.0) -> pd.Series:
    mid = ema(close, n)
    band = k * atr(high, low, close, n)
    return (close - mid) / band.replace(0, np.nan)


def realised_vol(close: pd.Series, n: int) -> pd.Series:
    return close.pct_change().rolling(n, min_periods=n).std(ddof=0)


# ---------------------------------------------------------------------- volume


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def money_flow_index(high: pd.Series, low: pd.Series, close: pd.Series,
                     volume: pd.Series, n: int = 14) -> pd.Series:
    tp = (high + low + close) / 3.0
    flow = tp * volume
    up = flow.where(tp.diff() > 0, 0.0).rolling(n, min_periods=n).sum()
    down = flow.where(tp.diff() < 0, 0.0).rolling(n, min_periods=n).sum()
    ratio = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + ratio)


def session_vwap(high: pd.Series, low: pd.Series, close: pd.Series,
                 volume: pd.Series, session: pd.Series) -> pd.Series:
    """Volume-weighted average price, reset each session.

    `session` is the trading date. cumsum within a session is trailing by
    construction, so this carries no lookahead.
    """
    tp = (high + low + close) / 3.0
    pv = (tp * volume).groupby(session).cumsum()
    vv = volume.groupby(session).cumsum()
    return pv / vv.replace(0, np.nan)
