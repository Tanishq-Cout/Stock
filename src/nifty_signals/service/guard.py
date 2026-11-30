"""The stale-data guard.

The component that matters most in production. A trading system that silently
degrades is worse than one that visibly stops, so when the data is not fit to
act on this refuses and says why, rather than scoring whatever it was handed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from ..config import IST, MARKET_CLOSE, MARKET_OPEN, TIMEFRAMES

# Maximum age of the newest bar before the data is considered stale, per
# timeframe: about two bars' grace, which absorbs a slow provider but not an
# outage.
MAX_BAR_AGE = {
    "5m": pd.Timedelta(minutes=12),
    "15m": pd.Timedelta(minutes=35),
    "1h": pd.Timedelta(minutes=130),
    "1d": pd.Timedelta(days=4),       # covers a long weekend
}


@dataclass
class GuardVerdict:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    checked: dict[str, object] = field(default_factory=dict)

    def __str__(self) -> str:
        return "data ok" if self.ok else "REFUSED: " + "; ".join(self.reasons)


class DataGuard:
    def __init__(self, timeframe: str, min_symbols: int = 20) -> None:
        self.timeframe = timeframe
        self.min_symbols = min_symbols

    def check(self, feature_rows: pd.DataFrame,
              now: pd.Timestamp | None = None) -> GuardVerdict:
        now = now or pd.Timestamp.now(tz=IST)
        reasons: list[str] = []
        checked: dict[str, object] = {"now": now, "timeframe": self.timeframe}

        if len(feature_rows) == 0:
            return GuardVerdict(False, ["no feature rows at all"], checked)

        n_symbols = int(feature_rows["symbol"].nunique())
        checked["symbols"] = n_symbols
        if n_symbols < self.min_symbols:
            reasons.append(f"only {n_symbols} symbols returned data "
                           f"(need {self.min_symbols}); provider may be degraded")

        newest = feature_rows["timestamp"].max()
        age = now - newest
        checked["newest_bar"] = newest
        checked["age"] = age
        limit = MAX_BAR_AGE[self.timeframe]
        if age > limit and self.is_market_open(now):
            reasons.append(f"newest bar is {age} old, limit {limit}: data is stale")

        # A bar from the future means a clock or timezone fault somewhere.
        if newest > now + pd.Timedelta(minutes=1):
            reasons.append(f"newest bar {newest} is in the future; check timezones")

        close_col = feature_rows.get("close")
        if close_col is not None:
            bad = int((~(close_col > 0)).sum())
            checked["non_positive_close"] = bad
            if bad:
                reasons.append(f"{bad} rows have a non-positive close")

        return GuardVerdict(not reasons, reasons, checked)

    # ------------------------------------------------------------ market hours

    @staticmethod
    def is_market_open(now: pd.Timestamp | None = None) -> bool:
        now = now or pd.Timestamp.now(tz=IST)
        if now.dayofweek >= 5:
            return False
        open_t = now.normalize() + pd.Timedelta(hours=MARKET_OPEN[0],
                                                minutes=MARKET_OPEN[1])
        close_t = now.normalize() + pd.Timedelta(hours=MARKET_CLOSE[0],
                                                 minutes=MARKET_CLOSE[1])
        return open_t <= now <= close_t

    @staticmethod
    def next_bar_close(timeframe: str, now: pd.Timestamp | None = None) -> pd.Timestamp:
        """When the current bar of `timeframe` closes. Drives the scheduler."""
        now = now or pd.Timestamp.now(tz=IST)
        if timeframe == "1d":
            return now.normalize() + pd.Timedelta(hours=MARKET_CLOSE[0],
                                                  minutes=MARKET_CLOSE[1])
        minutes = {"5m": 5, "15m": 15, "1h": 60}[timeframe]
        open_t = now.normalize() + pd.Timedelta(hours=MARKET_OPEN[0],
                                                minutes=MARKET_OPEN[1])
        elapsed = (now - open_t).total_seconds() / 60.0
        n = int(elapsed // minutes) + 1
        return open_t + pd.Timedelta(minutes=minutes * n)
