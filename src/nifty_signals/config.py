"""Typed configuration. Credentials come from the environment, never from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

# NSE equity cash session.
MARKET_OPEN = (9, 15)
MARKET_CLOSE = (15, 30)


@dataclass(frozen=True)
class TimeframeSpec:
    """Everything that varies per timeframe lives here, in one place.

    horizon  -- vertical barrier, in bars
    atr_mult -- profit/stop barrier, as a multiple of ATR
    yf_interval -- the string yfinance expects
    max_history_days -- what the free provider will actually serve
    """

    name: str
    yf_interval: str
    horizon: int
    atr_mult: float
    max_history_days: int
    bars_per_day: int
    parents: tuple[str, ...] = ()

    @property
    def resample_rule(self) -> str:
        return {"5m": "5min", "15m": "15min", "1h": "60min", "1d": "1D"}[self.name]


# Parents are ordered low -> high. Each timeframe carries its parents' state as features.
TIMEFRAMES: dict[str, TimeframeSpec] = {
    "5m": TimeframeSpec("5m", "5m", horizon=6, atr_mult=1.0, max_history_days=59,
                        bars_per_day=75, parents=("15m", "1h", "1d")),
    "15m": TimeframeSpec("15m", "15m", horizon=8, atr_mult=1.0, max_history_days=59,
                         bars_per_day=25, parents=("1h", "1d")),
    "1h": TimeframeSpec("1h", "1h", horizon=6, atr_mult=1.5, max_history_days=729,
                        bars_per_day=7, parents=("1d",)),
    "1d": TimeframeSpec("1d", "1d", horizon=5, atr_mult=2.0, max_history_days=3650,
                        bars_per_day=1, parents=()),
}

BENCHMARK = "^CRSLDX"  # Nifty 500 index on Yahoo Finance


@dataclass(frozen=True)
class CostConfig:
    """Indian equity intraday costs. Approximate published rates -- verify against
    your broker's own schedule before trading. Rates are fractions, not percentages."""

    brokerage_rate: float = 0.0003       # 0.03% per order ...
    brokerage_cap: float = 20.0          # ... capped at Rs 20 per order
    stt_sell_rate: float = 0.00025       # 0.025%, sell side only (intraday)
    exchange_txn_rate: float = 0.0000297  # NSE transaction charge
    sebi_rate: float = 0.000001          # Rs 10 per crore
    stamp_duty_buy_rate: float = 0.00003  # 0.003%, buy side only
    gst_rate: float = 0.18               # on brokerage + exchange txn charge
    half_spread: float = 0.00025         # slippage: half the typical bid-ask spread
    # Square-root market impact: impact_per_leg = Y * sigma * sqrt(participation).
    # This coefficient is Y * sigma. With a ~2% daily sigma and Y ~ 1 that is
    # about 0.02, i.e. roughly one daily sigma of impact at full participation,
    # and ~0.2% per leg when trading 1% of a bar's volume.
    impact_coefficient: float = 0.02


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("./data")
    seed: int = 7
    min_avg_turnover: float = 2.0e7   # Rs 2 crore average daily traded value
    signal_threshold: float = 0.50    # overridden by the value fitted on validation
    top_k: int = 10
    costs: CostConfig = field(default_factory=CostConfig)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def features_dir(self) -> Path:
        return self.data_dir / "features"

    @property
    def meta_dir(self) -> Path:
        return self.data_dir / "meta"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.features_dir, self.meta_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_settings(data_dir: str | Path | None = None) -> Settings:
    import os

    root = Path(data_dir or os.environ.get("NIFTY_SIGNALS_DATA_DIR", "./data"))
    s = Settings(data_dir=root)
    s.ensure_dirs()
    return s
