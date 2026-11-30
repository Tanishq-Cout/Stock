"""Indian equity intraday transaction costs.

Getting this roughly right matters more than getting the model right. At a
5-minute horizon the available move is small and the round-trip cost is close to
fixed, so a 0.1% error here swamps any edge the model might have.

Rates are the published retail discount-broker schedule and are approximate --
verify against your own broker's contract note before trading. Slippage, not
brokerage, is usually the largest single component.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import CostConfig


@dataclass(frozen=True)
class CostBreakdown:
    brokerage: float
    stt: float
    exchange: float
    sebi: float
    stamp_duty: float
    gst: float
    slippage: float

    @property
    def total(self) -> float:
        return (self.brokerage + self.stt + self.exchange + self.sebi
                + self.stamp_duty + self.gst + self.slippage)

    def as_fraction(self, notional: float) -> float:
        return self.total / notional if notional else 0.0


class CostModel:
    """Costs for one round trip (buy then sell, or sell then buy)."""

    def __init__(self, config: CostConfig | None = None) -> None:
        self.c = config or CostConfig()

    def breakdown(self, notional: float, participation: float = 0.0) -> CostBreakdown:
        """`notional` is the value of ONE leg. `participation` is order size as a
        fraction of the bar's traded volume, which drives market impact."""
        c = self.c
        per_leg_brokerage = min(notional * c.brokerage_rate, c.brokerage_cap)
        brokerage = 2 * per_leg_brokerage                 # both legs
        stt = notional * c.stt_sell_rate                  # sell leg only
        exchange = 2 * notional * c.exchange_txn_rate
        sebi = 2 * notional * c.sebi_rate
        stamp = notional * c.stamp_duty_buy_rate          # buy leg only
        gst = c.gst_rate * (brokerage + exchange)

        # Slippage: half-spread on each leg, plus square-root market impact,
        # Y * sigma * sqrt(participation). This is the term that makes thin
        # small-caps genuinely expensive and liquid large-caps cheap.
        impact = c.impact_coefficient * np.sqrt(max(participation, 0.0))
        slippage = 2 * notional * (c.half_spread + impact)

        return CostBreakdown(brokerage, stt, exchange, sebi, stamp, gst, float(slippage))

    def round_trip_fraction(self, notional: float, participation: float = 0.0) -> float:
        return self.breakdown(notional, participation).as_fraction(notional)

    def apply(self, returns: pd.Series, notional: float,
              participation: pd.Series | float = 0.0) -> pd.Series:
        """Subtract round-trip cost from a series of gross trade returns."""
        if isinstance(participation, pd.Series):
            costs = participation.map(
                lambda p: self.round_trip_fraction(notional, float(p)))
        else:
            costs = pd.Series(self.round_trip_fraction(notional, float(participation)),
                              index=returns.index)
        return returns - costs


def round_trip_cost(notional: float, participation: float = 0.0,
                    config: CostConfig | None = None) -> float:
    return CostModel(config).round_trip_fraction(notional, participation)
