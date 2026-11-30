"""Bar-close scheduler.

Each timeframe's pipeline runs once, when its bar closes -- not on a polling
loop. Outside NSE hours no intraday job runs at all.
"""

from __future__ import annotations

import logging
import time

import pandas as pd

from ..config import IST, TIMEFRAMES, Settings, load_settings
from .guard import DataGuard
from .inference import generate_signals

log = logging.getLogger(__name__)

# Seconds after a bar closes before the pipeline fires: the provider needs a
# moment to publish the completed bar.
SETTLE_SECONDS = {"5m": 20, "15m": 25, "1h": 30, "1d": 120}


def run_cycle(settings: Settings, timeframe: str, top_k: int = 10,
              model_name: str = "lightgbm") -> pd.DataFrame:
    """One pipeline run for one timeframe. Latency is logged against the budget."""
    t0 = time.time()
    try:
        out = generate_signals(settings, timeframe, model_name=model_name, top_k=top_k)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return pd.DataFrame()
    elapsed = time.time() - t0

    budget = {"5m": 60, "15m": 120, "1h": 300, "1d": 600}[timeframe]
    level = logging.WARNING if elapsed > budget else logging.INFO
    log.log(level, "%s cycle: %d signals in %.1fs (budget %ds)",
            timeframe, len(out), elapsed, budget)
    return out


def start(timeframes: list[str] | None = None, top_k: int = 10,
          data_dir: str | None = None) -> None:
    """Block and run the schedule. Ctrl-C to stop."""
    from apscheduler.schedulers.blocking import BlockingScheduler

    settings = load_settings(data_dir)
    timeframes = timeframes or ["5m", "15m", "1h", "1d"]
    sched = BlockingScheduler(timezone=str(IST))

    def job(tf: str) -> None:
        now = pd.Timestamp.now(tz=IST)
        if tf != "1d" and not DataGuard.is_market_open(now):
            return
        run_cycle(settings, tf, top_k)

    # Intraday jobs fire a few seconds after each bar close, within NSE hours.
    cron = {
        "5m": dict(minute="0,5,10,15,20,25,30,35,40,45,50,55", hour="9-15"),
        "15m": dict(minute="0,15,30,45", hour="9-15"),
        "1h": dict(minute="15", hour="10-15"),
        "1d": dict(minute="35", hour="15"),
    }
    for tf in timeframes:
        if tf not in TIMEFRAMES:
            raise ValueError(f"unknown timeframe {tf!r}")
        sched.add_job(job, "cron", args=[tf], day_of_week="mon-fri",
                      second=SETTLE_SECONDS[tf], id=f"cycle_{tf}", **cron[tf])
        log.info("scheduled %s: %s", tf, cron[tf])

    log.info("scheduler running (Asia/Kolkata); Ctrl-C to stop")
    try:
        sched.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("scheduler stopped")
