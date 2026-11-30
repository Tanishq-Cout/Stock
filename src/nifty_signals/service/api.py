"""FastAPI surface over the signal engine.

    uvicorn nifty_signals.service.api:app --reload
"""

from __future__ import annotations

import logging

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from ..config import TIMEFRAMES, load_settings
from .guard import DataGuard
from .inference import generate_signals

log = logging.getLogger(__name__)
app = FastAPI(title="Nifty 500 signal engine", version="0.1.0")
_settings = load_settings()


@app.get("/health")
def health() -> dict:
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    return {
        "status": "ok",
        "now_ist": str(now),
        "market_open": DataGuard.is_market_open(now),
        "timeframes": list(TIMEFRAMES),
    }


@app.get("/signals/{timeframe}")
def signals(
    timeframe: str,
    top: int = Query(10, ge=1, le=100),
    model: str = "lightgbm",
) -> dict:
    if timeframe not in TIMEFRAMES:
        raise HTTPException(404, f"unknown timeframe {timeframe!r}")
    try:
        df = generate_signals(_settings, timeframe, model_name=model, top_k=top)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc

    if len(df) == 0:
        # An empty list is the honest answer when the guard refuses. The caller
        # must be able to tell "no signal" from "system broken".
        raise HTTPException(
            503, "no signals: the stale-data guard refused this cycle. "
                 "Check provider health and bar freshness.")
    return {
        "timeframe": timeframe,
        "model": model,
        "generated_at": str(df["generated_at"].iloc[0]),
        "as_of_bar": str(df["as_of"].max()),
        "signals": df.drop(columns=["generated_at"]).to_dict(orient="records"),
    }
