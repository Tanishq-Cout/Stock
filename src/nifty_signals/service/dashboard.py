"""Streamlit dashboard: a ranked table and the context needed to trust it.

    streamlit run src/nifty_signals/service/dashboard.py

Deliberately small. The dashboard is an instrument for one user; a week spent on
a React front end is a week not spent on the model.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nifty_signals.config import TIMEFRAMES, load_settings
from nifty_signals.service.guard import DataGuard
from nifty_signals.service.inference import generate_signals

st.set_page_config(page_title="Nifty 500 signals", layout="wide")
st.title("Nifty 500 multi-timeframe signals")

settings = load_settings()
now = pd.Timestamp.now(tz="Asia/Kolkata")

col1, col2, col3 = st.columns(3)
col1.metric("Now (IST)", now.strftime("%Y-%m-%d %H:%M"))
col2.metric("Market", "open" if DataGuard.is_market_open(now) else "closed")

with st.sidebar:
    timeframe = st.selectbox("Timeframe", list(TIMEFRAMES), index=3)
    top_k = st.slider("Top k", 5, 50, 10)
    model_name = st.selectbox("Model", ["lightgbm", "logistic", "persistence"])
    st.caption("Signals are a model's probability estimate, not advice. "
               "Backtest performance is an upper bound on live performance.")

col3.metric("Next bar close", DataGuard.next_bar_close(timeframe, now).strftime("%H:%M"))

if st.button("Refresh signals", type="primary"):
    st.cache_data.clear()


@st.cache_data(ttl=60)
def _signals(tf: str, k: int, model: str) -> pd.DataFrame:
    return generate_signals(settings, tf, model_name=model, top_k=k)


try:
    df = _signals(timeframe, top_k, model_name)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

if len(df) == 0:
    st.error("The stale-data guard refused this cycle, so no signals were "
             "produced. This is the system stopping visibly rather than "
             "degrading silently. Check provider health and bar freshness.")
    st.stop()

st.caption(f"As of bar {df['as_of'].max()} · generated {df['generated_at'].iloc[0]}")
st.dataframe(
    df[["rank", "symbol", "score", "close", "why"]],
    width="stretch", hide_index=True,
    column_config={
        "score": st.column_config.ProgressColumn(
            "P(up)", min_value=0.0, max_value=1.0, format="%.3f"),
        "close": st.column_config.NumberColumn("Close", format="%.2f"),
        "why": st.column_config.TextColumn("Top contributing features", width="large"),
    },
)
st.bar_chart(df.set_index("symbol")["score"])
