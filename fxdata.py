"""Forex data from Yahoo Finance (free, via yfinance). Cached so many visitors share one request."""
import pandas as pd
import streamlit as st
import yfinance as yf

from fx import resample_4h

COLS = ["Open", "High", "Low", "Close", "Volume"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(-1)
    df = df.dropna(subset=["Close"]).copy()
    if "Volume" not in df:
        df["Volume"] = 0.0
    df = df[COLS]
    # Yahoo sometimes sends a bar with a broken high/low (0 or a huge spike); keep the candle sane
    body_hi = df[["Open", "Close"]].max(axis=1)
    body_lo = df[["Open", "Close"]].min(axis=1)
    df["High"] = df["High"].where((df["High"] >= body_hi) & (df["High"] < body_hi * 1.2), body_hi)
    df["Low"] = df["Low"].where((df["Low"] <= body_lo) & (df["Low"] > body_lo * 0.8), body_lo)
    return df


@st.cache_data(ttl=60, show_spinner=False, max_entries=40)
def bars(tickers: tuple, interval: str, period: str, to4h: bool = False) -> dict:
    """OHLC bars for many pairs in one request. 4H bars are built from 1H bars."""
    try:
        raw = yf.download(list(tickers), period=period, interval=interval, group_by="ticker",
                          auto_adjust=False, threads=True, progress=False)
    except Exception:
        return {}
    out = {}
    for t in tickers:
        try:
            df = raw[t] if len(tickers) > 1 else raw
            df = _clean(df)
            if to4h:
                df = resample_4h(df)
            if len(df) > 60:
                out[t] = df
        except (KeyError, ValueError):
            continue
    return out


@st.cache_data(ttl=2, show_spinner=False, max_entries=60)
def live(ticker: str) -> pd.DataFrame:
    """1-minute bars of the current trading day (last bar = latest price). Cached 2 seconds."""
    try:
        d = yf.Ticker(ticker).history(period="1d", interval="1m", timeout=5)
        if d is None or len(d) < 5:          # day just started or weekend: show the last trading day
            d = yf.Ticker(ticker).history(period="5d", interval="1m", timeout=5)
            if len(d):
                last_day = d.index[-1].date()
                d = d[d.index.date == last_day]
        return _clean(d) if d is not None and len(d) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()
