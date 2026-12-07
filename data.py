"""Data fetching from Yahoo Finance (free, via yfinance)."""
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
import yfinance as yf


@st.cache_data(ttl=300, show_spinner=False)
def daily_history(tickers: tuple, period: str = "2y") -> dict:
    """Daily OHLCV for many tickers in one batched request. Cached 5 minutes.
    During market hours the last bar is today's bar with the latest price."""
    raw = yf.download(list(tickers), period=period, interval="1d", group_by="ticker",
                      auto_adjust=True, threads=True, progress=False)
    out = {}
    for t in tickers:
        try:
            df = raw[t] if len(tickers) > 1 else raw
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(-1)
            df = df.dropna(subset=["Close"])
            if len(df) > 30:
                out[t] = df[["Open", "High", "Low", "Close", "Volume"]]
        except KeyError:
            pass
    return out


@st.cache_data(ttl=60, show_spinner=False)
def intraday(ticker: str) -> pd.DataFrame:
    """Today's 1-minute bars (cached 1 minute)."""
    df = yf.Ticker(ticker).history(period="1d", interval="1m")
    return df


@st.cache_data(ttl=900, show_spinner=False)
def company_info(ticker: str) -> dict:
    try:
        i = yf.Ticker(ticker).info
        return {k: i.get(k) for k in ["shortName", "sector", "industry", "marketCap", "trailingPE",
                                       "forwardPE", "dividendYield", "targetMeanPrice",
                                       "recommendationKey", "longBusinessSummary"]}
    except Exception:
        return {}


@st.cache_data(ttl=600, show_spinner=False)
def news(ticker: str, limit: int = 12) -> list:
    """Latest headlines. Handles both old and new yfinance news formats."""
    try:
        items = yf.Ticker(ticker).news or []
    except Exception:
        return []
    out = []
    for it in items[:limit]:
        c = it.get("content", it)
        title = c.get("title")
        link = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or c.get("link")
        pub = (c.get("provider") or {}).get("displayName") or c.get("publisher", "")
        when = c.get("pubDate") or c.get("providerPublishTime")
        if isinstance(when, (int, float)):
            when = datetime.fromtimestamp(when, tz=timezone.utc).isoformat()
        if title:
            out.append({"title": title, "link": link, "publisher": pub, "time": (when or "")[:16].replace("T", " ")})
    return out
