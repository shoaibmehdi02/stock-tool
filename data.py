"""Data fetching from Yahoo Finance (free, via yfinance)."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
import yfinance as yf


@st.cache_data(ttl=120, show_spinner=False)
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


@st.cache_data(ttl=2, show_spinner=False, max_entries=50)
def intraday(ticker: str) -> pd.DataFrame:
    """Today's 1-minute bars. Cached 2 seconds and shared by all visitors, so many open pages
    still make at most one Yahoo request per stock every 2 seconds.
    The last bar holds the current price and keeps changing until the minute closes."""
    try:
        return yf.Ticker(ticker).history(period="1d", interval="1m", timeout=5)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=900, show_spinner=False)
def company_info(ticker: str) -> dict:
    out = {}
    try:
        i = yf.Ticker(ticker).info
        out = {k: i.get(k) for k in ["shortName", "sector", "industry", "marketCap", "trailingPE",
                                      "forwardPE", "dividendYield", "targetMeanPrice",
                                      "recommendationKey", "longBusinessSummary"]}
    except Exception:
        pass
    if not out.get("marketCap"):  # Yahoo often blocks .info on cloud servers; fast_info still works
        try:
            out["marketCap"] = getattr(yf.Ticker(ticker).fast_info, "market_cap", None)
        except Exception:
            pass
    return {k: v for k, v in out.items() if v is not None}


# ---------------------------------------------------------------- insider trades from SEC (official, free)
def sec_email() -> str:
    """SEC requires a contact email in every request. Put it in Streamlit Cloud → app Settings → Secrets as
    SEC_CONTACT_EMAIL = "you@example.com"  (kept private, not in GitHub)."""
    import os
    try:
        e = st.secrets.get("SEC_CONTACT_EMAIL", "")
    except Exception:
        e = ""
    return str(e or os.environ.get("SEC_CONTACT_EMAIL", "")).strip()
TX_CODES = {"P": "Purchase (bazaar se khareed)", "S": "Sale (bazaar mein farokht)", "A": "Award (company ne diye)",
            "M": "Option exercise", "F": "Tax ke liye shares diye", "G": "Gift", "D": "Company ko wapis",
            "C": "Conversion", "X": "Option exercise", "J": "Other"}


def _sec_get(url):
    import requests
    headers = {"User-Agent": f"US100StockSignals {sec_email()}".strip(), "Accept-Encoding": "gzip, deflate"}
    r = requests.get(url, headers=headers, timeout=15)
    r.raise_for_status()
    return r


@st.cache_data(ttl=86400, show_spinner=False)
def sec_cik_map() -> dict:
    j = _sec_get("https://www.sec.gov/files/company_tickers.json").json()
    return {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in j.values()}


def parse_form4(xml_text: str, link: str) -> list:
    """Rows of one SEC Form 4 (insider's own report of buying/selling the company's shares)."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_text)
    g = lambda el, path: (el.findtext(path) or "").strip() if el is not None else ""
    owner = root.find("reportingOwner")
    name = g(owner, "reportingOwnerId/rptOwnerName")
    rel = owner.find("reportingOwnerRelationship") if owner is not None else None
    roles = []
    if g(rel, "officerTitle"):
        roles.append(g(rel, "officerTitle"))
    if g(rel, "isDirector") in ("1", "true"):
        roles.append("Director")
    if g(rel, "isTenPercentOwner") in ("1", "true"):
        roles.append("10% owner")
    rows = []
    for tx in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = g(tx, "transactionCoding/transactionCode")
        sh = pd.to_numeric(g(tx, "transactionAmounts/transactionShares/value"), errors="coerce")
        px = pd.to_numeric(g(tx, "transactionAmounts/transactionPricePerShare/value"), errors="coerce")
        rows.append({"Start Date": pd.to_datetime(g(tx, "transactionDate/value"), errors="coerce"),
                     "Insider": name.title(), "Position": ", ".join(roles) or "—",
                     "Text": TX_CODES.get(code, code), "Shares": sh, "Price": px,
                     "Value": (sh * px) if pd.notna(sh) and pd.notna(px) else None, "Link": link})
    return rows


@st.cache_data(ttl=43200, show_spinner=False)
def insider_trades(ticker: str, max_filings: int = 25) -> tuple:
    """Company insiders' (CEO, directors) trades from their latest SEC Form 4 filings. Cached 12 hours.
    Falls back to Yahoo if SEC can't be reached. Returns (DataFrame, problem text)."""
    err = ""
    try:
        cik = sec_cik_map().get(ticker.upper())
        if cik:
            rec = _sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
            jobs = []
            for i, form in enumerate(rec["form"]):
                if form == "4":
                    acc = rec["accessionNumber"][i].replace("-", "")
                    doc = rec["primaryDocument"][i].split("/")[-1]  # raw XML, not the xsl-rendered page
                    jobs.append(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}")
                if len(jobs) >= max_filings:
                    break

            errs = []

            def one(url):
                try:
                    return parse_form4(_sec_get(url).text, url.rsplit("/", 1)[0] + "/")
                except Exception as e:
                    errs.append(f"{type(e).__name__}: {str(e)[:120]}")
                    return []
            with ThreadPoolExecutor(max_workers=4) as ex:  # SEC allows up to 10 requests/second
                rows = [r for rs in ex.map(one, jobs) for r in rs]
            if rows:
                return pd.DataFrame(rows).sort_values("Start Date", ascending=False).reset_index(drop=True), ""
            err = f"SEC: {len(jobs)} Form 4 filings mili lekin parh nahi saka ({errs[0] if errs else 'khaali'})"
        else:
            err = "SEC list mein yeh ticker nahi mila"
    except Exception as e:
        err = f"SEC: {type(e).__name__}: {str(e)[:150]}"
        if "403" in err and not sec_email():
            err = ("SEC ko har request ke saath contact email chahiye. Streamlit app ki Settings → Secrets mein "
                   'SEC_CONTACT_EMAIL = "aap@email.com" daalein.')
    try:
        df = yf.Ticker(ticker).insider_transactions
        if isinstance(df, pd.DataFrame) and not df.empty:
            return df, ""
    except Exception as e:
        err += f" | Yahoo: {type(e).__name__}"
    return pd.DataFrame(), err


def _parse_news(items, limit):
    out = []
    for it in (items or [])[:limit]:
        c = it.get("content", it)
        title = c.get("title")
        link = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or c.get("link")
        pub = (c.get("provider") or {}).get("displayName") or c.get("publisher", "")
        when = c.get("pubDate") or c.get("providerPublishTime")
        if isinstance(when, (int, float)):
            when = datetime.fromtimestamp(when, tz=timezone.utc).isoformat()
        if title:
            out.append({"title": title, "link": link, "publisher": pub,
                        "time": (when or "")[:16].replace("T", " ")})
    return out


@st.cache_data(ttl=600, show_spinner=False)
def news(ticker: str, limit: int = 12) -> list:
    """Latest headlines for one company (cached 10 minutes)."""
    try:
        return _parse_news(yf.Ticker(ticker).news, limit)
    except Exception:
        return []


@st.cache_data(ttl=1800, show_spinner=False)
def news_many(tickers: tuple, limit: int = 10) -> dict:
    """Headlines for all companies, fetched in parallel. Cached 30 minutes
    so 100 companies don't get the server blocked by Yahoo."""
    def one(t):
        try:
            return t, _parse_news(yf.Ticker(t).news, limit)
        except Exception:
            return t, []
    with ThreadPoolExecutor(max_workers=8) as ex:
        return dict(ex.map(one, tickers))
