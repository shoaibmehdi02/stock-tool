"""US Top-100 Stock Signal Tool
Run:  streamlit run app.py
"""
import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_js_eval import streamlit_js_eval

from analysis import (add_indicators, backtest, headline_sentiment, hold_text, label,
                      latest_signal, news_score, score_breakdown)
import ai
from data import company_info, daily_history, insider_trades, intraday, news, news_many
from tickers import NAMES, TOP_100

st.set_page_config(page_title="US Top 100 Stock Signals", page_icon="📈", layout="wide")
NY = ZoneInfo("America/New_York")
GREEN, RED = "#0a8a3a", "#c62828"

# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
custom = st.sidebar.text_area("Tickers (comma separated)", ", ".join(TOP_100), height=140)
TICKERS = tuple(dict.fromkeys(t.strip().upper() for t in custom.split(",") if t.strip()))
refresh = st.sidebar.select_slider("Table / analysis refresh", options=[30, 60, 120, 300, 600], value=60,
                                   format_func=lambda s: f"{s//60} min" if s >= 60 else f"{s} sec")
st.sidebar.caption("Stock ka live graph alag se har second update hota hai.")
use_news = st.sidebar.toggle("News ko signal mein shamil karein", value=True)
st.sidebar.markdown("**Signal / backtest rules**")
entry_score = st.sidebar.slider("Buy when score ≥", 10, 80, 30, 5)
exit_score = st.sidebar.slider("Exit when score ≤", -60, 20, -10, 5)
atr_stop = st.sidebar.slider("Stop-loss (× ATR)", 1.0, 4.0, 2.0, 0.5)
atr_target = st.sidebar.slider("Target (× ATR)", 1.0, 6.0, 3.0, 0.5)
max_hold = st.sidebar.slider("Time limit (din, 0 = koi had nahi)", 0, 60, 0, 5,
                             help="Itne trading din mein target na aaye to trade band. Backtest mein bhi lagta hai.")
st.sidebar.caption("ATR = aam rozana utaar-charhao. 2× ATR stop ka matlab: price ko ~2 aam dinon jitna hilne ki jagah.")
st.sidebar.warning("Sirf seekhne ka tool hai, financial advice nahi. Koi signal profit ki guarantee nahi deta. "
                   "Pichle backtest ke natije aage ki zamanat nahi. Hamesha stop-loss lagayein.")


def market_open() -> bool:
    now = datetime.now(NY)
    return now.weekday() < 5 and (now.hour, now.minute) >= (9, 30) and now.hour < 16


def market_status() -> str:
    now = datetime.now(NY)
    return f"{'🟢 Market OPEN' if market_open() else '🔴 Market CLOSED'} · New York {now:%a %d %b %H:%M:%S}"


def combine(tech, pts):
    return np.nan if pd.isna(tech) else float(np.clip(tech + pts, -100, 100))


NO_NEWS = {"points": 0.0, "pos": 0, "neg": 0, "label": "—"}


def make_alert(sig, ns, rsi):
    a = []
    if "BUY" in sig and ns["points"] < 0:
        a.append("⚠️ Buri khabar")
    if "SELL" in sig and ns["points"] > 0:
        a.append("ℹ️ Achi khabar")
    if rsi > 75:
        a.append("🔥 RSI garam")
    if rsi < 30:
        a.append("🧊 RSI oversold")
    return " · ".join(a)


@st.cache_data(ttl=120, show_spinner="Saare stocks analyze ho rahe hain...")
def build_screener(tickers, entry_score, exit_score, atr_stop, atr_target, max_hold, use_news):
    hist = daily_history(tickers)
    nmap = news_many(tickers) if use_news else {}
    rows = []
    for t, df in hist.items():
        try:
            s = latest_signal(df, atr_stop, atr_target)
            _, bt, _ = backtest(df, entry_score, exit_score, atr_stop, atr_target, max_hold=max_hold)
            ns = news_score(nmap.get(t, [])) if use_news else NO_NEWS
            total = combine(s["score"], ns["points"])
            sig = label(total)
            rows.append({"Ticker": t, "Company": NAMES.get(t, ""), "Price": s["price"], "Change %": s["change_pct"],
                         "Signal": sig, "Score": total, "News": ns["label"], "Alert": make_alert(sig, ns, s["rsi"]),
                         "RSI": s["rsi"], "Entry": s["entry"], "Stop-loss": s["stop_loss"], "Target": s["target"],
                         "Hold (din)": bt["hold_win"], "Backtest win %": bt["win_rate"],
                         "Backtest return %": bt["strategy_return"], "Buy&Hold %": bt["buy_hold_return"],
                         "Trades": bt["trades"]})
        except Exception:
            continue
    return pd.DataFrame(rows), sorted(set(tickers) - set(hist))


def color_signal(v):
    return {"STRONG BUY": "background-color:#0f7a3a;color:white", "BUY": "background-color:#bfe8cc",
            "SELL / EXIT": "background-color:#f6c9c9", "STRONG SELL": "background-color:#a61b1b;color:white"}.get(v, "")


def pnum(v):
    return "" if pd.isna(v) else f"color:{GREEN if v > 0 else RED}"


# ================================================================ PORTFOLIO STORAGE (browser only)
# The portfolio lives ONLY in the visitor's own browser (localStorage). It is never written to the
# server, a file or a database, and other visitors can't see it.
PF_KEY = "us100_portfolio_v1"
TICKER_RE = re.compile(r"^[A-Z0-9.\-]{1,10}$")


NAME_TO_TICKER = {}
for _t, _n in NAMES.items():
    for _k in {_n.upper(), _n.split(" (")[0].upper(), _n.split()[0].upper().strip("'")}:
        NAME_TO_TICKER.setdefault(_k, _t)


NAME_TO_TICKER.update({"GOOGLE": "GOOGL", "FACEBOOK": "META", "BERKSHIRE": "BRK-B", "BRK.B": "BRK-B", "COCA COLA": "KO"})


def resolve_ticker(t: str) -> str:
    """'VISA' -> 'V', 'apple' -> 'AAPL'; real tickers stay as they are."""
    t = (t or "").upper().strip()
    if t in NAMES:
        return t
    return NAME_TO_TICKER.get(t, t)


def clean_pf(items) -> list:
    out = []
    for x in items if isinstance(items, list) else []:
        try:
            t = resolve_ticker(str(x["ticker"]))
            sh, bp = float(x["shares"]), float(x["price"])
            dt = str(x.get("date") or "")[:10]
            if TICKER_RE.match(t) and sh > 0 and bp > 0:
                out.append({"id": str(x.get("id") or f"{t}-{dt}-{bp}-{sh}")[:60], "ticker": t,
                            "shares": sh, "price": bp, "date": dt})
        except (KeyError, TypeError, ValueError):
            continue
    return out


# read once per visit: returns '[]' when empty, None until the browser has answered
_raw = streamlit_js_eval(js_expressions=f"localStorage.getItem('{PF_KEY}') || '[]'", key="pf_load")
if "pf" not in st.session_state and _raw is not None:
    try:
        _orig = json.loads(_raw)
        st.session_state.pf = clean_pf(_orig)
        if isinstance(_orig, list) and [str(x.get("ticker", "")).upper() for x in _orig if isinstance(x, dict)] != \
                [h["ticker"] for h in st.session_state.pf]:
            st.session_state.pf_ver = st.session_state.get("pf_ver", 0) + 1  # save the corrected tickers
    except (ValueError, TypeError, AttributeError):
        st.session_state.pf = []
# write after every change (a new key makes the browser run it once)
if st.session_state.get("pf_ver"):
    _payload = json.dumps(json.dumps(st.session_state.get("pf", [])))
    streamlit_js_eval(js_expressions=f"localStorage.setItem('{PF_KEY}', {_payload}); 'saved'",
                      key=f"pf_save_{st.session_state.pf_ver}")


def save_pf():
    st.session_state.pf_ver = st.session_state.get("pf_ver", 0) + 1


def add_holding():
    t = resolve_ticker(st.session_state.get("pf_t2") or st.session_state.get("pf_t") or "")
    sh, bp, dt = st.session_state.get("pf_sh", 0), st.session_state.get("pf_bp", 0), st.session_state.get("pf_dt")
    if not TICKER_RE.match(t) or sh <= 0 or bp <= 0:
        st.session_state.pf_msg = "Ticker, shares aur khareed price sahi bharein."
        return
    st.session_state.pf.append({"id": f"{t}-{datetime.now().timestamp():.0f}", "ticker": t, "shares": float(sh),
                                "price": float(bp), "date": str(dt or "")})
    st.session_state.pf_msg = f"✅ {t} add ho gaya."
    save_pf()


def remove_holdings():
    ids = set(st.session_state.get("pf_rm") or [])
    st.session_state.pf = [h for h in st.session_state.pf if h["id"] not in ids]
    save_pf()


def clear_pf():
    st.session_state.pf = []
    save_pf()


def import_pf():
    f = st.session_state.get("pf_file")
    if f is None:
        return
    try:
        st.session_state.pf = clean_pf(json.loads(f.getvalue().decode("utf-8")))
        st.session_state.pf_msg = f"✅ {len(st.session_state.pf)} holdings import ho gayi."
        save_pf()
    except (ValueError, UnicodeDecodeError):
        st.session_state.pf_msg = "File sahi nahi hai."


def portfolio_page():
    st.caption("🔒 **Privacy:** aap ka portfolio sirf aap ke **isi browser** mein save hota hai. Server, file ya kisi database "
               "mein nahi jata, aur koi doosra user isay nahi dekh sakta. Doosre browser/phone ya private window mein yeh "
               "nazar nahi aayega, aur browser ka data saaf karne se mit jayega. Is liye neeche se backup download kar lein.")
    if "pf" not in st.session_state:
        st.info("Browser se aap ka portfolio load ho raha hai...")
        return
    with st.form("add_pf", clear_on_submit=True):
        st.markdown("**➕ Naya share add karein**")
        c = st.columns([2, 1.4, 1, 1.1, 1.2])
        c[0].selectbox("Company", TICKERS, key="pf_t", format_func=lambda x: f"{x} · {NAMES.get(x, '')}")
        c[1].text_input("Ya koi aur ticker / naam", key="pf_t2", placeholder="e.g. SHOP ya Visa")
        c[2].number_input("Shares", min_value=0.0, step=1.0, key="pf_sh")
        c[3].number_input("Khareed price ($)", min_value=0.0, step=0.01, format="%.2f", key="pf_bp")
        c[4].date_input("Khareed ki tareekh", key="pf_dt", max_value=datetime.now(NY).date())
        st.form_submit_button("Add karein", on_click=add_holding, type="primary")
    if st.session_state.get("pf_msg"):
        st.toast(st.session_state.pop("pf_msg"))
    pf = st.session_state.pf
    if not pf:
        st.info("Abhi koi share add nahi kiya. Upar form se apne shares daalein, ya backup file import karein.")
    else:
        holdings()
    if pf:
        edit_holdings(pf)
    with st.expander("💾 Backup / import"):
        if pf:
            st.download_button("⬇️ Backup download", json.dumps(pf, indent=1), file_name="my_portfolio.json",
                               mime="application/json")
        st.file_uploader("Backup file import karein (purana portfolio is se badal jayega)", type="json", key="pf_file")
        st.button("Import karein", on_click=import_pf)


def _date_or_none(s):
    try:
        return pd.to_datetime(s).date() if s else None
    except (ValueError, TypeError):
        return None


def edit_holdings(pf):
    """Edit / delete / add holdings directly in a table, then Save."""
    st.markdown("#### ✏️ Edit / 🗑️ Delete")
    st.caption("**Edit:** kisi bhi cell par double-click karke shares, price ya tareekh badlein.  \n"
               "**Delete:** row ke bayen (left) wale box ko tick karein, phir table ke upar 🗑️ icon dabayein.  \n"
               "**Add:** table ke neeche ➕ wali khali row mein likhein.  \n"
               "Aakhir mein **💾 Save changes** zaroor dabayein.")
    ed = pd.DataFrame([{"id": h["id"], "Ticker": h["ticker"], "Shares": h["shares"], "Khareed price ($)": h["price"],
                        "Khareed ki tareekh": _date_or_none(h["date"])} for h in pf])
    edited = st.data_editor(
        ed, key=f"pf_editor_{st.session_state.get('pf_ver', 0)}", num_rows="dynamic", hide_index=True, width="stretch",
        column_config={
            "id": None,  # hidden
            "Ticker": st.column_config.TextColumn("Ticker / naam", required=True, help="Masalan V, AAPL ya 'Visa'"),
            "Shares": st.column_config.NumberColumn(min_value=0.0, step=1.0, format="%g", required=True),
            "Khareed price ($)": st.column_config.NumberColumn(min_value=0.0, step=0.01, format="$%.2f", required=True),
            "Khareed ki tareekh": st.column_config.DateColumn(max_value=datetime.now(NY).date(), format="YYYY-MM-DD"),
        })
    c = st.columns([1.2, 1.2, 3])
    if c[0].button("💾 Save changes", type="primary", key="pf_save_btn"):
        now = datetime.now().timestamp()
        rows = []
        for i, r in enumerate(edited.to_dict("records")):
            rid = r.get("id")
            rows.append({"id": rid if isinstance(rid, str) and rid else f"new-{now:.0f}-{i}",
                         "ticker": r.get("Ticker") or "", "shares": r.get("Shares"), "price": r.get("Khareed price ($)"),
                         "date": str(r["Khareed ki tareekh"])[:10] if pd.notna(r.get("Khareed ki tareekh")) else ""})
        new = clean_pf(rows)
        skipped = len(rows) - len(new)
        st.session_state.pf = new
        st.session_state.pf_msg = (f"✅ Save ho gaya: {len(new)} holdings"
                                   + (f" ({skipped} adhoori/ghalat row chhod di)" if skipped else ""))
        save_pf()
        st.rerun()
    with c[1].popover("🗑️ Sab hatayein"):
        st.write("Poora portfolio is browser se mit jayega. Pehle backup download kar lein.")
        st.button("Haan, sab hata do", on_click=clear_pf, type="primary", key="pf_clear_btn")


@st.fragment(run_every=refresh)
def holdings():
    pf = st.session_state.pf
    hist = dict(daily_history(TICKERS))
    extra = tuple(sorted({h["ticker"] for h in pf} - set(hist)))
    if extra:
        hist.update(daily_history(extra))
    today_ = datetime.now(NY).date()
    rows = []
    for h in pf:
        t, sh, bp = h["ticker"], h["shares"], h["price"]
        df = hist.get(t)
        if df is None:
            rows.append({"Ticker": t, "Company": NAMES.get(t, ""), "Shares": sh, "Khareed": bp,
                         "Advice": "Data nahi mila: ticker check karein (masalan Visa = V, Google = GOOGL)"})
            continue
        s = latest_signal(df, atr_stop, atr_target)
        _, bt, _ = backtest(df, entry_score, exit_score, atr_stop, atr_target, max_hold=max_hold)
        ns = news_score(news(t)) if use_news else NO_NEWS
        sig = label(combine(s["score"], ns["points"]))
        price = s["price"]
        prev = price / (1 + s["change_pct"] / 100) if not pd.isna(s["change_pct"]) else price
        # today's P/L: from the buy price if bought today, else from yesterday's close;
        # zero when the market hasn't traded today (weekend / holiday)
        traded_today = df.index[-1].date() == today_
        bought_today = str(h.get("date") or "")[:10] == str(today_)
        day_ref = bp if bought_today else (prev if traded_today else price)
        plp = (price / bp - 1) * 100
        my_stop, my_target = bp - atr_stop * s["atr"], bp + atr_target * s["atr"]
        try:
            held = int(np.busday_count(pd.to_datetime(h["date"]).date(), today_)) if h["date"] else None
        except ValueError:
            held = None
        if "SELL" in sig:
            adv = "🔴 Signal SELL: nikalne ka sochein"
        elif price <= my_stop:
            adv = "⚠️ Stop-loss toot gaya: nuqsan barhne se pehle nikalein"
        elif price >= my_target:
            adv = "🎯 Target aa gaya: kuch profit le lein"
        elif held is not None and not pd.isna(bt["hold_max"]) and held > bt["hold_max"]:
            adv = "⏳ Aam muddat se zyada ho gaya: target door ho to nikalne ka sochein"
        elif "BUY" in sig:
            adv = "🟢 Hold rakhein"
        else:
            adv = "🟡 Hold, nazar rakhein"
        rows.append({"Ticker": t, "Company": NAMES.get(t, ""), "Shares": sh, "Khareed": bp, "Abhi": price,
                     "Aaj %": s["change_pct"], "Value": price * sh, "P/L $": (price - bp) * sh, "P/L %": plp,
                     "Aaj ka P/L $": (price - day_ref) * sh, "Signal": sig, "Advice": adv,
                     "Aap ka stop": my_stop, "Aap ka target": my_target,
                     "Din se hai": held, "Aam hold (din)": bt["hold_win"]})
    tb = pd.DataFrame(rows)
    if "Value" in tb:
        cost = float((tb["Shares"] * tb["Khareed"])[tb["Value"].notna()].sum())
        val = float(tb["Value"].sum())
        c = st.columns(4)
        c[0].metric("Kul lagaya", f"${cost:,.2f}")
        c[1].metric("Abhi ki value", f"${val:,.2f}")
        c[2].metric("Kul profit / loss", f"${val - cost:+,.2f}", f"{(val / cost - 1) * 100:+.2f}%" if cost else None)
        c[3].metric("Aaj ka profit / loss", f"${tb['Aaj ka P/L $'].sum():+,.2f}")
    st.caption(f"{market_status()} · har {refresh}s update · 👇 kisi row par click karein, tafseel neeche khulegi")
    money = {c: "${:,.2f}" for c in ["Khareed", "Abhi", "Value", "Aap ka stop", "Aap ka target"]}
    styled = tb.style.format({**money, "P/L $": "${:+,.2f}", "Aaj ka P/L $": "${:+,.2f}", "P/L %": "{:+.2f}%",
                              "Aaj %": "{:+.2f}%", "Shares": "{:g}", "Din se hai": "{:.0f}", "Aam hold (din)": "{:.0f}"},
                             na_rep="—")
    pl_cols = [c for c in ["P/L $", "P/L %", "Aaj %", "Aaj ka P/L $"] if c in tb]
    if "Signal" in tb:
        styled = styled.map(color_signal, subset=["Signal"])
    styled = styled.map(pnum, subset=pl_cols)
    ev = st.dataframe(styled, width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row", key="pf_grid")
    rws = list(ev.selection.rows)
    if rws != st.session_state.get("_pf_rows"):
        st.session_state._pf_rows = rws
        if rws and rws[0] < len(tb) and tb.iloc[rws[0]]["Ticker"] != st.session_state.get("sel"):
            st.session_state.sel = tb.iloc[rws[0]]["Ticker"]
            st.rerun()
    if "Value" in tb and tb["Value"].notna().any():
        alloc = tb.groupby("Ticker")["Value"].sum().dropna()
        fig = go.Figure(go.Pie(labels=alloc.index, values=alloc.values, hole=0.5))
        fig.update_layout(height=300, margin=dict(t=30, b=10), title="Paisa kahan laga hai")
        st.plotly_chart(fig, width="stretch", key="pf_pie")
    st.caption("'Aaj ka P/L': aaj khareede shares ka aap ki khareed price se, baqi ka kal ke close se. "
               "'Aap ka stop/target' aap ki khareed price se nikale gaye hain (2×ATR neeche / 3×ATR upar, sidebar se badlein).")


# ================================================================ SCREENER
st.title("📈 US Top 100 Stocks · Live Signals")


@st.fragment(run_every=refresh)
def screener():
    st.caption(f"{market_status()} · table har {refresh}s update · data: Yahoo Finance (thori deri ho sakti hai)")
    df, missing = build_screener(TICKERS, entry_score, exit_score, atr_stop, atr_target, max_hold, use_news)
    if df.empty:
        st.error("Data nahi mila. Yahoo Finance ne server ko thori der ke liye roka ho sakta hai - 1 minute baad dobara dekhein.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stocks tracked", len(df))
    c2.metric("BUY signals", int(df["Signal"].str.contains("BUY").sum()))
    c3.metric("SELL signals", int(df["Signal"].str.contains("SELL").sum()))
    c4.metric("Avg day change", f"{df['Change %'].mean():+.2f}%")

    f = st.radio("Show", ["All", "Buy signals", "Sell signals", "Alerts"], horizontal=True, key="filter")
    view = df
    if f == "Buy signals":
        view = df[df["Signal"].str.contains("BUY")]
    elif f == "Sell signals":
        view = df[df["Signal"].str.contains("SELL")]
    elif f == "Alerts":
        view = df[df["Alert"] != ""]
    view = view.sort_values(["Score", "Ticker"], ascending=[f == "Sell signals", True]).reset_index(drop=True)

    st.markdown("👇 **Kisi bhi stock ki row par click karein**, us ki poori tafseel neeche khul jayegi.")
    styled = (view.style.map(color_signal, subset=["Signal"]).map(pnum, subset=["Change %"])
              .format({"Price": "${:,.2f}", "Change %": "{:+.2f}%", "Score": "{:+.0f}", "RSI": "{:.0f}",
                       "Entry": "${:,.2f}", "Stop-loss": "${:,.2f}", "Target": "${:,.2f}", "Hold (din)": "{:.0f}",
                       "Backtest win %": "{:.0f}%", "Backtest return %": "{:+.1f}%", "Buy&Hold %": "{:+.1f}%"},
                      na_rep="—"))
    ev = st.dataframe(styled, width="stretch", hide_index=True, height=480,
                      on_select="rerun", selection_mode="single-row", key="grid")
    rows = list(ev.selection.rows)
    # only react to a real click, not to the table re-sorting itself on refresh
    if rows != st.session_state.get("_rows"):
        st.session_state._rows = rows
        if rows and rows[0] < len(view):
            tk = view.iloc[rows[0]]["Ticker"]
            if tk != st.session_state.get("sel"):
                st.session_state.sel = tk
                st.rerun()
    if missing:
        st.caption("In ka data nahi mila: " + ", ".join(missing))
    st.caption("Score −100…+100 = technical (trend, MACD, RSI, volume) + news (±15). "
               "Hold (din) = pichle jeetne wale trades ko target tak kitne trading din lage.")


@st.dialog("🏆 Top gainers aur top losers", width="large")
def movers_dialog():
    hist = daily_history(TICKERS)
    sig_df, _ = build_screener(TICKERS, entry_score, exit_score, atr_stop, atr_target, max_hold, use_news)
    per = st.segmented_control("Muddat", ["Aaj", "1 hafta", "1 mahina", "3 mahine"], default="Aaj", key="mv_per") or "Aaj"
    n = {"Aaj": 1, "1 hafta": 5, "1 mahina": 21, "3 mahine": 63}[per]
    top_n = st.select_slider("Kitne stocks dikhayein", options=[5, 10, 15, 20], value=10, key="mv_n")
    rows = []
    for t, d in hist.items():
        c = d["Close"]
        if len(c) > n:
            rows.append({"Ticker": t, "Company": NAMES.get(t, ""), "Price": float(c.iloc[-1]),
                         "Change %": float((c.iloc[-1] / c.iloc[-1 - n] - 1) * 100)})
    if not rows:
        st.warning("Abhi data nahi mila, thori der baad dobara kholein.")
        return
    mv = pd.DataFrame(rows)
    if not sig_df.empty:
        mv = mv.merge(sig_df[["Ticker", "Signal"]], on="Ticker", how="left")
    st.caption(f"{market_status()} · {per} ki tabdeeli · {len(mv)} stocks mein se. "
               "👇 Kisi stock par click karein: yeh window band ho kar us ki poori tafseel neeche khul jayegi.")
    lists = [("🟢 Top gainers", mv.nlargest(top_n, "Change %"), "mv_g"),
             ("🔴 Top losers", mv.nsmallest(top_n, "Change %"), "mv_l")]
    cols = st.columns(2)
    for col, (title, data, key) in zip(cols, lists):
        data = data.reset_index(drop=True)
        with col:
            st.markdown(f"**{title}**")
            sty = data.style.format({"Price": "${:,.2f}", "Change %": "{:+.2f}%"}, na_rep="—").map(pnum, subset=["Change %"])
            if "Signal" in data:
                sty = sty.map(color_signal, subset=["Signal"])
            ev = st.dataframe(sty, hide_index=True, width="stretch", on_select="rerun",
                              selection_mode="single-row", key=f"{key}_{per}_{top_n}")
            r = list(ev.selection.rows)
            if r and r[0] < len(data) and data.iloc[r[0]]["Ticker"] != st.session_state.get("sel"):
                st.session_state.sel = data.iloc[r[0]]["Ticker"]
                st.rerun()  # closes the window and opens the stock below
    both = pd.concat([lists[0][1], lists[1][1]]).drop_duplicates("Ticker").sort_values("Change %")
    fig = go.Figure(go.Bar(x=both["Change %"], y=both["Ticker"], orientation="h",
                           marker_color=[GREEN if v >= 0 else RED for v in both["Change %"]],
                           text=[f"{v:+.1f}%" for v in both["Change %"]], textposition="outside",
                           hovertext=both["Company"]))
    fig.update_layout(height=max(320, 22 * len(both)), margin=dict(t=10, b=10, l=10, r=40),
                      xaxis_title=f"{per} ki tabdeeli %", showlegend=False)
    st.plotly_chart(fig, width="stretch", key=f"mv_fig_{per}_{top_n}")
    if per == "Aaj" and not market_open():
        st.caption("Market band hai: 'Aaj' ka matlab aakhri trading din ki tabdeeli hai.")


_vc = st.columns([4, 1.3])
with _vc[0]:
    VIEW = st.segmented_control("View", ["📋 Screener (100 stocks)", "💼 Mera portfolio"],
                                default="📋 Screener (100 stocks)", key="view")
with _vc[1]:
    st.write("")
    if st.button("🏆 Top gainers / losers", width="stretch", key="movers_btn"):
        movers_dialog()
if VIEW == "💼 Mera portfolio":
    portfolio_page()
else:
    screener()


# ================================================================ DETAIL (below the table)
def pick_changed():
    st.session_state.sel = st.session_state[st.session_state._pick_key]


sel = st.session_state.get("sel")
st.divider()
opts = list(dict.fromkeys(list(TICKERS) + [h["ticker"] for h in st.session_state.get("pf", [])]))
st.session_state._pick_key = f"pick_{sel}"
st.selectbox("Ya yahan se company chunein", opts, index=opts.index(sel) if sel in opts else None,
             placeholder="Company chunein...", key=st.session_state._pick_key, on_change=pick_changed,
             format_func=lambda x: f"{x} · {NAMES.get(x, '')}")

if not sel:
    st.info("Upar table mein kisi stock par click karein ya yahan se chunein.")
    st.stop()

hist = daily_history(TICKERS)
if sel not in hist:
    hist = daily_history((sel,))
if sel not in hist:
    st.error(f"{sel} ka data nahi mila.")
    st.stop()
DF = hist[sel]
info = company_info(sel)
NAME = info.get("shortName") or NAMES.get(sel, "")
today = datetime.now(NY).date()
PREV_CLOSE = float(DF["Close"].iloc[-2] if DF.index[-1].date() == today else DF["Close"].iloc[-1])
S = latest_signal(DF, atr_stop, atr_target)

st.header(f"{sel} · {NAME}")
st.caption(f"{info.get('sector') or ''} {('/ ' + info['industry']) if info.get('industry') else ''}")

# ---------------------------------------------------------------- 1. live every second
st.subheader("⚡ Live price aur aaj ka graph")
LIVE_MINUTES = 10  # live updates pause on their own so a forgotten open tab doesn't load the server forever
if st.session_state.get("live_for") != sel:
    st.session_state.live_for = sel
    st.session_state.live_start = datetime.now(NY)
live_on = st.toggle("Har second update karein", value=True, key="live_on")
if live_on and (datetime.now(NY) - st.session_state.live_start).total_seconds() > LIVE_MINUTES * 60:
    live_on = False
    st.info(f"Live update {LIVE_MINUTES} minute baad ruk gaya (server ka bojh kam rakhne ke liye).")
    if st.button("▶️ Dobara live chalayein"):
        st.session_state.live_start = datetime.now(NY)
        st.rerun()


@st.fragment(run_every=1 if live_on else None)
def live_price():
    """Light part, every second: price, today's numbers and a small per-second line."""
    intr = intraday(sel)
    if intr is None or intr.empty:
        st.info("Aaj ka minute-by-minute data nahi mila (market band hai, chhutti hai, ya Yahoo ne roka). "
                "Neeche poora daily chart dekhein.")
        return
    last = float(intr["Close"].iloc[-1])
    now = datetime.now(NY)
    ticks = st.session_state.setdefault(f"ticks_{sel}", [])
    ticks.append((now, last))
    del ticks[:-600]  # last 10 minutes of seconds
    c = st.columns(4)
    c[0].metric("🔴 Live price", f"${last:,.2f}", f"{(last / PREV_CLOSE - 1) * 100:+.2f}% aaj")
    c[1].metric("Aaj high / low", f"${intr['High'].max():,.2f} / ${intr['Low'].min():,.2f}")
    c[2].metric("Aaj ka volume", f"{intr['Volume'].sum() / 1e6:,.1f}M")
    c[3].metric("Aakhri update", now.strftime("%H:%M:%S"), market_status().split(" · ")[0], delta_color="off")
    ty = [p for _, p in ticks]
    fig = go.Figure(go.Scatter(x=[t for t, _ in ticks], y=ty, mode="lines",
                               line=dict(color=GREEN if ty[-1] >= ty[0] else RED, width=2)))
    fig.update_layout(height=200, margin=dict(t=30, b=10, l=10, r=10), showlegend=False, uirevision=sel,
                      title=dict(text="Har second ki price (page khulne ke baad se)", font=dict(size=13)))
    st.plotly_chart(fig, key=f"ticks_{sel}_fig", width="stretch")


@st.fragment(run_every=15 if live_on else None)
def live_candles():
    """Heavier part, every 15 seconds: today's 1-minute candle chart."""
    intr = intraday(sel)
    if intr is None or intr.empty:
        return
    fig = go.Figure(go.Candlestick(x=intr.index, open=intr["Open"], high=intr["High"], low=intr["Low"],
                                   close=intr["Close"], name="Price"))
    for y, txt, clr in [(S["stop_loss"], "Stop-loss", RED), (S["target"], "Target", GREEN), (PREV_CLOSE, "Kal ka close", "#888")]:
        if intr["Low"].min() * 0.97 < y < intr["High"].max() * 1.03:
            fig.add_hline(y=y, line_dash="dot", line_color=clr, annotation_text=txt)
    fig.update_layout(height=420, xaxis_rangeslider_visible=False, showlegend=False, uirevision=sel,
                      margin=dict(t=30, b=10), title=dict(text="Aaj ka 1-minute candle chart (har 15 sec)", font=dict(size=13)))
    st.plotly_chart(fig, key=f"live_{sel}", width="stretch")
    st.caption("Yahoo ka free data hai: price har kuch second baad badalti hai aur kabhi thori deri se aati hai. "
               "Trade se pehle broker par price zaroor dekhein.")


live_price()
live_candles()


# ---------------------------------------------------------------- 2. full analysis (refreshes with the table)
@st.fragment(run_every=refresh)
def analysis_box():
    df = daily_history(TICKERS).get(sel) if sel in TICKERS else daily_history((sel,)).get(sel)
    df = DF if df is None else df
    s = latest_signal(df, atr_stop, atr_target)
    items = news(sel)
    ns = news_score(items) if use_news else NO_NEWS
    total = combine(s["score"], ns["points"])
    sig = label(total)
    trades, bt, eq = backtest(df, entry_score, exit_score, atr_stop, atr_target, max_hold=max_hold)
    rr = (s["target"] - s["entry"]) / max(s["entry"] - s["stop_loss"], 1e-9)

    # ---- signal summary
    st.subheader("🎯 Signal")
    c = st.columns(6)
    c[0].metric("Signal", sig, f"score {total:+.0f}", delta_color="off")
    c[1].metric("Entry", f"${s['entry']:,.2f}")
    c[2].metric("Stop-loss", f"${s['stop_loss']:,.2f}", f"{(s['stop_loss'] / s['price'] - 1) * 100:.1f}%")
    c[3].metric("Target", f"${s['target']:,.2f}", f"+{(s['target'] / s['price'] - 1) * 100:.1f}%")
    c[4].metric("Risk : Reward", f"1 : {rr:.1f}")
    c[5].metric("Kitni dair hold", f"~{bt['hold_win']:.0f} din" if not pd.isna(bt["hold_win"]) else "—",
                f"max {bt['hold_max']:.0f} din" if not pd.isna(bt["hold_max"]) else None, delta_color="off",
                help=hold_text(bt))
    alert = make_alert(sig, ns, s["rsi"])
    if alert:
        st.warning(alert)

    # ---- why: every point explained
    st.subheader("🧠 Yeh signal kyun aaya? (har cheez ke points)")
    br = score_breakdown(df)
    if use_news:
        br.append({"Cheez": "News (pichle 3 din)", "Value": f"{ns['pos']} achi, {ns['neg']} buri", "Points": ns["points"],
                   "Matlab": "Achi khabrein zyada: score barha" if ns["points"] > 0 else
                   "Buri khabrein zyada: score ghata" if ns["points"] < 0 else "Koi khaas khabar nahi"})
    bdf = pd.DataFrame(br)
    st.dataframe(bdf.style.map(lambda v: f"color:{GREEN if v > 0 else RED if v < 0 else '#888'};font-weight:600",
                               subset=["Points"]).format({"Points": "{:+.0f}"}),
                 width="stretch", hide_index=True)
    tech = float(bdf["Points"].sum() - (ns["points"] if use_news else 0))
    st.markdown(f"**Kul score: {total:+.0f}** (technical {tech:+.0f}"
                + (f", news {ns['points']:+.0f}" if use_news else "") + "). "
                f"Rules: {entry_score}+ par BUY, 60+ par STRONG BUY, −30 se neeche SELL.")
    pos = [r["Matlab"] for r in br if r["Points"] > 0]
    neg = [r["Matlab"] for r in br if r["Points"] < 0]
    cc = st.columns(2)
    cc[0].success("**Haq mein:**\n\n" + ("\n".join(f"- {x}" for x in pos) if pos else "- Kuch nahi"))
    cc[1].error("**Khilaaf:**\n\n" + ("\n".join(f"- {x}" for x in neg) if neg else "- Kuch nahi"))

    # ---- how long to hold
    st.subheader("⏳ Kitni dair hold karna hoga?")
    if bt["trades"]:
        hw = bt["hold_win"]
        st.info(
            f"Pichle **{bt['trades']} trades** (isi stock, inhi rules ke saath) ka hisaab:\n\n"
            f"- Jeetne wale trades ko target tak aam tor par **{hw:.0f} trading din** lage.\n" if not pd.isna(hw) else
            f"Pichle **{bt['trades']} trades** ka hisaab:\n\n- Koi trade jeeta nahi, is stock par rules kaam nahi kar rahe.\n")
        st.markdown(
            f"- Aam trade (jeet ya haar) **{bt['hold_typical']:.0f} din** chala.\n"
            f"- **Mashwara:** agar **{bt['hold_max']:.0f} trading din** (~{bt['hold_max'] * 7 / 5:.0f} calendar din) tak "
            f"target ${s['target']:,.2f} na aaye, to nikal jayein, paisa phansa na rakhein.\n"
            f"- Is se pehle bhi nikalna hai agar price stop-loss ${s['stop_loss']:,.2f} ko chhoo le, "
            f"ya signal SELL ho jaye.\n"
            f"- Sidebar mein **Time limit** laga kar dekh sakte hain ke time-stop se natija behtar hota hai ya nahi.")
    else:
        st.write("Pichli history mein is stock par koi trade nahi bana, is liye andaza nahi.")

    # ---- full chart
    st.subheader("📊 Poora chart")
    span = st.radio("Muddat", ["3M", "6M", "1Y", "2Y"], index=1, horizontal=True, key=f"span_{sel}")
    n = {"3M": 63, "6M": 126, "1Y": 252, "2Y": 520}[span]
    d = add_indicators(df).tail(n)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, row_heights=[0.5, 0.14, 0.18, 0.18], vertical_spacing=0.025,
                        subplot_titles=("Price, averages, Bollinger aur purane entry/exit", "Volume", "RSI", "MACD"))
    fig.add_trace(go.Scatter(x=d.index, y=d["BB_up"], line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["BB_low"], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(120,120,200,0.12)", name="Bollinger"), 1, 1)
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="Price"), 1, 1)
    for col, clr in [("SMA20", "#f9a825"), ("SMA50", "#1e88e5"), ("SMA200", "#8e24aa")]:
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col, line=dict(width=1.4, color=clr)), 1, 1)
    fig.add_hline(y=s["stop_loss"], line_dash="dot", line_color=RED, annotation_text="Stop-loss", row=1, col=1)
    fig.add_hline(y=s["target"], line_dash="dot", line_color=GREEN, annotation_text="Target", row=1, col=1)
    if len(trades):
        tr = trades[trades["entry_date"] >= d.index[0]]
        fig.add_trace(go.Scatter(x=tr["entry_date"], y=tr["entry"], mode="markers", name="Entry",
                                 marker=dict(symbol="triangle-up", size=12, color=GREEN)), 1, 1)
        tr2 = trades[trades["exit_date"] >= d.index[0]]
        fig.add_trace(go.Scatter(x=tr2["exit_date"], y=tr2["exit"], mode="markers", name="Exit",
                                 text=tr2["reason"], marker=dict(symbol="triangle-down", size=12, color=RED)), 1, 1)
    fig.add_trace(go.Bar(x=d.index, y=d["Volume"], name="Volume", showlegend=False,
                         marker_color=[GREEN if c >= o else RED for c, o in zip(d["Close"], d["Open"])]), 2, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["Vol20"], name="Avg vol", line=dict(color="#555", width=1)), 2, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI", line=dict(color="#555")), 3, 1)
    fig.add_hline(y=70, line_dash="dot", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", row=3, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["MACD_hist"], name="MACD hist", showlegend=False,
                         marker_color=[GREEN if v > 0 else RED for v in d["MACD_hist"]]), 4, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], name="MACD", line=dict(color="#1e88e5", width=1)), 4, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD_signal"], name="Signal line", line=dict(color="#f9a825", width=1)), 4, 1)
    fig.update_layout(height=980, xaxis_rangeslider_visible=False, margin=dict(t=90, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0), uirevision=f"{sel}{span}")
    st.plotly_chart(fig, width="stretch", key=f"full_{sel}")
    k = st.columns(4)
    k[0].metric("52-hafte high", f"${s['high_52w']:,.2f}", f"{(s['price'] / s['high_52w'] - 1) * 100:+.1f}% door")
    k[1].metric("52-hafte low", f"${s['low_52w']:,.2f}", f"{(s['price'] / s['low_52w'] - 1) * 100:+.1f}% upar")
    k[2].metric("ATR (aam rozana hilna)", f"${s['atr']:,.2f}", f"{s['atr'] / s['price'] * 100:.1f}%", delta_color="off")
    k[3].metric("RSI", f"{s['rsi']:.0f}")

    # ---- backtest
    st.subheader("🧪 History ka test (backtest)")
    k = st.columns(6)
    k[0].metric("Strategy return", f"{bt['strategy_return']:+.1f}%")
    k[1].metric("Sirf khareed kar rakhna", f"{bt['buy_hold_return']:+.1f}%")
    k[2].metric("Win rate", f"{bt['win_rate']:.0f}%")
    k[3].metric("Trades", bt["trades"])
    k[4].metric("Avg trade", f"{bt['avg_trade']:+.2f}%")
    k[5].metric("Sab se bara girao", f"{bt['max_drawdown']:.1f}%")
    if bt["strategy_return"] < bt["buy_hold_return"]:
        st.warning("Is stock par signals se kam faida hua, sirf khareed kar rakhna behtar tha. Is stock ke signals par kam bharosa karein.")
    else:
        st.success("Is stock par signals ne sirf khareed kar rakhne se behtar natija diya (pichle data par).")
    bh = df["Close"].loc[eq.index] / df["Close"].loc[eq.index].iloc[0]
    fig = go.Figure([go.Scatter(x=eq.index, y=(eq - 1) * 100, name="Strategy"),
                     go.Scatter(x=bh.index, y=(bh - 1) * 100, name="Buy & hold")])
    fig.update_layout(height=320, yaxis_title="Return %", margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch", key=f"eq_{sel}")
    if len(trades):
        st.dataframe(trades.sort_values("entry_date", ascending=False)
                     .assign(entry_date=lambda x: x["entry_date"].dt.date, exit_date=lambda x: x["exit_date"].dt.date)
                     [["entry_date", "entry", "exit_date", "exit", "days", "return_pct", "reason", "stop", "target"]]
                     .rename(columns={"days": "din"})
                     .style.map(pnum, subset=["return_pct"])
                     .format({"entry": "${:,.2f}", "exit": "${:,.2f}", "stop": "${:,.2f}",
                              "target": "${:,.2f}", "return_pct": "{:+.2f}%"}),
                     width="stretch", hide_index=True, height=300)

    # ---- news
    st.subheader("📰 Taaza khabrein")
    if not items:
        st.write("Koi taaza khabar nahi mili.")
    for it in items:
        snt = headline_sentiment(it["title"])
        icon = {"Positive": "🟢", "Negative": "🔴"}.get(snt, "⚪")
        title = it["title"].replace("[", "(").replace("]", ")")
        title = f"[{title}]({it['link']})" if (it["link"] or "").startswith("http") else title
        st.markdown(f"{icon} **{title}**  \n{it['publisher']} · {it['time']} UTC · {snt}")
    st.caption("Positive/negative sirf alfaaz dekh kar andaza hai, faisle se pehle khabar khud parhein.")

    # ---- insiders
    st.subheader("🕵️ Insider trading (company ke andar wale log)")
    ins, ins_err = insider_trades(sel)
    if ins.empty:
        st.write("Insider ka data nahi mila.")
        if ins_err:
            st.caption(f"Wajah: {ins_err}")
    else:
        txt = ins.get("Text", pd.Series("", index=ins.index)).fillna("").astype(str).str.lower()
        dates = pd.to_datetime(ins.get("Start Date"), errors="coerce")
        recent = dates >= pd.Timestamp.now() - pd.Timedelta(days=180)
        val = pd.to_numeric(ins.get("Value"), errors="coerce").fillna(0)
        # only real open-market buys/sales count; awards, options and tax withholding are routine
        buys = recent & txt.str.contains("purchase|buy") & ~txt.str.contains("award|option")
        sells = recent & txt.str.contains("sale|sell")
        k = st.columns(3)
        k[0].metric("Khareed (6 mahine)", int(buys.sum()), f"${val[buys].sum() / 1e6:,.1f}M", delta_color="off")
        k[1].metric("Farokht (6 mahine)", int(sells.sum()), f"${val[sells].sum() / 1e6:,.1f}M", delta_color="off")
        verdict = ("Andar wale khareed rahe hain: aam tor par acha ishara" if buys.sum() > sells.sum()
                   else "Andar wale zyada bech rahe hain: aksar yeh tankhwah/stock awards ki routine farokht hoti hai, "
                        "lekin bari farokht par nazar rakhein" if sells.sum() else "Koi khaas harkat nahi")
        k[2].markdown(f"**Matlab:** {verdict}")
        cols = [c for c in ["Start Date", "Insider", "Position", "Text", "Shares", "Price", "Value", "Link"] if c in ins.columns]
        st.dataframe(ins[cols].head(40), width="stretch", hide_index=True,
                     column_config={"Start Date": st.column_config.DateColumn("Tareekh"),
                                    "Text": "Kya kiya", "Shares": st.column_config.NumberColumn(format="%,.0f"),
                                    "Price": st.column_config.NumberColumn(format="$%.2f"),
                                    "Value": st.column_config.NumberColumn(format="$%,.0f"),
                                    "Link": st.column_config.LinkColumn("SEC filing", display_text="dekhein")})
        st.caption("Source: SEC Form 4 (America ka sarkari regulator). Sirf 'Purchase' aur 'Sale' asli khareed/farokht hain; "
                   "Award, option aur tax wali entries routine hoti hain. Yeh score mein shamil nahi, sirf maloomat ke liye.")

    # ---- company
    st.subheader("🏢 Company aur analysts")
    m = st.columns(4)
    mc = info.get("marketCap")
    m[0].metric("Market cap", f"${mc / 1e9:,.0f}B" if mc else "—")
    m[1].metric("P/E (trailing)", f"{info['trailingPE']:.1f}" if info.get("trailingPE") else "—")
    tp = info.get("targetMeanPrice")
    m[2].metric("Analysts ka target", f"${tp:,.2f}" if tp else "—", f"{(tp / s['price'] - 1) * 100:+.1f}%" if tp else None)
    m[3].metric("Analysts ki raye", (info.get("recommendationKey") or "—").upper())
    if info.get("longBusinessSummary"):
        with st.expander("Company kya karti hai"):
            st.write(info["longBusinessSummary"])
    if not info:
        st.caption("Yahoo ne company ki maloomat abhi nahi di; kuch der baad dobara dekhein.")


analysis_box()


# ---------------------------------------------------------------- 3. AI analysis (Gemini)
def build_ai_context(t, include_pf: bool) -> str:
    """Everything the tool knows about this stock, as plain text for the AI."""
    df = daily_history(TICKERS).get(t) if t in TICKERS else daily_history((t,)).get(t)
    df = DF if df is None else df
    s = latest_signal(df, atr_stop, atr_target)
    items = news(t)
    ns = news_score(items) if use_news else NO_NEWS
    total = combine(s["score"], ns["points"])
    trades, bt, _ = backtest(df, entry_score, exit_score, atr_stop, atr_target, max_hold=max_hold)
    d = add_indicators(df)
    last = d.iloc[-1]
    chg = lambda n: (df["Close"].iloc[-1] / df["Close"].iloc[-1 - n] - 1) * 100 if len(df) > n else float("nan")
    L = [f"Stock: {t} ({NAME}), sector: {info.get('sector') or '-'} / {info.get('industry') or '-'}",
         f"Data waqt: {datetime.now(NY):%Y-%m-%d %H:%M} New York, {market_status().split(' · ')[0]}",
         f"Price: ${s['price']:.2f}, aaj {s['change_pct']:+.2f}%, 1 hafta {chg(5):+.1f}%, 1 mahina {chg(21):+.1f}%, 3 mahine {chg(63):+.1f}%",
         f"52-hafte high ${s['high_52w']:.2f}, low ${s['low_52w']:.2f}",
         f"20/50/200-din average: ${last['SMA20']:.2f} / ${last['SMA50']:.2f} / ${last['SMA200']:.2f}",
         f"RSI {s['rsi']:.0f}, ATR ${s['atr']:.2f} ({s['atr'] / s['price'] * 100:.1f}% rozana)",
         "",
         f"Tool ka signal: {label(total)}, score {total:+.0f} (technical {s['score']:+.0f}, news {ns['points']:+.0f}). "
         f"Rules: {entry_score}+ BUY, 60+ STRONG BUY, -30 se neeche SELL.",
         "Score ke hisse:"]
    for r in score_breakdown(df):
        L.append(f"- {r['Cheez']}: {r['Value']} -> {r['Points']:+} ({r['Matlab']})")
    L += [f"Entry ${s['entry']:.2f}, stop-loss ${s['stop_loss']:.2f}, target ${s['target']:.2f}",
          "",
          f"Backtest (pichle ~1.5 saal, inhi rules par): {bt['trades']} trades, win rate {bt['win_rate']:.0f}%, "
          f"avg trade {bt['avg_trade']:+.2f}%, strategy return {bt['strategy_return']:+.1f}% vs buy & hold {bt['buy_hold_return']:+.1f}%, "
          f"sab se bara girao {bt['max_drawdown']:.1f}%, jeetne wale trades ka aam hold {bt['hold_win']} din, max {bt['hold_max']} din"]
    if len(trades):
        L.append("Aakhri 5 backtest trades:")
        for _, r in trades.tail(5).iterrows():
            L.append(f"- {r['entry_date']:%Y-%m-%d} ${r['entry']:.2f} -> {r['exit_date']:%Y-%m-%d} ${r['exit']:.2f}, "
                     f"{r['return_pct']:+.1f}%, {r['days']} din, {r['reason']}")
    L += ["", "Taaza khabrein (title, source, waqt UTC, keyword-andaza):"]
    for it in items[:10]:
        L.append(f"- {it['title']} | {it['publisher']} | {it['time']} | {headline_sentiment(it['title'])}")
    if not items:
        L.append("- koi khabar nahi mili")
    ins, _ = insider_trades(t)
    if not ins.empty and "Text" in ins:
        txt = ins["Text"].fillna("").astype(str).str.lower()
        dates = pd.to_datetime(ins.get("Start Date"), errors="coerce")
        recent = dates >= pd.Timestamp.now() - pd.Timedelta(days=180)
        L.append(f"Insiders (6 mahine): {int((recent & txt.str.contains('purchase')).sum())} khareed, "
                 f"{int((recent & txt.str.contains('sale')).sum())} farokht")
    else:
        L.append("Insider data: dastyab nahi")
    if info.get("trailingPE") or info.get("targetMeanPrice"):
        L.append(f"P/E {info.get('trailingPE')}, analysts ka target {info.get('targetMeanPrice')}, raye {info.get('recommendationKey')}")
    if include_pf:
        mine = [h for h in st.session_state.get("pf", []) if h["ticker"] == t]
        for h in mine:
            L.append(f"User ke paas: {h['shares']:g} shares, khareed ${h['price']:.2f}, tareekh {h['date'] or '-'}")
        if not mine:
            L.append("User ke portfolio mein yeh stock nahi hai.")
    return "\n".join(L)


def ai_section():
    st.subheader("🤖 AI analysis (Google Gemini)")
    key = ai.gemini_key()
    if not key:
        st.info("AI abhi band hai: Gemini API key nahi mili. Streamlit par app ki **Settings → Secrets** mein yeh line daalein:  \n"
                "`GEMINI_API_KEY = \"aap-ki-key\"`  \nFree key yahan se milti hai: https://aistudio.google.com/apikey")
        return
    st.caption("AI upar ka saara data (signal, backtest, khabrein, insiders) parh kar samjhata hai. AI ghalti kar sakta hai; "
               "yeh financial advice nahi. Free Gemini aap ke sawal Google ki training mein istemal kar sakta hai, "
               "is liye apni zaati maloomat na likhein.")
    chat_key = f"ai_chat_{sel}"
    chat = st.session_state.setdefault(chat_key, [])
    c = st.columns([1.3, 1.6, 3])
    include_pf = c[1].checkbox("Mera portfolio bhi bhejein", value=False, key="ai_pf",
                               help="Is stock mein aap ke shares aur khareed price bhi AI ko jayenge.")
    if c[0].button("🤖 AI se analysis karwayein" if not chat else "🔄 Naya analysis", type="primary", key=f"ai_go_{sel}"):
        ctx = build_ai_context(sel, include_pf)
        first = [{"role": "user", "text": "Yeh is stock ka data hai:\n\n" + ctx + "\n\nIs ka mukammal analysis do."}]
        with st.chat_message("assistant"):
            try:
                text = st.write_stream(ai.ask_stream(ai.SYSTEM_PROMPT, first, key))
            except ai.AIError as e:
                text = None
                st.error(str(e))
        if text:
            st.session_state[chat_key] = first + [{"role": "model", "text": text}]
            st.rerun()
    for i, m in enumerate(chat):
        if i == 0:
            continue  # the data dump itself
        with st.chat_message("assistant" if m["role"] == "model" else "user"):
            st.markdown(m["text"])
    if len(chat) >= 2:
        with st.form(f"ai_q_{sel}", clear_on_submit=True):
            q = st.text_input("Is stock ke baare mein AI se kuch poochein",
                              placeholder="Masalan: agar main 10 shares loon to stop-loss kahan rakhun?")
            if st.form_submit_button("Poochein") and q.strip():
                chat.append({"role": "user", "text": q.strip()[:1000]})
                send = chat if len(chat) <= 11 else chat[:2] + chat[-9:]  # keep the data + first analysis
                with st.chat_message("assistant"):
                    try:
                        text = st.write_stream(ai.ask_stream(ai.SYSTEM_PROMPT, send, key))
                    except ai.AIError as e:
                        text = None
                        st.error(str(e))
                if text:
                    chat.append({"role": "model", "text": text})
                    st.rerun()
                else:
                    chat.pop()

ai_section()
