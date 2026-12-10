"""Forex Live Signals
Run:  streamlit run forex_app.py
"""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_js_eval import streamlit_js_eval

import ai
import fx
import fxdata
from analysis import add_indicators, headline_sentiment
from data import news

st.set_page_config(page_title="Forex Live Signals", page_icon="💱", layout="wide")
GREEN, RED = "#0a8a3a", "#c62828"
# USD pairs always fetched: they convert pip values of every pair into dollars
CONVERT = ("EURUSD=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X", "USDJPY=X", "USDCHF=X", "USDCAD=X", "USDPKR=X")
SPREAD = {"Major": 1.2, "Cross": 2.5, "Exotic": 50.0, "Commodity": 3.0, "Index": 2.0}
TZS = ["America/New_York", "Asia/Karachi", "Europe/London", "Asia/Dubai", "Asia/Riyadh", "Asia/Kolkata", "UTC"]

# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
TICKERS = tuple(st.sidebar.multiselect("Pairs", fx.DEFAULT_PAIRS, default=fx.DEFAULT_PAIRS, format_func=fx.name)) \
    or tuple(fx.DEFAULT_PAIRS)
TF = st.sidebar.radio("Timeframe (har candle kitne waqt ki)", list(fx.INTERVALS), index=1,
                      help="1H: chhote trades (ghante). 4H: kuch din ke trades. Daily: hafton ke trades.")
IV, SCR_PERIOD, BT_PERIOD, TO4H, HPB = fx.INTERVALS[TF]
BAR = {1: "ghanta", 4: "4-ghanta", 24: "din"}[HPB]
refresh = st.sidebar.select_slider("Table / analysis refresh", options=[30, 60, 120, 300], value=60,
                                   format_func=lambda s: f"{s // 60} min" if s >= 60 else f"{s} sec")
SHOW_TZ = st.sidebar.selectbox("Waqt kis shehar ke hisaab se", TZS, index=0)
st.sidebar.markdown("**Signal / backtest rules**")
entry_score = st.sidebar.slider("BUY jab score ≥ (SELL jab ≤ minus)", 10, 80, 30, 5)
exit_score = st.sidebar.slider("Trade band jab score ulti taraf itna ho", 0, 40, 10, 5,
                               help="BUY trade band jab score −10 se neeche, SELL trade band jab +10 se upar (default).")
atr_stop = st.sidebar.slider("Stop-loss (× ATR)", 0.5, 4.0, 1.5, 0.5)
atr_target = st.sidebar.slider("Target (× ATR)", 0.5, 6.0, 2.5, 0.5)
spread_x = st.sidebar.slider("Spread (× aam spread)", 0.5, 3.0, 1.0, 0.5,
                             help="Backtest har trade par spread ka kharcha kaat-ta hai. Aam: majors 1.2 pip, crosses 2.5, gold 3.")
allow_short = st.sidebar.toggle("SELL (short) trades bhi", value=True)
max_hold = st.sidebar.slider(f"Time limit (candles, 0 = koi had nahi)", 0, 100, 0, 5)
st.sidebar.caption("ATR = aam tor par aik candle mein price kitni hilti hai. Pip = price ka chhota hissa "
                   "(EUR/USD mein 0.0001, JPY pairs mein 0.01, gold mein 0.1).")
st.sidebar.error("⚠️ Forex mein leverage hota hai: thori si harkat par bara nuqsan ho sakta hai. Yeh sirf seekhne ka tool hai, "
                 "financial advice nahi. Har trade par stop-loss lagayein aur aik trade mein 1-2% se zyada risk na lein.")


def spread_for(t):
    return SPREAD.get(fx.group(t), 2.0) * spread_x


def status_line() -> str:
    now = datetime.now(timezone.utc).astimezone(fx.ZoneInfo(SHOW_TZ))
    return (f"{'🟢 Forex market KHULA' if fx.market_open() else '🔴 Forex market BAND (weekend)'} · "
            f"{SHOW_TZ.split('/')[-1].replace('_', ' ')} {now:%a %d %b %H:%M:%S}")


def color_signal(v):
    return {"STRONG BUY": "background-color:#0f7a3a;color:white", "BUY": "background-color:#bfe8cc",
            "SELL": "background-color:#f6c9c9", "STRONG SELL": "background-color:#a61b1b;color:white"}.get(v, "")


def pnum(v):
    return "" if v is None or pd.isna(v) else f"color:{GREEN if v > 0 else RED if v < 0 else '#888'}"


def fetch_tuple():
    mine = tuple(x["pair"] for x in st.session_state.get("trades", []) if x.get("pair") in fx.PAIRS)
    return tuple(dict.fromkeys(TICKERS + CONVERT + mine))


def daily():
    return fxdata.bars(fetch_tuple(), "1d", "1y")


def live_prices() -> dict:
    return {t: float(d["Close"].iloc[-1]) for t, d in daily().items()}


# ---------------------------------------------------------------- header + sessions
st.title("💱 Forex Live Signals")


@st.fragment(run_every=30)
def sessions_strip():
    ss = fx.sessions(show_tz=SHOW_TZ)
    cols = st.columns(len(ss) + 1)
    cols[0].markdown(f"**{status_line()}**")
    for c, s in zip(cols[1:], ss):
        c.markdown(f"{'🟢' if s['open'] else '⚪'} **{s['Session']}**  \n{s['Time']}  \n"
                   f"<span style='color:#888;font-size:0.85em'>{s['Note']}</span>", unsafe_allow_html=True)
    st.caption(fx.overlap_note(ss) + f" · Waqt: {SHOW_TZ} (sidebar se badlein)")


sessions_strip()


# ---------------------------------------------------------------- screener
@st.cache_data(ttl=60, show_spinner="Saare pairs analyze ho rahe hain...")
def build_screener(tickers, tf, entry_score, exit_score, atr_stop, atr_target, spread_x, max_hold, allow_short):
    iv, per, _, to4h, hpb = fx.INTERVALS[tf]
    hist = fxdata.bars(tickers, iv, per, to4h)
    dly = fxdata.bars(tuple(dict.fromkeys(tickers + CONVERT)), "1d", "1y")
    rows = []
    for t in tickers:
        df = hist.get(t)
        if df is None:
            continue
        try:
            s = fx.signal(df, t, atr_stop, atr_target)
            _, bt, _ = fx.backtest(df, t, entry_score, exit_score, atr_stop, atr_target,
                                   SPREAD.get(fx.group(t), 2.0) * spread_x, max_hold, allow_short)
            dd = dly.get(t)
            chg = float((dd["Close"].iloc[-1] / dd["Close"].iloc[-2] - 1) * 100) if dd is not None and len(dd) > 1 else np.nan
            chg_p = float((dd["Close"].iloc[-1] - dd["Close"].iloc[-2]) / fx.pip_size(t)) if dd is not None and len(dd) > 1 else np.nan
            sig = fx.label(s["score"])
            rows.append({"Ticker": t, "Pair": fx.name(t), "Qisam": fx.group(t), "Price": s["price"],
                         "Aaj %": chg, "Aaj pips": chg_p, "Signal": sig, "Score": s["score"], "RSI": s["rsi"],
                         "Stop": s["stop_loss"] if "WAIT" not in sig else np.nan,
                         "Target": s["target"] if "WAIT" not in sig else np.nan,
                         "Stop pips": s["stop_pips"], "Target pips": s["target_pips"],
                         "Hold": fx.bars_text(bt["hold_win"], hpb), "Win %": bt["win_rate"],
                         "Pips (test)": bt["total_pips"], "Trades": bt["trades"]})
        except Exception:
            continue
    return pd.DataFrame(rows), sorted(set(tickers) - set(hist))


@st.fragment(run_every=refresh)
def screener():
    df, missing = build_screener(TICKERS, TF, entry_score, exit_score, atr_stop, atr_target, spread_x, max_hold, allow_short)
    st.caption(f"Timeframe **{TF}** · table har {refresh}s update · data: Yahoo Finance (thori deri ho sakti hai)")
    if df.empty:
        st.error("Data nahi mila. Yahoo Finance ne server ko thori der ke liye roka ho sakta hai - 1 minute baad dobara dekhein.")
        return
    c = st.columns(4)
    c[0].metric("Pairs", len(df))
    c[1].metric("BUY signals", int(df["Signal"].str.contains("BUY").sum()))
    c[2].metric("SELL signals", int(df["Signal"].str.contains("SELL").sum()))
    c[3].metric("Intezar (WAIT)", int((df["Signal"] == "WAIT").sum()))
    f = st.radio("Dikhayein", ["Sab", "BUY", "SELL", "Majors", "Gold / Silver / DXY"], horizontal=True, key="fx_filter")
    view = {"BUY": df[df["Signal"].str.contains("BUY")], "SELL": df[df["Signal"].str.contains("SELL")],
            "Majors": df[df["Qisam"] == "Major"],
            "Gold / Silver / DXY": df[df["Qisam"].isin(["Commodity", "Index"])]}.get(f, df)
    view = view.assign(_abs=view["Score"].abs()).sort_values(["_abs", "Pair"], ascending=[False, True]) \
        .drop(columns="_abs").reset_index(drop=True)
    st.markdown("👇 **Kisi bhi pair ki row par click karein**, us ki poori tafseel neeche khul jayegi.")
    show = view.drop(columns=["Ticker"]).copy()
    for col in ["Price", "Stop", "Target"]:
        show[col] = [fx.fmt(t, v) for t, v in zip(view["Ticker"], view[col])]
    styled = (show.style.map(color_signal, subset=["Signal"]).map(pnum, subset=["Aaj %", "Aaj pips", "Pips (test)"])
              .format({"Aaj %": "{:+.2f}%", "Aaj pips": "{:+.0f}", "Score": "{:+.0f}", "RSI": "{:.0f}",
                       "Stop pips": "{:.0f}", "Target pips": "{:.0f}", "Win %": "{:.0f}%", "Pips (test)": "{:+,.0f}"},
                      na_rep="—"))
    ev = st.dataframe(styled, width="stretch", hide_index=True, height=520, on_select="rerun",
                      selection_mode="single-row", key="fx_grid")
    rows = list(ev.selection.rows)
    if rows != st.session_state.get("_fx_rows"):
        st.session_state._fx_rows = rows
        if rows and rows[0] < len(view) and view.iloc[rows[0]]["Ticker"] != st.session_state.get("sel"):
            st.session_state.sel = view.iloc[rows[0]]["Ticker"]
            st.rerun()
    if missing:
        st.caption("In ka data nahi mila: " + ", ".join(fx.name(t) for t in missing))
    st.caption("Score −100…+100: +30 se upar BUY (khareedo), −30 se neeche SELL (becho / short). "
               "Stop/Target usi taraf ke hisaab se hain. Hold = pichle jeetne wale trades ko target tak kitna waqt laga. "
               f"Win % aur Pips (test) = isi timeframe ke taaza data par backtest, spread kaat kar.")


@st.dialog("🏆 Top gainers / losers aur currency strength", width="large")
def movers_dialog():
    dly = daily()
    per = st.segmented_control("Muddat", ["Aaj", "1 hafta", "1 mahina", "3 mahine"], default="Aaj", key="fx_mv_per") or "Aaj"
    n = {"Aaj": 1, "1 hafta": 5, "1 mahina": 21, "3 mahine": 63}[per]
    rows = []
    for t in TICKERS:
        d = dly.get(t)
        if d is not None and len(d) > n:
            c = d["Close"]
            rows.append({"Ticker": t, "Pair": fx.name(t), "Price": fx.fmt(t, c.iloc[-1]),
                         "Change %": float((c.iloc[-1] / c.iloc[-1 - n] - 1) * 100),
                         "Pips": float((c.iloc[-1] - c.iloc[-1 - n]) / fx.pip_size(t))})
    if not rows:
        st.warning("Abhi data nahi mila, thori der baad dobara kholein.")
        return
    mv = pd.DataFrame(rows)
    st.caption(f"{status_line()} · {per} ki tabdeeli. 👇 Kisi pair par click karein: us ki tafseel neeche khul jayegi.")
    top_n = min(8, len(mv))
    cols = st.columns(2)
    for col, (title, data, key) in zip(cols, [("🟢 Sab se zyada upar", mv.nlargest(top_n, "Change %"), "g"),
                                              ("🔴 Sab se zyada neeche", mv.nsmallest(top_n, "Change %"), "l")]):
        data = data.reset_index(drop=True)
        with col:
            st.markdown(f"**{title}**")
            ev = st.dataframe(data.drop(columns="Ticker").style.format({"Change %": "{:+.2f}%", "Pips": "{:+,.0f}"})
                              .map(pnum, subset=["Change %", "Pips"]), hide_index=True, width="stretch",
                              on_select="rerun", selection_mode="single-row", key=f"fx_mv_{key}_{per}")
            r = list(ev.selection.rows)
            if r and r[0] < len(data) and data.iloc[r[0]]["Ticker"] != st.session_state.get("sel"):
                st.session_state.sel = data.iloc[r[0]]["Ticker"]
                st.rerun()
    # currency strength from every major and cross pair
    ch = {}
    for t, d in dly.items():
        if len(d) > n:
            ch[t] = float((d["Close"].iloc[-1] / d["Close"].iloc[-1 - n] - 1) * 100)
    strength = fx.currency_strength(ch)
    if len(strength):
        st.markdown(f"**💪 Currency strength ({per})**: kaun si currency sab se mazboot, kaun si kamzor")
        fig = go.Figure(go.Bar(x=strength.index, y=strength.values, text=[f"{v:+.2f}%" for v in strength.values],
                               textposition="outside", marker_color=[GREEN if v >= 0 else RED for v in strength.values]))
        fig.update_layout(height=300, margin=dict(t=10, b=10), yaxis_title="Aam tabdeeli %")
        st.plotly_chart(fig, width="stretch", key=f"fx_str_{per}")
        st.caption(f"Tip: mazboot currency ko kamzor ke khilaaf dekhna aam tareeqa hai, masalan abhi "
                   f"**{strength.index[0]}** mazboot aur **{strength.index[-1]}** kamzor hai. Yeh sirf ishara hai, signal nahi.")


# ================================================================ MERI TRADES (browser only)
TR_KEY = "fx_trades_v1"


def clean_trades(items) -> list:
    out = []
    for x in items if isinstance(items, list) else []:
        try:
            t = str(x["pair"]).strip()
            t = fx.NAME_TO_TICKER.get(t, t)
            side = str(x["side"]).upper()
            lots, entry = float(x["lots"]), float(x["entry"])
            sl = float(x["sl"]) if x.get("sl") not in (None, "") and not pd.isna(x.get("sl")) else None
            tp = float(x["tp"]) if x.get("tp") not in (None, "") and not pd.isna(x.get("tp")) else None
            if t in fx.PAIRS and side in ("BUY", "SELL") and lots > 0 and entry > 0:
                out.append({"id": str(x.get("id") or f"{t}-{entry}-{lots}")[:60], "pair": t, "side": side,
                            "lots": lots, "entry": entry, "sl": sl, "tp": tp, "date": str(x.get("date") or "")[:10]})
        except (KeyError, TypeError, ValueError):
            continue
    return out


_raw = streamlit_js_eval(js_expressions=f"localStorage.getItem('{TR_KEY}') || '[]'", key="tr_load")
if "trades" not in st.session_state and _raw is not None:
    try:
        st.session_state.trades = clean_trades(json.loads(_raw))
    except (ValueError, TypeError, AttributeError):
        st.session_state.trades = []
if st.session_state.get("tr_ver"):
    _payload = json.dumps(json.dumps(st.session_state.get("trades", [])))
    streamlit_js_eval(js_expressions=f"localStorage.setItem('{TR_KEY}', {_payload}); 'saved'",
                      key=f"tr_save_{st.session_state.tr_ver}")


def save_trades():
    st.session_state.tr_ver = st.session_state.get("tr_ver", 0) + 1


def add_trade():
    ss = st.session_state
    if ss.get("tr_lots", 0) <= 0 or ss.get("tr_entry", 0) <= 0:
        ss.tr_msg = "Lots aur entry price sahi bharein."
        return
    ss.trades.append({"id": f"{ss.tr_pair}-{datetime.now().timestamp():.0f}", "pair": ss.tr_pair, "side": ss.tr_side,
                      "lots": float(ss.tr_lots), "entry": float(ss.tr_entry),
                      "sl": float(ss.tr_sl) if ss.get("tr_sl") else None, "tp": float(ss.tr_tp) if ss.get("tr_tp") else None,
                      "date": str(ss.get("tr_date") or "")})
    ss.tr_msg = f"✅ {fx.name(ss.tr_pair)} {ss.tr_side} add ho gaya."
    save_trades()


def clear_trades():
    st.session_state.trades = []
    save_trades()


def import_trades():
    f = st.session_state.get("tr_file")
    if f is None:
        return
    try:
        st.session_state.trades = clean_trades(json.loads(f.getvalue().decode("utf-8")))
        st.session_state.tr_msg = f"✅ {len(st.session_state.trades)} trades import ho gayi."
        save_trades()
    except (ValueError, UnicodeDecodeError):
        st.session_state.tr_msg = "File sahi nahi hai."


def trades_page():
    st.caption("🔒 **Privacy:** aap ki trades sirf aap ke **isi browser** mein save hoti hain. Server ya kisi database mein nahi "
               "jatin, koi doosra nahi dekh sakta. Browser ka data saaf karne se mit jayengi, is liye neeche se backup le lein.")
    if "trades" not in st.session_state:
        st.info("Browser se aap ki trades load ho rahi hain...")
        return
    with st.form("add_tr", clear_on_submit=True):
        st.markdown("**➕ Nayi trade add karein**")
        c = st.columns([1.6, 1, 1, 1.2, 1.2, 1.2, 1.2])
        c[0].selectbox("Pair", fx.DEFAULT_PAIRS, key="tr_pair", format_func=fx.name)
        c[1].selectbox("Taraf", ["BUY", "SELL"], key="tr_side")
        c[2].number_input("Lots", min_value=0.0, step=0.01, value=0.01, format="%.2f", key="tr_lots",
                          help="1 lot = 100,000 units, 0.1 = mini, 0.01 = micro")
        c[3].number_input("Entry price", min_value=0.0, step=0.0001, format="%.5f", key="tr_entry")
        c[4].number_input("Stop-loss (optional)", min_value=0.0, step=0.0001, format="%.5f", key="tr_sl")
        c[5].number_input("Target (optional)", min_value=0.0, step=0.0001, format="%.5f", key="tr_tp")
        c[6].date_input("Tareekh", key="tr_date")
        st.form_submit_button("Add karein", on_click=add_trade, type="primary")
    if st.session_state.get("tr_msg"):
        st.toast(st.session_state.pop("tr_msg"))
    tr = st.session_state.trades
    if not tr:
        st.info("Abhi koi trade add nahi ki. Upar form se apni trade daalein (sirf hisaab ke liye; yeh app khud trade nahi karti).")
    else:
        trades_table()
        edit_trades(tr)
    with st.expander("💾 Backup / import"):
        if tr:
            st.download_button("⬇️ Backup download", json.dumps(tr, indent=1), file_name="my_fx_trades.json",
                               mime="application/json")
        st.file_uploader("Backup file import karein (purani list is se badal jayegi)", type="json", key="tr_file")
        st.button("Import karein", on_click=import_trades)


@st.fragment(run_every=refresh)
def trades_table():
    prices = live_prices()
    sig_df, _ = build_screener(tuple(dict.fromkeys(TICKERS + tuple(x["pair"] for x in st.session_state.trades))),
                               TF, entry_score, exit_score, atr_stop, atr_target, spread_x, max_hold, allow_short)
    sigs = dict(zip(sig_df["Ticker"], sig_df["Signal"])) if not sig_df.empty else {}
    rows = []
    for x in st.session_state.trades:
        t, sgn = x["pair"], 1 if x["side"] == "BUY" else -1
        now = prices.get(t)
        pv = fx.pip_value_usd(t, prices)
        if now is None:
            rows.append({"Ticker": t, "Pair": fx.name(t), "Taraf": x["side"], "Lots": x["lots"], "Advice": "Price nahi mili"})
            continue
        pips = sgn * (now - x["entry"]) / fx.pip_size(t)
        sig = sigs.get(t, "—")
        if x["sl"] and sgn * (now - x["sl"]) <= 0:
            adv = "⚠️ Stop-loss toot gaya: trade band karein"
        elif x["tp"] and sgn * (now - x["tp"]) >= 0:
            adv = "🎯 Target aa gaya: profit le lein"
        elif (sgn > 0 and "SELL" in sig) or (sgn < 0 and "BUY" in sig):
            adv = "🔴 Signal ulta ho gaya: nikalne ka sochein"
        elif not x["sl"]:
            adv = "⚠️ Stop-loss nahi laga: zaroor lagayein"
        elif (sgn > 0 and "BUY" in sig) or (sgn < 0 and "SELL" in sig):
            adv = "🟢 Signal saath hai: hold"
        else:
            adv = "🟡 Hold, nazar rakhein"
        rows.append({"Ticker": t, "Pair": fx.name(t), "Taraf": x["side"], "Lots": x["lots"], "Entry": fx.fmt(t, x["entry"]),
                     "Abhi": fx.fmt(t, now), "P/L pips": pips,
                     "P/L $": pips * pv * x["lots"] if not pd.isna(pv) else np.nan,
                     "Stop": fx.fmt(t, x["sl"]), "Target": fx.fmt(t, x["tp"]),
                     "Risk $": abs(x["entry"] - x["sl"]) / fx.pip_size(t) * pv * x["lots"] if x["sl"] and not pd.isna(pv) else np.nan,
                     "Signal": sig, "Advice": adv})
    tb = pd.DataFrame(rows)
    if "P/L $" in tb:
        c = st.columns(3)
        c[0].metric("Khuli trades", len(tb))
        tot = tb["P/L $"].sum()
        c[1].metric("Kul P/L", f"${tot:+,.2f}")
        c[2].metric("Kul P/L pips", f"{tb['P/L pips'].sum():+,.0f}")
    st.caption(f"{status_line()} · har {refresh}s update · 👇 row par click karein to pair ki tafseel neeche khulegi")
    sty = tb.drop(columns="Ticker").style.format({"Lots": "{:g}", "P/L pips": "{:+,.1f}", "P/L $": "${:+,.2f}",
                                                  "Risk $": "${:,.2f}"}, na_rep="—")
    sty = sty.map(pnum, subset=[c for c in ["P/L pips", "P/L $"] if c in tb]).map(color_signal, subset=["Signal"] if "Signal" in tb else [])
    ev = st.dataframe(sty, width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row", key="tr_grid")
    r = list(ev.selection.rows)
    if r != st.session_state.get("_tr_rows"):
        st.session_state._tr_rows = r
        if r and r[0] < len(tb) and tb.iloc[r[0]]["Ticker"] != st.session_state.get("sel"):
            st.session_state.sel = tb.iloc[r[0]]["Ticker"]
            st.rerun()
    st.caption("P/L $ = pips × 1 lot ki pip value × lots (broker ke commission/swap ke baghair, andaza). "
               "Price Yahoo ki hai; broker ki price thori mukhtalif ho sakti hai.")


def edit_trades(tr):
    st.markdown("#### ✏️ Edit / 🗑️ Delete")
    st.caption("**Edit:** cell par double-click karein. **Delete:** row ke left box ko tick karke upar 🗑️ dabayein. "
               "**Add:** neeche ➕ wali row. Aakhir mein **💾 Save changes** zaroor dabayein.")
    ed = pd.DataFrame([{"id": x["id"], "Pair": fx.name(x["pair"]), "Taraf": x["side"], "Lots": x["lots"],
                        "Entry": x["entry"], "Stop-loss": x["sl"], "Target": x["tp"],
                        "Tareekh": pd.to_datetime(x["date"], errors="coerce").date() if x["date"] else None} for x in tr])
    edited = st.data_editor(
        ed, key=f"tr_editor_{st.session_state.get('tr_ver', 0)}", num_rows="dynamic", hide_index=True, width="stretch",
        column_config={
            "id": None,
            "Pair": st.column_config.SelectboxColumn(options=[fx.name(t) for t in fx.DEFAULT_PAIRS], required=True),
            "Taraf": st.column_config.SelectboxColumn(options=["BUY", "SELL"], required=True),
            "Lots": st.column_config.NumberColumn(min_value=0.0, step=0.01, format="%.2f", required=True),
            "Entry": st.column_config.NumberColumn(min_value=0.0, step=0.00001, format="%.5f", required=True),
            "Stop-loss": st.column_config.NumberColumn(min_value=0.0, step=0.00001, format="%.5f"),
            "Target": st.column_config.NumberColumn(min_value=0.0, step=0.00001, format="%.5f"),
            "Tareekh": st.column_config.DateColumn(format="YYYY-MM-DD"),
        })
    c = st.columns([1.2, 1.2, 3])
    if c[0].button("💾 Save changes", type="primary", key="tr_save_btn"):
        now = datetime.now().timestamp()
        rows = [{"id": r.get("id") if isinstance(r.get("id"), str) and r.get("id") else f"new-{now:.0f}-{i}",
                 "pair": r.get("Pair") or "", "side": r.get("Taraf") or "", "lots": r.get("Lots"), "entry": r.get("Entry"),
                 "sl": r.get("Stop-loss"), "tp": r.get("Target"),
                 "date": str(r["Tareekh"])[:10] if pd.notna(r.get("Tareekh")) else ""}
                for i, r in enumerate(edited.to_dict("records"))]
        new = clean_trades(rows)
        st.session_state.trades = new
        skipped = len(rows) - len(new)
        st.session_state.tr_msg = f"✅ Save ho gaya: {len(new)} trades" + (f" ({skipped} adhoori row chhod di)" if skipped else "")
        save_trades()
        st.rerun()
    with c[1].popover("🗑️ Sab hatayein"):
        st.write("Saari trades is browser se mit jayengi. Pehle backup download kar lein.")
        st.button("Haan, sab hata do", on_click=clear_trades, type="primary", key="tr_clear_btn")


# ---------------------------------------------------------------- view switch
_vc = st.columns([4, 1.6])
with _vc[0]:
    VIEW = st.segmented_control("View", ["📋 Pairs aur signals", "💼 Meri trades"], default="📋 Pairs aur signals", key="fx_view")
with _vc[1]:
    st.write("")
    if st.button("🏆 Gainers / losers · 💪 Strength", width="stretch", key="fx_movers_btn"):
        movers_dialog()
if VIEW == "💼 Meri trades":
    trades_page()
else:
    screener()


# ================================================================ DETAIL
def pick_changed():
    st.session_state.sel = st.session_state[st.session_state._pick_key]


sel = st.session_state.get("sel")
st.divider()
opts = list(dict.fromkeys(list(TICKERS) + [x["pair"] for x in st.session_state.get("trades", [])]))
st.session_state._pick_key = f"fx_pick_{sel}"
st.selectbox("Ya yahan se pair chunein", opts, index=opts.index(sel) if sel in opts else None, placeholder="Pair chunein...",
             key=st.session_state._pick_key, on_change=pick_changed, format_func=fx.name)
if not sel:
    st.info("Upar table mein kisi pair par click karein ya yahan se chunein.")
    st.stop()

PIP = fx.pip_size(sel)
NAME = fx.name(sel)
_d = daily().get(sel)
if _d is None:
    _d = fxdata.bars((sel,), "1d", "1y").get(sel)
PREV_CLOSE = float(_d["Close"].iloc[-2]) if _d is not None and len(_d) > 1 else None

st.header(f"{NAME}")
st.caption(f"{fx.group(sel)} · 1 pip = {PIP:g} · timeframe {TF}")

# ---------------------------------------------------------------- live every second
st.subheader("⚡ Live price")
LIVE_MINUTES = 10
if st.session_state.get("live_for") != sel:
    st.session_state.live_for = sel
    st.session_state.live_start = datetime.now(timezone.utc)
live_on = st.toggle("Har second update karein", value=True, key="fx_live_on")
if live_on and (datetime.now(timezone.utc) - st.session_state.live_start).total_seconds() > LIVE_MINUTES * 60:
    live_on = False
    st.info(f"Live update {LIVE_MINUTES} minute baad ruk gaya (server ka bojh kam rakhne ke liye).")
    if st.button("▶️ Dobara live chalayein"):
        st.session_state.live_start = datetime.now(timezone.utc)
        st.rerun()


@st.fragment(run_every=1 if live_on else None)
def live_price():
    intr = fxdata.live(sel)
    if intr is None or intr.empty:
        st.info("Minute-by-minute data nahi mila (market band hai ya Yahoo ne roka). Neeche ka chart dekhein.")
        return
    last = float(intr["Close"].iloc[-1])
    now = datetime.now(timezone.utc)
    ticks = st.session_state.setdefault(f"fx_ticks_{sel}", [])
    ticks.append((now, last))
    del ticks[:-600]
    c = st.columns(4)
    if PREV_CLOSE:
        c[0].metric("🔴 Live price", fx.fmt(sel, last),
                    f"{(last - PREV_CLOSE) / PIP:+,.1f} pips ({(last / PREV_CLOSE - 1) * 100:+.2f}%) aaj")
    else:
        c[0].metric("🔴 Live price", fx.fmt(sel, last))
    c[1].metric("Aaj high / low", f"{fx.fmt(sel, intr['High'].max())} / {fx.fmt(sel, intr['Low'].min())}")
    c[2].metric("Aaj ki range", f"{(intr['High'].max() - intr['Low'].min()) / PIP:,.0f} pips")
    c[3].metric("Aakhri update", now.astimezone(fx.ZoneInfo(SHOW_TZ)).strftime("%H:%M:%S"),
                "Market khula" if fx.market_open() else "Market band", delta_color="off")
    ty = [p for _, p in ticks]
    fig = go.Figure(go.Scatter(x=[t for t, _ in ticks], y=ty, mode="lines",
                               line=dict(color=GREEN if ty[-1] >= ty[0] else RED, width=2)))
    fig.update_layout(height=200, margin=dict(t=30, b=10, l=10, r=10), showlegend=False, uirevision=sel,
                      yaxis_tickformat=f".{fx.decimals(sel)}f",
                      title=dict(text="Har second ki price (page khulne ke baad se)", font=dict(size=13)))
    st.plotly_chart(fig, key=f"fx_ticks_{sel}_fig", width="stretch")


@st.fragment(run_every=15 if live_on else None)
def live_candles():
    intr = fxdata.live(sel)
    if intr is None or intr.empty:
        return
    intr = intr.tail(240)
    fig = go.Figure(go.Candlestick(x=intr.index, open=intr["Open"], high=intr["High"], low=intr["Low"],
                                   close=intr["Close"], name="Price"))
    if PREV_CLOSE and intr["Low"].min() * 0.997 < PREV_CLOSE < intr["High"].max() * 1.003:
        fig.add_hline(y=PREV_CLOSE, line_dash="dot", line_color="#888", annotation_text="Kal ka close")
    fig.update_layout(height=400, xaxis_rangeslider_visible=False, showlegend=False, uirevision=sel,
                      yaxis_tickformat=f".{fx.decimals(sel)}f", margin=dict(t=30, b=10),
                      title=dict(text="Aakhri 4 ghante ki 1-minute candles (har 15 sec)", font=dict(size=13)))
    st.plotly_chart(fig, key=f"fx_live_{sel}", width="stretch")
    st.caption("Yahoo ka free data: price har kuch second mein badalti hai aur broker se thori mukhtalif ho sakti hai. "
               "Trade se pehle broker ki price dekhein.")


live_price()
live_candles()


# ---------------------------------------------------------------- full analysis
def pair_history():
    df = fxdata.bars((sel,), IV, BT_PERIOD, TO4H).get(sel)
    if df is None:   # long history failed: use the screener's shorter history
        df = fxdata.bars(TICKERS, IV, SCR_PERIOD, TO4H).get(sel)
    return df


@st.fragment(run_every=refresh)
def analysis_box():
    df = pair_history()
    if df is None or len(df) < 220:
        st.error("Is pair ka itna data nahi mila ke analysis ho sake. Thori der baad dobara dekhein.")
        return
    s = fx.signal(df, sel, atr_stop, atr_target)
    sig = s["signal"]
    trades, bt, eq = fx.backtest(df, sel, entry_score, exit_score, atr_stop, atr_target, spread_for(sel), max_hold, allow_short)
    side_word = "BUY (khareedo)" if s["side"] == "BUY" else "SELL (becho / short)"

    st.subheader("🎯 Signal")
    c = st.columns(6)
    c[0].metric("Signal", sig, f"score {s['score']:+.0f}", delta_color="off")
    c[1].metric("Entry", fx.fmt(sel, s["entry"]))
    c[2].metric("Stop-loss", fx.fmt(sel, s["stop_loss"]), f"{s['stop_pips']:.0f} pips", delta_color="inverse")
    c[3].metric("Target", fx.fmt(sel, s["target"]), f"{s['target_pips']:.0f} pips")
    c[4].metric("Risk : Reward", f"1 : {atr_target / atr_stop:.1f}")
    c[5].metric("Kitni dair", f"~{fx.bars_text(bt['hold_win'], HPB)}",
                f"max {fx.bars_text(bt['hold_max'], HPB)}" if not pd.isna(bt["hold_max"]) else None, delta_color="off")
    if sig == "WAIT":
        st.info(f"Abhi koi pakka signal nahi (score {s['score']:+.0f}, ±{entry_score} chahiye). Score {s['side']} ki taraf "
                f"jhuka hua hai, is liye upar ke stop/target **{side_word}** ke hisaab se dikhaye hain, sirf andaze ke liye.")
    else:
        st.success(f"**{side_word}**: entry {fx.fmt(sel, s['entry'])}, stop-loss {fx.fmt(sel, s['stop_loss'])} "
                   f"({s['stop_pips']:.0f} pips {'neeche' if s['side'] == 'BUY' else 'upar'}), target {fx.fmt(sel, s['target'])} "
                   f"({s['target_pips']:.0f} pips {'upar' if s['side'] == 'BUY' else 'neeche'}).")
    if s["rsi"] > 75 and "BUY" in sig:
        st.warning("🔥 RSI bohat garam hai: BUY deir se ho sakti hai.")
    if s["rsi"] < 25 and "SELL" in sig:
        st.warning("🧊 RSI bohat neeche hai: SELL deir se ho sakti hai.")

    st.subheader("🧠 Yeh signal kyun aaya?")
    br = fx.breakdown(df, sel, BAR)
    bdf = pd.DataFrame(br)
    st.dataframe(bdf.style.map(lambda v: f"color:{GREEN if v > 0 else RED if v < 0 else '#888'};font-weight:600",
                               subset=["Points"]).format({"Points": "{:+.0f}"}), width="stretch", hide_index=True)
    st.markdown(f"**Kul score: {s['score']:+.0f}**. +{entry_score} se upar BUY, −{entry_score} se neeche SELL, ±60 par STRONG. "
                "Forex mein volume ka asli data nahi hota, is liye volume wala hissa shamil nahi. "
                "Khabrein score mein nahi (aik hi khabar aik currency ke liye achi aur doosri ke liye buri hoti hai), neeche parhein.")
    pos = [r["Matlab"] for r in br if r["Points"] > 0]
    neg = [r["Matlab"] for r in br if r["Points"] < 0]
    cc = st.columns(2)
    cc[0].success("**BUY (upar) ki taraf:**\n\n" + ("\n".join(f"- {x}" for x in pos) if pos else "- Kuch nahi"))
    cc[1].error("**SELL (neeche) ki taraf:**\n\n" + ("\n".join(f"- {x}" for x in neg) if neg else "- Kuch nahi"))

    st.subheader("⏳ Kitni dair trade rakhni hogi?")
    if bt["trades"]:
        msg = (f"Pichle **{bt['trades']} trades** ({TF}, isi pair, inhi rules par):\n\n"
               + (f"- Jeetne wale trades ko target tak aam tor par **{fx.bars_text(bt['hold_win'], HPB)}** lage.\n"
                  if not pd.isna(bt["hold_win"]) else "- Koi trade jeeta nahi: is pair par yeh rules kaam nahi kar rahe.\n")
               + f"- Aam trade **{fx.bars_text(bt['hold_typical'], HPB)}** chala.\n"
               f"- **Mashwara:** agar **{fx.bars_text(bt['hold_max'], HPB)}** tak target na aaye to nikal jayein. "
               "Us se pehle bhi nikalna hai agar stop-loss chhoo jaye ya signal ulta ho jaye.")
        if HPB < 24:
            msg += "\n- Forex weekend par band hota hai: Friday raat se pehle chhoti trades band karne ka sochein (Monday gap ka khatra)."
        st.info(msg)
    else:
        st.write("Is data mein koi trade nahi bana, is liye andaza nahi.")

    # ---- chart
    st.subheader("📊 Poora chart")
    spans = {1: {"1 hafta": 120, "2 hafte": 240, "1 mahina": 480},
             4: {"1 mahina": 130, "3 mahine": 390, "6 mahine": 780},
             24: {"6 mahine": 130, "1 saal": 260, "2 saal": 520}}[HPB]
    span = st.radio("Muddat", list(spans), index=1, horizontal=True, key=f"fx_span_{sel}_{HPB}")
    d = add_indicators(fx._prep(df)).tail(spans[span])
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03,
                        subplot_titles=("Price, averages, Bollinger aur purani trades", "RSI", "MACD"))
    fig.add_trace(go.Scatter(x=d.index, y=d["BB_up"], line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["BB_low"], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(120,120,200,0.12)", name="Bollinger"), 1, 1)
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="Price"), 1, 1)
    for col, clr in [("SMA20", "#f9a825"), ("SMA50", "#1e88e5"), ("SMA200", "#8e24aa")]:
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col, line=dict(width=1.4, color=clr)), 1, 1)
    if sig != "WAIT":
        fig.add_hline(y=s["stop_loss"], line_dash="dot", line_color=RED, annotation_text="Stop-loss", row=1, col=1)
        fig.add_hline(y=s["target"], line_dash="dot", line_color=GREEN, annotation_text="Target", row=1, col=1)
    if len(trades):
        tr = trades[trades["entry_time"] >= d.index[0]]
        for side, sym, clr in [("BUY", "triangle-up", GREEN), ("SELL", "triangle-down", RED)]:
            x = tr[tr["side"] == side]
            fig.add_trace(go.Scatter(x=x["entry_time"], y=x["entry"], mode="markers", name=f"{side} entry",
                                     marker=dict(symbol=sym, size=11, color=clr)), 1, 1)
        x = trades[trades["exit_time"] >= d.index[0]]
        fig.add_trace(go.Scatter(x=x["exit_time"], y=x["exit"], mode="markers", name="Exit",
                                 text=[f"{r} ({p:+.0f} pips)" for r, p in zip(x["reason"], x["pips"])],
                                 marker=dict(symbol="x", size=9, color="#333")), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI", line=dict(color="#555")), 2, 1)
    fig.add_hline(y=70, line_dash="dot", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", row=2, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["MACD_hist"], name="MACD hist", showlegend=False,
                         marker_color=[GREEN if v > 0 else RED for v in d["MACD_hist"]]), 3, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], name="MACD", line=dict(color="#1e88e5", width=1)), 3, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD_signal"], name="Signal line", line=dict(color="#f9a825", width=1)), 3, 1)
    if HPB < 24:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(height=860, xaxis_rangeslider_visible=False, margin=dict(t=90, b=10),
                      yaxis_tickformat=f".{fx.decimals(sel)}f",
                      legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0), uirevision=f"{sel}{span}{TF}")
    st.plotly_chart(fig, width="stretch", key=f"fx_full_{sel}")
    k = st.columns(4)
    k[0].metric("ATR (aik candle ki aam harkat)", f"{s['atr_pips']:,.0f} pips")
    k[1].metric("RSI", f"{s['rsi']:.0f}")
    hi, lo = float(d["High"].max()), float(d["Low"].min())
    k[2].metric(f"{span} high", fx.fmt(sel, hi), f"{(s['price'] - hi) / PIP:+,.0f} pips")
    k[3].metric(f"{span} low", fx.fmt(sel, lo), f"{(s['price'] - lo) / PIP:+,.0f} pips")

    # ---- backtest
    st.subheader("🧪 History ka test (backtest)")
    span_txt = f"{df.index[0]:%d %b %Y} se {df.index[-1]:%d %b %Y}"
    k = st.columns(6)
    k[0].metric("Kul pips", f"{bt['total_pips']:+,.0f}")
    k[1].metric("Win rate", f"{bt['win_rate']:.0f}%")
    k[2].metric("Trades", bt["trades"], f"{bt['buy_trades']} BUY / {bt['sell_trades']} SELL", delta_color="off")
    k[3].metric("Avg trade", f"{bt['avg_pips']:+.1f} pips")
    pf = bt["profit_factor"]
    k[4].metric("Profit factor", "∞" if pf == np.inf else ("—" if pd.isna(pf) else f"{pf:.2f}"),
                help="Kul jeet ÷ kul haar. 1 se upar = faida, 1 se neeche = nuqsan.")
    k[5].metric("Sab se bara girao", f"{bt['max_drawdown']:.1f}%", help="Bina leverage ke. 1:100 leverage par yeh kai guna hota.")
    st.caption(f"Data: {span_txt} ({len(df)} candles). Har trade par {spread_for(sel):.1f} pips spread kata. "
               + (f"BUY trades jeete {bt['buy_win']:.0f}%" if not pd.isna(bt["buy_win"]) else "")
               + (f", SELL trades jeete {bt['sell_win']:.0f}%." if not pd.isna(bt["sell_win"]) else "."))
    if bt["trades"] and bt["total_pips"] < 0:
        st.warning("Is pair par, is timeframe mein, in rules se pichle data par **nuqsan** hua. In signals par kam bharosa karein, "
                   "ya timeframe / stop-target badal kar dekhein.")
    elif bt["trades"]:
        st.success("Pichle data par in rules se is pair par faida hua. Aage bhi aisa ho, yeh zaroori nahi.")
    pips_curve = pd.Series(0.0, index=eq.index)
    if len(trades):
        cum = trades.set_index("exit_time")["pips"].cumsum()
        pips_curve = cum.reindex(eq.index, method="ffill").fillna(0)
    fig = go.Figure(go.Scatter(x=pips_curve.index, y=pips_curve.values, name="Kul pips", fill="tozeroy",
                               line=dict(color=GREEN if bt["total_pips"] >= 0 else RED)))
    if HPB < 24:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(height=300, yaxis_title="Jama pips", margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch", key=f"fx_eq_{sel}")
    if len(trades):
        show = trades.sort_values("entry_time", ascending=False).copy()
        for col in ["entry", "exit", "stop", "target"]:
            show[col] = show[col].map(lambda v: fx.fmt(sel, v))
        fmt_t = "%Y-%m-%d" if HPB >= 24 else "%Y-%m-%d %H:%M"
        show["entry_time"] = show["entry_time"].dt.strftime(fmt_t)
        show["exit_time"] = show["exit_time"].dt.strftime(fmt_t)
        st.dataframe(show[["side", "entry_time", "entry", "exit_time", "exit", "bars", "pips", "reason", "stop", "target"]]
                     .rename(columns={"side": "Taraf", "bars": "candles"})
                     .style.map(pnum, subset=["pips"]).format({"pips": "{:+.1f}"}),
                     width="stretch", hide_index=True, height=300)

    # ---- news
    st.subheader("📰 Taaza khabrein")
    items = news(sel)
    if not items:
        st.write("Is pair ki koi taaza khabar nahi mili.")
    for it in items:
        snt = headline_sentiment(it["title"])
        title = it["title"].replace("[", "(").replace("]", ")")
        title = f"[{title}]({it['link']})" if (it["link"] or "").startswith("http") else title
        st.markdown(f"• **{title}**  \n{it['publisher']} · {it['time']} UTC")
    st.caption("Forex ko sab se zyada hilane wali khabrein: interest rate (Fed, ECB, BoE, BoJ), inflation (CPI), "
               "America ki naukriyon ki report (NFP, aksar mahine ka pehla Friday) aur GDP. In ke waqt spread barh jata hai.")


analysis_box()


# ---------------------------------------------------------------- lot size calculator
@st.fragment
def lot_calc():
    st.subheader("🧮 Lot size calculator (kitna lagayein?)")
    prices = live_prices()
    df = pair_history()
    if df is None or len(df) < 220:
        return
    s = fx.signal(df, sel, atr_stop, atr_target)
    pv = fx.pip_value_usd(sel, prices)
    c = st.columns(5)
    bal = c[0].number_input("Account balance ($)", min_value=10.0, value=1000.0, step=100.0, key="lc_bal")
    risk = c[1].number_input("Aik trade mein risk (%)", min_value=0.1, max_value=10.0, value=1.0, step=0.5, key="lc_risk")
    stop_p = c[2].number_input("Stop-loss (pips)", min_value=1.0, value=float(round(s["stop_pips"], 0) or 20), step=1.0,
                               key=f"lc_stop_{sel}_{TF}")
    tgt_p = c[3].number_input("Target (pips)", min_value=1.0, value=float(round(s["target_pips"], 0) or 40), step=1.0,
                              key=f"lc_tgt_{sel}_{TF}")
    lev = c[4].selectbox("Leverage", [10, 30, 50, 100, 200, 500], index=3, format_func=lambda x: f"1:{x}", key="lc_lev")
    if pd.isna(pv):
        st.warning("Is pair ki pip value ka hisaab nahi ho saka (conversion rate nahi mila).")
        return
    lots = fx.lot_size(bal, risk, stop_p, pv)
    units = lots * fx.contract_size(sel)
    _, q = fx.base_quote(sel)
    margin = units * s["price"] * fx.usd_per(q, prices) / lev if sel != "DX-Y.NYB" else np.nan
    k = st.columns(5)
    k[0].metric("Lot size", f"{lots:.2f} lots" if lots >= 0.01 else f"{lots:.3f} lots", f"{units:,.0f} units", delta_color="off")
    k[1].metric("Agar stop lage: nuqsan", f"−${bal * risk / 100:,.2f}")
    k[2].metric("Agar target aaye: faida", f"+${tgt_p * pv * lots:,.2f}")
    k[3].metric("1 lot par 1 pip", f"${pv:,.2f}")
    k[4].metric("Margin chahiye", f"${margin:,.2f}" if not pd.isna(margin) else "—",
                f"{margin / bal * 100:.0f}% balance ka" if not pd.isna(margin) else None, delta_color="off")
    if lots < 0.01:
        st.warning("Lot size 0.01 (sab se chhota micro lot) se bhi kam hai: is balance par yeh stop bohat bara hai. "
                   "Stop chhota karein ya yeh trade chhor dein.")
    if not pd.isna(margin) and margin > bal * 0.5:
        st.error("Margin balance ke aadhe se zyada hai: yeh bohat bara trade hai, margin call ka khatra.")
    st.caption("Lot = balance × risk% ÷ (stop pips × 1 pip ki value). 1 lot = 100,000 units (gold mein 100 ounce). "
               "Broker ke hisaab se pip value aur margin thora mukhtalif ho sakta hai.")


lot_calc()


# ---------------------------------------------------------------- AI analysis (Gemini)
FX_PROMPT = """Tum aik seekhne-sikhane wale (educational) forex market analysis assistant ho.
Hamesha aasan Roman Urdu mein jawab do (Urdu, sirf Latin/English harfon mein; Urdu ya Hindi script bilkul nahi),
mushkil English alfaaz (pip, lot, leverage, spread waghera) ka matlab saath likho.

Qawaid:
- Sirf usi data par baat karo jo tumhein diya gaya hai. Koi number, khabar ya waqiya apni taraf se mat banao.
  Agar koi maloomat data mein nahi, to saaf kaho ke "yeh data mein nahi hai".
- Forex mein dono taraf trade hoti hai: BUY (pair upar jayega) aur SELL/short (pair neeche jayega). Dono ka zikr karo.
- Kabhi profit ki guarantee mat do, aur pakki pesh-goi mat karo.
- Leverage ka khatra zaroor batao; aik trade mein 1-2% se zyada risk na lene ka mashwara do.
- Backtest ke natije (kul pips, win rate, profit factor, BUY vs SELL) zaroor tolo: agar nuqsan hua, saaf batao.
- Jawab ke aakhir mein aik line: "Yeh financial advice nahi, sirf seekhne ke liye analysis hai."

Pehle analysis ka format (markdown headings, mukhtasar):
### Khulasa
### Upar (BUY) ki taraf ishare
### Neeche (SELL) ki taraf ishare
### Khabrein aur market ka waqt
### Agar trade lena ho
(taraf, entry, stop-loss aur target pips mein, kitni dair, lot size ka tareeqa: diye gaye numbers ke saath)
### Kis cheez par nazar rakhein
Baad ke sawalon ka jawab seedha aur chhota do."""


def build_ai_context(include_trades: bool) -> str:
    df = pair_history()
    s = fx.signal(df, sel, atr_stop, atr_target)
    trades, bt, _ = fx.backtest(df, sel, entry_score, exit_score, atr_stop, atr_target, spread_for(sel), max_hold, allow_short)
    d = add_indicators(fx._prep(df))
    last = d.iloc[-1]
    dly = daily().get(sel)

    def chg(n):
        if dly is None or len(dly) <= n:
            return "?"
        c = dly["Close"]
        return f"{(c.iloc[-1] - c.iloc[-1 - n]) / PIP:+,.0f} pips ({(c.iloc[-1] / c.iloc[-1 - n] - 1) * 100:+.2f}%)"

    ss = fx.sessions(show_tz="UTC")
    L = [f"Pair: {NAME} ({fx.group(sel)}), 1 pip = {PIP:g}, timeframe {TF}",
         f"Waqt: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC, {'market khula' if fx.market_open() else 'market band (weekend)'}, "
         f"khule sessions: {', '.join(x['Session'] for x in ss if x['open']) or 'koi nahi'}",
         f"Price {fx.fmt(sel, s['price'])}; tabdeeli: 1 din {chg(1)}, 1 hafta {chg(5)}, 1 mahina {chg(21)}, 3 mahine {chg(63)}",
         f"20/50/200 candle average: {fx.fmt(sel, last['SMA20'])} / {fx.fmt(sel, last['SMA50'])} / {fx.fmt(sel, last['SMA200'])}",
         f"RSI {s['rsi']:.0f}, ATR {s['atr_pips']:.0f} pips per candle",
         "",
         f"Tool ka signal: {s['signal']}, score {s['score']:+.0f} (+{entry_score} se upar BUY, -{entry_score} se neeche SELL). Hisse:"]
    for r in fx.breakdown(df, sel, BAR):
        L.append(f"- {r['Cheez']}: {r['Value']} -> {r['Points']:+} ({r['Matlab']})")
    L += [f"{s['side']} ki taraf: entry {fx.fmt(sel, s['entry'])}, stop {fx.fmt(sel, s['stop_loss'])} ({s['stop_pips']:.0f} pips), "
          f"target {fx.fmt(sel, s['target'])} ({s['target_pips']:.0f} pips)",
          f"1 lot par 1 pip = ${fx.pip_value_usd(sel, live_prices()):.2f}",
          "",
          f"Backtest ({df.index[0]:%Y-%m-%d} se, {TF}, spread {spread_for(sel):.1f} pips): {bt['trades']} trades "
          f"({bt['buy_trades']} BUY, {bt['sell_trades']} SELL), win rate {bt['win_rate']:.0f}%, kul {bt['total_pips']:+.0f} pips, "
          f"avg {bt['avg_pips']:+.1f} pips, profit factor {bt['profit_factor']:.2f}, bara girao {bt['max_drawdown']:.1f}% (bina leverage), "
          f"jeetne wale trades ka aam waqt {fx.bars_text(bt['hold_win'], HPB)}, max {fx.bars_text(bt['hold_max'], HPB)}"]
    if len(trades):
        L.append("Aakhri 5 backtest trades:")
        for _, r in trades.tail(5).iterrows():
            L.append(f"- {r['side']} {r['entry_time']:%Y-%m-%d %H:%M} {fx.fmt(sel, r['entry'])} -> {fx.fmt(sel, r['exit'])}, "
                     f"{r['pips']:+.0f} pips, {r['bars']} candles, {r['reason']}")
    L += ["", "Taaza khabrein (title | source | waqt UTC):"]
    items = news(sel)
    for it in items[:10]:
        L.append(f"- {it['title']} | {it['publisher']} | {it['time']}")
    if not items:
        L.append("- koi khabar nahi mili")
    if include_trades:
        mine = [x for x in st.session_state.get("trades", []) if x["pair"] == sel]
        for x in mine:
            L.append(f"User ki trade: {x['side']} {x['lots']:g} lots, entry {fx.fmt(sel, x['entry'])}, "
                     f"stop {fx.fmt(sel, x['sl'])}, target {fx.fmt(sel, x['tp'])}, tareekh {x['date'] or '-'}")
        if not mine:
            L.append("User ki is pair mein koi trade nahi.")
    return "\n".join(L)


def ai_section():
    st.subheader("🤖 AI analysis (Google Gemini)")
    key = ai.gemini_key()
    if not key:
        st.info("AI abhi band hai: Gemini API key nahi mili. Streamlit par app ki **Settings → Secrets** mein yeh line daalein:  \n"
                "`GEMINI_API_KEY = \"aap-ki-key\"`  \nFree key yahan se milti hai: https://aistudio.google.com/apikey")
        return
    if pair_history() is None:
        return
    st.caption("AI upar ka saara data (signal, backtest, khabrein, sessions) parh kar samjhata hai. AI ghalti kar sakta hai; "
               "yeh financial advice nahi. Free Gemini aap ke sawal Google ki training mein istemal kar sakta hai.")
    chat_key = f"fx_ai_{sel}_{TF}"
    chat = st.session_state.setdefault(chat_key, [])
    c = st.columns([1.3, 1.6, 3])
    inc = c[1].checkbox("Meri trades bhi bhejein", value=False, key="fx_ai_tr")
    if c[0].button("🤖 AI se analysis karwayein" if not chat else "🔄 Naya analysis", type="primary", key=f"fx_ai_go_{sel}"):
        first = [{"role": "user", "text": "Yeh is forex pair ka data hai:\n\n" + build_ai_context(inc)
                  + "\n\nIs ka mukammal analysis do."}]
        with st.chat_message("assistant"):
            try:
                text = st.write_stream(ai.ask_stream(FX_PROMPT, first, key))
            except ai.AIError as e:
                text = None
                st.error(str(e))
        if text:
            st.session_state[chat_key] = first + [{"role": "model", "text": text}]
            st.rerun()
    for i, m in enumerate(chat):
        if i == 0:
            continue
        with st.chat_message("assistant" if m["role"] == "model" else "user"):
            st.markdown(m["text"])
    if len(chat) >= 2:
        with st.form(f"fx_ai_q_{sel}", clear_on_submit=True):
            q = st.text_input("Is pair ke baare mein AI se kuch poochein",
                              placeholder="Masalan: $500 account par kitne lot lagaun aur stop kahan rakhun?")
            if st.form_submit_button("Poochein") and q.strip():
                chat.append({"role": "user", "text": q.strip()[:1000]})
                send = chat if len(chat) <= 11 else chat[:2] + chat[-9:]
                with st.chat_message("assistant"):
                    try:
                        text = st.write_stream(ai.ask_stream(FX_PROMPT, send, key))
                    except ai.AIError as e:
                        text = None
                        st.error(str(e))
                if text:
                    chat.append({"role": "model", "text": text})
                    st.rerun()
                else:
                    chat.pop()


ai_section()
