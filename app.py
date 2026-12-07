"""US Top-100 Stock Signal Tool
Run:  streamlit run app.py
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from analysis import add_indicators, backtest, headline_sentiment, latest_signal, score_frame
from data import company_info, daily_history, intraday, news
from tickers import TOP_100

st.set_page_config(page_title="US Top 100 Stock Signals", page_icon="📈", layout="wide")
NY = ZoneInfo("America/New_York")


# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
custom = st.sidebar.text_area("Tickers (comma separated)", ", ".join(TOP_100), height=140)
TICKERS = tuple(dict.fromkeys(t.strip().upper() for t in custom.split(",") if t.strip()))
refresh = st.sidebar.select_slider("Auto-refresh every", options=[30, 60, 120, 300, 600], value=60,
                                   format_func=lambda s: f"{s//60} min" if s >= 60 else f"{s} sec")
st.sidebar.markdown("**Signal / backtest rules**")
entry_score = st.sidebar.slider("Buy when score ≥", 10, 80, 30, 5)
exit_score = st.sidebar.slider("Exit when score ≤", -60, 20, -10, 5)
atr_stop = st.sidebar.slider("Stop-loss (× ATR)", 1.0, 4.0, 2.0, 0.5)
atr_target = st.sidebar.slider("Target (× ATR)", 1.0, 6.0, 3.0, 0.5)
st.sidebar.caption("ATR = average daily move. 2× ATR stop means price can wiggle ~2 normal days before you exit.")
st.sidebar.warning("Educational tool only, not financial advice. No signal guarantees profit. "
                   "Past backtest results do not predict future returns. Always use a stop-loss.")


def market_status() -> str:
    now = datetime.now(NY)
    open_ = now.weekday() < 5 and (now.hour, now.minute) >= (9, 30) and now.hour < 16
    return f"{'🟢 Market OPEN' if open_ else '🔴 Market CLOSED'} · New York {now:%a %d %b %H:%M}"


@st.cache_data(ttl=300, show_spinner="Analyzing all stocks...")
def build_screener(tickers, entry_score, exit_score, atr_stop, atr_target):
    hist = daily_history(tickers)
    rows = []
    for t, df in hist.items():
        try:
            s = latest_signal(df, atr_stop, atr_target)
            _, bt, _ = backtest(df, entry_score, exit_score, atr_stop, atr_target)
            rows.append({"Ticker": t, "Price": s["price"], "Change %": s["change_pct"],
                         "Signal": s["signal"], "Score": s["score"], "RSI": s["rsi"],
                         "Entry": s["entry"], "Stop-loss": s["stop_loss"], "Target": s["target"],
                         "From 52w high %": (s["price"] / s["high_52w"] - 1) * 100,
                         "Backtest win %": bt["win_rate"], "Backtest return %": bt["strategy_return"],
                         "Buy&Hold %": bt["buy_hold_return"], "Trades": bt["trades"]})
        except Exception:
            continue
    return pd.DataFrame(rows), sorted(set(tickers) - set(hist))


def color_signal(v):
    return {"STRONG BUY": "background-color:#0f7a3a;color:white", "BUY": "background-color:#bfe8cc",
            "SELL / EXIT": "background-color:#f6c9c9", "STRONG SELL": "background-color:#a61b1b;color:white"}.get(v, "")


# ---------------------------------------------------------------- screener page
def screener_page():
    @st.fragment(run_every=refresh)
    def live():
        st.caption(f"{market_status()} · auto-refresh {refresh}s · prices from Yahoo Finance (may be delayed)")
        df, missing = build_screener(TICKERS, entry_score, exit_score, atr_stop, atr_target)
        if df.empty:
            st.error("No data received. Yahoo Finance may be rate-limiting this server - wait a minute and refresh.")
            return
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Stocks tracked", len(df))
        c2.metric("BUY signals", int(df["Signal"].str.contains("BUY").sum()))
        c3.metric("SELL signals", int(df["Signal"].str.contains("SELL").sum()))
        c4.metric("Avg day change", f"{df['Change %'].mean():+.2f}%")

        f = st.radio("Show", ["All", "Buy signals", "Sell signals"], horizontal=True)
        view = df if f == "All" else df[df["Signal"].str.contains("BUY" if f == "Buy signals" else "SELL")]
        view = view.sort_values("Score", ascending=(f == "Sell signals"))
        st.dataframe(
            view.style.map(color_signal, subset=["Signal"])
            .map(lambda v: f"color:{'#0a8a3a' if v > 0 else '#c62828'}", subset=["Change %"])
            .format({"Price": "${:,.2f}", "Change %": "{:+.2f}%", "Score": "{:+.0f}", "RSI": "{:.0f}",
                     "Entry": "${:,.2f}", "Stop-loss": "${:,.2f}", "Target": "${:,.2f}",
                     "From 52w high %": "{:+.1f}%", "Backtest win %": "{:.0f}%",
                     "Backtest return %": "{:+.1f}%", "Buy&Hold %": "{:+.1f}%"}),
            width="stretch", hide_index=True, height=600)
        if missing:
            st.caption("No data for: " + ", ".join(missing))
        st.caption("Score −100…+100 combines trend (50/200-day averages), MACD momentum, RSI and volume. "
                   "Backtest = same rules applied to the last ~1.5 years (after 200-day warm-up), with 0.05% cost per trade.")
    live()


# ---------------------------------------------------------------- detail page
def detail_page():
    t = st.selectbox("Choose a company", TICKERS)

    @st.fragment(run_every=refresh)
    def live():
        hist = daily_history(TICKERS)
        if t not in hist:
            st.error(f"No data for {t}.")
            return
        df = hist[t]
        info = company_info(t)
        s = latest_signal(df, atr_stop, atr_target)
        st.subheader(f"{t} · {info.get('shortName') or ''}")
        st.caption(f"{market_status()} · {info.get('sector') or ''} / {info.get('industry') or ''}")

        c = st.columns(5)
        c[0].metric("Price", f"${s['price']:,.2f}", f"{s['change_pct']:+.2f}%")
        c[1].metric("Signal", s["signal"], f"score {s['score']:+.0f}", delta_color="off")
        c[2].metric("Entry", f"${s['entry']:,.2f}")
        c[3].metric("Stop-loss", f"${s['stop_loss']:,.2f}", f"{(s['stop_loss']/s['price']-1)*100:.1f}%")
        c[4].metric("Target", f"${s['target']:,.2f}", f"+{(s['target']/s['price']-1)*100:.1f}%")
        rr = (s["target"] - s["entry"]) / max(s["entry"] - s["stop_loss"], 1e-9)
        st.info("**Why:** " + " · ".join(s["reasons"]) + f"  \n**Risk/Reward:** 1 : {rr:.1f}")

        tab1, tab2, tab3, tab4 = st.tabs(["📊 Chart", "🧪 History backtest", "📰 News", "ℹ️ Company"])

        with tab1:
            span = st.radio("Range", ["Today (1-min)", "3M", "6M", "1Y", "2Y"], index=2, horizontal=True, key="span")
            if span.startswith("Today"):
                intr = intraday(t)
                if intr.empty:
                    st.warning("No intraday data (market closed or holiday).")
                else:
                    fig = go.Figure(go.Candlestick(x=intr.index, open=intr["Open"], high=intr["High"],
                                                   low=intr["Low"], close=intr["Close"]))
                    fig.update_layout(height=500, xaxis_rangeslider_visible=False, margin=dict(t=10, b=10))
                    st.plotly_chart(fig, width="stretch")
            else:
                n = {"3M": 63, "6M": 126, "1Y": 252, "2Y": 520}[span]
                d = add_indicators(df)
                d["Score"] = score_frame(d)
                d = d.tail(n)
                trades, _, _ = backtest(df, entry_score, exit_score, atr_stop, atr_target)
                fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
                fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"],
                                             close=d["Close"], name="Price"), 1, 1)
                for col, clr in [("SMA20", "#f9a825"), ("SMA50", "#1e88e5"), ("SMA200", "#8e24aa")]:
                    fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col, line=dict(width=1.3, color=clr)), 1, 1)
                if len(trades):
                    tr = trades[trades["entry_date"] >= d.index[0]]
                    fig.add_trace(go.Scatter(x=tr["entry_date"], y=tr["entry"], mode="markers", name="Entry",
                                             marker=dict(symbol="triangle-up", size=12, color="#0a8a3a")), 1, 1)
                    tr2 = trades[trades["exit_date"] >= d.index[0]]
                    fig.add_trace(go.Scatter(x=tr2["exit_date"], y=tr2["exit"], mode="markers", name="Exit",
                                             marker=dict(symbol="triangle-down", size=12, color="#c62828")), 1, 1)
                fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI", line=dict(color="#555")), 2, 1)
                fig.add_hline(y=70, line_dash="dot", row=2, col=1)
                fig.add_hline(y=30, line_dash="dot", row=2, col=1)
                fig.add_trace(go.Bar(x=d.index, y=d["MACD_hist"], name="MACD hist",
                                     marker_color=["#0a8a3a" if v > 0 else "#c62828" for v in d["MACD_hist"]]), 3, 1)
                fig.update_layout(height=700, xaxis_rangeslider_visible=False, margin=dict(t=10, b=10),
                                  legend=dict(orientation="h", y=1.02))
                st.plotly_chart(fig, width="stretch")

        with tab2:
            trades, bt, eq = backtest(df, entry_score, exit_score, atr_stop, atr_target)
            k = st.columns(5)
            k[0].metric("Strategy return", f"{bt['strategy_return']:+.1f}%")
            k[1].metric("Buy & hold", f"{bt['buy_hold_return']:+.1f}%")
            k[2].metric("Win rate", f"{bt['win_rate']:.0f}%")
            k[3].metric("Trades", bt["trades"])
            k[4].metric("Max drawdown", f"{bt['max_drawdown']:.1f}%")
            bh = df["Close"].loc[eq.index] / df["Close"].loc[eq.index].iloc[0]
            fig = go.Figure([go.Scatter(x=eq.index, y=(eq - 1) * 100, name="Strategy"),
                             go.Scatter(x=bh.index, y=(bh - 1) * 100, name="Buy & hold")])
            fig.update_layout(height=350, yaxis_title="Return %", margin=dict(t=10, b=10))
            st.plotly_chart(fig, width="stretch")
            if len(trades):
                st.dataframe(trades.assign(entry_date=trades["entry_date"].dt.date, exit_date=trades["exit_date"].dt.date)
                             .style.format({"entry": "${:,.2f}", "exit": "${:,.2f}", "stop": "${:,.2f}",
                                            "target": "${:,.2f}", "return_pct": "{:+.2f}%"}),
                             width="stretch", hide_index=True)
            st.caption("If strategy return is below buy & hold for this stock, the signals are not adding value here - adjust rules in the sidebar.")

        with tab3:
            items = news(t)
            if not items:
                st.write("No recent news found.")
            for it in items:
                sent = headline_sentiment(it["title"])
                icon = {"Positive": "🟢", "Negative": "🔴"}.get(sent, "⚪")
                title = f"[{it['title']}]({it['link']})" if it["link"] and it["link"].startswith("http") else it["title"]
                st.markdown(f"{icon} **{title}**  \n<small>{it['publisher']} · {it['time']} · {sent}</small>",
                            unsafe_allow_html=False)
            st.caption("Sentiment is a simple keyword guess - read the article before acting.")

        with tab4:
            m = st.columns(4)
            mc = info.get("marketCap")
            m[0].metric("Market cap", f"${mc/1e9:,.0f}B" if mc else "—")
            m[1].metric("P/E (trailing)", f"{info['trailingPE']:.1f}" if info.get("trailingPE") else "—")
            m[2].metric("Analyst target", f"${info['targetMeanPrice']:,.2f}" if info.get("targetMeanPrice") else "—")
            m[3].metric("Analyst view", (info.get("recommendationKey") or "—").upper())
            st.write(info.get("longBusinessSummary") or "")
    live()


st.title("📈 US Top 100 Stocks · Live Signals")
page = st.segmented_control("View", ["Screener (all stocks)", "Single stock detail"], default="Screener (all stocks)")
if page == "Single stock detail":
    detail_page()
else:
    screener_page()
