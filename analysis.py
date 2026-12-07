"""Technical indicators, entry/exit signals and a simple backtest.
Pure pandas/numpy - no network access needed, so it can be tested offline."""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- indicators
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """df needs columns Open, High, Low, Close, Volume (daily bars)."""
    d = df.copy()
    c = d["Close"]
    d["SMA20"] = c.rolling(20).mean()
    d["SMA50"] = c.rolling(50).mean()
    d["SMA200"] = c.rolling(200).mean()

    # RSI (Wilder)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = (100 - 100 / (1 + rs)).fillna(100)

    # MACD 12/26/9
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_hist"] = d["MACD"] - d["MACD_signal"]

    # Bollinger 20,2
    std = c.rolling(20).std()
    d["BB_up"] = d["SMA20"] + 2 * std
    d["BB_low"] = d["SMA20"] - 2 * std

    # ATR 14
    prev = c.shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - prev).abs(), (d["Low"] - prev).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    d["Vol20"] = d["Volume"].rolling(20).mean()
    return d


# ---------------------------------------------------------------- scoring
def score_frame(d: pd.DataFrame) -> pd.Series:
    """Composite score from -100 (strong sell) to +100 (strong buy), per bar."""
    s = pd.Series(0.0, index=d.index)
    c = d["Close"]
    s += np.where(c > d["SMA200"], 20, -20)                 # long-term trend
    s += np.where(d["SMA20"] > d["SMA50"], 20, -20)         # medium trend
    s += np.where(d["MACD_hist"] > 0, 15, -15)              # momentum
    s += np.where(d["MACD_hist"] > d["MACD_hist"].shift(), 5, -5)  # momentum improving
    rsi = d["RSI"]
    s += np.select([rsi < 30, rsi < 45, rsi > 75, rsi > 65], [15, 5, -20, -5], 0)  # pullback good, overheated bad
    s += np.where(c > d["SMA50"], 10, -10)
    # volume confirmation on the day's direction
    up_day = c > c.shift()
    heavy = d["Volume"] > 1.3 * d["Vol20"]
    s += np.where(heavy & up_day, 10, np.where(heavy & ~up_day, -10, 0))
    s[d["SMA200"].isna()] = np.nan
    return s.clip(-100, 100)


def score_breakdown(df: pd.DataFrame) -> list:
    """Each part of the latest score with its value, points and a plain explanation.
    Mirrors score_frame() exactly, so the points add up to the technical score."""
    d = add_indicators(df)
    r, p = d.iloc[-1], d.iloc[-2]
    c = r["Close"]
    out = []

    def add(name, value, pts, why):
        out.append({"Cheez": name, "Value": value, "Points": pts, "Matlab": why})

    up = c > r["SMA200"]
    add("200-din average", f"${r['SMA200']:,.2f}", 20 if up else -20,
        "Price lambi muddat ki average se upar hai: bara trend upar ka hai" if up
        else "Price lambi muddat ki average se neeche hai: bara trend neeche ka hai")
    x = r["SMA20"] > r["SMA50"]
    add("20-din vs 50-din average", f"${r['SMA20']:,.2f} vs ${r['SMA50']:,.2f}", 20 if x else -20,
        "Chhoti average bari se upar: darmiyani muddat ka trend mazboot" if x
        else "Chhoti average bari se neeche: darmiyani muddat ka trend kamzor")
    m = r["MACD_hist"] > 0
    add("MACD momentum", f"{r['MACD_hist']:+.2f}", 15 if m else -15,
        "Khareedne walon ka zor zyada hai" if m else "Bechne walon ka zor zyada hai")
    imp = r["MACD_hist"] > p["MACD_hist"]
    add("MACD ka rukh", "behtar ho raha" if imp else "kamzor ho raha", 5 if imp else -5,
        "Momentum kal se behtar hua" if imp else "Momentum kal se kamzor hua")
    rsi = r["RSI"]
    if rsi < 30:
        pts, why = 15, "RSI 30 se neeche: stock zyada bik chuka (oversold), wapsi ka imkaan"
    elif rsi < 45:
        pts, why = 5, "RSI kam hai: price thori sasti hui hai (pullback), entry ka acha moqa ho sakta hai"
    elif rsi > 75:
        pts, why = -20, "RSI 75 se upar: stock bohat garam (overbought), girne ka khatra"
    elif rsi > 65:
        pts, why = -5, "RSI 65 se upar: stock garam ho raha hai, deir se entry khatarnak"
    else:
        pts, why = 0, "RSI darmiyan mein: na zyada garam, na sasta"
    add("RSI (14 din)", f"{rsi:.0f}", pts, why)
    a50 = c > r["SMA50"]
    add("50-din average", f"${r['SMA50']:,.2f}", 10 if a50 else -10,
        "Price 50-din average se upar" if a50 else "Price 50-din average se neeche")
    heavy = r["Volume"] > 1.3 * r["Vol20"]
    upd = c > p["Close"]
    vp = (10 if upd else -10) if heavy else 0
    add("Volume", f"{r['Volume']/1e6:,.1f}M (aam {r['Vol20']/1e6:,.1f}M)", vp,
        ("Bhaari volume ke saath price barhi: khareed mazboot" if upd else "Bhaari volume ke saath price giri: bikwali mazboot")
        if heavy else "Volume aam jaisa hai, koi khaas ishara nahi")
    return out


def label(score: float) -> str:
    if pd.isna(score):
        return "N/A"
    if score >= 60:
        return "STRONG BUY"
    if score >= 30:
        return "BUY"
    if score <= -60:
        return "STRONG SELL"
    if score <= -30:
        return "SELL / EXIT"
    return "HOLD / WAIT"


def latest_signal(df: pd.DataFrame, atr_stop: float = 2.0, atr_target: float = 3.0) -> dict:
    """Summary for the most recent bar: signal, entry, stop-loss and target."""
    d = add_indicators(df)
    d["Score"] = score_frame(d)
    last = d.iloc[-1]
    prev_close = d["Close"].iloc[-2] if len(d) > 1 else np.nan
    price = float(last["Close"])
    atr = float(last["ATR"])
    reasons = []
    if not pd.isna(last["SMA200"]):
        reasons.append("Price above 200-day average (uptrend)" if price > last["SMA200"] else "Price below 200-day average (downtrend)")
    reasons.append("20-day avg above 50-day (bullish cross)" if last["SMA20"] > last["SMA50"] else "20-day avg below 50-day (bearish)")
    reasons.append(f"RSI {last['RSI']:.0f}" + (" - oversold" if last["RSI"] < 30 else " - overbought" if last["RSI"] > 70 else ""))
    reasons.append("MACD momentum positive" if last["MACD_hist"] > 0 else "MACD momentum negative")
    return {
        "price": price,
        "change_pct": (price / prev_close - 1) * 100 if prev_close else np.nan,
        "score": float(last["Score"]) if not pd.isna(last["Score"]) else np.nan,
        "signal": label(last["Score"]),
        "rsi": float(last["RSI"]),
        "entry": price,
        "stop_loss": price - atr_stop * atr,
        "target": price + atr_target * atr,
        "atr": atr,
        "reasons": reasons,
        "high_52w": float(d["High"].tail(252).max()),
        "low_52w": float(d["Low"].tail(252).min()),
    }


# ---------------------------------------------------------------- backtest
def backtest(df: pd.DataFrame, entry_score: float = 30, exit_score: float = -10,
             atr_stop: float = 2.0, atr_target: float = 3.0, cost_pct: float = 0.05,
             max_hold: int = 0):
    """Long-only test of the same rules on past data.
    Buy at next day's open when score >= entry_score.
    Sell at stop-loss / target (intraday), next open when score <= exit_score,
    or at the close after `max_hold` trading days (0 = no time limit).
    cost_pct = round-trip cost+slippage in %. Returns (trades_df, stats, equity)."""
    d = add_indicators(df)
    d["Score"] = score_frame(d)
    d = d.dropna(subset=["Score"])
    # plain numpy arrays: ~50x faster than row-by-row pandas access
    o, h, lo, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    sc, atr = d["Score"].to_numpy(float), d["ATR"].to_numpy(float)
    idx = d.index
    n = len(d)
    eq = np.ones(n)
    trades, pos = [], None
    cap = 1.0
    for i in range(n - 1):
        if pos is None:
            if sc[i] >= entry_score:
                ep = o[i + 1]
                pos = {"entry_date": idx[i + 1], "entry": ep, "_i": i + 1,
                       "stop": ep - atr_stop * atr[i], "target": ep + atr_target * atr[i]}
        else:
            exit_px, reason, ex_i = None, None, i
            if lo[i] <= pos["stop"]:
                exit_px, reason = min(pos["stop"], o[i]), "Stop-loss"
            elif h[i] >= pos["target"]:
                exit_px, reason = max(pos["target"], o[i]), "Target"
            elif sc[i] <= exit_score:
                exit_px, reason, ex_i = o[i + 1], "Exit signal", i + 1
            elif max_hold and i - pos["_i"] + 1 >= max_hold:
                exit_px, reason = c[i], "Time limit"
            if exit_px is not None and pos["_i"] <= ex_i:
                ret = exit_px / pos["entry"] - 1 - cost_pct / 100
                cap *= 1 + ret
                p = {k: v for k, v in pos.items() if k != "_i"}
                trades.append({**p, "exit_date": idx[ex_i], "exit": float(exit_px), "days": ex_i - pos["_i"] + 1,
                               "return_pct": ret * 100, "reason": reason})
                pos = None
        eq[i] = cap if pos is None else cap * c[i] / pos["entry"]
    eq[-1] = cap if pos is None else cap * c[-1] / pos["entry"]
    equity = pd.Series(eq, index=idx)

    t = pd.DataFrame(trades)
    bh = d["Close"].iloc[-1] / d["Close"].iloc[0] - 1
    dd = (equity / equity.cummax() - 1).min()
    stats = {
        "trades": len(t),
        "win_rate": float((t["return_pct"] > 0).mean() * 100) if len(t) else 0.0,
        "avg_trade": float(t["return_pct"].mean()) if len(t) else 0.0,
        "strategy_return": float((equity.iloc[-1] - 1) * 100),
        "buy_hold_return": float(bh * 100),
        "max_drawdown": float(dd * 100),
        "open_position": pos is not None,
        **hold_stats(t),
    }
    return t, stats, equity


def hold_stats(t: pd.DataFrame) -> dict:
    """How long past trades lasted (in trading days)."""
    if not len(t):
        return {"hold_typical": np.nan, "hold_max": np.nan, "hold_win": np.nan}
    wins = t[t["return_pct"] > 0]["days"]
    return {
        "hold_typical": float(t["days"].median()),                       # aam trade kitne din chala
        "hold_max": float(t["days"].quantile(0.75)),                     # is se zyada ho to time-stop
        "hold_win": float(wins.median()) if len(wins) else np.nan,       # jeetne wale trade ko kitne din lage
    }


def hold_text(st: dict) -> str:
    if pd.isna(st.get("hold_typical")):
        return "Data kam hai"
    w = st["hold_win"]
    w_txt = f"{w:.0f}" if not pd.isna(w) else "?"
    return f"~{w_txt} din (zyada se zyada {st['hold_max']:.0f})"


# ---------------------------------------------------------------- news sentiment
POS = ["beat", "beats", "surge", "soar", "record", "upgrade", "raises", "growth", "strong", "rally",
       "jump", "gain", "bullish", "outperform", "profit", "buyback", "approval", "wins", "partnership"]
NEG = ["miss", "misses", "plunge", "fall", "falls", "drop", "downgrade", "cut", "lawsuit", "probe",
       "weak", "bearish", "slump", "loss", "recall", "warning", "layoff", "decline", "fine", "investigation"]


def headline_sentiment(title: str) -> str:
    t = (title or "").lower()
    p = sum(w in t for w in POS)
    n = sum(w in t for w in NEG)
    return "Positive" if p > n else "Negative" if n > p else "Neutral"


def news_score(items: list, hours: int = 72) -> dict:
    """News points for the signal: +5 per positive, -5 per negative headline
    from the last `hours`, capped at ±15. Newer news (last 24h) counts double."""
    now = pd.Timestamp.now(tz="UTC")
    pos = neg = 0
    pts = 0.0
    for it in items:
        ts = pd.to_datetime(it.get("time"), errors="coerce", utc=True)
        if pd.isna(ts):
            continue
        age = (now - ts).total_seconds() / 3600
        if age > hours or age < -24:
            continue
        s = headline_sentiment(it.get("title"))
        w = 2 if age <= 24 else 1
        if s == "Positive":
            pos += 1
            pts += 5 * w
        elif s == "Negative":
            neg += 1
            pts -= 5 * w
    pts = float(np.clip(pts, -15, 15))
    icon = "🟢" if pts > 0 else "🔴" if pts < 0 else "⚪"
    return {"points": pts, "pos": pos, "neg": neg, "label": f"{icon} {pos}+ / {neg}−"}
