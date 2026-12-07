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
             atr_stop: float = 2.0, atr_target: float = 3.0, cost_pct: float = 0.05):
    """Long-only test of the same rules on past data.
    Buy at next day's open when score >= entry_score.
    Sell at stop-loss / target (intraday) or next open when score <= exit_score.
    cost_pct = round-trip cost+slippage in %. Returns (trades_df, stats, equity)."""
    d = add_indicators(df)
    d["Score"] = score_frame(d)
    d = d.dropna(subset=["Score"])
    trades, pos = [], None
    equity = pd.Series(1.0, index=d.index)
    cap = 1.0
    idx = d.index
    for i in range(len(d) - 1):
        row, nxt = d.iloc[i], d.iloc[i + 1]
        if pos is None:
            if row["Score"] >= entry_score:
                ep = nxt["Open"]
                pos = {"entry_date": idx[i + 1], "entry": ep,
                       "stop": ep - atr_stop * row["ATR"], "target": ep + atr_target * row["ATR"]}
        else:
            exit_px, reason = None, None
            if row["Low"] <= pos["stop"]:
                exit_px, reason, ex_date = min(pos["stop"], row["Open"]), "Stop-loss", idx[i]
            elif row["High"] >= pos["target"]:
                exit_px, reason, ex_date = max(pos["target"], row["Open"]), "Target", idx[i]
            elif row["Score"] <= exit_score:
                exit_px, reason, ex_date = nxt["Open"], "Exit signal", idx[i + 1]
            if exit_px is not None and pos["entry_date"] <= ex_date:
                ret = exit_px / pos["entry"] - 1 - cost_pct / 100
                cap *= 1 + ret
                trades.append({**pos, "exit_date": ex_date, "exit": exit_px, "return_pct": ret * 100, "reason": reason})
                pos = None
        equity.iloc[i] = cap if pos is None else cap * row["Close"] / pos["entry"]
    equity.iloc[-1] = cap if pos is None else cap * d["Close"].iloc[-1] / pos["entry"]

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
    }
    return t, stats, equity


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
