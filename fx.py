"""Forex helpers: pairs, pips, lot value, market sessions, scoring and a long+short backtest.
Pure pandas/numpy (no network), so it can be tested offline."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from analysis import add_indicators, score_frame

# ---------------------------------------------------------------- instruments
# ticker -> (name, group)
PAIRS = {
    "EURUSD=X": ("EUR/USD", "Major"),
    "GBPUSD=X": ("GBP/USD", "Major"),
    "USDJPY=X": ("USD/JPY", "Major"),
    "USDCHF=X": ("USD/CHF", "Major"),
    "AUDUSD=X": ("AUD/USD", "Major"),
    "USDCAD=X": ("USD/CAD", "Major"),
    "NZDUSD=X": ("NZD/USD", "Major"),
    "EURGBP=X": ("EUR/GBP", "Cross"),
    "EURJPY=X": ("EUR/JPY", "Cross"),
    "GBPJPY=X": ("GBP/JPY", "Cross"),
    "AUDJPY=X": ("AUD/JPY", "Cross"),
    "EURCHF=X": ("EUR/CHF", "Cross"),
    "EURAUD=X": ("EUR/AUD", "Cross"),
    "EURCAD=X": ("EUR/CAD", "Cross"),
    "GBPCHF=X": ("GBP/CHF", "Cross"),
    "GBPAUD=X": ("GBP/AUD", "Cross"),
    "AUDNZD=X": ("AUD/NZD", "Cross"),
    "CADJPY=X": ("CAD/JPY", "Cross"),
    "CHFJPY=X": ("CHF/JPY", "Cross"),
    "NZDJPY=X": ("NZD/JPY", "Cross"),
    "USDPKR=X": ("USD/PKR", "Exotic"),
    "GC=F": ("Gold (XAU/USD)", "Commodity"),
    "SI=F": ("Silver (XAG/USD)", "Commodity"),
    "DX-Y.NYB": ("Dollar Index (DXY)", "Index"),
}
DEFAULT_PAIRS = list(PAIRS)
NAME_TO_TICKER = {v[0]: k for k, v in PAIRS.items()}


def name(t: str) -> str:
    return PAIRS.get(t, (t.replace("=X", ""), ""))[0]


def group(t: str) -> str:
    return PAIRS.get(t, ("", "Other"))[1]


def base_quote(t: str):
    """('EUR','USD') for EURUSD=X; gold/silver are priced in USD per ounce."""
    if t == "GC=F":
        return "XAU", "USD"
    if t == "SI=F":
        return "XAG", "USD"
    if t == "DX-Y.NYB":
        return "DXY", "USD"
    s = t.replace("=X", "")
    return (s[:3], s[3:6]) if len(s) >= 6 else (s, "USD")


def pip_size(t: str) -> float:
    if t == "GC=F":
        return 0.1
    if t == "SI=F":
        return 0.01
    if t == "DX-Y.NYB":
        return 0.01
    _, q = base_quote(t)
    return 0.01 if q in ("JPY", "PKR") else 0.0001


def contract_size(t: str) -> float:
    """Units in 1 standard lot."""
    if t == "GC=F":
        return 100        # 100 troy ounces
    if t == "SI=F":
        return 5000       # 5000 ounces
    if t == "DX-Y.NYB":
        return 1000       # $1000 per index point (futures)
    return 100_000


def decimals(t: str) -> int:
    p = pip_size(t)
    return {0.0001: 5, 0.01: 3, 0.1: 2}.get(p, 4)


def fmt(t: str, x) -> str:
    if x is None or pd.isna(x):
        return "-"
    return f"{x:,.{decimals(t)}f}"


def usd_per(ccy: str, prices: dict) -> float:
    """How many USD one unit of `ccy` is worth, from live prices of the USD pairs."""
    if ccy == "USD":
        return 1.0
    direct = f"{ccy}USD=X"      # EURUSD, GBPUSD, AUDUSD, NZDUSD
    inverse = f"USD{ccy}=X"     # USDJPY, USDCHF, USDCAD, USDPKR
    if prices.get(direct):
        return float(prices[direct])
    if prices.get(inverse):
        return 1.0 / float(prices[inverse])
    return np.nan


def pip_value_usd(t: str, prices: dict) -> float:
    """USD value of a 1-pip move for 1 standard lot."""
    _, q = base_quote(t)
    return pip_size(t) * contract_size(t) * usd_per(q, prices)


def lot_size(balance: float, risk_pct: float, stop_pips: float, pip_val: float) -> float:
    """Lots so that hitting the stop loses `risk_pct` % of the balance."""
    if not stop_pips or not pip_val or pd.isna(pip_val) or stop_pips <= 0:
        return 0.0
    return balance * risk_pct / 100 / (stop_pips * pip_val)


# ---------------------------------------------------------------- market sessions
SESSIONS = [  # name, city timezone, local open hour, local close hour
    ("Sydney", "Australia/Sydney", 7, 16),
    ("Tokyo", "Asia/Tokyo", 9, 18),
    ("London", "Europe/London", 8, 17),
    ("New York", "America/New_York", 8, 17),
]
NY = ZoneInfo("America/New_York")


def market_open(now: datetime | None = None) -> bool:
    """Forex runs 24/5: closed from Friday 17:00 to Sunday 17:00 New York time."""
    n = (now or datetime.now(timezone.utc)).astimezone(NY)
    wd, h = n.weekday(), n.hour
    if wd == 5:
        return False
    if wd == 4 and h >= 17:
        return False
    if wd == 6 and h < 17:
        return False
    return True


def sessions(now: datetime | None = None, show_tz: str = "America/New_York") -> list:
    """Each session: open now?, and its open/close time today in `show_tz`."""
    now = now or datetime.now(timezone.utc)
    tz_show = ZoneInfo(show_tz)
    fx_open = market_open(now)
    out = []
    for nm, tzname, o, c in SESSIONS:
        tz = ZoneInfo(tzname)
        loc = now.astimezone(tz)
        is_open = fx_open and loc.weekday() < 5 and o <= loc.hour < c
        start = loc.replace(hour=o, minute=0, second=0, microsecond=0)
        end = loc.replace(hour=c, minute=0, second=0, microsecond=0)
        if loc >= end or loc.weekday() >= 5:         # next opening
            start += timedelta(days=1)
            end += timedelta(days=1)
            while start.weekday() >= 5:
                start += timedelta(days=1)
                end += timedelta(days=1)
        if is_open:
            left = end - loc
            note = f"band hoga {int(left.total_seconds() // 3600)}g {int(left.total_seconds() % 3600 // 60)}m mein"
        else:
            wait = start - loc
            note = f"khulega {int(wait.total_seconds() // 3600)}g {int(wait.total_seconds() % 3600 // 60)}m mein"
        out.append({
            "Session": nm, "open": is_open,
            "Time": f"{start.astimezone(tz_show):%I:%M %p} - {end.astimezone(tz_show):%I:%M %p}",
            "Note": note,
        })
    return out


def overlap_note(ss: list) -> str:
    open_names = [s["Session"] for s in ss if s["open"]]
    if "London" in open_names and "New York" in open_names:
        return "🔥 London + New York dono khule: din ka sab se tez waqt, spread kam aur move bara."
    if "Tokyo" in open_names and "London" in open_names:
        return "Tokyo + London overlap: JPY, EUR aur GBP pairs mein harkat."
    if not open_names:
        return "Abhi koi bara session nahi: market dheemi, spread zyada ho sakta hai."
    return "Khule sessions: " + ", ".join(open_names)


# ---------------------------------------------------------------- bars
def resample_4h(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df:
        agg["Volume"] = "sum"
    return df.resample("4h").agg(agg).dropna(subset=["Close"])


INTERVALS = {  # label -> (yahoo interval, screener period, backtest period, resample to 4h?, hours per bar)
    "1 ghanta (1H)": ("1h", "60d", "720d", False, 1),
    "4 ghante (4H)": ("1h", "180d", "720d", True, 4),
    "Daily (1D)": ("1d", "2y", "10y", False, 24),
}


def bars_text(bars, hours_per_bar: int) -> str:
    if bars is None or pd.isna(bars):
        return "?"
    h = bars * hours_per_bar
    if hours_per_bar >= 24:
        return f"{bars:.0f} din"
    if h < 48:
        return f"{h:.0f} ghante"
    return f"{h / 24:.1f} din"


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "Volume" not in d:
        d["Volume"] = 0.0
    d["Volume"] = 0.0          # forex has no central volume; volume rule is switched off
    return d


# ---------------------------------------------------------------- scoring
def label(score: float) -> str:
    if score is None or pd.isna(score):
        return "N/A"
    if score >= 60:
        return "STRONG BUY"
    if score >= 30:
        return "BUY"
    if score <= -60:
        return "STRONG SELL"
    if score <= -30:
        return "SELL"
    return "WAIT"


def scored(df: pd.DataFrame) -> pd.DataFrame:
    d = add_indicators(_prep(df))
    d["Score"] = score_frame(d)
    return d


def breakdown(df: pd.DataFrame, t: str, bar_word: str = "bar") -> list:
    """Each part of the latest score (mirrors analysis.score_frame without the volume rule)."""
    d = add_indicators(_prep(df))
    r, p = d.iloc[-1], d.iloc[-2]
    c = r["Close"]
    out = []

    def add(nm, value, pts, why):
        out.append({"Cheez": nm, "Value": value, "Points": pts, "Matlab": why})

    up = c > r["SMA200"]
    add(f"200-{bar_word} average", fmt(t, r["SMA200"]), 20 if up else -20,
        "Price lambi average se upar: bara trend upar (BUY ki taraf)" if up
        else "Price lambi average se neeche: bara trend neeche (SELL ki taraf)")
    x = r["SMA20"] > r["SMA50"]
    add("20 vs 50 average", f"{fmt(t, r['SMA20'])} vs {fmt(t, r['SMA50'])}", 20 if x else -20,
        "Chhoti average bari se upar: darmiyani trend upar" if x
        else "Chhoti average bari se neeche: darmiyani trend neeche")
    m = r["MACD_hist"] > 0
    add("MACD momentum", f"{r['MACD_hist'] / pip_size(t):+.1f} pips", 15 if m else -15,
        "Khareedne walon ka zor zyada" if m else "Bechne walon ka zor zyada")
    imp = r["MACD_hist"] > p["MACD_hist"]
    add("MACD ka rukh", "behtar" if imp else "kamzor", 5 if imp else -5,
        "Momentum pichle bar se upar gaya" if imp else "Momentum pichle bar se neeche gaya")
    rsi = r["RSI"]
    if rsi < 30:
        pts, why = 15, "RSI 30 se neeche: zyada bik chuka (oversold), upar wapsi ka imkaan"
    elif rsi < 45:
        pts, why = 5, "RSI kam: price thori neeche aayi hai (pullback)"
    elif rsi > 75:
        pts, why = -20, "RSI 75 se upar: bohat garam (overbought), neeche aane ka khatra"
    elif rsi > 65:
        pts, why = -5, "RSI 65 se upar: garam ho raha hai"
    else:
        pts, why = 0, "RSI darmiyan mein: koi khaas ishara nahi"
    add("RSI (14)", f"{rsi:.0f}", pts, why)
    a50 = c > r["SMA50"]
    add(f"50-{bar_word} average", fmt(t, r["SMA50"]), 10 if a50 else -10,
        "Price 50 average se upar" if a50 else "Price 50 average se neeche")
    return out


def signal(df: pd.DataFrame, t: str, atr_stop: float = 1.5, atr_target: float = 2.5) -> dict:
    """Latest signal with direction, entry, stop and target (also in pips)."""
    d = scored(df)
    last = d.iloc[-1]
    price = float(last["Close"])
    prev = float(d["Close"].iloc[-2]) if len(d) > 1 else np.nan
    atr = float(last["ATR"])
    sc = float(last["Score"]) if not pd.isna(last["Score"]) else np.nan
    side = "BUY" if (not pd.isna(sc) and sc >= 0) else "SELL"
    sgn = 1 if side == "BUY" else -1
    pip = pip_size(t)
    return {
        "price": price,
        "change_pct": (price / prev - 1) * 100 if prev else np.nan,
        "change_pips": (price - prev) / pip if prev else np.nan,
        "score": sc,
        "signal": label(sc),
        "side": side,                      # which way the score leans
        "rsi": float(last["RSI"]),
        "atr": atr,
        "atr_pips": atr / pip,
        "entry": price,
        "stop_loss": price - sgn * atr_stop * atr,
        "target": price + sgn * atr_target * atr,
        "stop_pips": atr_stop * atr / pip,
        "target_pips": atr_target * atr / pip,
    }


# ---------------------------------------------------------------- backtest (long + short)
def backtest(df: pd.DataFrame, t: str, entry_score: float = 30, exit_score: float = 10,
             atr_stop: float = 1.5, atr_target: float = 2.5, spread_pips: float = 1.5,
             max_hold: int = 0, allow_short: bool = True):
    """BUY at next bar's open when score >= entry_score; SELL (short) when score <= -entry_score.
    Exit at stop / target (inside the bar), at next open when the score turns against the trade
    by `exit_score` (long: score <= -exit_score, short: score >= exit_score), or after `max_hold` bars.
    Each trade pays the spread once. Results in pips and % of price (no leverage)."""
    d = scored(df).dropna(subset=["Score"])
    pip = pip_size(t)
    o, h, lo, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    sc, atr = d["Score"].to_numpy(float), d["ATR"].to_numpy(float)
    idx = d.index
    n = len(d)
    eq = np.ones(n)
    trades, pos, cap = [], None, 1.0
    for i in range(n - 1):
        if pos is None:
            sgn = 1 if sc[i] >= entry_score else -1 if (allow_short and sc[i] <= -entry_score) else 0
            if sgn:
                ep = o[i + 1]
                pos = {"side": "BUY" if sgn > 0 else "SELL", "sgn": sgn, "entry_time": idx[i + 1], "entry": ep,
                       "_i": i + 1, "stop": ep - sgn * atr_stop * atr[i], "target": ep + sgn * atr_target * atr[i]}
        else:
            sgn = pos["sgn"]
            exit_px, reason, ex_i = None, None, i
            hit_stop = lo[i] <= pos["stop"] if sgn > 0 else h[i] >= pos["stop"]
            hit_tgt = h[i] >= pos["target"] if sgn > 0 else lo[i] <= pos["target"]
            if hit_stop:   # worst case first: if both touched in one bar, count the stop
                exit_px = min(pos["stop"], o[i]) if sgn > 0 else max(pos["stop"], o[i])
                reason = "Stop-loss"
            elif hit_tgt:
                exit_px = max(pos["target"], o[i]) if sgn > 0 else min(pos["target"], o[i])
                reason = "Target"
            elif sgn * sc[i] <= -exit_score:
                exit_px, reason, ex_i = o[i + 1], "Signal palat gaya", i + 1
            elif max_hold and i - pos["_i"] + 1 >= max_hold:
                exit_px, reason = c[i], "Time limit"
            if exit_px is not None and pos["_i"] <= ex_i:
                pips = sgn * (exit_px - pos["entry"]) / pip - spread_pips
                ret = pips * pip / pos["entry"]
                cap *= 1 + ret
                trades.append({"side": pos["side"], "entry_time": pos["entry_time"], "entry": float(pos["entry"]),
                               "stop": float(pos["stop"]), "target": float(pos["target"]),
                               "exit_time": idx[ex_i], "exit": float(exit_px), "bars": ex_i - pos["_i"] + 1,
                               "pips": float(pips), "return_pct": ret * 100, "reason": reason})
                pos = None
        if pos is None:
            eq[i] = cap
        else:
            eq[i] = cap * (1 + pos["sgn"] * (c[i] - pos["entry"]) / pos["entry"])
    eq[-1] = cap if pos is None else cap * (1 + pos["sgn"] * (c[-1] - pos["entry"]) / pos["entry"])
    equity = pd.Series(eq, index=idx)

    tr = pd.DataFrame(trades)
    stats = {"trades": len(tr), "win_rate": 0.0, "total_pips": 0.0, "avg_pips": 0.0,
             "buy_trades": 0, "buy_win": np.nan, "sell_trades": 0, "sell_win": np.nan,
             "profit_factor": np.nan,
             "strategy_return": float((equity.iloc[-1] - 1) * 100) if n else 0.0,
             "max_drawdown": float((equity / equity.cummax() - 1).min() * 100) if n else 0.0,
             "pair_move_pct": float((c[-1] / c[0] - 1) * 100) if n else 0.0,
             "open_position": pos["side"] if pos else None,
             "hold_typical": np.nan, "hold_max": np.nan, "hold_win": np.nan}
    if len(tr):
        win = tr["pips"] > 0
        gains, losses = tr.loc[win, "pips"].sum(), -tr.loc[~win, "pips"].sum()
        b, s = tr[tr["side"] == "BUY"], tr[tr["side"] == "SELL"]
        stats.update({
            "win_rate": float(win.mean() * 100),
            "total_pips": float(tr["pips"].sum()),
            "avg_pips": float(tr["pips"].mean()),
            "buy_trades": len(b), "buy_win": float((b["pips"] > 0).mean() * 100) if len(b) else np.nan,
            "sell_trades": len(s), "sell_win": float((s["pips"] > 0).mean() * 100) if len(s) else np.nan,
            "profit_factor": float(gains / losses) if losses > 0 else np.inf,
            "hold_typical": float(tr["bars"].median()),
            "hold_max": float(tr["bars"].quantile(0.75)),
            "hold_win": float(tr.loc[win, "bars"].median()) if win.any() else np.nan,
        })
    return tr, stats, equity


# ---------------------------------------------------------------- currency strength
MAJORS = ["USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"]


def currency_strength(changes: dict) -> pd.Series:
    """Average % move of each currency across all pairs it is in (base counts +, quote counts -).
    `changes`: ticker -> % change. Returns a Series sorted strongest first."""
    acc = {c: [] for c in MAJORS}
    for t, ch in changes.items():
        if ch is None or pd.isna(ch) or group(t) not in ("Major", "Cross"):
            continue
        b, q = base_quote(t)
        if b in acc:
            acc[b].append(ch)
        if q in acc:
            acc[q].append(-ch)
    s = pd.Series({k: float(np.mean(v)) for k, v in acc.items() if v})
    return s.sort_values(ascending=False)
