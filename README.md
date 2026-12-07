# US Top 100 Stocks · Live Signals

Top 100 American companies ke liye live web tool:

1. **Live data**: prices khud update hoti hain (har 30 sec se 10 min tak, aap select karein)
2. **News**: har company ki latest khabrein, positive/negative tag ke saath
3. **Technical analysis**: 20/50/200-day averages, RSI, MACD, Bollinger, ATR, volume
4. **History backtest**: wohi rules pichle ~1.5 saal par chala kar dikhata hai ke kitna profit/loss hota, win rate, aur buy & hold se muqabla
5. **Entry / Exit signal**: STRONG BUY / BUY / HOLD / SELL, saath mein entry price, stop-loss aur target
6. **News signal mein shamil**: pichle 3 din ki khabrein score ko ±15 tak badalti hain, aur buri khabar par ⚠️ alert aata hai
7. **Row par click**: kisi stock par click karein to neeche us ki poori tafseel: har point ki wajah, poora chart, backtest, news, insider trading, company
8. **Har second live graph**: chuni hui company ki price aur aaj ka chart har second update
9. **Kitni dair hold karein**: pichle trades se andaza ke target tak kitne din lagte hain, aur kab time-stop lagayein
10. **Mera portfolio**: har user apne shares add kare. Data **sirf us ke browser** (localStorage) mein rehta hai, server par nahi

## Files
| File | Kaam |
|---|---|
| `app.py` | Web app (screen aur charts) |
| `analysis.py` | Indicators, signals, backtest |
| `data.py` | Yahoo Finance se data |
| `tickers.py` | 100 companies ki list (jo chahein badal dein) |

---

## Online server par chalana (FREE, Streamlit Community Cloud)

1. **GitHub account** banayein: https://github.com
2. Naya repository banayein (masalan `stock-tool`), "Public" rakhein.
3. "Add file → Upload files" se yeh 5 files upload karein: `app.py`, `analysis.py`, `data.py`, `tickers.py`, `requirements.txt` → **Commit**.
4. https://share.streamlit.io par jayein → GitHub se sign in karein.
5. **Create app** → apna repository chunein, Branch `main`, Main file `app.py` → **Deploy**.
6. 2-3 minute mein aap ko link mil jayega (jaise `https://stock-tool.streamlit.app`). Yeh link mobile par bhi chalta hai.

> Agar app kehe "No data received", to Yahoo Finance ne server ko thori der ke liye rok diya hai. 1-2 minute baad refresh karein, ya refresh time 5 min kar dein.

### Doosre servers (agar Streamlit Cloud na chale)
- **Render.com**: New → Web Service → repo chunein
  - Build command: `pip install -r requirements.txt`
  - Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- **Apna VPS** (DigitalOcean, Hostinger, waghera):
  ```
  pip install -r requirements.txt
  streamlit run app.py --server.port 80 --server.address 0.0.0.0
  ```

## Apne computer par chalana
```
pip install -r requirements.txt
streamlit run app.py
```
Browser mein `http://localhost:8501` khul jayega.

---

## Signal kaise banta hai (Score −100 se +100)
| Cheez | Points |
|---|---|
| Price 200-day average se upar / neeche | +20 / −20 |
| 20-day average 50-day se upar / neeche | +20 / −20 |
| MACD positive / negative | +15 / −15 |
| MACD behtar ho raha / kharab | +5 / −5 |
| RSI < 30 (sasta) / > 75 (garam) | +15 / −20 |
| Price 50-day average se upar / neeche | +10 / −10 |
| Bhaari volume ke saath upar / neeche | +10 / −10 |

- **Score ≥ 30** → BUY, **≥ 60** → STRONG BUY
- **Score ≤ −30** → SELL / EXIT
- **Stop-loss** = price − 2 × ATR, **Target** = price + 3 × ATR (sidebar se badal sakte hain)

## Zaroori baat
Yeh tool **profit ki guarantee nahi deta**. Koi bhi signal ghalat ho sakta hai aur backtest ka acha natija aane wale waqt ki zamanat nahi. Har stock ka backtest tab dekhein: agar strategy "Buy & hold" se kam hai, to us stock par yeh signals faida nahi de rahe. Hamesha stop-loss lagayein aur utna hi paisa lagayein jitna khone ki gunjaish ho. Yeh financial advice nahi hai.

Data: Yahoo Finance (free). Prices thori der se ho sakti hain; asli trade se pehle broker par price check karein.
