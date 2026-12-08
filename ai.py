"""AI analysis with Google Gemini (free tier works).
The API key is read from Streamlit Secrets:  GEMINI_API_KEY = "..."
Optional:                                     GEMINI_MODEL = "model-id"  (else picked automatically)
"""
import os
import re

import requests
import streamlit as st

API = "https://generativelanguage.googleapis.com/v1beta"


class AIError(Exception):
    pass


def gemini_key() -> str:
    try:
        k = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        k = ""
    return str(k or os.environ.get("GEMINI_API_KEY", "")).strip()


def _headers(key):
    # key goes in a header, never in the URL
    return {"x-goog-api-key": key, "Content-Type": "application/json"}


def _version(name: str) -> tuple:
    nums = re.findall(r"\d+(?:\.\d+)?", name)
    return tuple(float(n) for n in nums[:1]) or (0.0,)


@st.cache_data(ttl=86400, show_spinner=False)
def pick_model(key: str) -> str:
    """Use GEMINI_MODEL from secrets if set, else the newest general 'flash' model this key can use."""
    try:
        m = st.secrets.get("GEMINI_MODEL", "")
    except Exception:
        m = ""
    if m:
        return str(m)
    r = requests.get(f"{API}/models", headers=_headers(key), params={"pageSize": 200}, timeout=20)
    if r.status_code in (400, 401, 403):
        raise AIError("Gemini API key ghalat hai ya chalu nahi. Secrets mein GEMINI_API_KEY check karein.")
    r.raise_for_status()
    names = []
    for mdl in r.json().get("models", []):
        name = mdl.get("name", "").split("/")[-1]
        if "generateContent" not in mdl.get("supportedGenerationMethods", []):
            continue
        low = name.lower()
        if "flash" in low and not any(x in low for x in ("lite", "image", "tts", "live", "audio", "exp", "thinking")):
            names.append(name)
    if not names:
        raise AIError("Is key ke saath koi Gemini 'flash' model nahi mila. Secrets mein GEMINI_MODEL likh dein.")
    names.sort(key=lambda n: (_version(n), "preview" not in n), reverse=True)
    return names[0]


def ask(system: str, history: list, key: str, max_tokens: int = 1500) -> str:
    """history = [{'role': 'user'|'model', 'text': ...}, ...]; returns the model's reply text."""
    model = pick_model(key)
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": h["role"], "parts": [{"text": h["text"]}]} for h in history],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": max_tokens},
    }
    try:
        r = requests.post(f"{API}/models/{model}:generateContent", headers=_headers(key), json=body, timeout=90)
    except requests.RequestException as e:
        raise AIError(f"Gemini tak pohanch nahi saka ({type(e).__name__}). Thori der baad koshish karein.")
    if r.status_code == 429:
        raise AIError("Gemini ki free had poori ho gayi (har minute/din mein kuch hi sawal). 1-2 minute baad dobara koshish karein.")
    if r.status_code in (400, 401, 403):
        msg = (r.json().get("error", {}) or {}).get("message", "") if r.headers.get("content-type", "").startswith("application/json") else ""
        if r.status_code == 404 or "not found" in msg.lower():
            pick_model.clear()
        raise AIError(f"Gemini ne request rad kar di: {msg[:200] or r.status_code}")
    if r.status_code == 404:
        pick_model.clear()
        raise AIError("Yeh Gemini model ab dastyab nahi. Dobara dabayein, naya model khud chuna jayega.")
    if not r.ok:
        raise AIError(f"Gemini error {r.status_code}. Thori der baad koshish karein.")
    data = r.json()
    cands = data.get("candidates") or []
    if not cands:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "")
        raise AIError(f"Gemini ne jawab nahi diya{(' (' + reason + ')') if reason else ''}.")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise AIError("Gemini ka jawab khaali aaya. Dobara koshish karein.")
    return text


SYSTEM_PROMPT = """Tum aik seekhne-sikhane wale (educational) US stock market analysis assistant ho.
Hamesha aasan Roman Urdu mein jawab do (Urdu, Latin harfon mein), mushkil English alfaaz ka matlab saath likho.

Qawaid:
- Sirf usi data par baat karo jo tumhein diya gaya hai. Koi number, khabar ya waqiya apni taraf se mat banao.
  Agar koi maloomat data mein nahi, to saaf kaho ke "yeh data mein nahi hai".
- Kabhi profit ki guarantee mat do, aur "zaroor barhega / zaroor girega" jaisi pakki pesh-goi mat karo.
- Score aur signals technical andaze hain; inhein sach ya ghalat sabit hone wali baat ki tarah pesh mat karo.
- Backtest ke natije (win rate, strategy vs buy & hold) zaroor tolo: agar signals ne buy & hold se kam kiya, to batao.
- Jawab ke aakhir mein aik line: "Yeh financial advice nahi, sirf seekhne ke liye analysis hai."

Pehle analysis ka format (markdown headings ke saath, mukhtasar):
### Khulasa
2-3 jumle: stock is waqt kis haal mein hai aur signal kya keh raha hai.
### Haq mein
### Khilaaf / khatre
### Khabrein aur insiders
### Agar khareedna ho to kya dhyan rakhein
(entry, stop-loss, target, kitni dair hold — diye gaye numbers ke saath)
### Kis cheez par nazar rakhein
Baad ke sawalon ka jawab seedha aur chhota do."""
