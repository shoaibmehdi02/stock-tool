"""AI analysis with Google Gemini (free tier works).
The API key is read from Streamlit Secrets:  GEMINI_API_KEY = "..."
Optional:                                     GEMINI_MODEL = "model-id"  (else picked automatically)
"""
import json
import os
import re
import time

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
def pick_models(key: str) -> list:
    """GEMINI_MODEL from secrets first (if set), then this key's general 'flash' models, newest first."""
    try:
        m = st.secrets.get("GEMINI_MODEL", "")
    except Exception:
        m = ""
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
        if "flash" in low and not any(x in low for x in ("image", "tts", "live", "audio", "exp", "thinking", "cyber")):
            names.append(name)
    if not names and not m:
        raise AIError("Is key ke saath koi Gemini 'flash' model nahi mila. Secrets mein GEMINI_MODEL likh dein.")
    # stable before preview, full flash before lite, newest first
    names.sort(key=lambda n: ("preview" not in n, "lite" not in n, _version(n)), reverse=True)
    full = [n for n in names if "lite" not in n][:2]
    lite = [n for n in names if "lite" in n][:1]
    out = full + lite
    if m:
        out = [str(m)] + [n for n in out if n != m]
    return out


def pick_model(key: str) -> str:
    return pick_models(key)[0]


def _call(model, body, key, timeout):
    return requests.post(f"{API}/models/{model}:generateContent", headers=_headers(key), json=body, timeout=timeout)


def ask(system: str, history: list, key: str, max_tokens: int = 1500) -> str:
    """history = [{'role': 'user'|'model', 'text': ...}, ...]; returns the model's reply text.
    Busy errors (500/503/504) are retried, then the next available model is tried."""
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": h["role"], "parts": [{"text": h["text"]}]} for h in history],
        # room for the model's own "thinking" plus the answer
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": max(max_tokens, 4096),
                             # think less = answer much faster (supported by Gemini 3.x flash models)
                             "thinkingConfig": {"thinkingLevel": "LOW"}},
    }
    last_err = "Gemini ne jawab nahi diya."
    deadline = time.time() + 100  # never keep the user waiting more than ~100 seconds
    for model in pick_models(key):
        for attempt in range(2):
            left = deadline - time.time()
            if left < 8:
                raise AIError(last_err + " Thori der baad dobara koshish karein.")
            try:
                r = _call(model, body, key, timeout=min(60, left))
            except requests.Timeout:
                last_err = f"Gemini ({model}) ne waqt par jawab nahi diya."
                break  # a slow model: go to the next one
            except requests.RequestException as e:
                last_err = f"Gemini tak pohanch nahi saka ({type(e).__name__})."
                time.sleep(2)
                continue
            if r.status_code in (500, 502, 503, 504):
                last_err = f"Gemini ({model}) abhi masroof hai (error {r.status_code})."
                time.sleep(3)
                continue
            if r.status_code == 429:
                raise AIError("Gemini ki free had poori ho gayi (har minute/din mein kuch hi sawal). "
                              "1-2 minute baad dobara koshish karein.")
            if r.status_code == 404:
                last_err = f"Model {model} dastyab nahi."
                pick_models.clear()
                break  # try the next model
            if r.status_code in (400, 401, 403):
                try:
                    msg = (r.json().get("error") or {}).get("message", "")
                except ValueError:
                    msg = ""
                if r.status_code == 400 and "thinking" in msg.lower() and "thinkingConfig" in body["generationConfig"]:
                    body["generationConfig"].pop("thinkingConfig")  # this model doesn't take it: retry without
                    continue
                raise AIError(f"Gemini ne request rad kar di: {msg[:200] or r.status_code}")
            if not r.ok:
                last_err = f"Gemini error {r.status_code}."
                break
            data = r.json()
            cands = data.get("candidates") or []
            if not cands:
                reason = (data.get("promptFeedback") or {}).get("blockReason", "")
                raise AIError(f"Gemini ne jawab nahi diya{(' (' + reason + ')') if reason else ''}.")
            parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            if text:
                return text
            last_err = f"Gemini ({model}) ka jawab khaali aaya ({cands[0].get('finishReason', '')})."
            break
    raise AIError(last_err + " Thori der baad dobara koshish karein.")


def ask_stream(system: str, history: list, key: str, max_tokens: int = 2048):
    """Yields the answer piece by piece as Gemini writes it (shown live on the page).
    If a model is busy, missing or doesn't start within 40 s, the next model is tried."""
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": h["role"], "parts": [{"text": h["text"]}]} for h in history],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": max_tokens,
                             "thinkingConfig": {"thinkingLevel": "LOW"}},
    }
    errors = []
    for model in pick_models(key):
        for _ in range(2):  # 2nd round only if the model refused thinkingConfig
            try:
                r = requests.post(f"{API}/models/{model}:streamGenerateContent", params={"alt": "sse"},
                                  headers=_headers(key), json=body, stream=True, timeout=(10, 40))
            except requests.Timeout:
                errors.append(f"{model}: 40 sec mein shuru nahi hua")
                break
            except requests.RequestException as e:
                errors.append(f"{model}: {type(e).__name__}")
                break
            if r.status_code == 400:
                try:
                    msg = (r.json().get("error") or {}).get("message", "")
                except ValueError:
                    msg = ""
                if "thinking" in msg.lower() and "thinkingConfig" in body["generationConfig"]:
                    body["generationConfig"].pop("thinkingConfig")
                    continue
                raise AIError(f"Gemini ne request rad kar di: {msg[:200] or 400}")
            if r.status_code in (401, 403):
                raise AIError("Gemini API key ghalat hai ya band hai. Secrets mein GEMINI_API_KEY check karein.")
            if r.status_code == 429:
                errors.append(f"{model}: free had poori")
                break
            if not r.ok:
                errors.append(f"{model}: error {r.status_code}")
                if r.status_code == 404:
                    pick_models.clear()
                break
            got = False
            r.encoding = "utf-8"  # the stream doesn't name its charset; without this Urdu/Hindi letters get garbled
            try:
                for line in r.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    try:
                        d = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    for c in d.get("candidates") or []:
                        parts = (c.get("content") or {}).get("parts") or []
                        txt = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                        if txt:
                            got = True
                            yield txt
            except (requests.Timeout, requests.exceptions.ChunkedEncodingError, requests.ConnectionError):
                if got:
                    yield "\n\n_(jawab beech mein ruk gaya — dobara pooch lein)_"
                    return
                errors.append(f"{model}: jawab shuru nahi hua")
                break
            if got:
                return
            errors.append(f"{model}: khaali jawab")
            break
    if any("free had" in e for e in errors) and len(errors) == sum("free had" in e for e in errors):
        raise AIError("Gemini ki free had poori ho gayi. 1-2 minute baad (ya kal) dobara koshish karein.")
    raise AIError("Gemini se jawab nahi mila (" + "; ".join(errors) + "). Thori der baad dobara koshish karein.")


SYSTEM_PROMPT = """Tum aik seekhne-sikhane wale (educational) US stock market analysis assistant ho.
Hamesha aasan Roman Urdu mein jawab do (Urdu, sirf Latin/English harfon mein; Urdu ya Hindi script bilkul nahi),
mushkil English alfaaz ka matlab saath likho.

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
