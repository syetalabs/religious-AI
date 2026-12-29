"""
Text and speech models for the Buddhist companion.

Gemini writes Sinhala and Tamil directly and both hears and speaks them, so it is
used when GEMINI_API_KEY is set. Without it, text falls back to Groq.
Azure Speech is an optional second voice (AZURE_SPEECH_KEY + AZURE_SPEECH_REGION).
"""

import base64
import io
import json
import os
import queue
import threading
import time
import wave
from xml.sax.saxutils import escape

import requests

from rag_answer import GROQ_API_KEY, GROQ_URL, MODEL_DEFAULT, MODEL_TRANSLATE, LLMError, _groq_payload

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL   = os.environ.get("GEMINI_MODEL")      or "gemini-3.8-flash"
GEMINI_LITE    = os.environ.get("GEMINI_MODEL_LITE") or "gemini-3.5-flash-lite"
# Each model has its own free quota and its own busy hours
GEMINI_SPARES  = ["gemini-3.1-flash-lite", "gemini-3.6-flash"]
GEMINI_TTS     = os.environ.get("GEMINI_MODEL_TTS")  or "gemini-3.8-flash-lite-tts"
GEMINI_VOICE   = os.environ.get("GEMINI_VOICE")      or "Sulafat"
GEMINI_BASE    = "https://generativelanguage.googleapis.com/v1beta"

GROQ_STT_MODEL = os.environ.get("GROQ_MODEL_STT") or "whisper-large-v3"

AZURE_KEY    = os.environ.get("AZURE_SPEECH_KEY", "").strip()
AZURE_REGION = os.environ.get("AZURE_SPEECH_REGION", "").strip()
AZURE_VOICES = {
    "si": ("si-LK", os.environ.get("AZURE_VOICE_SI") or "si-LK-ThiliniNeural"),
    "ta": ("ta-LK", os.environ.get("AZURE_VOICE_TA") or "ta-LK-SaranyaNeural"),
    "en": ("en-US", os.environ.get("AZURE_VOICE_EN") or "en-US-JennyNeural"),
}

# A busy Gemini model can hang or refuse for minutes. When one stays silent, the
# next is started beside it and the first to speak wins. The loser is then tried
# last for a while, so that few visitors have to wait.
HEAD_START    = 3
# Groq starts fastest, so it must not win just by being quick. It never answers in Sinhala or
# Tamil while Gemini is set up: its Sinhala said that kamma is fate. "Try again" is better.
SPARE_DELAY   = 10
GROQ_DELAY    = 15
SILENCE_LIMIT = 25
REST_SECONDS  = 600
_resting_until: dict[str, float] = {}

LANGUAGE_NAMES = {"en": "English", "si": "Sinhala", "ta": "Tamil"}


def _log_failure(service: str, resp: requests.Response) -> None:
    print(f"  [llm] {service} {resp.status_code}: {resp.text[:300]}")


def _gemini_headers() -> dict:
    return {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}


def _sse_json(resp: requests.Response):
    """Yield each JSON object of a server-sent event stream."""
    for raw in resp.iter_lines():
        line = raw.decode("utf-8") if raw else ""
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        yield json.loads(data)


# ── Text ─────────────────────────────────────────────────────────

def _stream_gemini(model: str, system: str, messages: list[dict], max_tokens: int):
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
        ],
        "generationConfig": {
            "temperature":     0.2,
            "maxOutputTokens": max_tokens,
            "thinkingConfig":  {"thinkingLevel": "low"},
        },
    }
    url = f"{GEMINI_BASE}/models/{model}:streamGenerateContent?alt=sse"
    with requests.post(url, headers=_gemini_headers(), json=body, stream=True, timeout=(5, SILENCE_LIMIT)) as resp:
        if not resp.ok:
            _log_failure(f"Gemini {model}", resp)
            raise LLMError("gemini")
        finish = ""
        for event in _sse_json(resp):
            for candidate in event.get("candidates", []):
                finish = candidate.get("finishReason") or finish
                for part in (candidate.get("content") or {}).get("parts", []):
                    if part.get("text") and not part.get("thought"):
                        yield part["text"]
        if finish != "STOP":
            # MAX_TOKENS, but also RECITATION, OTHER or a stream that just ended
            print(f"  [llm] {model} finished with {finish or 'no reason'}")
            yield None


def _stream_groq(model: str, system: str, messages: list[dict], max_tokens: int):
    payload = _groq_payload(model, [{"role": "system", "content": system}, *messages], 0.3, max_tokens)
    payload["stream"]     = True
    # Groq counts the reserved output against its free 8,000 tokens a minute
    payload["max_tokens"] = min(payload["max_tokens"], 3600)
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
    with requests.post(GROQ_URL, headers=headers, json=payload, stream=True, timeout=(10, 60)) as resp:
        if not resp.ok:
            _log_failure(f"Groq {model}", resp)
            raise LLMError("groq")
        finish = ""
        for event in _sse_json(resp):
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield text
        if finish == "length":
            yield None


def stream_text(system: str, messages: list[dict], language: str, max_tokens: int = 8192):
    """
    Yield the answer in pieces. A final None means it was cut off.
    All pieces come from one model: the first that starts to answer.
    """
    models = []
    if GEMINI_API_KEY:
        models += [(_stream_gemini, m) for m in dict.fromkeys([GEMINI_MODEL, GEMINI_LITE, *GEMINI_SPARES])]
    if language == "en" or not GEMINI_API_KEY:
        groq = [MODEL_DEFAULT, MODEL_TRANSLATE]
        models += [(_stream_groq, m) for m in (groq if language == "en" else reversed(groq))]
    # Resting models go after the others of their kind, not away: the others may fail too
    models.sort(key=lambda m: (m[0] is _stream_groq, _resting_until.get(m[1], 0) > time.time(), m[1] in GEMINI_SPARES))

    events: queue.Queue = queue.Queue()     # (model, kind, value)
    winner = None
    closed = False

    def run(stream, model):
        try:
            for piece in stream(model, system, messages, max_tokens):
                if closed or winner not in (None, model):
                    return
                events.put((model, "piece", piece))
            events.put((model, "end", None))
        except (LLMError, requests.RequestException, ValueError) as exc:
            events.put((model, "failed", exc))

    waiting, running, overdue, t0 = list(models), [], False, time.time()
    try:
        while waiting or running:
            if waiting and (overdue or not running):
                overdue = False
                stream, model = waiting.pop(0)
                running.append(model)
                threading.Thread(target=run, args=(stream, model), daemon=True).start()
            try:
                if not waiting:
                    patience = SILENCE_LIMIT + 10
                elif waiting[0][0] is _stream_groq and GEMINI_API_KEY:
                    patience = max(0.1, t0 + GROQ_DELAY - time.time())
                elif waiting[0][1] in GEMINI_SPARES:
                    patience = max(0.1, t0 + SPARE_DELAY - time.time())
                else:
                    patience = HEAD_START
                model, kind, value = events.get(timeout=patience)
            except queue.Empty:
                if waiting:
                    overdue = True
                    continue
                break
            if kind == "piece" and value:
                winner = model
                print(f"  [llm] {model} started after {time.time() - t0:.1f}s")
                for slow in running:
                    if slow != model:
                        _resting_until[slow] = time.time() + REST_SECONDS
                yield value
                break
            if kind != "piece":
                print(f"  [llm] {model} failed: {value or 'no answer'}")
                _resting_until[model] = time.time() + REST_SECONDS
                running.remove(model)
        if winner is None:
            raise LLMError("no model available")

        while True:
            try:
                model, kind, value = events.get(timeout=SILENCE_LIMIT + 10)
            except queue.Empty:
                raise LLMError("interrupted") from None
            if model != winner:
                continue
            if kind == "end":
                return
            if kind == "failed":
                # Another model cannot continue this one's half-written answer
                print(f"  [llm] {model} stopped midway: {value}")
                raise LLMError("interrupted")
            yield value
    finally:
        closed = True


def complete_text(system: str, prompt: str) -> str:
    """Short, quick completion used to turn a message into a search query."""
    attempts = [(_stream_gemini, m) for m in (GEMINI_LITE, GEMINI_SPARES[0])] if GEMINI_API_KEY else []
    attempts.append((_stream_groq, MODEL_DEFAULT))
    for stream, model in attempts:
        try:
            text = "".join(p for p in stream(model, system, [{"role": "user", "content": prompt}], 1024) if p)
            if text.strip():
                return text.strip()
        except (LLMError, requests.RequestException, ValueError) as exc:
            print(f"  [llm] {model} failed: {exc}")
    raise LLMError("no model available")


# ── Speech ───────────────────────────────────────────────────────

def can_listen() -> bool:
    return bool(GEMINI_API_KEY or GROQ_API_KEY)


def can_speak() -> bool:
    return bool(GEMINI_API_KEY or (AZURE_KEY and AZURE_REGION))


def _transcribe_gemini(audio: bytes, language: str) -> str:
    prompt = (
        f"Write down exactly what the speaker says. They speak {LANGUAGE_NAMES[language]}, possibly mixed with Pali or English "
        f"Buddhist terms. Use the normal script of {LANGUAGE_NAMES[language]}. Output only the words spoken, with punctuation. "
        "Do not answer or translate. If there is no speech, output nothing."
    )
    body = {
        "contents": [{"role": "user", "parts": [
            {"text": prompt},
            {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(audio).decode()}},
        ]}],
        "generationConfig": {"temperature": 0},
    }
    resp = requests.post(
        f"{GEMINI_BASE}/models/{GEMINI_LITE}:generateContent", headers=_gemini_headers(), json=body, timeout=(10, 45),
    )
    if not resp.ok:
        _log_failure("Gemini transcription", resp)
        raise LLMError("gemini")
    candidates = resp.json().get("candidates") or [{}]
    parts = (candidates[0].get("content") or {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


def _transcribe_groq(audio: bytes, language: str) -> str:
    resp = requests.post(
        GROQ_URL.replace("/chat/completions", "/audio/transcriptions"),
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        files={"file": ("question.wav", audio, "audio/wav")},
        data={"model": GROQ_STT_MODEL, "language": language, "temperature": "0"},
        timeout=(10, 45),
    )
    if not resp.ok:
        _log_failure("Groq transcription", resp)
        raise LLMError("groq")
    return resp.json().get("text", "").strip()


def transcribe(audio: bytes, language: str) -> str:
    attempts = [_transcribe_gemini] if GEMINI_API_KEY else []
    attempts.append(_transcribe_groq)
    for attempt in attempts:
        try:
            return attempt(audio, language)
        except (LLMError, requests.RequestException, ValueError) as exc:
            print(f"  [voice] {attempt.__name__} failed: {exc}")
    raise LLMError("transcription unavailable")


def _speak_azure(text: str, language: str) -> tuple[bytes, str]:
    locale, voice = AZURE_VOICES[language]
    ssml = (
        f"<speak version='1.0' xml:lang='{locale}'><voice name='{voice}'>"
        f"<prosody rate='-6%'>{escape(text)}</prosody></voice></speak>"
    )
    resp = requests.post(
        f"https://{AZURE_REGION}.tts.speech.microsoft.com/cognitiveservices/v1",
        headers={
            "Ocp-Apim-Subscription-Key": AZURE_KEY,
            "Content-Type":              "application/ssml+xml",
            "X-Microsoft-OutputFormat":  "audio-24khz-48kbitrate-mono-mp3",
            "User-Agent":                "religious-ai",
        },
        data=ssml.encode("utf-8"),
        timeout=(10, 45),
    )
    if not resp.ok:
        _log_failure("Azure speech", resp)
        raise LLMError("azure")
    return resp.content, "audio/mpeg"


def _pcm_to_wav(pcm: bytes, rate: int = 24000) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm)
    return out.getvalue()


def _speak_gemini(text: str, language: str) -> tuple[bytes, str]:
    body = {
        "model": GEMINI_TTS,
        "input": [{"type": "user_input", "content": [{
            "type": "text",
            "text": text,
            "annotations": [{"type": "speech_metadata", "style": "calm, warm and unhurried, like a kind teacher"}],
        }]}],
        "response_format":   {"type": "audio"},
        "generation_config": {"speech_config": [{"voice": GEMINI_VOICE}]},
    }
    resp = requests.post(f"{GEMINI_BASE}/interactions", headers=_gemini_headers(), json=body, timeout=(10, 60))
    if not resp.ok:
        _log_failure("Gemini speech", resp)
        raise LLMError("gemini")
    clips = [
        part["data"]
        for step in resp.json().get("steps", [])
        for part in step.get("content") or []
        if part.get("type") == "audio" and part.get("data")
    ]
    if not clips:
        raise LLMError("gemini returned no audio")
    audio = base64.b64decode(clips[-1])
    return (audio if audio[:4] == b"RIFF" else _pcm_to_wav(audio)), "audio/wav"


def speak(text: str, language: str) -> tuple[bytes, str]:
    """Return (audio, media type)."""
    attempts = []
    if AZURE_KEY and AZURE_REGION:
        attempts.append(_speak_azure)
    if GEMINI_API_KEY:
        attempts.append(_speak_gemini)
    for attempt in attempts:
        try:
            return attempt(text, language)
        except (LLMError, requests.RequestException, ValueError) as exc:
            print(f"  [voice] {attempt.__name__} failed: {exc}")
    raise LLMError("speech unavailable")
