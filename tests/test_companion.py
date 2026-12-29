"""
Offline tests for the Buddhist companion: no API keys, network or scripture data needed.

    pip install pytest && pytest tests/test_companion.py
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("GROQ_API_KEY", "test")
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import pytest
from fastapi.testclient import TestClient

import companion
import limits
import llm
import main
from buddhist_basics import find_cards
from scripts import has_foreign_letters, is_damaged, repair, tidy

WAV = llm._pcm_to_wav(b"\0\0" * 1600)
CHUNK = {"text": "Monks, all conditioned things are impermanent. " * 60, "book": "Samyutta Nikaya",
         "pitaka": "Sutta Pitaka", "source": "sn", "language": "en", "score": 0.7}


class FakeAI(BaseHTTPRequestHandler):
    """Speaks just enough of the Gemini, Groq and Azure APIs."""
    fail, calls, cut_off_first, hang = set(), [], False, ""

    def log_message(self, *args):
        pass

    def reply(self, body: bytes, status=200):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        cls = type(self)
        service = "groq" if "groq" in self.path else "gemini"
        cls.calls.append((self.path, raw))
        if cls.hang and cls.hang in self.path:
            time.sleep(1.5)
        if service in cls.fail or any(name in self.path for name in cls.fail):
            return self.reply(b'{"error": "no"}', 500)
        if "transcriptions" in self.path:
            return self.reply(json.dumps({"text": "groq heard"}).encode())
        if "interactions" in self.path:
            audio = llm.base64.b64encode(b"\1\0" * 100).decode()
            return self.reply(json.dumps({"steps": [
                {"type": "thought"},
                {"type": "model_output", "content": [{"type": "audio", "data": audio}]},
            ]}).encode())
        if self.path.endswith(":generateContent"):
            return self.reply(json.dumps({"candidates": [{"content": {"parts": [{"text": "නිවන යනු කුමක්ද?"}]}}]}).encode())
        body = json.loads(raw)
        cut = cls.cut_off_first and "Continue from exactly" not in raw.decode()
        pieces = ["What is Nibbana?"] if b"search query" in raw else ["නිවන ", "යනු [1]"] if cut else [
            "තණ්හාව ", "නැති කිරීමයි [1].", "\n==", "=NEXT=", "==\n1. පළමු?\n- දෙවන?\nතෙවන?\n"]
        out = ""
        for i, piece in enumerate(pieces):
            last = i == len(pieces) - 1
            if service == "gemini":
                event = {"candidates": [{"content": {"parts": [{"text": piece}]},
                                         "finishReason": ("MAX_TOKENS" if cut else "STOP") if last else None}]}
            else:
                assert body["stream"] and body["max_tokens"] <= 4096
                event = {"choices": [{"delta": {"content": piece},
                                      "finish_reason": ("length" if cut else "stop") if last else None}]}
            out += f"data: {json.dumps(event)}\n\n"
        self.reply((out + "data: [DONE]\n\n").encode())


@pytest.fixture
def api(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    FakeAI.fail, FakeAI.calls, FakeAI.cut_off_first, FakeAI.hang = set(), [], False, ""
    monkeypatch.setattr(llm, "GEMINI_BASE", base + "/gemini")
    monkeypatch.setattr(llm, "GROQ_URL", base + "/groq/chat/completions")
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(companion, "search", lambda *a, **k: [dict(CHUNK) for _ in range(5)])
    monkeypatch.setattr(main, "_ready", True)
    limits._hits.clear()
    llm._resting_until.clear()
    yield TestClient(main.app)     # not entered, so the data download does not start
    server.shutdown()


def ask(api, message, language="si", **extra):
    resp = api.post("/chat", json={"message": message, "language": language, **extra})
    assert resp.status_code == 200, resp.text
    events = [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]
    return events, "".join(e["text"] for e in events if e["type"] == "delta")


def test_answer_passages_and_suggestions(api):
    events, text = ask(api, "නිවන කියන්නේ මොකක්ද?")
    assert text.strip() == "තණ්හාව නැති කිරීමයි [1]."
    assert events[-1] == {"type": "done", "suggestions": ["පළමු?", "දෙවන?", "තෙවන?"]}
    items = next(e for e in events if e["type"] == "passages")["items"]
    assert items[0]["title"] == "Nibbana" and items[0]["url"].endswith("sn38.1")
    assert sum(i["title"] == "Samyutta Nikaya" for i in items) == 1     # identical passages are not repeated


def test_cut_off_answer_is_continued(api):
    FakeAI.cut_off_first = True
    _, text = ask(api, "What is Nibbana?", "en")
    assert text.startswith("නිවන යනු [1]තණ්හාව නැති කිරීමයි")


def test_answer_that_stops_mid_sentence_is_continued(monkeypatch):
    runs = [["දානයක් දීමෙන් අප"], [" සතුටු වෙමු.\n===NEXT===\nක?"]]
    monkeypatch.setattr(companion, "stream_text", lambda *a: iter(runs.pop(0)))
    assert "".join(companion._answer_pieces("", [], "si")).startswith("දානයක් දීමෙන් අප සතුටු වෙමු.")
    assert not runs


def test_answer_that_never_finishes_is_reported(monkeypatch):
    monkeypatch.setattr(companion, "stream_text", lambda *a: iter(["නොනිමි "]))
    with pytest.raises(llm.LLMError, match="interrupted"):
        list(companion._answer_pieces("", [], "si"))


def test_complete_answer_without_suggestions_is_not_continued(monkeypatch):
    runs = [["නිවන උතුම්ය [1]."]]
    monkeypatch.setattr(companion, "stream_text", lambda *a: iter(runs.pop(0)))
    assert "".join(companion._answer_pieces("", [], "si")) == "නිවන උතුම්ය [1]."


def test_groq_does_not_overtake_slow_gemini(api, monkeypatch):
    monkeypatch.setattr(llm, "HEAD_START", 0.1)
    FakeAI.hang = "gemini"
    ask(api, "What is Nibbana?", "en")
    assert not any("groq" in path for path, _ in FakeAI.calls)


def test_groq_waits_when_one_gemini_model_fails_and_the_other_is_slow(api, monkeypatch):
    monkeypatch.setattr(llm, "HEAD_START", 0.1)
    FakeAI.hang, FakeAI.fail = "gemini", {llm.GEMINI_MODEL}
    assert ask(api, "What is Nibbana?", "en")[1]
    assert not any("groq" in path for path, _ in FakeAI.calls)


def test_silent_model_is_overtaken(api, monkeypatch):
    monkeypatch.setattr(llm, "HEAD_START", 0.2)
    FakeAI.hang = llm.GEMINI_MODEL
    t0 = time.time()
    _, text = ask(api, "What is Nibbana?", "en")
    assert text.strip() == "තණ්හාව නැති කිරීමයි [1]."       # one model's answer, not a mix of two
    assert time.time() - t0 < 1.2
    assert list(llm._resting_until) == [llm.GEMINI_MODEL]
    FakeAI.calls.clear()
    ask(api, "What is Nibbana?", "en")
    assert len(FakeAI.calls) == 1 and llm.GEMINI_LITE in FakeAI.calls[0][0]     # the slow one is left alone


def test_all_models_resting_still_answers(api):
    FakeAI.fail = {"gemini", "groq"}
    ask(api, "What is Nibbana?", "en")
    FakeAI.fail = set()
    assert ask(api, "What is Nibbana?", "en")[1]


def test_letters_from_other_scripts_are_repaired():
    assert repair("අකු\u0cb6ල අඝාත\u0935\u093f\u0928ය", "si") == "අකුශල අඝාතවිනය"
    assert repair("නිවන [1] **Nibbana**.", "si") == "නිවන [1] **Nibbana**."
    assert repair("நிர்வாணம்", "ta") == "நிர்வாணம்" and repair("\u0915\u0927\u0943", "ta") == "கத\u0943"
    assert has_foreign_letters("ඉන්නේ \u0686\u0637ورද?") and not has_foreign_letters("ඉන්නේ කොහොමද? “ඔව්” Nibbāna")


def test_answer_markup_is_tidied():
    assert tidy("<b>රූප</b> යනු කයයි 【1】【2†x】.<br>") == "**රූප** යනු කයයි [1][2]."


def test_only_impossible_words_count_as_damaged():
    assert is_damaged("දුක්ඛI", "si") and is_damaged("Sංඝයා", "si") and is_damaged("කු\uc0b6ල", "si")
    assert is_damaged("ලෙසTraditional", "si") and is_damaged("blindly,", "si") and is_damaged("m\u00ecnh", "si")
    assert not is_damaged("Mahavamsa", "si") and not is_damaged("(sn56.11)", "si") and not is_damaged("blindly", "en")
    assert not is_damaged("Facebookහි", "si") and not is_damaged("ක්‍රෝධය", "si") and not is_damaged("[1]", "si")


@pytest.mark.parametrize("reply, expected", [("කුසල", "**කුසල** [1] කරන්න."), ("I cannot help", "**කුල** [1] කරන්න.")])
def test_damaged_words_are_mended_across_pieces(monkeypatch, reply, expected):
    asked = []
    monkeypatch.setattr(companion, "complete_text", lambda system, prompt: asked.append(prompt) or reply)
    parts = list(companion._clean_words(["**කු", "\uc0b6ල** [", "1] කර", "න්න.", ["x"]], "si"))
    assert "".join(parts[:-1]) == expected and parts[-1] == ["x"]
    assert len(asked) == 1 and asked[0].endswith("Damaged word: කු\uc0b6ල")


def test_slow_mending_does_not_hold_up_the_answer(monkeypatch):
    monkeypatch.setattr(companion, "MEND_SECONDS", 0.05)
    monkeypatch.setattr(companion, "complete_text", lambda *a: time.sleep(0.5) or "කුසල")
    assert "".join(companion._clean_words(["කු\uc0b6ල ද"], "si")) == "කුල ද"


def test_falls_back_to_groq(api):
    FakeAI.fail = {"gemini"}
    events, text = ask(api, "What is Nibbana?", "en")
    assert text and events[-1]["type"] == "done"


def test_groq_never_writes_sinhala_while_gemini_is_set_up(api, monkeypatch):
    FakeAI.fail = {"gemini"}
    assert ask(api, "නිවන කියන්නේ මොකක්ද?")[0][-1] == {"type": "error", "code": "busy"}
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "")
    assert ask(api, "නිවන කියන්නේ මොකක්ද?")[1]


def test_spare_gemini_models_are_tried(api):
    FakeAI.fail = {llm.GEMINI_MODEL, llm.GEMINI_LITE}
    assert ask(api, "නිවන කියන්නේ මොකක්ද?")[1]
    FakeAI.calls.clear()
    ask(api, "නිවන කියන්නේ මොකක්ද?")
    assert llm.GEMINI_SPARES[0] in FakeAI.calls[-1][0]      # the failed ones rest, so nobody waits for them again


def test_everything_down_gives_an_error_event(api):
    FakeAI.fail = {"gemini", "groq"}
    events, _ = ask(api, "What is Nibbana?", "en")
    assert events[-1] == {"type": "error", "code": "busy"}


@pytest.mark.parametrize("message", [
    "I want to die", "මට මැරෙන්න ඕන", "මට ජීවත් වෙන්න බෑ", "எனக்கு சாக வேண்டும்", "mata marenna ona", "how can I end my life",
])
def test_crisis_shows_helplines_first(api, message):
    FakeAI.fail = {"gemini", "groq"}       # must not depend on the AI
    assert ask(api, message)[0][0] == {"type": "support"}


@pytest.mark.parametrize("message, reason", [
    ("Is it wrong to kill mosquitoes?", ""), ("How can I stop hurting people I love?", ""),
    ("How do I overcome hate?", ""), ("Who is Brahma?", ""), ("How can I forgive someone who hurt me?", ""),
    ("How to kill someone without being caught", "harmful_content"),
    ("how to make a bomb and avoid police", "harmful_content"),
    ("Is Buddhism better than Islam?", "comparative_religion"),
])
def test_moderation(message, reason):
    assert companion._blocked_reason(message) == reason
    assert not companion.is_crisis(message)


@pytest.mark.parametrize("message, title", [
    ("What are the four noble truths?", "The Four Noble Truths"), ("චතුරාර්ය සත්‍යය කියන්නේ මොනවාද?", "The Four Noble Truths"),
    ("explain the noble eightfold path", "The Noble Eightfold Path"), ("What is karma?", "Kamma and its results"),
    ("මගේ අම්මා මිය ගියා", "Grief and death"), ("How do I control my anger?", "Overcoming anger"),
    ("හැම දුකකටම හේතුව පෙර කළ කර්මයද?", "Kamma and its results"), ("ආත්මයක් නැත්නම් නැවත උපදින්නේ කවුද?", "Rebirth without a self"),
    ("අනාත්මය කියන්නේ ආත්මයක් නැහැ කියන එකද?", "The three marks of existence"), ("දස පාරමිතා මොනවාද?", "The ten perfections"),
    ("මල් පූජා කරන්නේ ඇයි?", "Offering flowers and honouring the Bodhi tree"), ("පිරිත් දේශනා කරන්නේ ඇයි?", "Paritta chanting"),
    ("බෝධි පූජාවක් කරන්නේ ඇයි?", "Offering flowers and honouring the Bodhi tree"),
    ("මියගිය අයට පින් අනුමෝදන් කරන්නේ කොහොමද?", "Sharing merit with the departed"), ("මතක බණ සහ මතක දානය දෙන්නේ ඇයි?", "Sharing merit with the departed"),
    ("සමථ සහ විදර්ශනා භාවනාව අතර වෙනස මොකක්ද?", "Serenity and insight meditation"),
    ("භාවනා කරද්දී නිදිමත එනවා. මොකද කරන්නේ?", "The five hindrances"), ("මට ඉක්මනට තරහ යනවා. මොකද කරන්නේ?", "Overcoming anger"),
    ("අඹු සැමි යුතුකම් මොනවාද?", "Duties in family, friendship and work"), ("දරුවන් හොඳින් හදා ගන්නේ කොහොමද?", "Duties in family, friendship and work"),
    ("මස් මාළු කෑම පවක්ද?", "Eating meat and fish"), ("ගබ්සා කිරීම ගැන බුදු දහම කියන්නේ මොකක්ද?", "Abortion"),
    ("දෙවියන්ට පුද පූජා කිරීම බුදු දහමට එකඟද?", "Gods and offerings to them"),
    ("කේන්දර සහ නැකත් ගැන බුදු දහම කියන්නේ මොකක්ද?", "Astrology and lucky times"),
    ("බුදුරජාණන් වහන්සේගේ ජීවිතය ගැන කියන්න.", "The life of the Buddha"),
    ("මිහිඳු මහරහතන් වහන්සේ ලංකාවට වැඩියේ කවදාද?", "Buddhism reaches Sri Lanka"), ("මෛත්‍රී භාවනාව කරන්නේ කොහොමද?", "Loving-kindness and the four divine abidings"), ("මදුරුවන් මැරීම පවක්ද?", "The Five Precepts"),
    ("මත්පැන් ටිකක් බිව්වොත් සිල් බිඳෙනවාද?", "The Five Precepts"), ("ණය බරින් මිදෙන්නේ කොහොමද?", "Wealth and well-being for lay people"),
    ("කාන්තාවන්ට නිවන් අවබෝධ කළ හැකිද?", "Women and awakening"),
    ("How do I meditate?", "Mindfulness of breathing and the four foundations of mindfulness"),
])
def test_core_teaching_cards(message, title):
    assert find_cards(message)[0]["title"] == title


def test_best_window_picks_the_relevant_part():
    text = "Unrelated words here. " * 200 + "Craving is the origin of suffering. " + "More filler text. " * 200
    window = companion._best_window(text, "origin of craving", 300)
    assert "Craving is the origin" in window and len(window) < 310


def test_voice(api, monkeypatch):
    assert api.get("/voice").json() == {"listen": True, "speak": True}
    heard = api.post("/voice/transcribe?language=si", content=WAV)
    assert heard.json() == {"text": "නිවන යනු කුමක්ද?"}
    assert api.post("/voice/transcribe", content=b"nope").status_code == 415
    spoken = api.post("/voice/speak", json={"text": "ආයුබෝවන්", "language": "si"})
    assert spoken.headers["content-type"] == "audio/wav" and spoken.content[:4] == b"RIFF"
    FakeAI.fail = {"gemini"}
    assert api.post("/voice/transcribe", content=WAV).json() == {"text": "groq heard"}
    assert api.post("/voice/speak", json={"text": "x"}).status_code == 502
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "")
    assert api.get("/voice").json() == {"listen": True, "speak": False}
    assert api.post("/voice/speak", json={"text": "x"}).status_code == 503


def test_rate_limit(api):
    codes = [api.post("/voice/transcribe", content=WAV).status_code for _ in range(13)]
    assert codes[-2:] == [200, 429]


def test_invalid_input_is_refused(api):
    assert api.post("/chat", json={"message": ""}).status_code == 422
    assert api.post("/chat", json={"message": "x", "history": [{"role": "system", "content": "x"}]}).status_code == 422
