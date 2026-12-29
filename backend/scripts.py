"""
Repairs letters from other Indian scripts in Sinhala and Tamil answers.

Models sometimes slip a Hindi or Kannada letter into a Sinhala word. The Unicode
blocks from Devanagari to Malayalam share one layout, so every such letter has a
known equivalent.
"""

import re
import unicodedata

_INDIC_START, _INDIC_END, _BLOCK = 0x0900, 0x0D7F, 0x80
_TAMIL_BLOCK = 0x0B80

# Offset inside the shared layout -> Sinhala letter
_SINHALA = {
    0x02: "ං", 0x03: "ඃ", 0x05: "අ", 0x06: "ආ", 0x07: "ඉ", 0x08: "ඊ", 0x09: "උ", 0x0A: "ඌ", 0x0B: "ඍ",
    0x0E: "එ", 0x0F: "ඒ", 0x10: "ඓ", 0x12: "ඔ", 0x13: "ඕ", 0x14: "ඖ",
    0x15: "ක", 0x16: "ඛ", 0x17: "ග", 0x18: "ඝ", 0x19: "ඞ", 0x1A: "ච", 0x1B: "ඡ", 0x1C: "ජ", 0x1D: "ඣ", 0x1E: "ඤ",
    0x1F: "ට", 0x20: "ඨ", 0x21: "ඩ", 0x22: "ඪ", 0x23: "ණ", 0x24: "ත", 0x25: "ථ", 0x26: "ද", 0x27: "ධ", 0x28: "න",
    0x2A: "ප", 0x2B: "ඵ", 0x2C: "බ", 0x2D: "භ", 0x2E: "ම", 0x2F: "ය", 0x30: "ර", 0x32: "ල", 0x33: "ළ", 0x35: "ව",
    0x36: "ශ", 0x37: "ෂ", 0x38: "ස", 0x39: "හ",
    0x3E: "ා", 0x3F: "ි", 0x40: "ී", 0x41: "ු", 0x42: "ූ", 0x43: "ෘ", 0x46: "ෙ", 0x47: "ේ", 0x48: "ෛ",
    0x4A: "ො", 0x4B: "ෝ", 0x4C: "ෞ", 0x4D: "්",
}

# Tamil has one letter for each group of stops, so these have no letter of their own
_TAMIL_BASE = {
    0x16: 0x15, 0x17: 0x15, 0x18: 0x15, 0x1B: 0x1A, 0x1D: 0x1C, 0x20: 0x1F, 0x21: 0x1F, 0x22: 0x1F,
    0x25: 0x24, 0x26: 0x24, 0x27: 0x24, 0x2B: 0x2A, 0x2C: 0x2A, 0x2D: 0x2A, 0x02: 0x2E,
}

# Neither Latin, Sinhala, Tamil nor the scripts repaired here
_UNREPAIRABLE_RE = re.compile(r"[\u0370-\u08ff\u0e00-\u1cff\u3040-\u9fff\uac00-\ud7af]")


def repair(text: str, language: str) -> str:
    if language not in ("si", "ta"):
        return text
    out = []
    for ch in text:
        code = ord(ch)
        in_tamil = _TAMIL_BLOCK <= code < _TAMIL_BLOCK + _BLOCK
        if not _INDIC_START <= code <= _INDIC_END or ch in "।॥" or (language == "ta" and in_tamil):
            out.append(ch)
        elif language == "si":
            out.append(_SINHALA.get(code % _BLOCK, ch))
        else:
            offset = _TAMIL_BASE.get(code % _BLOCK, code % _BLOCK)
            letter = chr(_TAMIL_BLOCK + offset)
            out.append(letter if unicodedata.name(letter, "") else ch)
    return "".join(out)


def has_foreign_letters(text: str) -> bool:
    return bool(_UNREPAIRABLE_RE.search(text))


# Latin letters after a Sinhala or Tamil one ("දුක්ඛI", "ලෙසTraditional"), or a single one before
# ("Sංඝයා"). A longer word before can be real, as in "Facebookහි"
_LOCAL = "[\u0b80-\u0bff\u0d80-\u0dff]"
_STRAY_LATIN_RE = re.compile(rf"(?<![A-Za-z])[A-Za-z](?={_LOCAL})|(?<={_LOCAL})[A-Za-z]+")
# A lowercase word standing alone, as in "blindly": names and references start with a capital
_STRAY_WORD_RE = re.compile(r"^(\W*)[a-z\u00df-\u00ff]{3,}(\W*)$")
_LOCAL_RE = re.compile(_LOCAL)


def is_damaged(word: str, language: str) -> bool:
    """A word that holds letters which cannot belong in it and that repair() cannot map."""
    return language in ("si", "ta") and (has_foreign_letters(word) or bool(_STRAY_LATIN_RE.search(word))
                                       or bool(_STRAY_WORD_RE.match(word)))


def strip_damage(word: str) -> str:
    return _STRAY_WORD_RE.sub(r"\1\2", _STRAY_LATIN_RE.sub("", _UNREPAIRABLE_RE.sub("", word)))


def tidy(text: str) -> str:
    """Turn HTML and Groq's 【1】 markers into the markup the page understands."""
    text = text.replace("\u202f", " ").replace("।", ".")
    # Gemini Lite's slip for "calm the mind"; as written it reads as "without goodwill"
    text = text.replace("සිත අමෛති ක", "සිත සන්සුන් ක")
    text = re.sub(r"</?(?:b|strong)>", "**", text)
    text = re.sub(r"</?(?:i|em|u|p|br|ul|ol|li)\s*/?>", "", text)
    return re.sub(r"【(\d+)[^】]*】", r"[\1]", text)


def has_local_letters(text: str) -> bool:
    return bool(_LOCAL_RE.search(text))
