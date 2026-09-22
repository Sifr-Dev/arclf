"""Arabic text normalisation in explicit, separately testable levels.

none   leave the text alone
light  remove diacritics (tashkeel) and tatweel, collapse whitespace
full   light, plus unify alef and yaa forms, drop Latin letters and digits runs
       to a placeholder, and squeeze letter elongation ("جداااا" to "جدا")

Dialect writers often elongate letters and mix alef and yaa forms, so the full
level removes noise a classifier would otherwise memorise as spelling variants.
"""

from __future__ import annotations

import re

LEVELS = ("none", "light", "full")

# Fathatan to sukun, superscript alef, and the Quranic marks block.
_DIACRITICS = re.compile("[\u064b-\u065f\u0670\u06d6-\u06ed]")
_TATWEEL = "\u0640"
_ALEF = re.compile("[\u0622\u0623\u0625\u0671]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_DIGITS = re.compile(r"[0-9\u0660-\u0669\u06f0-\u06f9]+")
_WS = re.compile(r"\s+")
_REPEAT = re.compile(r"(.)\1{2,}")


def has_diacritics(text: str) -> bool:
    return bool(_DIACRITICS.search(text))


def strip_diacritics(text: str) -> str:
    return _DIACRITICS.sub("", text).replace(_TATWEEL, "")


def squeeze(text: str, keep: int = 2) -> str:
    """Cut any run of the same character longer than `keep` down to `keep`."""
    return _REPEAT.sub(lambda m: m.group(1) * keep, text)


def normalize(text: str, level: str = "full") -> str:
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; choose from {', '.join(LEVELS)}")
    if level == "none":
        return text
    text = strip_diacritics(text)
    text = _WS.sub(" ", text).strip()
    if level == "light":
        return text
    text = _URL.sub(" \ue000 ", text)
    text = _MENTION.sub(" \ue001 ", text)
    text = _ALEF.sub("\u0627", text)
    text = text.replace("\u0649", "\u064a")  # alef maqsura to yaa
    text = text.replace("\u0624", "\u0648").replace("\u0626", "\u064a")  # hamza on waw and yaa
    text = _LATIN_WORD.sub(" LAT ", text)
    text = _DIGITS.sub(" NUM ", text)
    text = squeeze(text)
    text = text.replace("\ue000", "URL").replace("\ue001", "USER")
    return _WS.sub(" ", text).strip()
