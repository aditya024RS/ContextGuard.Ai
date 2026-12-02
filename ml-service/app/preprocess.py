import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
RT_PREFIX_RE = re.compile(r"^\s*RT\s*:?\s*", re.IGNORECASE)
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
WHITESPACE_RE = re.compile(r"\s+")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")

# High-frequency Romanized Hindi cues to separate Hinglish from pure English
HINGLISH_MARKERS = {
    "hai", "hain", "nahi", "nahin", "kya", "kyu", "kyun", "tum", "aap", "mera",
    "meri", "tera", "teri", "bhai", "behen", "desh", "sarkar", "log", "sab",
    "kuch", "kar", "karo", "raha", "rahi", "rahe", "mat", "bhi", "yeh", "woh",
    "mein", "aur", "toh", "jhoot", "jhooth", "bakwas", "pagal", "ganda", "saala",
    "deshdrohi", "neta", "bharat", "hindustan", "dharma", "paisa", "kaun", "kaise",
}

ScriptType = Literal["devanagari", "code_mixed_hinglish", "pure_english", "other"]


@dataclass(frozen=True)
class PreprocessedText:
    cleaned: str
    script_type: ScriptType


def clean_text_production(raw_text: str) -> str:
    """Debiased text_production normalizer matching Stage 4 training input."""
    text = unicodedata.normalize("NFC", raw_text or "")
    text = ZERO_WIDTH_RE.sub("", text)
    text = RT_PREFIX_RE.sub("", text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    # Keep hashtag word content without '#' symbol
    text = text.replace("#", " ")
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def detect_script(cleaned_text: str) -> ScriptType:
    dev_chars = len(DEVANAGARI_RE.findall(cleaned_text))
    latin_words = [w.lower() for w in LATIN_WORD_RE.findall(cleaned_text)]
    latin_chars = sum(len(w) for w in latin_words)
    total_alpha = dev_chars + latin_chars

    if total_alpha == 0:
        return "other"

    dev_ratio = dev_chars / total_alpha
    if dev_ratio >= 0.60:
        return "devanagari"
    if dev_chars > 0:
        return "code_mixed_hinglish"

    # Zero Devanagari: distinguish Romanized Hinglish from pure English
    hinglish_hits = sum(1 for w in latin_words if w in HINGLISH_MARKERS)
    if hinglish_hits >= 2 or (len(latin_words) <= 5 and hinglish_hits >= 1):
        return "code_mixed_hinglish"
    return "pure_english"


def preprocess_post(raw_text: str) -> PreprocessedText:
    cleaned = clean_text_production(raw_text)
    script = detect_script(cleaned)
    return PreprocessedText(cleaned=cleaned, script_type=script)