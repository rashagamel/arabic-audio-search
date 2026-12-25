"""Single source of truth for Arabic text normalization."""
import re

_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u0640]")
_NON_WORD = re.compile(r"[^\w\s]|_")
_TABLE = str.maketrans("أإآٱةىئؤ٠١٢٣٤٥٦٧٨٩", "ااااهييو0123456789")


def normalize_arabic(text: str) -> str:
    """Strip diacritics/tatweel/punctuation, unify letter variants, lowercase."""
    if not text:
        return ""
    text = _DIACRITICS.sub("", text).translate(_TABLE)
    text = _NON_WORD.sub(" ", text)
    return " ".join(text.split()).lower()
