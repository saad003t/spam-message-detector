import re


def normalize_text(text):
    """Lowercase and remove punctuation and symbols."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    return re.sub(r"[^a-z0-9\s]", "", text)
