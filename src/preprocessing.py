"""Text cleaning shared by the notebook and the saved model."""
import re


def normalize_text(text):
    """Lowercase and replace URLs, money amounts and long numbers with tokens."""
    text = text.lower()
    text = re.sub(r"(https?://\S+|www\.\S+)", " urltoken ", text)
    text = re.sub(r"[£$€]\s?\d[\d,.]*", " moneytoken ", text)
    text = re.sub(r"\b\d{5,}\b", " numtoken ", text)
    return text
