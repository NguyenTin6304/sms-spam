import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class BehaviorFeatures(BaseEstimator, TransformerMixin):
    """
    Trích xuất các đặc trưng hành vi của tin nhắn SMS.
    Mỗi tin => 1 vector số gồm:
    [len_chars, len_words, num_digits, num_upper, num_exclam,
     has_url, has_phone, has_keyword]
    """

    def __init__(self):
        self.url_pattern = re.compile(r"(http[s]?://|www\.)", re.IGNORECASE)
        self.phone_pattern = re.compile(r"\d{3,}")
        self.spam_keywords = [
            "free", "win", "winner", "prize", "cash", "urgent",
            "claim", "now", "call", "text", "offer"
        ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # X là list/array các chuỗi tin nhắn
        features = []
        for text in X:
            if not isinstance(text, str):
                text = "" if text is None else str(text)

            length_chars = len(text)
            tokens = text.split()
            length_words = len(tokens)
            num_digits = sum(ch.isdigit() for ch in text)
            num_upper = sum(ch.isupper() for ch in text)
            num_exclam = text.count("!")
            has_url = int(bool(self.url_pattern.search(text)))
            has_phone = int(bool(self.phone_pattern.search(text)))
            lower = text.lower()
            has_keyword = int(any(kw in lower for kw in self.spam_keywords))

            features.append([
                length_chars,
                length_words,
                num_digits,
                num_upper,
                num_exclam,
                has_url,
                has_phone,
                has_keyword,
            ])

        return np.array(features, dtype=float)
