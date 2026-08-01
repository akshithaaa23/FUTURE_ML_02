"""
text_cleaning.py
-----------------
Text preprocessing utilities for support tickets:
    - lowercasing
    - punctuation / digit handling
    - tokenization
    - stopword removal
    - lemmatization

This is the first stage of the pipeline: raw ticket text -> clean tokens
-> a single cleaned string ready for TF-IDF vectorization.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

for pkg in ["stopwords", "punkt", "punkt_tab", "wordnet"]:
    try:
        nltk.data.find(pkg)
    except LookupError:
        nltk.download(pkg, quiet=True)

STOPWORDS = set(stopwords.words("english"))
# Keep a few negation / urgency-relevant words that are useful signals
# for priority prediction, even though they're normally stripped.
KEEP_WORDS = {"not", "no", "never", "asap", "now", "immediately"}
STOPWORDS = STOPWORDS - KEEP_WORDS

LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Full cleaning pipeline: returns a cleaned, space-joined string."""
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs and emails (common noise in real tickets)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)

    # 3. Remove currency/amount tokens but keep a normalized placeholder
    #    (amount itself rarely matters for category/priority, but its
    #    presence can be a signal for Billing)
    text = re.sub(r"\$\d+(\.\d+)?", " amount ", text)

    # 4. Remove punctuation and digits, keep letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # 5. Collapse extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # 6. Tokenize
    tokens = word_tokenize(text)

    # 7. Remove stopwords + very short tokens
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]

    # 8. Lemmatize
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    return " ".join(tokens)


if __name__ == "__main__":
    sample = "Hi team, I was charged $49.00 TWICE for my Pro plan!! This is URGENT, please help ASAP at support@example.com"
    print("RAW  :", sample)
    print("CLEAN:", clean_text(sample))
