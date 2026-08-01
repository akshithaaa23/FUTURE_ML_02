"""
predict.py
----------
Load the trained models and classify NEW, unseen support tickets:
returns both a category and a priority level.

Usage:
    python3 src/predict.py "My card was charged twice and I need this fixed ASAP!"

Or import and call `classify_ticket(text)` from other code / a Flask API /
a helpdesk integration.
"""

import os
import sys
import joblib

from text_cleaning import clean_text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

_category_model = None
_category_vectorizer = None
_priority_model = None
_priority_vectorizer = None


def _load_models():
    global _category_model, _category_vectorizer, _priority_model, _priority_vectorizer
    if _category_model is None:
        _category_model = joblib.load(os.path.join(MODELS_DIR, "category_model.joblib"))
        _category_vectorizer = joblib.load(os.path.join(MODELS_DIR, "category_vectorizer.joblib"))
        _priority_model = joblib.load(os.path.join(MODELS_DIR, "priority_model.joblib"))
        _priority_vectorizer = joblib.load(os.path.join(MODELS_DIR, "priority_vectorizer.joblib"))


def classify_ticket(raw_text: str) -> dict:
    """
    Takes raw ticket text and returns a dict with predicted category,
    predicted priority, and the cleaned text used for prediction.
    """
    _load_models()
    cleaned = clean_text(raw_text)

    cat_features = _category_vectorizer.transform([cleaned])
    category = _category_model.predict(cat_features)[0]

    pri_features = _priority_vectorizer.transform([cleaned])
    priority = _priority_model.predict(pri_features)[0]

    return {
        "ticket_text": raw_text,
        "cleaned_text": cleaned,
        "predicted_category": category,
        "predicted_priority": priority,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sample_texts = [" ".join(sys.argv[1:])]
    else:
        sample_texts = [
            "Production is completely down, our customers can't check out, we need this fixed ASAP!",
            "Just wondering if the Pro plan includes API access, no rush at all.",
            "I was charged twice this month for my subscription, please refund the extra amount.",
            "I forgot my password and cannot log in, this is somewhat urgent since I have a meeting.",
        ]

    for text in sample_texts:
        result = classify_ticket(text)
        print("\nTicket   :", result["ticket_text"])
        print("Category :", result["predicted_category"])
        print("Priority :", result["predicted_priority"])
