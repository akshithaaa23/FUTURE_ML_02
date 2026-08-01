"""
train_and_evaluate.py
----------------------
End-to-end pipeline:
    1. Load ticket data
    2. Clean text (src.text_cleaning)
    3. Vectorize with TF-IDF
    4. Train + compare multiple classifiers for:
         a) CATEGORY  (Billing / Technical Issue / Account / General Query)
         b) PRIORITY  (High / Medium / Low)
    5. Evaluate with accuracy, precision, recall, F1, confusion matrices
    6. Save the best models + vectorizers to /models
    7. Save evaluation artifacts (metrics, plots) to /outputs

Run:
    python3 src/train_and_evaluate.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

from text_cleaning import clean_text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "tickets.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} tickets.")
    df["clean_text"] = df["ticket_text"].apply(clean_text)
    return df


def get_candidate_models():
    """Models we compare for each classification task."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE),
    }


def evaluate_model(name, model, X_test, y_test, labels, task_name):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(y_test, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print(f"\n--- {task_name} | Model: {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision (weighted): {precision:.4f}")
    print(f"Recall    (weighted): {recall:.4f}")
    print(f"F1-score  (weighted): {f1:.4f}")
    print(report)

    return {
        "model_name": name,
        "accuracy": acc,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_pred": y_pred,
    }


def plot_confusion_matrix(cm, labels, title, filepath):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()


def run_task(df, target_col, task_name, model_prefix):
    print("\n" + "=" * 70)
    print(f"TASK: {task_name}  (target = '{target_col}')")
    print("=" * 70)

    X = df["clean_text"]
    y = df[target_col]
    labels = sorted(y.unique())

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    results = {}
    for name, model in get_candidate_models().items():
        model.fit(X_train, y_train)
        results[name] = evaluate_model(name, model, X_test, y_test, labels, task_name)
        results[name]["model_obj"] = model

    # Pick best model by weighted F1
    best_name = max(results, key=lambda n: results[n]["f1_weighted"])
    best = results[best_name]
    print(f"\n>>> Best model for {task_name}: {best_name} (F1 weighted = {best['f1_weighted']:.4f})")

    # Save confusion matrix plot for the best model
    cm_path = os.path.join(OUTPUTS_DIR, f"confusion_matrix_{model_prefix}.png")
    plot_confusion_matrix(best["confusion_matrix"], labels, f"{task_name} - Confusion Matrix ({best_name})", cm_path)

    # Save model comparison bar chart
    comp_df = pd.DataFrame({
        n: {"Accuracy": r["accuracy"], "Precision": r["precision_weighted"],
            "Recall": r["recall_weighted"], "F1": r["f1_weighted"]}
        for n, r in results.items()
    }).T
    comp_df.plot(kind="bar", figsize=(8, 5), ylim=(0, 1))
    plt.title(f"{task_name}: Model Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, f"model_comparison_{model_prefix}.png"), dpi=150)
    plt.close()

    # Persist best model + vectorizer + metrics
    joblib.dump(best["model_obj"], os.path.join(MODELS_DIR, f"{model_prefix}_model.joblib"))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, f"{model_prefix}_vectorizer.joblib"))

    metrics_summary = {
        "task": task_name,
        "best_model": best_name,
        "labels": labels,
        "all_models": {
            n: {"accuracy": r["accuracy"], "precision_weighted": r["precision_weighted"],
                "recall_weighted": r["recall_weighted"], "f1_weighted": r["f1_weighted"]}
            for n, r in results.items()
        },
        "best_model_classification_report": best["classification_report"],
    }
    with open(os.path.join(OUTPUTS_DIR, f"metrics_{model_prefix}.json"), "w") as f:
        json.dump(metrics_summary, f, indent=2)

    return metrics_summary


def main():
    df = load_data()

    category_metrics = run_task(df, "category", "Category Classification", "category")
    priority_metrics = run_task(df, "priority", "Priority Prediction", "priority")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Category model  -> best: {category_metrics['best_model']}")
    print(f"Priority model  -> best: {priority_metrics['best_model']}")
    print(f"Models saved to: {MODELS_DIR}")
    print(f"Reports/plots saved to: {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
