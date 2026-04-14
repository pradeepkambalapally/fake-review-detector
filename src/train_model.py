"""
SVM Model Training & Evaluation
Trains a linear SVM on TF-IDF features and saves the model artifacts.
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

# Add project root to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocess import TextPreprocessor, build_tfidf_vectorizer

# --- Paths ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "reviews.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "svm_model.joblib")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")


def train():
    """Full training pipeline."""

    # --- 1. Load Data ---
    print("=" * 60)
    print("  FAKE REVIEW DETECTOR — SVM TRAINING")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        print(f"\n[✗] Dataset not found at: {DATA_PATH}")
        print("    Run `python data/generate_dataset.py` first.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"\n[1/5] Loaded dataset: {len(df)} reviews")
    print(f"      Label distribution:\n{df['label'].value_counts().to_string()}")

    # --- 2. Preprocess ---
    print("\n[2/5] Preprocessing text...")
    preprocessor = TextPreprocessor()
    df["clean_review"] = preprocessor.clean_batch(df["review"])

    # --- 3. TF-IDF Vectorization ---
    print("[3/5] Extracting TF-IDF features...")
    vectorizer = build_tfidf_vectorizer(max_features=5000, ngram_range=(1, 2))

    X = vectorizer.fit_transform(df["clean_review"])
    y = (df["label"] == "fake").astype(int).values  # 1 = fake, 0 = genuine

    print(f"      Feature matrix shape: {X.shape}")

    # --- 4. Train / Test Split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

    # --- 5. Train SVM ---
    print("\n[4/5] Training Linear SVM...")
    model = LinearSVC(
        C=1.0,
        max_iter=10000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    # --- 6. Evaluate ---
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=["Genuine", "Fake"]
    )
    cm = confusion_matrix(y_test, y_pred)

    print("\n[5/5] Evaluation Results")
    print("-" * 60)
    print(f"  Accuracy: {accuracy:.4f} ({accuracy * 100:.1f}%)")
    print(f"\n  Classification Report:\n{report}")
    print(f"  Confusion Matrix:")
    print(f"                Predicted Genuine  Predicted Fake")
    print(f"  Actual Genuine       {cm[0][0]:>5}          {cm[0][1]:>5}")
    print(f"  Actual Fake          {cm[1][0]:>5}          {cm[1][1]:>5}")

    # --- 7. Save Model ---
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\n[✓] Model saved to:      {MODEL_PATH}")
    print(f"[✓] Vectorizer saved to: {VECTORIZER_PATH}")
    print("=" * 60)

    return model, vectorizer, accuracy


if __name__ == "__main__":
    train()
