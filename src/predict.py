"""
Prediction Module
Loads the trained SVM model and vectorizer, exposes a prediction function.
"""

import os
import sys

import joblib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocess import TextPreprocessor

# --- Paths ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "svm_model.joblib")
VECTORIZER_PATH = os.path.join(PROJECT_ROOT, "models", "tfidf_vectorizer.joblib")


class ReviewPredictor:
    """Loads trained model and provides prediction interface."""

    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run `python src/train_model.py` first."
            )

        self.model = joblib.load(MODEL_PATH)
        self.vectorizer = joblib.load(VECTORIZER_PATH)
        self.preprocessor = TextPreprocessor()

    def predict(self, review_text: str) -> dict:
        """
        Predict whether a review is genuine or fake.

        Returns:
            dict with keys: label, confidence, raw_score
        """
        # Preprocess
        cleaned = self.preprocessor.clean(review_text)

        # Vectorize
        features = self.vectorizer.transform([cleaned])

        # Predict
        decision = self.model.decision_function(features)[0]
        prediction = self.model.predict(features)[0]

        # Convert decision function to a confidence percentage (sigmoid-like)
        confidence = 1 / (1 + np.exp(-abs(decision)))
        confidence_pct = round(confidence * 100, 1)

        label = "Fake" if prediction == 1 else "Genuine"

        return {
            "label": label,
            "confidence": confidence_pct,
            "raw_score": round(float(decision), 4),
        }


if __name__ == "__main__":
    predictor = ReviewPredictor()

    test_reviews = [
        "This laptop is decent. Battery lasts about 6 hours which is okay for the price. Build feels a bit cheap though. 3.5/5.",
        "BEST PRODUCT EVER!!! BUY NOW!!! AMAZING INCREDIBLE PERFECT 5 STARS!!! CHANGED MY LIFE FOREVER!!!",
        "Works well for what I need. Nothing special but gets the job done. Wish it came in more colors.",
    ]

    print("\n--- Test Predictions ---\n")
    for review in test_reviews:
        result = predictor.predict(review)
        print(f"Review: {review[:80]}...")
        print(f"  → {result['label']} (Confidence: {result['confidence']}%)\n")
