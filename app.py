"""
Flask Web Application — Fake Review Detector
Provides a web UI for submitting reviews and seeing SVM predictions.
"""

import os
import sys

from flask import Flask, render_template, request, jsonify

sys.path.insert(0, os.path.dirname(__file__))

from src.predict import ReviewPredictor

app = Flask(__name__)

# Load model at startup
predictor = None


def get_predictor():
    global predictor
    if predictor is None:
        predictor = ReviewPredictor()
    return predictor


@app.route("/")
def index():
    """Render the main page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Accept a review and return the prediction."""
    data = request.get_json()

    if not data or "review" not in data:
        return jsonify({"error": "No review text provided."}), 400

    review_text = data["review"].strip()
    if not review_text:
        return jsonify({"error": "Review text is empty."}), 400

    try:
        result = get_predictor().predict(review_text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # Pre-load the model
    print("[*] Loading SVM model...")
    get_predictor()
    print("[✓] Model loaded. Starting server...")
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
