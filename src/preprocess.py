"""
Text Preprocessing & Feature Extraction Module
Handles cleaning, tokenization, stopword removal, lemmatization, and TF-IDF vectorization.
"""
import os
import re
import string

import nltk
from sklearn.feature_extraction.text import TfidfVectorizer

# Add custom NLTK data paths (for Render deployment)
_nltk_data_dir = os.environ.get("NLTK_DATA", "/opt/render/nltk_data")
if _nltk_data_dir not in nltk.data.path:
    nltk.data.path.append(_nltk_data_dir)

# Ensure required NLTK data is available
for resource in ["stopwords", "wordnet"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


class TextPreprocessor:
    """Clean and normalize review text."""

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

    def clean(self, text: str) -> str:
        """Full preprocessing pipeline for a single review."""
        # Lowercase
        text = text.lower()

        # Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", text)

        # Remove URLs
        text = re.sub(r"http\S+|www\.\S+", " ", text)

        # Remove numbers
        text = re.sub(r"\d+", " ", text)

        # Remove punctuation
        text = text.translate(str.maketrans("", "", string.punctuation))

        # Tokenize, remove stopwords, lemmatize
        tokens = text.split()
        tokens = [
            self.lemmatizer.lemmatize(t)
            for t in tokens
            if t not in self.stop_words and len(t) > 2
        ]

        return " ".join(tokens)

    def clean_batch(self, texts) -> list:
        """Clean a list/series of texts."""
        return [self.clean(str(t)) for t in texts]


def build_tfidf_vectorizer(max_features=5000, ngram_range=(1, 2)):
    """Create a TF-IDF vectorizer with sensible defaults."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
    )
