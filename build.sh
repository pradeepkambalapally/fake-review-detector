#!/usr/bin/env bash
set -e

echo "=== Installing dependencies ==="
pip install -r requirements.txt

echo "=== Downloading NLTK data ==="
python -c "import nltk; nltk.download('stopwords', download_dir='/opt/render/nltk_data'); nltk.download('wordnet', download_dir='/opt/render/nltk_data')"

echo "=== Generating dataset ==="
python data/generate_dataset.py

echo "=== Training SVM model ==="
python src/train_model.py

echo "=== Build complete ==="
