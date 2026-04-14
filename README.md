# 🛡️ Fake Review Detector — SVM-Based Machine Learning Project

Detect fake/deceptive online reviews using a **Support Vector Machine (SVM)** classifier. Includes a complete ML pipeline and a Flask web interface for live predictions.

## 🏗️ Project Structure

```
void-equinox/
├── app.py                  # Flask web application
├── requirements.txt        # Python dependencies
├── data/
│   └── generate_dataset.py # Synthetic dataset generator
├── src/
│   ├── preprocess.py       # Text preprocessing & TF-IDF
│   ├── train_model.py      # SVM training & evaluation
│   └── predict.py          # Prediction utilities
├── models/                 # Saved model & vectorizer (auto-generated)
├── templates/
│   └── index.html          # Web UI template
└── static/
    └── style.css           # UI styles
```

## ⚙️ Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK data (one-time)
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"

# 3. Generate the dataset
python data/generate_dataset.py

# 4. Train the SVM model
python src/train_model.py

# 5. Launch the web app
python app.py
```

Then open **http://localhost:5000** in your browser.

## 📊 How It Works

1. **Dataset** — A synthetic labeled dataset of genuine and fake reviews is generated.
2. **Preprocessing** — Reviews are cleaned, lowercased, lemmatized, and stopwords are removed.
3. **Feature Extraction** — TF-IDF (Term Frequency-Inverse Document Frequency) converts text to numerical vectors.
4. **SVM Classifier** — A linear-kernel SVM is trained on the TF-IDF features.
5. **Prediction** — New reviews are preprocessed, vectorized, and classified as Genuine or Fake with a confidence score.

## 🧪 Model Evaluation

After training, the console prints:
- **Classification Report** (precision, recall, F1-score)
- **Confusion Matrix**
- **Overall Accuracy**

## 🖥️ Web Interface

Paste any product review into the text box, hit **Analyze**, and get an instant verdict with a confidence percentage.

## 📜 License

MIT License — free for academic and personal use.
