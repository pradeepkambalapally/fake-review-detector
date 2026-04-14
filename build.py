"""
Build script for Render deployment.
Generates the dataset and trains the model during the build phase.
"""

import os
import sys
import subprocess

def main():
    print("=" * 50)
    print("  RENDER BUILD SCRIPT")
    print("=" * 50)

    # Install dependencies
    print("\n[1/3] Installing dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

    # Download NLTK data
    print("\n[2/3] Downloading NLTK data...")
    import nltk
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)

    # Generate dataset
    print("\n[3/3] Generating dataset & training model...")
    subprocess.check_call([sys.executable, "data/generate_dataset.py"])
    subprocess.check_call([sys.executable, "src/train_model.py"])

    print("\n[✓] Build complete!")

if __name__ == "__main__":
    main()
