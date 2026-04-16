"""
model.py — Model Training Script
=================================
Trains a TF-IDF + Logistic Regression pipeline on the fake news
dataset and saves the model/vectorizer to the models/ directory.

Run this ONCE before launching the Streamlit app:
    python model.py
"""

import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Local imports
import sys
sys.path.insert(0, os.path.dirname(__file__))
from agents.data_agent import DataCollectionAgent
from agents.preprocess_agent import PreprocessingAgent


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "fake_news.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
STATS_PATH = os.path.join(MODEL_DIR, "stats.pkl")


def train():
    """Full training pipeline: load → clean → vectorize → train → evaluate → save."""

    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── Stage 1: Data Collection Agent ────────────────────────────────────────
    print("\n" + "="*55)
    print("  MISINFORMATION DETECTOR — MODEL TRAINING")
    print("="*55)
    print("\n[Stage 1] Data Collection Agent running...")
    data_agent = DataCollectionAgent(DATASET_PATH)
    df = data_agent.load_data()
    stats = data_agent.get_stats()
    print(f"  • Total samples : {stats['total']}")
    print(f"  • FAKE samples  : {stats['fake']}")
    print(f"  • REAL samples  : {stats['real']}")

    # ── Stage 2: Preprocessing Agent ──────────────────────────────────────────
    print("\n[Stage 2] Preprocessing Agent running...")
    preprocess_agent = PreprocessingAgent(remove_stopwords=True)
    df["clean_text"] = preprocess_agent.clean_series(df["text"].tolist())

    # Drop empty cleaned texts
    df = df[df["clean_text"].str.len() > 10]
    print(f"  • Samples after cleaning: {len(df)}")

    # ── Stage 3: Train/Test Split ──────────────────────────────────────────────
    print("\n[Stage 3] Splitting dataset (80% train / 20% test)...")
    X = df["clean_text"]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  • Train samples : {len(X_train)}")
    print(f"  • Test samples  : {len(X_test)}")

    # ── Stage 4: TF-IDF Vectorizer ────────────────────────────────────────────
    print("\n[Stage 4] Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=10000,    # top 10k features
        ngram_range=(1, 2),    # unigrams + bigrams
        sublinear_tf=True,     # apply log normalization
        min_df=1,              # include rare terms (small dataset)
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(f"  • Vocabulary size: {len(vectorizer.vocabulary_)}")

    # ── Stage 5: Train Logistic Regression ────────────────────────────────────
    print("\n[Stage 5] Training Logistic Regression model...")
    model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        class_weight="balanced",  # handles class imbalance
        random_state=42,
    )
    model.fit(X_train_vec, y_train)
    print("  • Training complete.")

    # ── Stage 6: Evaluate ─────────────────────────────────────────────────────
    print("\n[Stage 6] Evaluating model on test set...")
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=["FAKE", "REAL"])

    print(f"\n  ✅ Test Accuracy : {accuracy * 100:.2f}%")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"  Confusion Matrix:\n{cm}")

    # ── Stage 7: Save Artifacts ───────────────────────────────────────────────
    print("\n[Stage 7] Saving model artifacts...")
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    # Save stats for display in app
    training_stats = {
        "accuracy": round(accuracy * 100, 2),
        "total_samples": stats["total"],
        "fake_samples": stats["fake"],
        "real_samples": stats["real"],
        "vocab_size": len(vectorizer.vocabulary_),
        "classification_report": report,
        "model_type": "Logistic Regression + TF-IDF",
    }
    with open(STATS_PATH, "wb") as f:
        pickle.dump(training_stats, f)

    print(f"  • Model saved     → {MODEL_PATH}")
    print(f"  • Vectorizer saved → {VECTORIZER_PATH}")
    print(f"  • Stats saved      → {STATS_PATH}")
    print("\n" + "="*55)
    print("  TRAINING COMPLETE — Run: streamlit run app.py")
    print("="*55 + "\n")

    return training_stats


if __name__ == "__main__":
    train()
