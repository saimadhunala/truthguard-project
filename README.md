# 🛡️ TruthGuard — Agent-Based Misinformation Detection Framework

An intelligent, multi-agent system for detecting and controlling misinformation
in news articles and social media posts. Built with Python, scikit-learn, and Streamlit.

---

## 🏗️ Architecture

```
project/
│── app.py                  # Streamlit dashboard (main UI)
│── model.py                # Model training script
│── agents/
│     ├── __init__.py
│     ├── data_agent.py     # Loads & validates dataset
│     ├── preprocess_agent.py  # Cleans and normalizes text
│     ├── detection_agent.py   # ML inference (TF-IDF + LR)
│     └── alert_agent.py    # Risk scoring & alerts
│── dataset/
│     └── fake_news.csv     # Sample labeled dataset
│── models/                 # Saved model artifacts (auto-created)
│     ├── model.pkl
│     ├── vectorizer.pkl
│     └── stats.pkl
│── utils/
│     ├── __init__.py
│     └── helpers.py        # Shared utilities
│── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python model.py
```

This will:
- Load and validate the dataset via `DataCollectionAgent`
- Clean text via `PreprocessingAgent`
- Train TF-IDF + Logistic Regression via scikit-learn
- Save `model.pkl`, `vectorizer.pkl`, and `stats.pkl` to `models/`
- Print accuracy and classification report

### 3. Launch the Streamlit dashboard

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501`

---

## 🤖 Agent Pipeline

| Agent | Role |
|-------|------|
| **DataCollectionAgent** | Loads CSV, validates columns, normalizes labels |
| **PreprocessingAgent** | Lowercases, removes URLs/HTML/punctuation/stopwords |
| **DetectionAgent** | Loads trained model, runs TF-IDF vectorization + LR prediction |
| **AlertAgent** | Translates prediction into risk level, message, recommendation |

---

## 🧠 ML Model Details

- **Vectorizer**: TF-IDF with 10,000 features, unigrams + bigrams, sublinear TF scaling
- **Classifier**: Logistic Regression (LBFGS solver, balanced class weights)
- **Output**: Binary label (FAKE / REAL) + probability scores for both classes
- **Confidence Thresholds**:
  - ≥ 85% → HIGH / TRUSTED
  - ≥ 65% → MEDIUM / LIKELY REAL
  - < 65% → UNCERTAIN

---

## 📊 Dashboard Features

- **Analyze Content tab**: Paste any news text and click Analyze
- **Example buttons**: Quickly test with pre-loaded fake/real examples
- **Probability bars**: Visual breakdown of FAKE vs REAL confidence
- **Risk Level**: Categorized assessment (HIGH / MEDIUM / UNCERTAIN)
- **Recommendation**: Actionable advice based on result
- **Model Info tab**: Training stats, per-class metrics (precision/recall/F1)
- **Sidebar**: Live agent status, dataset stats, model accuracy

---

## 📁 Dataset Format

The `dataset/fake_news.csv` file requires these columns:

```
title,text,label
"Article Title","Full article text here","FAKE"
"Another Title","More text here","REAL"
```

To use a larger dataset:
1. Download [LIAR Dataset](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip) or [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet)
2. Reformat to match the CSV schema above
3. Replace `dataset/fake_news.csv`
4. Re-run `python model.py`

---

## 🔧 Configuration

Edit `agents/alert_agent.py` to adjust thresholds:

```python
THRESHOLD_HIGH = 0.85    # Confidence for HIGH risk label
THRESHOLD_MEDIUM = 0.65  # Confidence for MEDIUM risk label
```

Edit `model.py` to change model parameters:

```python
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), ...)
model = LogisticRegression(C=1.0, max_iter=1000, ...)
```

---

## 📋 Requirements

```
streamlit>=1.32.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
```

Python 3.9+ recommended.

---

## ⚠️ Limitations

This system is a **demonstration** of agent-based architecture. The sample dataset
contains 51 labeled examples. For production use:

- Train on larger datasets (LIAR: 12,836 samples; FakeNewsNet: 20,000+)
- Consider transformer-based models (BERT, RoBERTa) for better accuracy
- Add source credibility checking via external APIs
- Implement feedback loop for continuous model improvement

---

## 📄 License

MIT License — Free to use, modify, and distribute.
