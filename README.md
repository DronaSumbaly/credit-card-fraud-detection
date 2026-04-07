# 🔍 Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![ML](https://img.shields.io/badge/ML-XGBoost%20%7C%20RandomForest%20%7C%20LR-orange)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red?logo=streamlit)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DronaSumbaly/credit-card-fraud-detection/blob/main/notebooks/fraud_detection.ipynb)

> A machine learning pipeline to detect fraudulent credit card transactions — built as a BTech 3rd Year Mini Project.

---

## 📌 Problem Statement

Credit card fraud causes **billions in financial losses** every year. The challenge is that fraud transactions make up only **0.17%** of all transactions — a classic class imbalance problem. The goal is to build a model that flags fraud with high precision and recall, minimizing both false positives (blocking legit transactions) and false negatives (missing fraud).

---

## 📂 Project Structure

```
fraud-detection/
│
├── data/                   ← Place creditcard.csv here (from Kaggle)
├── src/
│   ├── eda.py              ← Exploratory Data Analysis
│   └── train.py            ← Full training pipeline
├── app/
│   └── app.py              ← Streamlit web app
├── models/                 ← Saved model (generated after training)
├── outputs/                ← Plots and charts (generated after running)
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
- Go to [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Download `creditcard.csv` and place it in the `data/` folder

### 4. Run EDA
```bash
python src/eda.py
```

### 5. Train models
```bash
python src/train.py
```

### 6. Launch the app
```bash
streamlit run app/app.py
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Rows | 284,807 transactions |
| Fraud cases | 492 (0.17%) |
| Features | V1–V28 (PCA), Time, Amount |
| Target | `Class` — 0 = Legit, 1 = Fraud |

---

## ⚙️ ML Pipeline

```
Raw Data
   ↓
EDA (class imbalance, feature distributions, correlations)
   ↓
Preprocessing (scale Amount & Time)
   ↓
Train/Test Split (80/20, stratified)
   ↓
SMOTE (oversample minority fraud class)
   ↓
Model Training:
  ├── Logistic Regression (baseline)
  ├── Random Forest
  └── XGBoost ← Best model
   ↓
Evaluation (ROC-AUC, PR-AUC, Confusion Matrix)
   ↓
Save best model → Streamlit App
```

---

## 🤖 Models & Results

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | ~0.97 | ~0.71 |
| Random Forest | ~0.99 | ~0.87 |
| **XGBoost** | **~0.999** | **~0.90** |

> **Why PR-AUC over Accuracy?** With 99.83% legit transactions, even a model predicting "always legit" gets 99.83% accuracy — useless. Precision-Recall AUC focuses on how well the model handles the minority fraud class.

---

## 🧠 Key Concepts Covered

- **Class Imbalance** — handled with SMOTE (Synthetic Minority Oversampling Technique)
- **Feature Scaling** — StandardScaler on Amount and Time
- **Evaluation Metrics** — Precision, Recall, F1, ROC-AUC, PR-AUC
- **Ensemble Models** — Random Forest and XGBoost
- **Model Persistence** — joblib for saving and loading models
- **Deployment** — Interactive Streamlit app

---

## 📸 Screenshots

| EDA | Results |
|---|---|
| Class distribution, amount plots | Confusion matrix, PR curves |

*(Run the scripts to generate plots in `outputs/`)*

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Scikit-learn** — preprocessing, models, metrics
- **XGBoost** — gradient boosting
- **imbalanced-learn** — SMOTE
- **Pandas / NumPy** — data handling
- **Matplotlib / Seaborn** — EDA plots
- **Plotly** — interactive charts in app
- **Streamlit** — web app deployment

---

## 👨‍🎓 Author

**Drona Sumbaly**
BTech CSE/AIML — 3rd Year

- GitHub: [DronaSumbaly](https://github.com/DronaSumbaly)

---

## 📄 License

MIT License — free to use and modify.

---

## ⭐ If this helped you, give it a star!
