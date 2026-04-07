"""
Credit Card Fraud Detection - Training Pipeline
Author: [Your Name]
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_recall_curve, average_precision_score
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def load_data(path="data/creditcard.csv"):
    print("📦 Loading data...")
    df = pd.read_csv(path)
    print(f"   Shape: {df.shape}")
    print(f"   Fraud %: {df['Class'].mean()*100:.4f}%")
    return df


# ─────────────────────────────────────────────
# 2. PREPROCESS
# ─────────────────────────────────────────────
def preprocess(df):
    print("\n🔧 Preprocessing...")

    # Scale Amount and Time (V1–V28 are already PCA-transformed)
    scaler = StandardScaler()
    df["Amount_Scaled"] = scaler.fit_transform(df[["Amount"]])
    df["Time_Scaled"]   = scaler.fit_transform(df[["Time"]])
    df.drop(["Amount", "Time"], axis=1, inplace=True)

    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y, scaler


# ─────────────────────────────────────────────
# 3. HANDLE IMBALANCE WITH SMOTE
# ─────────────────────────────────────────────
def apply_smote(X_train, y_train):
    print("\n⚖️  Applying SMOTE to balance classes...")
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"   Before: {y_train.value_counts().to_dict()}")
    print(f"   After : {pd.Series(y_res).value_counts().to_dict()}")
    return X_res, y_res


# ─────────────────────────────────────────────
# 4. TRAIN MODELS
# ─────────────────────────────────────────────
def train_models(X_train, y_train):
    print("\n🚀 Training models...")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost":             xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss",
                                                  random_state=42, n_jobs=-1),
    }

    trained = {}
    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train, y_train)
        trained[name] = model

    return trained


# ─────────────────────────────────────────────
# 5. EVALUATE
# ─────────────────────────────────────────────
def evaluate(models, X_test, y_test):
    print("\n📊 Evaluation Results")
    print("=" * 60)

    results = {}
    for name, model in models.items():
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        roc_auc = roc_auc_score(y_test, y_proba)
        avg_pr  = average_precision_score(y_test, y_proba)

        print(f"\n🔹 {name}")
        print(f"   ROC-AUC  : {roc_auc:.4f}")
        print(f"   Avg PR   : {avg_pr:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

        results[name] = {"roc_auc": roc_auc, "avg_pr": avg_pr, "model": model}

    return results


# ─────────────────────────────────────────────
# 6. PLOTS
# ─────────────────────────────────────────────
def plot_confusion_matrix(model, X_test, y_test, name="XGBoost"):
    os.makedirs("outputs", exist_ok=True)
    cm = confusion_matrix(y_test, model.predict(X_test))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legit", "Fraud"],
                yticklabels=["Legit", "Fraud"])
    plt.title(f"Confusion Matrix — {name}")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"outputs/confusion_matrix_{name.replace(' ','_')}.png", dpi=150)
    plt.close()
    print(f"   Saved confusion matrix for {name}")


def plot_precision_recall(models_dict, X_test, y_test):
    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(8, 6))
    for name, info in models_dict.items():
        proba = info["model"].predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, proba)
        plt.plot(recall, precision, label=f"{name} (AP={info['avg_pr']:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(); plt.tight_layout()
    plt.savefig("outputs/precision_recall_curve.png", dpi=150)
    plt.close()
    print("   Saved precision-recall curve")


# ─────────────────────────────────────────────
# 7. SAVE BEST MODEL
# ─────────────────────────────────────────────
def save_best_model(results):
    os.makedirs("models", exist_ok=True)
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = results[best_name]["model"]
    joblib.dump(best_model, "models/best_model.pkl")
    print(f"\n✅ Best model: {best_name} (ROC-AUC: {results[best_name]['roc_auc']:.4f})")
    print("   Saved to models/best_model.pkl")
    return best_model


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    X, y, scaler = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    X_train_res, y_train_res = apply_smote(X_train, y_train)

    models    = train_models(X_train_res, y_train_res)
    results   = evaluate(models, X_test, y_test)

    print("\n📈 Generating plots...")
    plot_precision_recall(results, X_test, y_test)
    for name, info in results.items():
        plot_confusion_matrix(info["model"], X_test, y_test, name)

    save_best_model(results)

    # Save scaler too
    joblib.dump(scaler, "models/scaler.pkl")
    print("\n🎉 Training complete!")
