"""
Exploratory Data Analysis — Credit Card Fraud Detection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/creditcard.csv")

# ── 1. Class Distribution ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

counts = df["Class"].value_counts()
axes[0].bar(["Legit (0)", "Fraud (1)"], counts.values,
            color=["#3b82f6", "#ef4444"], edgecolor="white", linewidth=1.5)
axes[0].set_title("Class Distribution (Raw Count)", fontsize=13)
axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 50, f"{v:,}", ha="center", fontsize=11)

axes[1].pie(counts.values, labels=["Legit", "Fraud"],
            autopct="%1.3f%%", colors=["#3b82f6", "#ef4444"],
            startangle=90, wedgeprops={"edgecolor": "white"})
axes[1].set_title("Class Proportion", fontsize=13)

plt.suptitle("Dataset Class Imbalance", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/class_distribution.png", dpi=150)
plt.close()
print("✅ Class distribution saved")

# ── 2. Transaction Amount Distribution ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for cls, color, label in [(0, "#3b82f6", "Legit"), (1, "#ef4444", "Fraud")]:
    axes[0].hist(df[df["Class"] == cls]["Amount"],
                 bins=60, alpha=0.6, color=color, label=label)
axes[0].set_xlabel("Amount ($)"); axes[0].set_ylabel("Frequency")
axes[0].set_title("Transaction Amount Distribution")
axes[0].legend(); axes[0].set_xlim(0, 2500)

sns.boxplot(data=df, x="Class", y="Amount", palette={"0": "#3b82f6", "1": "#ef4444"}, ax=axes[1])
axes[1].set_xticklabels(["Legit", "Fraud"])
axes[1].set_title("Amount — Legit vs Fraud (Boxplot)")

plt.suptitle("Transaction Amount Analysis", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/amount_distribution.png", dpi=150)
plt.close()
print("✅ Amount distribution saved")

# ── 3. Correlation Heatmap (top features) ─────────────────────
corr = df.corr()["Class"].drop("Class").abs().sort_values(ascending=False)
top_features = corr.head(15).index.tolist() + ["Class"]

plt.figure(figsize=(12, 10))
sns.heatmap(df[top_features].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", center=0, linewidths=0.5,
            annot_kws={"size": 8})
plt.title("Correlation Heatmap (Top 15 Features)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=150)
plt.close()
print("✅ Correlation heatmap saved")

# ── 4. Feature Distributions for Top Correlated Features ──────
top5 = corr.head(5).index.tolist()
fig, axes = plt.subplots(1, len(top5), figsize=(18, 4))

for i, feat in enumerate(top5):
    for cls, color, label in [(0, "#3b82f6", "Legit"), (1, "#ef4444", "Fraud")]:
        axes[i].hist(df[df["Class"] == cls][feat],
                     bins=50, alpha=0.6, color=color, label=label, density=True)
    axes[i].set_title(feat); axes[i].legend(fontsize=8)

plt.suptitle("Top 5 Features — Legit vs Fraud Distribution", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/top_features_dist.png", dpi=150)
plt.close()
print("✅ Top features distribution saved")

print("\n📊 Summary Stats")
print(df.describe().T[["mean", "std", "min", "max"]].to_string())
