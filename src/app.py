"""
Credit Card Fraud Detection — Streamlit App
Run: streamlit run app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go
import plotly.express as px

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f172a; color: #e2e8f0; }
    .stApp { background-color: #0f172a; }
    .metric-card {
        background: #1e293b;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #334155;
        text-align: center;
    }
    .fraud-alert {
        background: linear-gradient(135deg, #7f1d1d, #991b1b);
        border: 2px solid #ef4444;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
    }
    .legit-alert {
        background: linear-gradient(135deg, #14532d, #166534);
        border: 2px solid #22c55e;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = "models/best_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

# ── Header ───────────────────────────────────────────────────
st.title("🔍 Credit Card Fraud Detection")
st.markdown("*A Machine Learning project — BTech Mini Project*")
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.header("🛠️ Navigation")
page = st.sidebar.radio("", ["🏠 Home", "🔮 Predict", "📊 EDA & Results", "📖 About"])

# ══════════════════════════════════════════════════════════════
# HOME PAGE
# ══════════════════════════════════════════════════════════════
if page == "🏠 Home":
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class='metric-card'>
            <h2 style='color:#3b82f6'>284,807</h2>
            <p>Total Transactions</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='metric-card'>
            <h2 style='color:#ef4444'>492</h2>
            <p>Fraud Cases (0.17%)</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='metric-card'>
            <h2 style='color:#22c55e'>~99.9%</h2>
            <p>Best ROC-AUC Score</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🚀 Project Overview")
    st.markdown("""
    This project detects **fraudulent credit card transactions** using machine learning.

    **Pipeline:**
    1. 📥 Load & explore the Kaggle Credit Card Fraud Dataset
    2. 🔧 Preprocess — scale `Amount` and `Time`, drop nulls
    3. ⚖️  Handle class imbalance using **SMOTE**
    4. 🤖 Train 3 models: Logistic Regression, Random Forest, XGBoost
    5. 📊 Evaluate using Precision-Recall AUC (better metric for imbalanced data)
    6. 🚀 Deploy with this Streamlit app

    **Tech Stack:** `Python` · `Scikit-learn` · `XGBoost` · `imbalanced-learn` · `Streamlit` · `Plotly`
    """)

    st.subheader("📂 Dataset Info")
    st.info("""
    **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

    Features V1–V28 are PCA-transformed for privacy. Only `Time`, `Amount`, and `Class` are in original form.
    """)

# ══════════════════════════════════════════════════════════════
# PREDICT PAGE
# ══════════════════════════════════════════════════════════════
elif page == "🔮 Predict":
    st.subheader("🔮 Predict a Transaction")

    if model is None:
        st.warning("⚠️ No trained model found. Run `python src/train.py` first.")
    else:
        st.markdown("Adjust the transaction features below and hit **Predict**:")

        col1, col2 = st.columns(2)

        with col1:
            amount = st.slider("Amount ($)", 0.0, 5000.0, 150.0, step=0.5)
            time_val = st.slider("Time (seconds since first tx)", 0, 172800, 50000)

        with col2:
            st.markdown("**Key PCA Features (V1–V10)**")
            v_vals = {}
            for i in range(1, 11):
                v_vals[f"V{i}"] = st.slider(f"V{i}", -5.0, 5.0, 0.0, step=0.01, key=f"v{i}")

        # Fill remaining V features with 0
        for i in range(11, 29):
            v_vals[f"V{i}"] = 0.0

        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()

        if st.button("🔍 Predict", use_container_width=True):
            input_data = {**v_vals}
            input_data["Amount_Scaled"] = (amount - 88.35) / 250.12  # approx normalization
            input_data["Time_Scaled"]   = (time_val - 94813) / 47488

            input_df = pd.DataFrame([input_data])
            # Reorder columns to match training
            feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount_Scaled", "Time_Scaled"]
            input_df = input_df[feature_cols]

            proba = model.predict_proba(input_df)[0][1]
            pred  = model.predict(input_df)[0]

            st.markdown("---")
            if pred == 1:
                st.markdown(f"""
                <div class='fraud-alert'>
                    🚨 FRAUD DETECTED<br>
                    <small>Confidence: {proba*100:.1f}%</small>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='legit-alert'>
                    ✅ LEGITIMATE TRANSACTION<br>
                    <small>Fraud probability: {proba*100:.2f}%</small>
                </div>""", unsafe_allow_html=True)

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                title={"text": "Fraud Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#ef4444" if pred == 1 else "#22c55e"},
                    "steps": [
                        {"range": [0, 30],  "color": "#14532d"},
                        {"range": [30, 70], "color": "#713f12"},
                        {"range": [70, 100],"color": "#7f1d1d"},
                    ]
                }
            ))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white", height=300)
            st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# EDA & RESULTS
# ══════════════════════════════════════════════════════════════
elif page == "📊 EDA & Results":
    st.subheader("📊 EDA & Model Results")

    output_imgs = {
        "Class Distribution":         "outputs/class_distribution.png",
        "Amount Distribution":         "outputs/amount_distribution.png",
        "Correlation Heatmap":         "outputs/correlation_heatmap.png",
        "Top Features Distribution":   "outputs/top_features_dist.png",
        "Precision-Recall Curve":      "outputs/precision_recall_curve.png",
    }

    for title, path in output_imgs.items():
        if os.path.exists(path):
            st.markdown(f"**{title}**")
            st.image(path, use_column_width=True)
            st.markdown("---")
        else:
            st.warning(f"⚠️ `{path}` not found — run `python src/eda.py` and `python src/train.py` first.")

# ══════════════════════════════════════════════════════════════
# ABOUT
# ══════════════════════════════════════════════════════════════
elif page == "📖 About":
    st.subheader("📖 About This Project")
    st.markdown("""
    ### Credit Card Fraud Detection
    **Mini ML Project — BTech 3rd Year**

    ---

    #### 🎯 Problem Statement
    Credit card fraud causes billions in losses annually. Manual review of every
    transaction is infeasible — ML models can flag suspicious activity in real time.

    #### ⚙️ Technical Highlights
    - **Class Imbalance**: Only 0.17% of transactions are fraud. Solved using SMOTE.
    - **Evaluation Metric**: Precision-Recall AUC preferred over accuracy for imbalanced data.
    - **Models Compared**: Logistic Regression (baseline), Random Forest, XGBoost (best).
    - **Feature Engineering**: Scaled `Amount` and `Time`; V1–V28 are already PCA-reduced.

    #### 📚 What I Learned
    - Real-world datasets are imbalanced — SMOTE is a practical fix.
    - ROC-AUC can be misleading; PR-AUC is more informative for fraud detection.
    - XGBoost consistently outperforms on tabular datasets.
    - Deploying with Streamlit makes ML accessible to non-technical users.

    #### 🔗 References
    - [Kaggle Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
    - [SMOTE Paper](https://arxiv.org/abs/1106.1813)
    - [XGBoost Docs](https://xgboost.readthedocs.io/)
    """)
