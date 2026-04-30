import streamlit as st
import pandas as pd
import joblib
import os

from src.features import add_features

st.set_page_config(page_title="Fraud Detection System", layout="wide")

# Title
st.title("💳 Credit Card Fraud Detection Dashboard")

st.markdown("""
This app predicts whether a transaction is **fraudulent or legitimate** using an XGBoost model optimized with Optuna.
""")

# Sidebar
st.sidebar.header("⚙️ Controls")

# Load model
@st.cache_resource
def load_model():
    model_bundle = joblib.load("models/fraud_xgb.joblib")
    return model_bundle['model'], model_bundle['threshold']

model, threshold = load_model()

# 🔧 REQUIRED COLUMNS (VERY IMPORTANT)
required_cols = [
    'merchant_cat_rare', 'device_type', 'is_international',
    'prev_1h_tx_count_card', 'high_velocity_high_amount',
    'velocity_amt_1h', 'is_weekend', 'intl_high_amount',
    'is_night', 'is_early_morning', 'night_intl',
    'tx_count_velocity', 'high_risk_merchant',
    'velocity_ratio', 'is_business_hours',
    'country', 'dayofweek', 'amount_vs_avg'
]

# Upload CSV
uploaded_file = st.sidebar.file_uploader("📂 Upload Transaction CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Uploaded Data")
    st.write(df.head())

    # Feature engineering
    df_processed = add_features(df.copy())

    cols_to_drop = ["is_fraud", "ts", "tx_id", "merchant_id_hash", "card_id_hash"]
    X = df_processed.drop(columns=[col for col in cols_to_drop if col in df_processed.columns], errors="ignore")

    # 🔧 FIX: Add missing columns
    for col in required_cols:
        if col not in X.columns:
            X[col] = 0

    # Prediction
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    df["fraud_probability"] = probs
    df["prediction"] = preds
    df["decision"] = df["fraud_probability"].apply(lambda x: "REVIEW" if x >= threshold else "ALLOW")

    st.subheader("🔍 Prediction Results")
    st.write(df.head())

    # Metrics
    st.subheader("📈 Summary")
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Transactions", len(df))
        st.metric("Fraud Detected", int((df["prediction"] == 1).sum()))

    with col2:
        st.metric("Legitimate", int((df["prediction"] == 0).sum()))
        st.metric("Threshold", f"{threshold:.2f}")

    # Download
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Predictions", csv, "predictions.csv", "text/csv")

else:
    st.info("👈 Upload a CSV file from the sidebar to start predictions")

# Divider
st.markdown("---")

# Manual Input Section
st.subheader("✍️ Manual Transaction Prediction")

amount = st.number_input("Transaction Amount", min_value=0.0, value=1000.0)
merchant_cat = st.selectbox("Merchant Category", ["grocery", "electronics", "fashion", "travel"])
city = st.text_input("City", "Mumbai")
channel = st.selectbox("Channel", ["online", "pos", "atm"])

if st.button("Predict Fraud"):
    input_df = pd.DataFrame({
        "amount": [amount],
        "merchant_cat": [merchant_cat],
        "city": [city],
        "channel": [channel]
    })

    input_df = add_features(input_df)

    X_input = input_df.copy()

    # 🔧 FIX: Add missing columns here also
    for col in required_cols:
        if col not in X_input.columns:
            X_input[col] = 0

    prob = model.predict_proba(X_input)[:, 1][0]
    pred = int(prob >= threshold)

    st.subheader("🧾 Result")
    st.write(f"**Fraud Probability:** {prob:.4f}")

    if pred == 1:
        st.error("🚨 Fraudulent Transaction - REVIEW")
    else:
        st.success("✅ Legitimate Transaction - ALLOW")