"""
Baseline Model Training
Logistic Regression + Random Forest with class weight handling.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score, 
    confusion_matrix, precision_recall_curve
)
import sys
sys.path.insert(0, '.')

from src.features import add_features, get_feature_groups
from src.pipeline import create_preprocessing_pipeline

def train_baselines():
    """Train baseline models (LogReg + Random Forest) with class weights."""
    
    print("=" * 80)
    print("BASELINE MODEL TRAINING")
    print("=" * 80)
    
    # Load data
    print("\n1️⃣ Loading data...")
    df = pd.read_parquet("data/transactions.parquet")
    print(f"   Dataset shape: {df.shape}")
    print(f"   Fraud rate: {df['is_fraud'].mean():.3%}")
    
    # Add features
    print("\n2️⃣ Engineering features...")
    df = add_features(df)
    feature_groups = get_feature_groups()
    print(f"   Total features: {len(feature_groups['numeric']) + len(feature_groups['categorical'])}")
    
    # Time-aware split (chronological)
    print("\n3️⃣ Splitting data (chronological 80/20)...")
    cut = int(len(df) * 0.8)
    train_df = df.iloc[:cut].copy()
    valid_df = df.iloc[cut:].copy()
    print(f"   Train: {train_df.shape[0]} | Valid: {valid_df.shape[0]}")
    print(f"   Train fraud rate: {train_df['is_fraud'].mean():.3%}")
    print(f"   Valid fraud rate: {valid_df['is_fraud'].mean():.3%}")
    
    # Prepare features
    cols_to_drop = ["is_fraud", "ts", "tx_id", "merchant_id_hash", "card_id_hash"]
    X_train = train_df.drop(columns=cols_to_drop)
    y_train = train_df["is_fraud"]
    X_valid = valid_df.drop(columns=cols_to_drop)
    y_valid = valid_df["is_fraud"]
    
    # Get preprocessing pipeline
    preprocessor = create_preprocessing_pipeline()
    
    # Train Logistic Regression
    print("\n4️⃣ Training Logistic Regression...")
    logit_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42, n_jobs=-1))
    ])
    logit_pipeline.fit(X_train, y_train)
    
    # Predictions
    y_pred_logit_proba = logit_pipeline.predict_proba(X_valid)[:, 1]
    
    # Metrics
    pr_auc_logit = average_precision_score(y_valid, y_pred_logit_proba)
    roc_auc_logit = roc_auc_score(y_valid, y_pred_logit_proba)
    
    # Threshold 0.5 metrics
    y_pred_logit = (y_pred_logit_proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_valid, y_pred_logit).ravel()
    
    print(f"   ✅ Logistic Regression Results:")
    print(f"      PR-AUC: {pr_auc_logit:.4f}")
    print(f"      ROC-AUC: {roc_auc_logit:.4f}")
    print(f"      Confusion Matrix (threshold=0.5):")
    print(f"        TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"      Precision: {tp/(tp+fp):.4f}, Recall: {tp/(tp+fn):.4f}")
    
    # Train Random Forest
    print("\n5️⃣ Training Random Forest...")
    rf_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestClassifier(
            n_estimators=500, 
            max_depth=15,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            verbose=0
        ))
    ])
    rf_pipeline.fit(X_train, y_train)
    
    # Predictions
    y_pred_rf_proba = rf_pipeline.predict_proba(X_valid)[:, 1]
    
    # Metrics
    pr_auc_rf = average_precision_score(y_valid, y_pred_rf_proba)
    roc_auc_rf = roc_auc_score(y_valid, y_pred_rf_proba)
    
    # Threshold 0.5 metrics
    y_pred_rf = (y_pred_rf_proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_valid, y_pred_rf).ravel()
    
    print(f"   ✅ Random Forest Results:")
    print(f"      PR-AUC: {pr_auc_rf:.4f}")
    print(f"      ROC-AUC: {roc_auc_rf:.4f}")
    print(f"      Confusion Matrix (threshold=0.5):")
    print(f"        TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"      Precision: {tp/(tp+fp):.4f}, Recall: {tp/(tp+fn):.4f}")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"{'Model':<20} {'PR-AUC':<10} {'ROC-AUC':<10}")
    print("-" * 40)
    print(f"{'Logistic Regression':<20} {pr_auc_logit:<10.4f} {roc_auc_logit:<10.4f}")
    print(f"{'Random Forest':<20} {pr_auc_rf:<10.4f} {roc_auc_rf:<10.4f}")
    
    best_model_name = "Random Forest" if pr_auc_rf > pr_auc_logit else "Logistic Regression"
    best_pr_auc = max(pr_auc_rf, pr_auc_logit)
    print(f"\n🏆 Best Baseline: {best_model_name} (PR-AUC: {best_pr_auc:.4f})")
    print("   → Next: Run hyperparameter tuning with XGBoost + Optuna")
    print("=" * 80)
    
    return {
        'logit_pipeline': logit_pipeline,
        'rf_pipeline': rf_pipeline,
        'logit_metrics': {'pr_auc': pr_auc_logit, 'roc_auc': roc_auc_logit},
        'rf_metrics': {'pr_auc': pr_auc_rf, 'roc_auc': roc_auc_rf},
        'valid_data': (X_valid, y_valid)
    }

if __name__ == "__main__":
    train_baselines()
