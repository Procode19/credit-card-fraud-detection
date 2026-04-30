"""
Advanced Model Training with Hyperparameter Tuning
XGBoost + Optuna + Cost-Optimal Threshold Selection
"""

import pandas as pd
import numpy as np
import joblib
import sys
sys.path.insert(0, '.')

from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
import optuna
from optuna.samplers import TPESampler
from xgboost import XGBClassifier

from src.features import add_features, get_feature_groups
from src.pipeline import create_preprocessing_pipeline

def objective_xgb(trial, X_train, y_train, X_valid, y_valid, preprocessor):
    """Optuna objective function for XGBoost tuning."""
    
    # Suggest hyperparameters
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 300, 900),
        'max_depth': trial.suggest_int('max_depth', 3, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 2),
        'tree_method': 'hist',
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': 0
    }
    
    # Add scale_pos_weight (imbalance handling)
    pos_weight = (len(y_train) - y_train.sum()) / max(1, y_train.sum())
    params['scale_pos_weight'] = pos_weight
    
    # Create and train pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('xgb', XGBClassifier(**params))
    ])
    
    pipeline.fit(X_train, y_train)
    
    # Evaluate on validation set
    y_pred_proba = pipeline.predict_proba(X_valid)[:, 1]
    pr_auc = average_precision_score(y_valid, y_pred_proba)
    
    return pr_auc

def pick_threshold(y_true, y_pred_proba, fn_cost=5000, fp_cost=50):
    """
    Find cost-optimal decision threshold.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        fn_cost: Cost of false negative (missed fraud)
        fp_cost: Cost of false positive (declined legitimate transaction)
    
    Returns:
        Optimal threshold and minimum cost
    """
    best_threshold = 0.5
    best_cost = float('inf')
    
    for threshold in np.linspace(0.01, 0.99, 99):
        y_pred = (y_pred_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Cost calculation
        cost = fn * fn_cost + fp * fp_cost
        
        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold
    
    return best_threshold, best_cost

def train_xgboost_optuna():
    """Train XGBoost with Optuna hyperparameter tuning."""
    
    print("=" * 80)
    print("XGBoost + Optuna HYPERPARAMETER TUNING")
    print("=" * 80)
    
    # Load and prepare data
    print("\n1️⃣ Loading and preparing data...")
    df = pd.read_parquet("data/transactions.parquet")
    df = add_features(df)
    
    cut = int(len(df) * 0.8)
    train_df = df.iloc[:cut].copy()
    valid_df = df.iloc[cut:].copy()
    
    cols_to_drop = ["is_fraud", "ts", "tx_id", "merchant_id_hash", "card_id_hash"]
    X_train = train_df.drop(columns=cols_to_drop)
    y_train = train_df["is_fraud"]
    X_valid = valid_df.drop(columns=cols_to_drop)
    y_valid = valid_df["is_fraud"]
    
    print(f"   Train set: {X_train.shape}")
    print(f"   Valid set: {X_valid.shape}")
    print(f"   Fraud rate (train): {y_train.mean():.3%}")
    print(f"   Fraud rate (valid): {y_valid.mean():.3%}")
    
    # Create preprocessor
    preprocessor = create_preprocessing_pipeline()
    
    # Optuna study
    print("\n2️⃣ Running Optuna hyperparameter search (40 trials)...")
    print("   This may take 5-15 minutes...\n")
    
    sampler = TPESampler(seed=42)
    study = optuna.create_study(
        direction='maximize',
        sampler=sampler
    )
    
    # Fit preprocessor once (for efficiency)
    preprocessor.fit(X_train, y_train)
    
    # Optimize
    study.optimize(
        lambda trial: objective_xgb(trial, X_train, y_train, X_valid, y_valid, preprocessor),
        n_trials=40,
        show_progress_bar=True
    )
    
    # Get best parameters
    print("\n✅ Optuna search complete!")
    best_params = study.best_params
    best_pr_auc = study.best_value
    
    print(f"\n3️⃣ Best Hyperparameters (PR-AUC: {best_pr_auc:.4f}):")
    for key, value in best_params.items():
        print(f"   {key}: {value}")
    
    # Train final model with best parameters
    print("\n4️⃣ Training final model with best parameters...")
    pos_weight = (len(y_train) - y_train.sum()) / max(1, y_train.sum())
    best_params['scale_pos_weight'] = pos_weight
    best_params['tree_method'] = 'hist'
    best_params['random_state'] = 42
    best_params['n_jobs'] = -1
    best_params['verbosity'] = 0
    
    final_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('xgb', XGBClassifier(**best_params))
    ])
    
    final_pipeline.fit(X_train, y_train)
    
    # Get predictions
    y_pred_proba = final_pipeline.predict_proba(X_valid)[:, 1]
    
    # Metrics at default threshold (0.5)
    pr_auc = average_precision_score(y_valid, y_pred_proba)
    roc_auc = roc_auc_score(y_valid, y_pred_proba)
    
    y_pred_50 = (y_pred_proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_valid, y_pred_50).ravel()
    
    print(f"\n   ✅ Model Performance (threshold=0.5):")
    print(f"      PR-AUC: {pr_auc:.4f}")
    print(f"      ROC-AUC: {roc_auc:.4f}")
    print(f"      Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"      Precision: {tp/(tp+fp):.4f}, Recall: {tp/(tp+fn):.4f}")
    
    # Find cost-optimal threshold
    print("\n5️⃣ Finding cost-optimal threshold...")
    print("   Cost: FN=5000 (missed fraud), FP=50 (false decline)")
    
    optimal_threshold, min_cost = pick_threshold(y_valid, y_pred_proba, fn_cost=5000, fp_cost=50)
    
    y_pred_opt = (y_pred_proba >= optimal_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_valid, y_pred_opt).ravel()
    
    print(f"   ✅ Optimal Threshold: {optimal_threshold:.4f}")
    print(f"      Minimum Cost: {int(min_cost)}")
    print(f"      Confusion Matrix:")
    print(f"        TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"      Precision: {tp/(tp+fp):.4f}, Recall: {tp/(tp+fn):.4f}")
    
    # Save model
    print("\n6️⃣ Saving model...")
    model_bundle = {
        'model': final_pipeline,
        'threshold': float(optimal_threshold),
        'best_params': best_params,
        'metrics': {
            'pr_auc': float(pr_auc),
            'roc_auc': float(roc_auc),
            'optimal_threshold': float(optimal_threshold),
            'min_cost': float(min_cost)
        }
    }
    
    joblib.dump(model_bundle, "models/fraud_xgb.joblib")
    print("   ✅ Model saved to: models/fraud_xgb.joblib")
    
    # Summary
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(f"Best PR-AUC (Optuna): {best_pr_auc:.4f}")
    print(f"Final PR-AUC (validation): {pr_auc:.4f}")
    print(f"Final ROC-AUC (validation): {roc_auc:.4f}")
    print(f"Optimal Threshold: {optimal_threshold:.4f}")
    print(f"Minimum Cost: {int(min_cost)}")
    print("=" * 80)
    print("✅ Model training complete! Ready for serving.\n")
    
    return {
        'model': final_pipeline,
        'threshold': optimal_threshold,
        'metrics': model_bundle['metrics'],
        'valid_data': (X_valid, y_valid)
    }

if __name__ == "__main__":
    train_xgboost_optuna()
