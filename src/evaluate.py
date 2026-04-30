"""
Model Evaluation and Visualization
Generates metrics, PR/ROC curves, and feature importance plots.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sys
sys.path.insert(0, '.')

from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_recall_curve, roc_curve, confusion_matrix,
    classification_report
)
import json

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    """Plot confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Fraud'],
                yticklabels=['Normal', 'Fraud'])
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    return plt.gcf()

def plot_pr_curve(y_true, y_pred_proba, title="Precision-Recall Curve"):
    """Plot precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = average_precision_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(10, 7))
    plt.plot(recall, precision, linewidth=2, label=f'PR-AUC = {pr_auc:.4f}')
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.tight_layout()
    
    return plt.gcf()

def plot_roc_curve(y_true, y_pred_proba, title="ROC Curve"):
    """Plot ROC curve."""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(10, 7))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC-AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.tight_layout()
    
    return plt.gcf()

def plot_threshold_analysis(y_true, y_pred_proba, fn_cost=5000, fp_cost=50):
    """Analyze metrics across different thresholds."""
    thresholds = np.linspace(0.01, 0.99, 99)
    precisions = []
    recalls = []
    costs = []
    f1_scores = []
    
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        cost = fn * fn_cost + fp * fp_cost
        
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        costs.append(cost)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Precision vs Threshold
    axes[0, 0].plot(thresholds, precisions, linewidth=2, color='blue')
    axes[0, 0].set_xlabel('Threshold')
    axes[0, 0].set_ylabel('Precision')
    axes[0, 0].set_title('Precision vs Threshold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Recall vs Threshold
    axes[0, 1].plot(thresholds, recalls, linewidth=2, color='green')
    axes[0, 1].set_xlabel('Threshold')
    axes[0, 1].set_ylabel('Recall')
    axes[0, 1].set_title('Recall vs Threshold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # F1 vs Threshold
    axes[1, 0].plot(thresholds, f1_scores, linewidth=2, color='orange')
    axes[1, 0].set_xlabel('Threshold')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].set_title('F1 Score vs Threshold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Cost vs Threshold
    axes[1, 1].plot(thresholds, costs, linewidth=2, color='red')
    axes[1, 1].set_xlabel('Threshold')
    axes[1, 1].set_ylabel('Cost')
    axes[1, 1].set_title(f'Cost vs Threshold (FN={fn_cost}, FP={fp_cost})')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_fraud_distribution(y_true, y_pred_proba):
    """Plot fraud score distribution for normal vs fraud."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    normal_scores = y_pred_proba[y_true == 0]
    fraud_scores = y_pred_proba[y_true == 1]
    
    axes[0].hist(normal_scores, bins=50, alpha=0.6, label='Normal', color='green')
    axes[0].hist(fraud_scores, bins=50, alpha=0.6, label='Fraud', color='red')
    axes[0].set_xlabel('Fraud Probability')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Distribution of Fraud Scores')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    axes[1].boxplot([normal_scores, fraud_scores], labels=['Normal', 'Fraud'])
    axes[1].set_ylabel('Fraud Probability')
    axes[1].set_title('Box Plot of Fraud Scores')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def evaluate_model(model_path="models/fraud_xgb.joblib", X_valid=None, y_valid=None):
    """Complete model evaluation with metrics and visualizations."""
    
    print("=" * 80)
    print("MODEL EVALUATION & VISUALIZATION")
    print("=" * 80)
    
    # Load model
    print("\n1️⃣ Loading model...")
    model_bundle = joblib.load(model_path)
    model = model_bundle['model']
    optimal_threshold = model_bundle['threshold']
    
    print(f"   ✅ Model loaded from: {model_path}")
    print(f"   Optimal threshold: {optimal_threshold:.4f}")
    
    # Make predictions
    print("\n2️⃣ Making predictions...")
    y_pred_proba = model.predict_proba(X_valid)[:, 1]
    y_pred = (y_pred_proba >= optimal_threshold).astype(int)
    
    # Calculate metrics
    print("\n3️⃣ Calculating metrics...")
    pr_auc = average_precision_score(y_valid, y_pred_proba)
    roc_auc = roc_auc_score(y_valid, y_pred_proba)
    
    tn, fp, fn, tp = confusion_matrix(y_valid, y_pred).ravel()
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    f1 = 2 * (precision * recall) / (precision + recall)
    
    print(f"   ✅ Metrics (threshold={optimal_threshold:.4f}):")
    print(f"      PR-AUC: {pr_auc:.4f}")
    print(f"      ROC-AUC: {roc_auc:.4f}")
    print(f"      Precision: {precision:.4f}")
    print(f"      Recall: {recall:.4f}")
    print(f"      Specificity: {specificity:.4f}")
    print(f"      F1 Score: {f1:.4f}")
    print(f"\n   Confusion Matrix:")
    print(f"      True Negatives: {tn}")
    print(f"      False Positives: {fp}")
    print(f"      False Negatives: {fn}")
    print(f"      True Positives: {tp}")
    
    # Generate visualizations
    print("\n4️⃣ Generating visualizations...")
    
    # Confusion matrix
    fig1 = plot_confusion_matrix(y_valid, y_pred)
    fig1.savefig("outputs/confusion_matrix.png", dpi=300, bbox_inches='tight')
    print("   ✅ Saved: outputs/confusion_matrix.png")
    
    # PR curve
    fig2 = plot_pr_curve(y_valid, y_pred_proba)
    fig2.savefig("outputs/pr_curve.png", dpi=300, bbox_inches='tight')
    print("   ✅ Saved: outputs/pr_curve.png")
    
    # ROC curve
    fig3 = plot_roc_curve(y_valid, y_pred_proba)
    fig3.savefig("outputs/roc_curve.png", dpi=300, bbox_inches='tight')
    print("   ✅ Saved: outputs/roc_curve.png")
    
    # Threshold analysis
    fig4 = plot_threshold_analysis(y_valid, y_pred_proba)
    fig4.savefig("outputs/threshold_analysis.png", dpi=300, bbox_inches='tight')
    print("   ✅ Saved: outputs/threshold_analysis.png")
    
    # Fraud distribution
    fig5 = plot_fraud_distribution(y_valid, y_pred_proba)
    fig5.savefig("outputs/fraud_distribution.png", dpi=300, bbox_inches='tight')
    print("   ✅ Saved: outputs/fraud_distribution.png")
    
    # Save metrics to JSON
    print("\n5️⃣ Saving metrics...")
    metrics = {
        'pr_auc': float(pr_auc),
        'roc_auc': float(roc_auc),
        'precision': float(precision),
        'recall': float(recall),
        'specificity': float(specificity),
        'f1_score': float(f1),
        'threshold': float(optimal_threshold),
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        }
    }
    
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("   ✅ Saved: outputs/metrics.json")
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print("All visualizations saved to outputs/")
    print("=" * 80 + "\n")
    
    plt.close('all')
    
    return metrics

if __name__ == "__main__":
    # This will be run as part of the full pipeline in main.py
    print("Note: Run 'python main.py' for full evaluation")
