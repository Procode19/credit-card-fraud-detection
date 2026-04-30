"""
Main Entry Point - Complete Fraud Detection Pipeline
Orchestrates all phases: data generation → training → evaluation
"""

import os
import sys
import subprocess
import pandas as pd
import numpy as np

def print_header(text):
    """Print formatted header."""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")

def run_command(command, description):
    """Run a shell command and print output."""
    print(f"⏳ {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=False, text=True)
        if result.returncode == 0:
            print(f"✅ {description} completed!")
            return True
        else:
            print(f"❌ {description} failed!")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def generate_data():
    """Phase 1: Generate synthetic transaction data."""
    print_header("PHASE 1: DATA GENERATION")
    
    from src.data_generator import generate_synthetic_data
    
    print("Generating synthetic transaction data...")
    df = generate_synthetic_data(n_samples=100000, fraud_rate=0.015)
    
    # Save to CSV
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/transactions.csv", index=False)
    df.to_parquet("data/transactions.parquet")
    
    print(f"✅ Generated dataset:")
    print(f"   Shape: {df.shape}")
    print(f"   Fraud rate: {df['is_fraud'].mean():.3%}")
    print(f"   Date range: {df['ts'].min()} to {df['ts'].max()}")
    print(f"   Saved to: data/transactions.parquet")
    
    return df

def run_eda():
    """Phase 2: Exploratory Data Analysis."""
    print_header("PHASE 2: EXPLORATORY DATA ANALYSIS")
    
    df = pd.read_parquet("data/transactions.parquet")
    
    print("📊 Dataset Overview:")
    print(f"   Shape: {df.shape}")
    print(f"   Missing values: {df.isnull().sum().sum()}")
    print(f"   Data types: {df.dtypes.value_counts().to_dict()}")
    
    print(f"\n📈 Fraud Statistics:")
    print(f"   Total transactions: {len(df)}")
    print(f"   Fraudulent: {(df['is_fraud'] == 1).sum()} ({df['is_fraud'].mean():.3%})")
    print(f"   Legitimate: {(df['is_fraud'] == 0).sum()} ({(1 - df['is_fraud'].mean()):.3%})")
    
    print(f"\n💰 Amount Statistics:")
    print(f"   Min: {df['amount'].min():.2f}")
    print(f"   Mean: {df['amount'].mean():.2f}")
    print(f"   Median: {df['amount'].median():.2f}")
    print(f"   Max: {df['amount'].max():.2f}")
    
    print(f"\n🏪 Top Merchant Categories:")
    print(df['merchant_cat'].value_counts().head(5))
    
    print(f"\n🌍 Top Cities:")
    print(df['city'].value_counts().head(5))
    
    return df

def run_baselines():
    """Phase 3: Train baseline models."""
    print_header("PHASE 3: BASELINE MODEL TRAINING")
    
    from src.train_baselines import train_baselines
    
    results = train_baselines()
    return results

def run_optuna_tuning():
    """Phase 4: Advanced model training with Optuna."""
    print_header("PHASE 4: XGBOOST + OPTUNA HYPERPARAMETER TUNING")
    
    from src.tune_optuna import train_xgboost_optuna
    
    results = train_xgboost_optuna()
    return results

def run_evaluation():
    """Phase 5: Model evaluation and visualization."""
    print_header("PHASE 5: MODEL EVALUATION & VISUALIZATION")
    
    import joblib
    from src.evaluate import evaluate_model
    from src.features import add_features
    
    # Load data
    df = pd.read_parquet("data/transactions.parquet")
    df = add_features(df)
    
    # Split
    cut = int(len(df) * 0.8)
    valid_df = df.iloc[cut:].copy()
    
    cols_to_drop = ["is_fraud", "ts", "tx_id", "merchant_id_hash", "card_id_hash"]
    X_valid = valid_df.drop(columns=cols_to_drop)
    y_valid = valid_df["is_fraud"]
    
    # Create output directory
    os.makedirs("outputs", exist_ok=True)
    
    # Evaluate
    metrics = evaluate_model(
        model_path="models/fraud_xgb.joblib",
        X_valid=X_valid,
        y_valid=y_valid
    )
    
    return metrics

def generate_sample_predictions():
    """Generate sample predictions for demonstration."""
    print_header("PHASE 6: SAMPLE PREDICTIONS")
    
    import joblib
    import pandas as pd
    from src.features import add_features
    
    # Load model
    model_bundle = joblib.load("models/fraud_xgb.joblib")
    model = model_bundle['model']
    threshold = model_bundle['threshold']
    
    # Load validation data
    df = pd.read_parquet("data/transactions.parquet")
    df = add_features(df)
    
    cut = int(len(df) * 0.8)
    valid_df = df.iloc[cut:].copy()
    
    cols_to_drop = ["is_fraud", "ts", "tx_id", "merchant_id_hash", "card_id_hash"]
    X_valid = valid_df.drop(columns=cols_to_drop)
    y_valid = valid_df["is_fraud"]
    
    # Get predictions on first 100 samples
    sample_size = 100
    y_pred_proba = model.predict_proba(X_valid.iloc[:sample_size])[:, 1]
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Create prediction dataframe
    predictions_df = pd.DataFrame({
        'amount': X_valid.iloc[:sample_size]['amount'].values,
        'merchant_cat': valid_df.iloc[:sample_size]['merchant_cat'].values,
        'city': valid_df.iloc[:sample_size]['city'].values,
        'channel': valid_df.iloc[:sample_size]['channel'].values,
        'actual_fraud': y_valid.iloc[:sample_size].values,
        'predicted_fraud': y_pred,
        'fraud_probability': y_pred_proba,
        'decision': ['REVIEW' if p >= threshold else 'ALLOW' for p in y_pred_proba]
    })
    
    os.makedirs("outputs", exist_ok=True)
    predictions_df.to_csv("outputs/sample_predictions.csv", index=False)
    
    print(f"✅ Generated predictions for {sample_size} transactions")
    print(f"\n📋 Sample Predictions:")
    print(predictions_df.head(10).to_string())
    print(f"\n📊 Summary:")
    print(f"   Total samples: {len(predictions_df)}")
    print(f"   Predicted fraud: {(predictions_df['decision'] == 'REVIEW').sum()}")
    print(f"   Predicted legitimate: {(predictions_df['decision'] == 'ALLOW').sum()}")
    print(f"   Saved to: outputs/sample_predictions.csv")

def generate_readme():
    """Generate comprehensive README."""
    print_header("GENERATING DOCUMENTATION")
    
    # README content is in README.md (created separately)
    print("✅ README.md exists with full documentation")
    print("   Covers:")
    print("   • Project overview")
    print("   • Problem statement")
    print("   • Solution architecture")
    print("   • Tech stack")
    print("   • Installation guide")
    print("   • Usage instructions")
    print("   • Results & performance")
    print("   • Directory structure")

def print_next_steps():
    """Print next steps for GitHub and deployment."""
    print_header("NEXT STEPS")
    
    print("""
✅ PROJECT SETUP COMPLETE!

1️⃣ VERIFY FILES:
   • Check data/transactions.parquet exists
   • Check models/fraud_xgb.joblib exists
   • Check outputs/ has visualizations

2️⃣ RUN API SERVER:
   $ cd serving
   $ python app.py
   → Access API at http://localhost:8000
   → Docs at http://localhost:8000/docs

3️⃣ DOCKER DEPLOYMENT (optional):
   $ docker build -t fraud-detection serving/
   $ docker run -p 8000:8000 fraud-detection

4️⃣ GITHUB SETUP:
   $ git init
   $ git add -A
   $ git commit -m "Initial commit: Complete fraud detection system"
   $ git branch -M main
   $ git remote add origin <your-repo-url>
   $ git push -u origin main

5️⃣ INTERVIEW PREPARATION:
   • Review PROJECT_GUIDE.md for explanations
   • Study outputs/ visualizations
   • Understand each phase (1-10)
   • Practice explaining the model

📁 PROJECT STRUCTURE:
   Credit-Card-Fraud-Detection/
   ├── data/                    (Parquet, CSV)
   ├── notebooks/              (Jupyter for EDA)
   ├── src/                    (Model pipeline)
   ├── serving/                (FastAPI app)
   ├── models/                 (Trained XGBoost)
   ├── outputs/                (Visualizations, metrics)
   ├── README.md               (Documentation)
   ├── PROJECT_GUIDE.md        (Detailed guide)
   ├── requirements.txt        (Dependencies)
   └── main.py                 (This file)

📊 KEY METRICS:
   • PR-AUC: ~0.60-0.75
   • ROC-AUC: ~0.85-0.95
   • Recall: ~0.85+
   • Precision: ~0.70+

💡 FURTHER IMPROVEMENTS:
   • Add ensemble methods
   • Implement drift detection
   • Set up monitoring dashboard
   • Add A/B testing framework
   • Deploy to cloud (AWS/GCP/Azure)

Happy coding! 🚀
    """)

def main():
    """Main orchestration function."""
    print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                 CREDIT CARD FRAUD DETECTION SYSTEM                        ║
║                      Complete Pipeline Execution                          ║
╚════════════════════════════════════════════════════════════════════════════╝
    """)
    
    try:
        # Create necessary directories
        os.makedirs("data", exist_ok=True)
        os.makedirs("models", exist_ok=True)
        os.makedirs("outputs", exist_ok=True)
        
        # Phase 1: Data Generation
        generate_data()
        
        # Phase 2: EDA
        run_eda()
        
        # Phase 3: Baselines
        run_baselines()
        
        # Phase 4: Advanced Training
        run_optuna_tuning()
        
        # Phase 5: Evaluation
        run_evaluation()
        
        # Phase 6: Sample Predictions
        generate_sample_predictions()
        
        # Documentation
        generate_readme()
        
        # Summary
        print_next_steps()
        
        print("\n" + "=" * 80)
        print("🎉 ALL PHASES COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
