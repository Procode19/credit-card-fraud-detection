# 📦 Installation & Setup Guide

## System Requirements

- **OS:** Windows, macOS, or Linux
- **Python:** 3.9 or higher
- **RAM:** 8GB minimum (16GB recommended for training)
- **Disk:** 5GB free space
- **Internet:** For downloading dependencies

---

## Step 1: Clone Repository

```bash
# Using HTTPS
git clone https://github.com/your-username/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection

# Or using SSH
git clone git@github.com:your-username/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

---

## Step 2: Create Virtual Environment

### Windows

```bash
# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate

# Verify activation (should show (venv) prefix)
python --version
```

### macOS/Linux

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate

# Verify activation
python --version
```

---

## Step 3: Install Dependencies

```bash
# Upgrade pip first
pip install --upgrade pip setuptools wheel

# Install all requirements
pip install -r requirements.txt

# Verify installation
python -c "import pandas, numpy, xgboost, fastapi; print('✅ All packages installed!')"
```

**Installation time:** 5-10 minutes (depending on internet speed)

---

## Step 4: Verify Setup

```bash
# Test imports
python -c "
import pandas as pd
import numpy as np
import sklearn
import xgboost
import optuna
import fastapi
import shap
print('✅ All imports successful!')
print(f'   Python: {pd.__version__}')
print(f'   NumPy: {np.__version__}')
print(f'   XGBoost: {xgboost.__version__}')
"
```

---

## Step 5: Create Directory Structure

```bash
# Create necessary directories (if not already present)
mkdir -p data
mkdir -p models
mkdir -p outputs
mkdir -p notebooks

# Verify
ls -la
```

---

## 🚀 Quick Start

```bash
# Run entire pipeline (30-60 minutes)
python main.py
```

**Expected output:**
```
================================================================================
  PHASE 1: DATA GENERATION
================================================================================
✅ Generated dataset: (100000, 19)
   Fraud rate: 1.500%

================================================================================
  PHASE 2: EXPLORATORY DATA ANALYSIS
================================================================================
📊 Dataset Overview:
   ...

... [more phases]

🎉 ALL PHASES COMPLETED SUCCESSFULLY!
```

---

## 📝 Detailed Setup Instructions

### Option A: Using Python venv (Recommended)

**Windows:**
```bash
# 1. Clone
git clone https://github.com/your-username/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection

# 2. Create venv
python -m venv venv

# 3. Activate
venv\Scripts\activate

# 4. Upgrade pip
python -m pip install --upgrade pip

# 5. Install requirements
pip install -r requirements.txt

# 6. Run pipeline
python main.py
```

**macOS/Linux:**
```bash
# 1. Clone
git clone https://github.com/your-username/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection

# 2. Create venv
python3 -m venv venv

# 3. Activate
source venv/bin/activate

# 4. Upgrade pip
pip install --upgrade pip

# 5. Install requirements
pip install -r requirements.txt

# 6. Run pipeline
python main.py
```

### Option B: Using Conda

```bash
# Create conda environment
conda create -n fraud-detection python=3.11

# Activate
conda activate fraud-detection

# Install requirements
pip install -r requirements.txt

# Run pipeline
python main.py
```

### Option C: Using Docker

```bash
# Build image
docker build -t fraud-detection .

# Run container
docker run -it -v $(pwd):/app fraud-detection python main.py
```

---

## Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'xgboost'`

**Solution:**
```bash
# Make sure you're in the virtual environment
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

# Reinstall requirements
pip install -r requirements.txt --force-reinstall
```

### Issue: `python: command not found` (macOS/Linux)

**Solution:**
```bash
# Use python3 instead
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 main.py
```

### Issue: Permission denied on macOS/Linux

**Solution:**
```bash
chmod +x main.py
python main.py
```

### Issue: Out of memory during training

**Solution:**
```bash
# Reduce dataset size in data_generator.py
# Change: n_samples=100000 → n_samples=50000

# Or reduce Optuna trials in tune_optuna.py
# Change: n_trials=40 → n_trials=20
```

### Issue: Port 8000 already in use (FastAPI)

**Solution:**
```bash
# Use different port
cd serving
python -c "
import uvicorn
from app import app
uvicorn.run(app, host='0.0.0.0', port=8001)
"

# Then access at http://localhost:8001
```

---

## 📊 Verify Complete Installation

Run this script to verify everything is working:

```bash
python -c "
import os
import sys

print('🔍 Verifying Fraud Detection Setup...')
print()

# Check Python version
print(f'✅ Python {sys.version_info.major}.{sys.version_info.minor}')

# Check directories
dirs = ['data', 'src', 'notebooks', 'serving', 'models', 'outputs']
for d in dirs:
    status = '✅' if os.path.isdir(d) else '❌'
    print(f'{status} {d}/')

# Check files
files = ['main.py', 'requirements.txt', 'README.md', '.gitignore']
for f in files:
    status = '✅' if os.path.isfile(f) else '❌'
    print(f'{status} {f}')

# Check imports
print()
print('🔍 Checking imports...')
try:
    import pandas as pd
    print('✅ pandas')
    import numpy as np
    print('✅ numpy')
    import sklearn
    print('✅ scikit-learn')
    import xgboost
    print('✅ xgboost')
    import optuna
    print('✅ optuna')
    import fastapi
    print('✅ fastapi')
    import shap
    print('✅ shap')
    print()
    print('🎉 All systems ready! Run: python main.py')
except ImportError as e:
    print(f'❌ Missing: {e}')
"
```

---

## 🔧 Advanced Configuration

### Customize Dataset Size

Edit `src/data_generator.py`:
```python
# Default: 100,000 transactions
def generate_synthetic_data(n_samples: int = 100000, fraud_rate: float = 0.015):
    
# Change to:
def generate_synthetic_data(n_samples: int = 500000, fraud_rate: float = 0.012):
```

### Customize Model Parameters

Edit `src/tune_optuna.py`:
```python
# Default: 40 trials
study.optimize(objective, n_trials=40)

# Change to:
study.optimize(objective, n_trials=100)  # More thorough search
```

### Customize Cost Function

Edit `src/tune_optuna.py`:
```python
# Default: FN=5000, FP=50
pick_threshold(p, yva, fn_cost=5000, fp_cost=50)

# Change to:
pick_threshold(p, yva, fn_cost=10000, fp_cost=100)  # More conservative
```

---

## Next Steps

1. ✅ **Setup complete!**
2. Run `python main.py`
3. Review results in `outputs/`
4. Start FastAPI: `cd serving && python app.py`
5. Explore API at http://localhost:8000/docs
6. Read `README.md` for project details
7. Check `PROJECT_GUIDE.md` for interviews

---

## Getting Help

- **Documentation:** See `README.md` and `PROJECT_GUIDE.md`
- **Issues:** Create issue on GitHub
- **Questions:** Start a discussion
- **Email:** your@email.com

---

## System Information

### Recommended Specifications

```
CPU:     Intel i5/i7 or Apple M1+ or AMD Ryzen 5+
RAM:     16GB (8GB minimum)
GPU:     Optional - RTX 3060+ for faster training (3x speedup)
Storage: 10GB SSD
Network: 10 Mbps+ for dependency installation
```

### Performance Benchmarks

On Intel i7-10700K:
- Data generation: 30 seconds
- Baseline training: 2 minutes
- Optuna tuning (40 trials): 15-20 minutes
- Evaluation: 2 minutes
- **Total: ~25 minutes**

---

## Deactivating Virtual Environment

When done working:

```bash
# Windows / macOS / Linux
deactivate

# Verify (prompt should return to normal)
```

---

## Important Notes

⚠️ **Always activate the virtual environment before working:**
```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

⚠️ **Don't commit large files to GitHub:**
- Models (`.joblib` files)
- Data files (`.parquet`, `.csv`)
- Output visualizations (`.png`)
- Use `.gitignore` (already configured)

---

**Setup complete! 🎉 Ready to build fraud detection models!**
