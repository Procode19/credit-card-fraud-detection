"""
Data Preprocessing Pipeline
Handles scaling, encoding, and missing value imputation.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
import pandas as pd

# Feature groups (must match features.py)
NUM_FEATURES = [
    'amount', 'log_amount',
    'prev_24h_tx_count_card', 'prev_24h_amt_card',
    'prev_1h_tx_count_card', 'velocity_amt_1h',
    'avg_tx_amt_24h', 'velocity_ratio', 'amount_vs_avg',
    'tx_count_velocity',
    'hour', 'dayofweek'
]

CAT_FEATURES = [
    'merchant_cat', 'city', 'country',
    'device_type', 'channel',
    'is_international', 'is_night',
    'is_weekend', 'is_business_hours', 'is_early_morning',
    'merchant_cat_rare', 'high_risk_merchant',
    'high_velocity_high_amount', 'intl_high_amount', 'night_intl'
]

def create_preprocessing_pipeline() -> ColumnTransformer:
    """
    Create preprocessing pipeline for numeric and categorical features.
    
    Returns:
        ColumnTransformer with numeric and categorical transformers
    """
    
    # Numeric transformations
    numeric_transformer = SkPipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical transformations
    categorical_transformer = SkPipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine transformations
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUM_FEATURES),
            ('cat', categorical_transformer, CAT_FEATURES)
        ]
    )
    
    return preprocessor

def get_feature_names_after_transform(preprocessor: ColumnTransformer) -> list:
    """
    Get feature names after OneHotEncoding.
    
    Args:
        preprocessor: Fitted ColumnTransformer
    
    Returns:
        List of feature names after transformation
    """
    feature_names = []
    
    # Numeric features keep their names
    feature_names.extend(NUM_FEATURES)
    
    # Categorical features get encoded names
    cat_transformer = preprocessor.named_transformers_['cat']
    onehot = cat_transformer.named_steps['onehot']
    cat_feature_names = onehot.get_feature_names_out(CAT_FEATURES)
    feature_names.extend(cat_feature_names)
    
    return feature_names

if __name__ == "__main__":
    # Test preprocessing pipeline
    import numpy as np
    
    # Create dummy data
    X_dummy = pd.DataFrame({
        # Numeric
        'amount': np.random.lognormal(4.5, 1.2, 100),
        'log_amount': np.log1p(np.random.lognormal(4.5, 1.2, 100)),
        'prev_24h_tx_count_card': np.random.poisson(5, 100),
        'prev_24h_amt_card': np.random.lognormal(5, 1, 100),
        'prev_1h_tx_count_card': np.random.poisson(1, 100),
        'velocity_amt_1h': np.random.lognormal(4, 0.8, 100),
        'avg_tx_amt_24h': np.random.lognormal(4.5, 0.8, 100),
        'velocity_ratio': np.random.uniform(0, 5, 100),
        'amount_vs_avg': np.random.uniform(0, 3, 100),
        'tx_count_velocity': np.random.uniform(0, 2, 100),
        'hour': np.random.randint(0, 24, 100),
        'dayofweek': np.random.randint(0, 7, 100),
        # Categorical
        'merchant_cat': np.random.choice(['grocery', 'hotel', 'airline'], 100),
        'city': np.random.choice(['Mumbai', 'Delhi', 'Bangalore'], 100),
        'country': np.random.choice(['India', 'UAE', 'US'], 100),
        'device_type': np.random.choice(['mobile', 'web', 'atm'], 100),
        'channel': np.random.choice(['online', 'offline', 'atm'], 100),
        'is_international': np.random.choice([0, 1], 100),
        'is_night': np.random.choice([0, 1], 100),
        'is_weekend': np.random.choice([0, 1], 100),
        'is_business_hours': np.random.choice([0, 1], 100),
        'is_early_morning': np.random.choice([0, 1], 100),
        'merchant_cat_rare': np.random.choice([0, 1], 100),
        'high_risk_merchant': np.random.choice([0, 1], 100),
        'high_velocity_high_amount': np.random.choice([0, 1], 100),
        'intl_high_amount': np.random.choice([0, 1], 100),
        'night_intl': np.random.choice([0, 1], 100),
    })
    
    # Create and fit pipeline
    preprocessor = create_preprocessing_pipeline()
    X_transformed = preprocessor.fit_transform(X_dummy)
    
    print(f"✅ Preprocessing pipeline created")
    print(f"   Input shape: {X_dummy.shape}")
    print(f"   Output shape: {X_transformed.shape}")
    print(f"   Numeric features: {len(NUM_FEATURES)}")
    print(f"   Categorical features: {len(CAT_FEATURES)}")
    print(f"✅ Pipeline is ready to use!")
