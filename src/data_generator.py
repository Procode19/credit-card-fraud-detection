"""
Synthetic Credit Card Transaction Data Generator
Generates realistic transaction data for fraud detection model training.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import hashlib

def hash_id(value: str, salt: str = "fraud_detection_2024") -> str:
    """Hash sensitive IDs for privacy."""
    return hashlib.md5(f"{value}{salt}".encode()).hexdigest()[:16]

def generate_synthetic_data(n_samples: int = 100000, fraud_rate: float = 0.015) -> pd.DataFrame:
    """
    Generate synthetic transaction data.
    
    Args:
        n_samples: Total number of transactions
        fraud_rate: Proportion of fraudulent transactions (default 1.5%)
    
    Returns:
        DataFrame with transaction features
    """
    np.random.seed(42)
    
    # Timestamps over 6 months
    start_date = datetime(2023, 7, 1)
    timestamps = [start_date + timedelta(seconds=np.random.randint(0, 15552000)) 
                  for _ in range(n_samples)]
    
    # Feature distributions
    amounts_normal = np.random.lognormal(mean=4.5, sigma=1.2, size=n_samples)
    amounts_fraud = np.random.lognormal(mean=5.5, sigma=1.5, size=n_samples)
    
    merchants = np.random.choice(
        ["grocery", "gas_station", "restaurant", "hotel", "airline", 
         "online_retail", "pharmacy", "entertainment", "utilities", "other"],
        size=n_samples,
        p=[0.25, 0.15, 0.15, 0.10, 0.08, 0.12, 0.05, 0.05, 0.03, 0.02]
    )
    
    cities = np.random.choice(
        ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", 
         "Pune", "Kolkata", "Dubai", "Singapore", "NYC"],
        size=n_samples,
        p=[0.2, 0.15, 0.15, 0.12, 0.10, 0.10, 0.08, 0.05, 0.03, 0.02]
    )
    
    devices = np.random.choice(["mobile", "web", "atm", "chip_reader"], 
                               size=n_samples, p=[0.4, 0.35, 0.15, 0.1])
    
    channels = np.random.choice(["online", "offline", "atm", "mobile_wallet"],
                                size=n_samples, p=[0.35, 0.35, 0.15, 0.15])
    
    is_fraud = np.concatenate([
        np.ones(int(n_samples * fraud_rate)),
        np.zeros(n_samples - int(n_samples * fraud_rate))
    ])
    np.random.shuffle(is_fraud)
    
    # Adjust amounts based on fraud
    amounts = np.where(is_fraud == 1, amounts_fraud, amounts_normal)
    amounts = np.clip(amounts, 10, 500000)  # Realistic range
    
    # Derived features
    hours = np.array([ts.hour for ts in timestamps])
    days_of_week = np.array([ts.weekday() for ts in timestamps])
    
    # Historical features (simulated)
    prev_24h_tx_count = np.random.poisson(5, size=n_samples)
    prev_24h_amt = prev_24h_tx_count * np.random.lognormal(mean=4.5, sigma=0.8)
    prev_1h_tx_count = np.random.poisson(1, size=n_samples)
    velocity_amt_1h = prev_1h_tx_count * np.random.lognormal(mean=4.0, sigma=0.8)
    
    # Fraud indicators
    is_international = (np.random.rand(n_samples) < 0.15).astype(int)
    is_night = ((hours >= 22) | (hours < 6)).astype(int)
    
    # Corrupt these features slightly for fraud
    for idx in np.where(is_fraud == 1)[0][:len(np.where(is_fraud == 1)[0])//2]:
        is_international[idx] = 1 if np.random.rand() < 0.7 else is_international[idx]
        prev_24h_tx_count[idx] = max(0, prev_24h_tx_count[idx] - 5)
        velocity_amt_1h[idx] = velocity_amt_1h[idx] * np.random.uniform(1.5, 3.0)
    
    df = pd.DataFrame({
        'tx_id': [f"TX{str(i).zfill(8)}" for i in range(n_samples)],
        'ts': timestamps,
        'amount': amounts,
        'merchant_cat': merchants,
        'merchant_id_hash': [hash_id(f"merchant_{i}") for i in np.random.randint(0, 5000, n_samples)],
        'card_id_hash': [hash_id(f"card_{i}") for i in np.random.randint(0, 10000, n_samples)],
        'city': cities,
        'country': np.where(is_international, 
                           np.random.choice(["UAE", "SG", "US", "UK"], size=n_samples),
                           "India"),
        'device_type': devices,
        'channel': channels,
        'hour': hours,
        'dayofweek': days_of_week,
        'prev_24h_tx_count_card': prev_24h_tx_count.astype(float),
        'prev_24h_amt_card': prev_24h_amt,
        'prev_1h_tx_count_card': prev_1h_tx_count.astype(float),
        'velocity_amt_1h': velocity_amt_1h,
        'is_international': is_international,
        'is_night': is_night,
        'is_fraud': is_fraud.astype(int)
    })
    
    # Sort by timestamp for temporal consistency
    df = df.sort_values('ts').reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    # Generate dataset
    df = generate_synthetic_data(n_samples=100000, fraud_rate=0.015)
    
    # Save to CSV
    df.to_csv("data/transactions.csv", index=False)
    print(f"✅ Generated dataset: {df.shape}")
    print(f"   Fraud rate: {df['is_fraud'].mean():.3%}")
    print(f"   Date range: {df['ts'].min()} to {df['ts'].max()}")
    print(f"   Saved to: data/transactions.csv")
    
    # Also save as Parquet for efficiency
    df.to_parquet("data/transactions.parquet")
    print(f"✅ Also saved as Parquet: data/transactions.parquet")
