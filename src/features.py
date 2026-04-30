import pandas as pd
import numpy as np

def add_features(df):
    df = df.copy()

    # -------------------------------
    # 1. Basic time features
    # -------------------------------
    if 'ts' in df.columns:
        df['ts'] = pd.to_datetime(df['ts'], errors='coerce')
        df['hour'] = df['ts'].dt.hour
        df['day'] = df['ts'].dt.day
        df['weekday'] = df['ts'].dt.weekday
    else:
        df['hour'] = 0
        df['day'] = 0
        df['weekday'] = 0

    # -------------------------------
    # 2. Amount-based features
    # -------------------------------
    df['log_amount'] = np.log1p(df['amount'])

    # -------------------------------
    # 3. Rolling / behavioral features
    # -------------------------------
    if 'card_id_hash' in df.columns:
        df = df.sort_values('ts')

        df['prev_24h_amt_card'] = df.groupby('card_id_hash')['amount'].cumsum()
        df['prev_24h_tx_count_card'] = df.groupby('card_id_hash').cumcount() + 1
    else:
        df['prev_24h_amt_card'] = df['amount']
        df['prev_24h_tx_count_card'] = 1

    # -------------------------------
    # 4. Derived features
    # -------------------------------
    df['avg_tx_amt_24h'] = (
        df['prev_24h_amt_card'] / df['prev_24h_tx_count_card']
    )

    # -------------------------------
    # 5. Encode categorical (simple)
    # -------------------------------
    for col in ['merchant_cat', 'city', 'channel']:
        if col in df.columns:
            df[col] = df[col].astype('category').cat.codes

    # -------------------------------
    # 6. Fill missing values
    # -------------------------------
    df = df.fillna(0)

    return df
def get_feature_groups():
    """Return feature groups for analysis (optional utility)."""
    return {
        "time_features": ["hour", "day", "weekday"],
        "amount_features": ["amount", "log_amount", "avg_tx_amt_24h"],
        "behavioral_features": ["prev_24h_amt_card", "prev_24h_tx_count_card"],
        "categorical_features": ["merchant_cat", "city", "channel"]
    }


def get_feature_descriptions():
    """Return descriptions of features."""
    return {
        "hour": "Hour of transaction",
        "day": "Day of month",
        "weekday": "Day of week",
        "amount": "Transaction amount",
        "log_amount": "Log-transformed amount",
        "prev_24h_amt_card": "Total spend in last 24h (approx)",
        "prev_24h_tx_count_card": "Transaction count in last 24h (approx)",
        "avg_tx_amt_24h": "Average transaction amount in last 24h",
        "merchant_cat": "Encoded merchant category",
        "city": "Encoded city",
        "channel": "Transaction channel"
    }