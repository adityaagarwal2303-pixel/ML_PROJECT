"""
data_preprocessing.py
---------------------
Handles loading, cleaning, scaling, and splitting the housing dataset.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV dataset into a pandas DataFrame."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")
    df = pd.read_csv(filepath)
    print(f"[✓] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, handle missing values."""
    df = df.drop_duplicates()
    # Fill numeric NaNs with column median
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())
    print(f"[✓] Data cleaned — {df.shape[0]} rows remaining")
    return df


def split_features_target(df: pd.DataFrame, target_col: str = "price"):
    """Separate features (X) and target (y)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def scale_features(X_train, X_test):
    """Standardise features using StandardScaler (fit on train, transform both)."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print("[✓] Features scaled with StandardScaler")
    return X_train_scaled, X_test_scaled, scaler


def preprocess(filepath: str, target_col: str = "price", test_size: float = 0.2, random_state: int = 42):
    """
    Full preprocessing pipeline.
    Returns: X_train, X_test, y_train, y_test, scaler
    """
    df = load_data(filepath)
    df = clean_data(df)

    X, y = split_features_target(df, target_col)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"[✓] Train/Test split — Train: {len(X_train)}, Test: {len(X_test)}")

    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
