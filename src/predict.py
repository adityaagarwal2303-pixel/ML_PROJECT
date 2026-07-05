"""
predict.py
----------
Load the saved best model and run an inference on a new sample house.
"""

import os
import sys
import numpy as np
import joblib

# ── Allow running from project root ──────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "scaler.pkl")


def predict_single(house_features: dict) -> float:
    """
    Predict the price of one house given its features.

    Parameters
    ----------
    house_features : dict
        Keys must match the training feature columns in order:
        area, bedrooms, bathrooms, floors, age, garage, pool, distance_to_city
    """
    # Feature order must match training data columns
    feature_order = [
        "area", "bedrooms", "bathrooms", "floors",
        "age", "garage", "pool", "distance_to_city"
    ]

    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    row = np.array([[house_features[f] for f in feature_order]])
    row_scaled = scaler.transform(row)
    prediction = model.predict(row_scaled)[0]
    return prediction


if __name__ == "__main__":
    # ── Sample house to predict ───────────────────────────────────────────────
    sample_house = {
        "area":             1800,   # sq ft
        "bedrooms":            3,
        "bathrooms":           2,
        "floors":              1,
        "age":                10,   # years old
        "garage":              1,   # 1 = yes, 0 = no
        "pool":                0,   # 1 = yes, 0 = no
        "distance_to_city":    8,   # km
    }

    print("\n🏠 House to Evaluate:")
    for k, v in sample_house.items():
        print(f"   {k:20s}: {v}")

    try:
        price = predict_single(sample_house)
        print(f"\n💰 Predicted Price: ${price:,.2f}\n")
    except FileNotFoundError:
        print("\n⚠  No saved model found. Run `python main.py` first to train.\n")
