"""
train.py
--------
Trains multiple regression models, selects the best one, and saves it.
"""

import os
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score


# ── Model Registry ─────────────────────────────────────────────────────────────
MODELS = {
    "Linear Regression": LinearRegression(),
    "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42),
}


def train_all_models(X_train, y_train) -> dict:
    """Train every model in the registry and return a dict of fitted models."""
    fitted = {}
    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        print(f"[✓] Trained: {name}")
    return fitted


def select_best_model(fitted_models: dict, X_val, y_val) -> tuple:
    """Choose the model with the highest R² on validation data."""
    best_name, best_model, best_score = None, None, -np.inf
    for name, model in fitted_models.items():
        score = r2_score(y_val, model.predict(X_val))
        print(f"    {name:25s}  R²= {score:.4f}")
        if score > best_score:
            best_score, best_name, best_model = score, name, model
    print(f"\n[★] Best model → {best_name}  (R²= {best_score:.4f})")
    return best_name, best_model


def save_model(model, path: str = "models/best_model.pkl"):
    """Persist the trained model to disk with joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"[✓] Model saved → {path}")


def load_model(path: str = "models/best_model.pkl"):
    """Load a previously saved model."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model at: {path}")
    model = joblib.load(path)
    print(f"[✓] Model loaded from {path}")
    return model
