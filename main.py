"""
main.py -- Entry Point
----------------------
Generates the dataset, runs the full ML pipeline, and saves outputs.

Usage:
    python main.py
"""
import sys, io
# Force UTF-8 output on Windows consoles
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


import os
import sys
import numpy as np
import pandas as pd
import joblib

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_preprocessing import preprocess
from train import train_all_models, select_best_model, save_model
from evaluate import print_metrics, plot_predictions


# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join("data", "housing.csv")
MODEL_PATH  = os.path.join("models", "best_model.pkl")
SCALER_PATH = os.path.join("models", "scaler.pkl")
PLOT_PATH   = os.path.join("models", "predictions_plot.png")
RANDOM_SEED = 42


# ═════════════════════════════════════════════════════════════════════════════
# Step 0 — Generate synthetic housing dataset
# ═════════════════════════════════════════════════════════════════════════════

def generate_dataset(n: int = 1000, seed: int = RANDOM_SEED, save_path: str = DATA_PATH):
    """Create and save a synthetic housing CSV."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    rng = np.random.default_rng(seed)

    area             = rng.integers(600,  4000, n)
    bedrooms         = rng.integers(1,    6,    n)
    bathrooms        = rng.integers(1,    4,    n)
    floors           = rng.integers(1,    4,    n)
    age              = rng.integers(0,    50,   n)
    garage           = rng.integers(0,    2,    n)
    pool             = rng.integers(0,    2,    n)
    distance_to_city = rng.uniform(1,    40,   n)

    # Deterministic price formula + noise
    noise = rng.normal(0, 15_000, n)
    price = (
          80   * area
        + 10_000 * bedrooms
        + 8_000  * bathrooms
        + 5_000  * floors
        - 500    * age
        + 20_000 * garage
        + 25_000 * pool
        - 1_000  * distance_to_city
        + noise
    ).clip(50_000, 1_200_000).astype(int)

    df = pd.DataFrame({
        "area": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "floors": floors, "age": age, "garage": garage,
        "pool": pool, "distance_to_city": distance_to_city.round(2),
        "price": price,
    })

    df.to_csv(save_path, index=False)
    print(f"[✓] Dataset generated → {save_path}  ({n} records)")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "=" * 50)
    print("   Basic ML Pipeline -- House Price Predictor")
    print("=" * 50)

    # ── 0. Generate data ─────────────────────────────────────────────────────
    print("\n[Step 0] Generating dataset …")
    generate_dataset()

    # ── 1. Preprocess ────────────────────────────────────────────────────────
    print("\n[Step 1] Preprocessing …")
    X_train, X_test, y_train, y_test, scaler = preprocess(DATA_PATH)

    # Save scaler for later inference use
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[✓] Scaler saved → {SCALER_PATH}")

    # ── 2. Train ─────────────────────────────────────────────────────────────
    print("\n[Step 2] Training models …")
    fitted_models = train_all_models(X_train, y_train)

    # ── 3. Select best ───────────────────────────────────────────────────────
    print("\n[Step 3] Selecting best model (on test set) …")
    best_name, best_model = select_best_model(fitted_models, X_test, y_test)

    # ── 4. Evaluate ──────────────────────────────────────────────────────────
    print("\n[Step 4] Evaluating best model …")
    y_pred = best_model.predict(X_test)
    print_metrics(y_test, y_pred, label=best_name)
    plot_predictions(y_test, y_pred, save_path=PLOT_PATH)

    # ── 5. Save ──────────────────────────────────────────────────────────────
    print("[Step 5] Saving best model …")
    save_model(best_model, MODEL_PATH)

    print("\n[DONE] Pipeline complete! Check the 'models/' folder for outputs.\n")


if __name__ == "__main__":
    main()
