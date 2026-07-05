"""
evaluate.py
-----------
Prints evaluation metrics and generates a residual plot.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def print_metrics(y_true, y_pred, label: str = "Model"):
    """Print MAE, RMSE, and R² for a set of predictions."""
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)

    print(f"\n{'─'*40}")
    print(f" Evaluation -- {label}")
    print(f"{'─'*40}")
    print(f"  MAE  : {mae:>10,.2f}")
    print(f"  RMSE : {rmse:>10,.2f}")
    print(f"  R²   : {r2:>10.4f}")
    print(f"{'─'*40}\n")
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def plot_predictions(y_true, y_pred, save_path: str = "models/predictions_plot.png"):
    """Scatter plot of actual vs. predicted values + residual distribution."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Model Evaluation", fontsize=14, fontweight="bold")

    # ── Actual vs Predicted ──────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.scatter(y_true, y_pred, alpha=0.5, color="#4C72B0", edgecolors="white", linewidths=0.3)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect fit")
    ax1.set_xlabel("Actual Price ($)")
    ax1.set_ylabel("Predicted Price ($)")
    ax1.set_title("Actual vs Predicted")
    ax1.legend()

    # ── Residuals ────────────────────────────────────────────────────────────
    ax2 = axes[1]
    residuals = np.array(y_true) - np.array(y_pred)
    ax2.hist(residuals, bins=30, color="#DD8452", edgecolor="white", linewidth=0.5)
    ax2.axvline(0, color="red", linestyle="--", lw=2)
    ax2.set_xlabel("Residual (Actual − Predicted)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Residual Distribution")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[✓] Plot saved → {save_path}")
