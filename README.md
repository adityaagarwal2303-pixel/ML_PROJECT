# 🤖 Basic ML Project — House Price Predictor

A beginner-friendly Machine Learning project using **scikit-learn** to predict house prices using regression models.

---

## 📁 Project Structure

```
ML/
├── data/
│   └── housing.csv          # Raw dataset (auto-generated)
├── models/
│   └── best_model.pkl       # Saved trained model
├── notebooks/
│   └── exploration.ipynb    # Jupyter notebook for EDA
├── src/
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── main.py                  # Entry point — runs full pipeline
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full ML pipeline
```bash
python main.py
```

### 3. Make a single prediction
```bash
python src/predict.py
```

---

## 🔍 What's Included

| Step | File | Description |
|---|---|---|
| Data Generation | `main.py` | Creates a synthetic housing dataset |
| Preprocessing | `src/data_preprocessing.py` | Cleans, scales, and splits the data |
| Training | `src/train.py` | Trains Linear Regression & Random Forest |
| Evaluation | `src/evaluate.py` | Prints MAE, MSE, R² metrics |
| Prediction | `src/predict.py` | Predicts on new sample data |

---

## 📊 Models Used

- **Linear Regression** — Simple baseline model
- **Random Forest Regressor** — Ensemble tree-based model
- Best model is automatically saved to `models/best_model.pkl`
