# Crop Yield Prediction under Climate Change 🌾

A comparative machine learning project that predicts crop yield from historical climate and agricultural data, benchmarking four regression algorithms — **Decision Tree**, **Random Forest**, **Gradient Boosting**, and **XGBoost** — to determine which best captures the relationship between climate conditions and agricultural output.

## Overview

Climate change has made agricultural production increasingly unpredictable. This project uses a data-driven approach to model how temperature, precipitation, CO₂ emissions, and other climate/agricultural factors relate to crop yield, comparing four tree-based algorithms to identify the most reliable predictor — and to understand *why* it performs the way it does.

## Key Findings

- **Data leakage caught and removed**: `Economic_Impact_Million_USD` correlated at r = 0.73 with the target — nearly 3× stronger than any other variable — but was excluded as a feature since it's a plausible *consequence* of yield rather than a legitimate predictor.
- **Overfitting demonstrated and fixed**: the untuned Decision Tree scored R² = **-0.30** (worse than predicting the mean); after depth-limiting via hyperparameter tuning, it jumped to R² = **0.33**, on par with the ensemble methods.
- **Random Forest was the best-performing model** after tuning (R² = 0.3286), though all four algorithms converged to a similar ~0.32–0.33 R² ceiling.
- **Average temperature dominates**: it accounts for **~88% of feature importance** in the winning model, despite only a modest linear correlation with yield (r = 0.26) — resolved by a partial dependence analysis showing a non-linear, inverted-U "optimal range" relationship that correlation coefficients can't detect but tree-based models can.

## Dataset

10,000 records × 15 variables covering climate, agriculture, location, and crop production data (1990–2024) across 10 countries, 34 regions, and 10 crop types. Target variable: `Crop_Yield_MT_per_HA`.

## Tech Stack

- Python, pandas, NumPy
- scikit-learn (Decision Tree, Random Forest, Gradient Boosting, preprocessing, evaluation)
- XGBoost
- Matplotlib, Seaborn (visualization)
- Jupyter (optional exploration)

## Project Structure

```
CM_ALGORITHMS/
│
├── data/                  # Raw dataset (CSV)
├── notebooks/              # Optional exploratory notebooks
├── src/
│   ├── eda.py               # Exploratory data analysis + visualizations
│   ├── train.py              # Baseline model training + evaluation
│   ├── tune.py                # Hyperparameter tuning (RandomizedSearchCV)
│   └── feature_importance.py   # Feature importance + partial dependence + model saving
├── models/                 # Saved trained model (.pkl)
├── plots/                  # Generated EDA and evaluation charts
└── main.py                 # Entry point for dataset loading/inspection
```

## Methodology

1. **Data cleaning** — verified zero missing values and zero duplicates across all 10,000 rows.
2. **EDA** — examined target distribution, correlation matrix, and categorical cardinality.
3. **Leakage removal** — dropped `Economic_Impact_Million_USD` for causal/leakage reasons.
4. **Encoding** — one-hot encoded `Country`, `Region`, `Crop_Type`, and `Adaptation_Strategies`.
5. **Train/test split** — 80/20 split, `random_state=42`.
6. **Baseline training** — all four models trained with default hyperparameters.
7. **Hyperparameter tuning** — `RandomizedSearchCV` with 5-fold cross-validation, 20 iterations per model.
8. **Evaluation** — MAE, MSE, RMSE, and R² across all models.
9. **Feature importance & partial dependence** — identified and explained the dominant driver of yield.

## Results

| Model              | MAE    | MSE    | RMSE   | R²      |
|--------------------|--------|--------|--------|---------|
| Random Forest      | 0.7152 | 0.7087 | 0.8418 | **0.3286** |
| Decision Tree      | 0.7159 | 0.7099 | 0.8426 | 0.3274  |
| Gradient Boosting  | 0.7178 | 0.7142 | 0.8451 | 0.3233  |
| XGBoost            | 0.7195 | 0.7184 | 0.8476 | 0.3194  |

*(Tuned results — see report for baseline comparison and full analysis.)*

## Setup & Usage

```bash
# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter

# Run the pipeline
python src/eda.py
python src/train.py
python src/tune.py
python src/feature_importance.py
```

## License

[Add your license here, e.g. MIT]
