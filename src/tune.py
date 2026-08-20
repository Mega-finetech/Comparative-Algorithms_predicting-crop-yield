import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load and prep data (same as before)
file_path = "data/climate_change_impact_on_agriculture_2024 (1).csv"
df = pd.read_csv(file_path)
df = df.drop(columns=["Economic_Impact_Million_USD"])

categorical_cols = ["Country", "Region", "Crop_Type", "Adaptation_Strategies"]
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

X = df_encoded.drop(columns=["Crop_Yield_MT_per_HA"])
y = df_encoded["Crop_Yield_MT_per_HA"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Define param grids per model
param_grids = {
    "Decision Tree": {
        "model": DecisionTreeRegressor(random_state=42),
        "params": {
            "max_depth": [3, 5, 7, 10, 15],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 5, 10, 20]
        }
    },
    "Random Forest": {
        "model": RandomForestRegressor(random_state=42),
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 5, 10]
        }
    },
    "Gradient Boosting": {
        "model": GradientBoostingRegressor(random_state=42),
        "params": {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [2, 3, 5],
            "subsample": [0.8, 1.0]
        }
    },
    "XGBoost": {
        "model": XGBRegressor(random_state=42, verbosity=0),
        "params": {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [2, 3, 5, 7],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0]
        }
    }
}

# 3. Tune each model
best_models = {}
results = []

for name, config in param_grids.items():
    print(f"\nTuning {name}...")
    search = RandomizedSearchCV(
        config["model"],
        config["params"],
        n_iter=20,
        cv=5,
        scoring="r2",
        random_state=42,
        n_jobs=-1
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    best_models[name] = best_model

    preds = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds)

    results.append({
        "Model": name,
        "Best Params": search.best_params_,
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4)
    })

    print(f"{name} best params: {search.best_params_}")
    print(f"{name} test R2: {r2:.4f}")

# 4. Comparison table
results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False)
print("\n=== TUNED MODEL COMPARISON ===")
print(results_df[["Model", "MAE", "MSE", "RMSE", "R2"]].to_string(index=False))