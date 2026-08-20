import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 1. Load data
file_path = "data/climate_change_impact_on_agriculture_2024 (1).csv"
df = pd.read_csv(file_path)

# 2. Drop leakage column
df = df.drop(columns=["Economic_Impact_Million_USD"])

# 3. Encode categoricals
categorical_cols = ["Country", "Region", "Crop_Type", "Adaptation_Strategies"]
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# 4. Split features/target
X = df_encoded.drop(columns=["Crop_Yield_MT_per_HA"])
y = df_encoded["Crop_Yield_MT_per_HA"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# 5. Define models
models = {
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "XGBoost": XGBRegressor(random_state=42, verbosity=0)
}

# 6. Train + evaluate
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds)

    results.append({
        "Model": name,
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4)
    })

    print(f"\n{name} done.")

# 7. Comparison table
results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False)
print("\n=== MODEL COMPARISON ===")
print(results_df.to_string(index=False))