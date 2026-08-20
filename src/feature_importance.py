import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

# 1. Load and prep data (same pipeline as before)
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

# 2. Train the best model with its tuned params (Random Forest won)
best_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=5,
    min_samples_split=2,
    min_samples_leaf=5,
    random_state=42
)
best_model.fit(X_train, y_train)

# 3. Feature importance
importances = best_model.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\n=== TOP 15 FEATURE IMPORTANCES ===")
print(importance_df.head(15).to_string(index=False))

# 4. Plot top 15
os.makedirs("plots", exist_ok=True)
plt.figure(figsize=(10, 8))
top15 = importance_df.head(15)
plt.barh(top15["Feature"], top15["Importance"])
plt.gca().invert_yaxis()
plt.title("Top 15 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("plots/feature_importance.png")
plt.close()

# 5. Save the best model
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/best_model_random_forest.pkl")
print("\nModel saved to models/best_model_random_forest.pkl")

from sklearn.inspection import PartialDependenceDisplay

# 6. Partial dependence plot for Average_Temperature_C
fig, ax = plt.subplots(figsize=(8, 6))
PartialDependenceDisplay.from_estimator(
    best_model, X_train, features=["Average_Temperature_C"], ax=ax
)
plt.title("Partial Dependence: Average Temperature vs Crop Yield")
plt.tight_layout()
plt.savefig("plots/pdp_temperature.png")
plt.close()
print("\nPartial dependence plot saved to plots/pdp_temperature.png")