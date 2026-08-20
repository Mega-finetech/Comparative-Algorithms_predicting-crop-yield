import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
file_path = "data/climate_change_impact_on_agriculture_2024 (1).csv"
df = pd.read_csv(file_path)

os.makedirs("plots", exist_ok=True)

# 1. Cardinality check for categorical columns
print("\nCARDINALITY OF CATEGORICAL COLUMNS:")
for col in ["Country", "Region", "Crop_Type", "Adaptation_Strategies"]:
    print(f"{col}: {df[col].nunique()} unique values")
    print(df[col].value_counts().head(10))
    print()

# 2. Target variable distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Crop_Yield_MT_per_HA"], kde=True)
plt.title("Distribution of Crop Yield (MT/HA)")
plt.savefig("plots/target_distribution.png")
plt.close()

# 3. Correlation matrix (numerical features only)
numerical_cols = df.select_dtypes(include=["float64", "int64"]).columns
corr = df[numerical_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("plots/correlation_matrix.png")
plt.close()

# 4. Correlation with target specifically, sorted
print("\nCORRELATION WITH CROP_YIELD_MT_per_HA:")
print(corr["Crop_Yield_MT_per_HA"].sort_values(ascending=False))

# 5. Crop yield by crop type (boxplot)
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x="Crop_Type", y="Crop_Yield_MT_per_HA")
plt.xticks(rotation=45)
plt.title("Crop Yield by Crop Type")
plt.tight_layout()
plt.savefig("plots/yield_by_crop_type.png")
plt.close()

# 6. Crop yield trend over years
plt.figure(figsize=(10, 5))
df.groupby("Year")["Crop_Yield_MT_per_HA"].mean().plot(kind="line", marker="o")
plt.title("Average Crop Yield Over Years")
plt.ylabel("Avg Crop Yield (MT/HA)")
plt.tight_layout()
plt.savefig("plots/yield_over_years.png")
plt.close()

print("\nAll plots saved to the plots/ folder.")