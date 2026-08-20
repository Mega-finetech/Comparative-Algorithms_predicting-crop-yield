import pandas as pd

print("Program started successfully!")

# Load the dataset
file_path = "data/climate_change_impact_on_agriculture_2024 (1).csv"

df = pd.read_csv(file_path)

# Display the first 5 rows
print("\nFIRST 5 ROWS:")
print(df.head())

# Dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# Column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Dataset information
print("\nDATASET INFORMATION:")
df.info()

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Duplicate rows
print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())