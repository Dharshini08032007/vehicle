import pandas as pd

# Load the preprocessed dataset
df = pd.read_csv("../data/processed/vehicle_dataset.csv")

# Check dataset
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# ==========================================
# Feature Engineering
# ==========================================

# Current year
CURRENT_YEAR = 2026

# 1. Vehicle Age
df["vehicle_age"] = CURRENT_YEAR - df["model_year"]

# 2. Has Previous Violations
df["has_previous_violations"] = (
    df["previous_violations"] > 0
).astype(int)

# ==========================================
# Verify New Features
# ==========================================

print("\nVehicle Age Feature:")
print(df[["model_year", "vehicle_age"]].head())

print("\nPrevious Violations Feature:")
print(
    df[
        [
            "previous_violations",
            "has_previous_violations"
        ]
    ].head()
)

# ==========================================
# Save Feature Engineered Dataset
# ==========================================

df.to_csv(
    "../data/processed/feature_engineered_dataset.csv",
    index=False
)

print("\nFeature Engineering Completed Successfully!")
print("Feature engineered dataset saved successfully!")
print(df.columns)