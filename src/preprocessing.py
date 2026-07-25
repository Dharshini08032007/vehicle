import pandas as pd

# Load raw dataset
df = pd.read_csv("../data/raw/vehicle_dataset.csv")

# Handle missing values
df["fitness_status"] = df["fitness_status"].fillna("Not Required")

# Categorical columns
categorical_columns = [
    "manufacturer",
    "model",
    "vehicle_type",
    "fuel_type",
    "owner_type",
    "registration_state",
    "puc_status",
    "fitness_status"
]

# Unique values
print("=" * 50)
print("Unique Values in Categorical Columns")

for col in categorical_columns:
    print(f"\n{col}:")
    print(df[col].unique())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Missing values
print("\n" + "=" * 50)
print("Missing Values")
print(df.isnull().sum())

# Duplicate rows
print("\n" + "=" * 50)
print("Duplicate Rows")
print(df.duplicated().sum())

# Save processed dataset
df.to_csv("../data/processed/vehicle_dataset.csv", index=False)

print("\nProcessed dataset saved successfully!")