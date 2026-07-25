import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Load feature engineered dataset
df = pd.read_csv("../data/processed/feature_engineered_dataset.csv")

# Features
X = df.drop(columns=["vehicle_number", "registration_date", "risk_score", "risk_level"])

# Target
y = df["risk_level"]

# Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create processed folder if it doesn't exist
os.makedirs("../data/processed", exist_ok=True)

# Save datasets
X_train.to_csv("../data/processed/X_train.csv", index=False)
X_test.to_csv("../data/processed/X_test.csv", index=False)

y_train.to_csv("../data/processed/y_train.csv", index=False)
y_test.to_csv("../data/processed/y_test.csv", index=False)

# Print details
print("Train-Test Split Completed!")
print(f"X_train Shape: {X_train.shape}")
print(f"X_test Shape : {X_test.shape}")
print(f"y_train Shape: {y_train.shape}")
print(f"y_test Shape : {y_test.shape}")

print("\nFiles Saved:")
print("- X_train.csv")
print("- X_test.csv")
print("- y_train.csv")
print("- y_test.csv")