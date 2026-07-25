import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Load training and testing datasets
X_train = pd.read_csv("../data/processed/X_train.csv")
X_test = pd.read_csv("../data/processed/X_test.csv")

# Categorical columns to encode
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

# Create folder to save encoders
os.makedirs("../models/encoders", exist_ok=True)

# Dictionary to store encoders
encoders = {}

# Encode categorical columns
for column in categorical_columns:

    # Create a new LabelEncoder for each column
    encoder = LabelEncoder()

    # Learn from training data and encode it
    X_train[column] = encoder.fit_transform(X_train[column])

    # Encode test data using the same mapping
    try:
        X_test[column] = encoder.transform(X_test[column])
    except ValueError as e:
        print(f"Error in column '{column}': {e}")
        raise

    # Store encoder in dictionary
    encoders[column] = encoder

    # Save encoder
    joblib.dump(
        encoder,
        f"../models/encoders/{column}_encoder.pkl"
    )

# Save encoded datasets
X_train.to_csv("../data/processed/X_train_encoded.csv", index=False)
X_test.to_csv("../data/processed/X_test_encoded.csv", index=False)

print("Label Encoding Completed Successfully!")
print(f"Encoded Training Data Shape : {X_train.shape}")
print(f"Encoded Testing Data Shape  : {X_test.shape}")

print("\nFiles Saved:")
print("- X_train_encoded.csv")
print("- X_test_encoded.csv")

print("\nEncoders Saved:")
for column in categorical_columns:
    print(f"- {column}_encoder.pkl")