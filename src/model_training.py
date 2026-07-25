from pathlib import Path
import os
import time
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
import mlflow.xgboost

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# ==========================================
# Base Directory
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent


# ==========================================
# Create Folders
# ==========================================

os.makedirs(BASE_DIR / "models", exist_ok=True)
os.makedirs(BASE_DIR / "results", exist_ok=True)


# ==========================================
# Load Data
# ==========================================

X_train = pd.read_csv(
    BASE_DIR / "data" / "processed" / "X_train_encoded.csv"
)

X_test = pd.read_csv(
    BASE_DIR / "data" / "processed" / "X_test_encoded.csv"
)

y_train = pd.read_csv(
    BASE_DIR / "data" / "processed" / "y_train.csv"
).squeeze()

y_test = pd.read_csv(
    BASE_DIR / "data" / "processed" / "y_test.csv"
).squeeze()


# ==========================================
# Encode Target
# ==========================================

target_encoder = LabelEncoder()

y_train = target_encoder.fit_transform(y_train)
y_test = target_encoder.transform(y_test)

joblib.dump(
    target_encoder,
    BASE_DIR / "models" / "target_encoder.pkl"
)


# ==========================================
# MLflow Experiment
# ==========================================

mlflow.set_experiment("Vehicle Risk Prediction")


# ==========================================
# Models
# ==========================================

models = {

    "Decision Tree": DecisionTreeClassifier(
        max_depth=6,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="mlogloss"
    )

}


# ==========================================
# Results Storage
# ==========================================

results = []


# ==========================================
# Train Models
# ==========================================

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Training : {model_name}")
    print("=" * 60)

    start = time.time()

    with mlflow.start_run(run_name=model_name):

        # -------------------------
        # Train
        # -------------------------

        model.fit(X_train, y_train)

        training_time = time.time() - start

        # -------------------------
        # Prediction
        # -------------------------

        y_pred = model.predict(X_test)

        # -------------------------
        # Metrics
        # -------------------------

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            average="weighted"
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="weighted"
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="weighted"
        )

        # -------------------------
        # Save Results
        # -------------------------

        results.append({

            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "Training Time (s)": training_time

        })

        # -------------------------
        # MLflow Parameters
        # -------------------------

        mlflow.log_param("model", model_name)
        mlflow.log_param("random_state", 42)

        # -------------------------
        # MLflow Metrics
        # -------------------------

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("training_time", training_time)

        # -------------------------
        # Print Results
        # -------------------------

        print(f"\nAccuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1 Score  : {f1:.4f}")
        print(f"Time Taken: {training_time:.4f} sec")

        print("\nClassification Report")
        print(classification_report(y_test, y_pred))

        print("Confusion Matrix")
        print(confusion_matrix(y_test, y_pred))

        # -------------------------
        # Save Model
        # -------------------------

        model_filename = (
            model_name.lower().replace(" ", "_") + ".pkl"
        )

        joblib.dump(
            model,
            BASE_DIR / "models" / model_filename
        )

        # -------------------------
        # MLflow Model Logging
        # -------------------------

        if model_name == "XGBoost":

            mlflow.xgboost.log_model(
                model,
                artifact_path="xgboost_model"
            )

        else:

            mlflow.sklearn.log_model(
                model,
                artifact_path=model_name.lower().replace(" ", "_")
            )

        print(f"\n{model_name} completed successfully.")


# ==========================================
# Comparison Table
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n")
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(results_df)

results_df.to_csv(
    BASE_DIR / "results" / "model_comparison.csv",
    index=False
)

print("\nComparison CSV Saved Successfully!")
print("Location :", BASE_DIR / "results" / "model_comparison.csv")