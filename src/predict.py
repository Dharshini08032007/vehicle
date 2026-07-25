from pathlib import Path
from datetime import datetime

import joblib
import pandas as pd

from vehicle_lookup import get_vehicle_details


# ==========================================
# Base Directory
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent


# ==========================================
# Load XGBoost Model
# ==========================================

model = joblib.load(
    BASE_DIR / "models" / "xgboost.pkl"
)


# ==========================================
# Load Target Encoder
# ==========================================

target_encoder = joblib.load(
    BASE_DIR / "models" / "target_encoder.pkl"
)


# ==========================================
# Load Feature Encoders
# ==========================================

ENCODER_PATH = BASE_DIR / "models" / "encoders"


manufacturer_encoder = joblib.load(
    ENCODER_PATH / "manufacturer_encoder.pkl"
)

model_encoder = joblib.load(
    ENCODER_PATH / "model_encoder.pkl"
)

vehicle_type_encoder = joblib.load(
    ENCODER_PATH / "vehicle_type_encoder.pkl"
)

fuel_type_encoder = joblib.load(
    ENCODER_PATH / "fuel_type_encoder.pkl"
)

owner_type_encoder = joblib.load(
    ENCODER_PATH / "owner_type_encoder.pkl"
)

registration_state_encoder = joblib.load(
    ENCODER_PATH / "registration_state_encoder.pkl"
)

puc_status_encoder = joblib.load(
    ENCODER_PATH / "puc_status_encoder.pkl"
)

fitness_status_encoder = joblib.load(
    ENCODER_PATH / "fitness_status_encoder.pkl"
)



# ==========================================
# Prediction Function
# ==========================================

def predict_vehicle_risk(input_data):


    # ------------------------------
    # Feature Engineering
    # ------------------------------

    vehicle_age = (
        datetime.now().year -
        int(input_data["model_year"])
    )


    has_previous_violations = (
        1
        if int(input_data["previous_violations"]) > 0
        else 0
    )


    # ------------------------------
    # Encoding
    # ------------------------------

    encoded_data = {


        "manufacturer":
            manufacturer_encoder.transform(
                [input_data["manufacturer"]]
            )[0],


        "model":
            model_encoder.transform(
                [input_data["model"]]
            )[0],


        "vehicle_type":
            vehicle_type_encoder.transform(
                [input_data["vehicle_type"]]
            )[0],


        "fuel_type":
            fuel_type_encoder.transform(
                [input_data["fuel_type"]]
            )[0],


        "model_year":
            int(input_data["model_year"]),


        "owner_type":
            owner_type_encoder.transform(
                [input_data["owner_type"]]
            )[0],


        "registration_state":
            registration_state_encoder.transform(
                [input_data["registration_state"]]
            )[0],


        "puc_status":
            puc_status_encoder.transform(
                [input_data["puc_status"]]
            )[0],


        "fitness_status":
            fitness_status_encoder.transform(
                [input_data["fitness_status"]]
            )[0],


        "previous_violations":
            int(input_data["previous_violations"]),


        "vehicle_age":
            vehicle_age,


        "has_previous_violations":
            has_previous_violations

    }



    # ------------------------------
    # DataFrame
    # ------------------------------

    X = pd.DataFrame(
        [encoded_data]
    )


    # ------------------------------
    # Prediction
    # ------------------------------

    prediction = model.predict(X)


    risk_level = target_encoder.inverse_transform(
        prediction
    )[0]


    return risk_level




# ==========================================
# Testing With Vehicle Number
# ==========================================

if __name__ == "__main__":


    vehicle_number = "KL25NH5330"


    vehicle_data = get_vehicle_details(
        vehicle_number
    )


    if vehicle_data is None:

        print("Vehicle Not Found")


    else:


        result = predict_vehicle_risk(
            vehicle_data
        )


        print("=" * 50)
        print("Vehicle Risk Prediction")
        print("=" * 50)


        print("\nVehicle Details")

        for key, value in vehicle_data.items():

            print(
                f"{key:25}: {value}"
            )


        print(
            "\nPredicted Risk Level :",
            result
        )