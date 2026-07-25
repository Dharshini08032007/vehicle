from pathlib import Path
import pandas as pd


# ==========================================
# Base Directory
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent


# ==========================================
# Load Vehicle Database
# ==========================================

vehicle_db = pd.read_csv(
    BASE_DIR / "data" / "raw" / "vehicle_dataset.csv"
)


# ==========================================
# Vehicle Lookup Function
# ==========================================

def get_vehicle_details(vehicle_number):

    vehicle = vehicle_db[
        vehicle_db["vehicle_number"] == vehicle_number
    ]


    # Vehicle not found

    if vehicle.empty:
        return None


    # Convert row into dictionary

    vehicle_details = vehicle.iloc[0].to_dict()


    # ------------------------------------------
    # Remove target columns
    # ------------------------------------------

    vehicle_details.pop(
        "risk_score",
        None
    )

    vehicle_details.pop(
        "risk_level",
        None
    )


    # ------------------------------------------
    # Handle Missing Values
    # ------------------------------------------

    for key, value in vehicle_details.items():

        if pd.isna(value):

            if key == "fitness_status":
                vehicle_details[key] = "Not Required"

            else:
                vehicle_details[key] = "Unknown"


    return vehicle_details



# ==========================================
# Testing
# ==========================================

if __name__ == "__main__":


    # Taking first vehicle number for testing

    sample_number = vehicle_db.iloc[0]["vehicle_number"]


    result = get_vehicle_details(
        sample_number
    )


    print("=" * 50)
    print("Vehicle Details")
    print("=" * 50)


    if result:

        for key, value in result.items():

            print(
                f"{key:25}: {value}"
            )

    else:

        print("Vehicle Not Found")