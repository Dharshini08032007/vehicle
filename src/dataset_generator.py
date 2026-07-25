import random
import string
from datetime import datetime
import os

import pandas as pd

from master_vehicle_data import VEHICLE_MASTER
from risk_engine import calculate_risk_score, calculate_risk_level


records = []

states = ["TN", "KA", "KL", "AP", "TS"]

for _ in range(10000):

    # ---------------- Manufacturer ----------------
    manufacturer = random.choice(list(VEHICLE_MASTER.keys()))

    # ---------------- Model ----------------
    model = random.choice(list(VEHICLE_MASTER[manufacturer].keys()))

    details = VEHICLE_MASTER[manufacturer][model]

    vehicle_type = details["vehicle_type"]

    fuel_type = random.choice(details["fuel_options"])

    # ---------------- Vehicle Number ----------------
    state = random.choice(states)
    rto = str(random.randint(1, 99)).zfill(2)
    letters = "".join(random.choices(string.ascii_uppercase, k=2))
    numbers = str(random.randint(1000, 9999))

    vehicle_number = f"{state}{rto}{letters}{numbers}"

    # ---------------- Model Year ----------------
    model_year = random.randint(2005, 2025)

    # ---------------- Registration Date ----------------
    month = random.randint(1, 12)
    day = random.randint(1, 28)

    registration_date = f"{model_year}-{month:02d}-{day:02d}"

    # ---------------- Owner Type ----------------
    owner_type = random.choice(
        ["Individual", "Company"]
    )

    # ---------------- Registration State ----------------
    registration_state = state

    # ---------------- PUC Status ----------------
    age = datetime.now().year - model_year

    if age >= 15:
        puc_status = random.choices(
            ["Valid", "Expired"],
            weights=[30, 70]
        )[0]

    elif age >= 8:
        puc_status = random.choices(
            ["Valid", "Expired"],
            weights=[60, 40]
        )[0]

    else:
        puc_status = random.choices(
            ["Valid", "Expired"],
            weights=[90, 10]
        )[0]

    # ---------------- Fitness Status ----------------
    if vehicle_type in ["Bus", "Truck", "LCV"]:
        fitness_status = random.choices(
            ["Valid", "Expired"],
            weights=[80, 20]
        )[0]
    else:
        fitness_status = "NA"

    # ---------------- Previous Violations ----------------
    previous_violations = random.choices(
        [0, 1, 2, 3, 4, 5],
        weights=[50, 20, 12, 8, 6, 4]
    )[0]

    # ---------------- Risk ----------------
    risk_score = calculate_risk_score(
        model_year=model_year,
        fuel_type=fuel_type,
        puc_status=puc_status,
        fitness_status=fitness_status,
        previous_violations=previous_violations,
        vehicle_type=vehicle_type
    )

    risk_level = calculate_risk_level(risk_score)

    # ---------------- Store Record ----------------
    records.append({
        "vehicle_number": vehicle_number,
        "manufacturer": manufacturer,
        "model": model,
        "vehicle_type": vehicle_type,
        "fuel_type": fuel_type,
        "model_year": model_year,
        "registration_date": registration_date,
        "owner_type": owner_type,
        "registration_state": registration_state,
        "puc_status": puc_status,
        "fitness_status": fitness_status,
        "previous_violations": previous_violations,
        "risk_score": risk_score,
        "risk_level": risk_level
    })

# ---------------- DataFrame ----------------
df = pd.DataFrame(records)

# ---------------- Save CSV ----------------
os.makedirs("../data/raw", exist_ok=True)

df.to_csv("../data/raw/vehicle_dataset.csv", index=False)

print("Dataset Generated Successfully!")
print(df.head())
print(f"\nTotal Records : {len(df)}")