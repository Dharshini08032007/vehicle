import random
from datetime import datetime


def calculate_vehicle_age(model_year):
    """
    Calculate vehicle age from model year.
    """
    current_year = datetime.now().year
    return current_year - model_year


def calculate_risk_score(
    model_year,
    fuel_type,
    puc_status,
    fitness_status,
    previous_violations,
    vehicle_type
):
    score = 0

    # ---------------- Vehicle Age ----------------
    age = calculate_vehicle_age(model_year)

    if age >= 15:
        score += random.randint(25, 35)
    elif age >= 10:
        score += random.randint(15, 25)
    elif age >= 5:
        score += random.randint(5, 15)
    else:
        score += random.randint(0, 5)

    # ---------------- Fuel Type ----------------
    if fuel_type == "Diesel":
        score += random.randint(15, 25)
    elif fuel_type == "Petrol":
        score += random.randint(8, 15)
    elif fuel_type == "CNG":
        score += random.randint(3, 8)
    elif fuel_type == "Hybrid":
        score += random.randint(1, 5)
    # Electric -> +0

    # ---------------- PUC Status ----------------
    if puc_status == "Expired":
        score += random.randint(20, 30)

    # ---------------- Fitness Certificate ----------------
    if vehicle_type in ["Bus", "Truck", "LCV"]:
        if fitness_status == "Expired":
            score += random.randint(10, 20)

    # ---------------- Previous Violations ----------------
    if previous_violations >= 5:
        score += random.randint(15, 25)
    elif previous_violations >= 3:
        score += random.randint(8, 15)
    elif previous_violations >= 1:
        score += random.randint(3, 8)

    # ---------------- Natural Randomness ----------------
    score += random.randint(-5, 5)

    # Keep score in valid range
    score = max(0, min(score, 100))

    return score


def calculate_risk_level(score):
    """
    Convert risk score into risk category.
    """
    if score >= 60:
        return "High"
    elif score >= 31:
        return "Medium"
    else:
        return "Low"


# ---------------- Test ----------------
if __name__ == "__main__":

    score = calculate_risk_score(
        model_year=2008,
        fuel_type="Diesel",
        puc_status="Expired",
        fitness_status="Expired",
        previous_violations=4,
        vehicle_type="Truck"
    )

    print("Risk Score :", score)
    print("Risk Level :", calculate_risk_level(score))