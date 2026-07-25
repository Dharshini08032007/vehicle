from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from vehicle_lookup import get_vehicle_details
from predict import predict_vehicle_risk


# ==========================================
# Create FastAPI App
# ==========================================

app = FastAPI(
    title="Vehicle Risk Prediction API",
    description="Predicts vehicle environmental risk using XGBoost",
    version="1.0.0"
)


# ==========================================
# Request Schema
# ==========================================

class VehicleRequest(BaseModel):
    vehicle_number: str


# ==========================================
# Home Route
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Vehicle Risk Prediction API is Running"
    }


# ==========================================
# Prediction Route
# ==========================================

@app.post("/predict")
def predict(request: VehicleRequest):

    vehicle_data = get_vehicle_details(
        request.vehicle_number
    )

    if vehicle_data is None:

        raise HTTPException(
            status_code=404,
            detail="Vehicle Number Not Found"
        )

    risk = predict_vehicle_risk(
        vehicle_data
    )

    return {

        "vehicle_number": request.vehicle_number,

        "manufacturer": vehicle_data["manufacturer"],

        "model": vehicle_data["model"],

        "vehicle_type": vehicle_data["vehicle_type"],

        "fuel_type": vehicle_data["fuel_type"],

        "risk_level": risk

    }