from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="Customer Churn Prediction API")

model = joblib.load("models/churn_model.joblib")


class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    MonthlyCharges: float
    TotalCharges: float
    PaymentMethod: str


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    risk_level: str


@app.get("/")
def read_root():
    return {"message": "Churn prediction API is running"}


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerData):
    data = pd.DataFrame([customer.model_dump()])

    prediction = int(model.predict(data)[0])
    probability = float(model.predict_proba(data)[0][1])

    if probability >= 0.7:
        risk_level = "high"
    elif probability >= 0.4:
        risk_level = "medium"
    else:
        risk_level = "low"

    return PredictionResponse(
        churn_prediction=prediction,
        churn_probability=round(probability, 4),
        risk_level=risk_level
    )