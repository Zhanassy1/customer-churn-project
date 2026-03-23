from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

from .config import MODEL_PATH

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

_model = None

def _load_model():
    global _model
    if _model is None:
        path = Path(MODEL_PATH)
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")
        _model = joblib.load(path)
    return _model


@app.get("/health")
def health():
    try:
        _load_model()
        return {"status": "healthy", "model_loaded": True}
    except Exception as e:
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "model_loaded": False, "error": str(e)}
        )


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
    return {
        "message": "Churn prediction API is running",
        "docs": "/docs",
        "health": "/health"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerData):
    try:
        model = _load_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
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