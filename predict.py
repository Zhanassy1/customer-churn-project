import joblib
import pandas as pd


def main():
    model = joblib.load("models/churn_model.joblib")

    new_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "MonthlyCharges": 89.85,
        "TotalCharges": 1081.25,
        "PaymentMethod": "Electronic check"
    }

    data = pd.DataFrame([new_customer])

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    result = "Customer will churn" if prediction == 1 else "Customer will stay"

    print("Prediction:", result)
    print("Churn probability:", round(probability, 4))


if __name__ == "__main__":
    main()