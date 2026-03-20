import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

df = pd.read_csv("data/Telco-Customer-Churn.csv")

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df = df.drop(columns=["customerID"])

X = df.drop("Churn", axis=1)
y = df["Churn"] 

X_train, X_test, y_train, y_test = train_test_split( 
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = joblib.load("models/churn_model.joblib")

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Test ROC AUC:", roc_auc_score(y_test, y_proba))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:") 
print(confusion_matrix(y_test, y_pred))