import json
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix


def main():
    df = pd.read_csv("data/Telco-Customer-Churn.csv")

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df = df.drop(columns=["customerID"])

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string", "str"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    log_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ]
    )

    rf_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=42))
        ]
    )

    log_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    log_pred = log_model.predict(X_test)
    log_proba = log_model.predict_proba(X_test)[:, 1]

    rf_pred = rf_model.predict(X_test)
    rf_proba = rf_model.predict_proba(X_test)[:, 1]

    log_accuracy = accuracy_score(y_test, log_pred)
    log_auc = roc_auc_score(y_test, log_proba)

    rf_accuracy = accuracy_score(y_test, rf_pred)
    rf_auc = roc_auc_score(y_test, rf_proba)

    print("===== Logistic Regression =====")
    print("Accuracy:", log_accuracy)
    print("ROC AUC:", log_auc)
    print(classification_report(y_test, log_pred))
    print(confusion_matrix(y_test, log_pred))

    print("===== Random Forest =====")
    print("Accuracy:", rf_accuracy)
    print("ROC AUC:", rf_auc)
    print(classification_report(y_test, rf_pred))
    print(confusion_matrix(y_test, rf_pred))

    if rf_auc > log_auc:
        best_model = rf_model
        best_model_name = "Random Forest"
        best_accuracy = rf_accuracy
        best_auc = rf_auc
    else:
        best_model = log_model
        best_model_name = "Logistic Regression"
        best_accuracy = log_accuracy
        best_auc = log_auc

    print("Best model:", best_model_name)

    joblib.dump(best_model, "models/churn_model.joblib")
    print("Best model saved to models/churn_model.joblib")

    metrics = {
        "best_model": best_model_name,
        "accuracy": round(best_accuracy, 4),
        "roc_auc": round(best_auc, 4)
    }

    with open("models/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("Metrics saved to models/metrics.json")


if __name__ == "__main__":
    main()