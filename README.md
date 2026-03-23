# Customer Churn Prediction

ML-сервис для предсказания оттока клиентов (Telco dataset). FastAPI + scikit-learn.

## Структура

```
├── app/
│   ├── main.py      # API
│   └── config.py    # конфиг (env)
├── src/
│   └── train.py     # обучение модели
├── models/          # артефакты (модель, метрики)
├── data/            # датасет Telco-Customer-Churn.csv
├── Dockerfile
└── docker-compose.yml
```

## Запуск

### Локально

```bash
# 1. Обучить модель (если ещё нет)
python -m src.train

# 2. Запуск API
uvicorn app.main:app --reload --port 8000
```

### Docker

```bash
# Сборка и запуск
docker compose up --build

# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

Модель должна существовать в `models/churn_model.joblib`. При первом запуске выполните `python -m src.train` локально и поместите модель в `models/`, либо смонтируйте volume с готовой моделью.

## API

| Endpoint | Описание |
|----------|----------|
| `GET /` | Статус |
| `GET /health` | Health check (модель загружена?) |
| `POST /predict` | Предсказание churn |

Пример `POST /predict`:

```json
{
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
```

## Обучение

- **Логистическая регрессия** vs **Random Forest**
- Выбор модели по ROC AUC
- Pipeline: StandardScaler + OneHotEncoder + классификатор

```bash
python -m src.train
# Результаты: models/churn_model.joblib, models/metrics.json
```

## Переменные окружения

| Переменная | По умолчанию |
|------------|--------------|
| `MODEL_PATH` | `models/churn_model.joblib` |
