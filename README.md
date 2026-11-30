# Climate Adaptation Decision Platform (UN SDG 13)

An ML-based climate risk assessment and adaptation decision-support platform aligned with **UN Sustainable Development Goal 13 (Climate Action)**, built with **Python**, **Flask**, and **scikit-learn**.

## Features

- **Dual ML Prediction Pipeline (scikit-learn)**:
  - `RandomForestClassifier` predicts the **Climate Risk Tier** (`Low`, `Moderate`, `High`, `Critical`) with class probabilities.
  - `GradientBoostingRegressor` predicts a continuous **Climate Vulnerability Index** (0–100).
- **UN SDG 13 Action Recommendations**: Maps predicted hazards (flooding, heat stress, drought, coastal surge) to concrete adaptation interventions tagged to **SDG 13.1** (resilience & adaptive capacity), **SDG 13.2** (climate policy integration), and **SDG 13.3** (early warning & capacity building).
- **Flask Web App & REST API**: Interactive web dashboard for planners and researchers plus JSON API endpoints (`/api/predict`, `/api/metrics`, `/api/health`).
- **Reproducible Dataset & Training**: Includes a 1,200-sample regional climate indicator dataset (`data/climate_adaptation_data.csv`) and automated training pipeline (`ml/train_model.py`).

## Tech Stack

- **Backend**: Python 3.11+, Flask 3
- **Machine Learning**: scikit-learn, pandas, numpy, joblib
- **Frontend**: HTML5, CSS3, Jinja2 Templates, Chart.js

## Getting Started

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1. Train the scikit-learn models (generates models/*.joblib + metrics)
python ml/train_model.py

# 2. Launch the Flask web application
python run.py
```

Open `http://localhost:5000` in your browser.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Climate Adaptation Decision Dashboard |
| `POST` | `/api/predict` | Submit regional climate & socioeconomic indicators, receive risk tier, vulnerability score, and SDG 13 action plan |
| `GET` | `/api/metrics` | Returns trained model evaluation metrics (accuracy, F1, R², MAE) |
| `GET` | `/api/health` | Service and model readiness check |

## Author

**Santhosh S** — [GitHub](https://github.com/Santos-Dev-git)
