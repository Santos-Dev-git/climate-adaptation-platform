# Climate Adaptation Decision Platform (UN SDG 13)

An ML-based climate risk assessment, what-if intervention simulator, and decision-support platform aligned with **UN Sustainable Development Goal 13 (Climate Action)**, built with **Python**, **Flask**, and **scikit-learn**.

## Features

- **Dual scikit-learn ML Pipeline**:
  - `RandomForestClassifier` predicts **Climate Risk Tier** (`Low`, `Moderate`, `High`, `Critical`) with class probabilities.
  - `GradientBoostingRegressor` predicts a continuous **Climate Vulnerability Index** (0–100) and extracts top feature importances.
- **What-If Intervention Simulator (`/api/simulate`)**: Simulates adaptation investments (+green cover, +infrastructure resilience, +early warning coverage) and quantifies the exact drop in vulnerability index.
- **UN SDG 13 Action Recommendations**: Maps predicted climate hazards to targeted interventions tagged to **SDG 13.1**, **SDG 13.2**, and **SDG 13.3**.
- **Interactive Flask + Chart.js Dashboard**: Includes regional presets (Chennai Coastal Surge, Arid Drought Belt, Urban Heat Island, Resilient Mountain Basin), live probability bar charts, and batch CSV prediction (`/api/batch-predict`).
- **Tested & Containerized**: Includes `pytest` test suite, `Dockerfile`, and GitHub Actions CI.

## Model Performance

![Model Evaluation](docs/model_evaluation.png)

## Quick Start

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1. Train models & inspect metrics
python ml/train_model.py

# 2. Run automated tests
pytest -v

# 3. Start the Flask web app (http://localhost:5000)
python run.py
```

Or run with Docker:

```bash
docker build -t climate-adaptation-platform .
docker run -p 5000:5000 climate-adaptation-platform
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Dashboard with Regional Presets & Chart.js |
| `POST` | `/api/predict` | Single-region vulnerability & SDG 13 recommendation prediction |
| `POST` | `/api/simulate` | What-if intervention simulator comparing baseline vs. upgraded resilience |
| `POST` | `/api/batch-predict` | Upload a CSV (`file`) to score multiple regions in batch |
| `GET` | `/api/metrics` | Trained model evaluation metrics & top feature importances |
| `GET` | `/api/scenarios` | Built-in regional scenario presets |
| `GET` | `/api/health` | Service and model readiness check |

## Author

**Santhosh S** — [GitHub](https://github.com/Santos-Dev-git)
