import json
from pathlib import Path
from flask import Flask, jsonify, render_template, request
import joblib
import pandas as pd

from ml.recommendations import generate_sdg13_recommendations
from ml.train_model import FEATURE_COLS, MODELS_DIR, train_and_save

app = Flask(__name__)

_classifier = None
_regressor = None
_metrics = None


def load_artifacts():
    global _classifier, _regressor, _metrics
    clf_path = MODELS_DIR / "risk_classifier.joblib"
    reg_path = MODELS_DIR / "vulnerability_regressor.joblib"
    metrics_path = MODELS_DIR / "metrics.json"

    if not clf_path.exists() or not reg_path.exists():
        train_and_save()

    _classifier = joblib.load(clf_path)
    _regressor = joblib.load(reg_path)
    _metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}


def parse_input(payload: dict) -> dict:
    return {
        "region_type": str(payload.get("region_type", "Coastal")),
        "avg_temp_anomaly_c": float(payload.get("avg_temp_anomaly_c", 1.5)),
        "annual_rainfall_mm": float(payload.get("annual_rainfall_mm", 1200)),
        "extreme_heat_days": int(payload.get("extreme_heat_days", 40)),
        "flood_events_5yr": int(payload.get("flood_events_5yr", 5)),
        "drought_index": float(payload.get("drought_index", 0.35)),
        "coastal_elevation_m": float(payload.get("coastal_elevation_m", 12.0)),
        "population_density": float(payload.get("population_density", 3500)),
        "green_cover_pct": float(payload.get("green_cover_pct", 22.0)),
        "infrastructure_resilience": float(payload.get("infrastructure_resilience", 55.0)),
        "early_warning_coverage_pct": float(payload.get("early_warning_coverage_pct", 65.0)),
    }


@app.route("/")
def index():
    if _metrics is None:
        load_artifacts()
    return render_template("index.html", metrics=_metrics)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "models_loaded": _classifier is not None and _regressor is not None})


@app.route("/api/metrics")
def metrics():
    if _metrics is None:
        load_artifacts()
    return jsonify(_metrics)


@app.route("/api/predict", methods=["POST"])
def predict():
    if _classifier is None or _regressor is None:
        load_artifacts()

    payload = request.get_json(silent=True) or request.form.to_dict()
    try:
        features = parse_input(payload)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid numeric input: {exc}"}), 400

    df = pd.DataFrame([features])[FEATURE_COLS]
    risk_tier = str(_classifier.predict(df)[0])
    probas = {
        str(cls): round(float(prob), 4)
        for cls, prob in zip(_classifier.classes_, _classifier.predict_proba(df)[0])
    }
    vulnerability_index = round(float(max(0.0, min(100.0, _regressor.predict(df)[0]))), 2)
    recommendations = generate_sdg13_recommendations(features, risk_tier, vulnerability_index)

    return jsonify(
        {
            "input": features,
            "risk_tier": risk_tier,
            "vulnerability_index": vulnerability_index,
            "probabilities": probas,
            "sdg13_recommendations": recommendations,
        }
    )
