import csv
import io
import json
from flask import Flask, Response, jsonify, render_template, request
import joblib
import pandas as pd

from app import db
from ml.recommendations import generate_sdg13_recommendations
from ml.train_model import FEATURE_COLS, MODELS_DIR, train_and_save

app = Flask(__name__)

_classifier = None
_regressor = None
_metrics = None

PRESET_SCENARIOS = {
    "chennai_coastal": {
        "name": "Chennai Coastal Surge",
        "region_type": "Coastal",
        "avg_temp_anomaly_c": 2.1,
        "annual_rainfall_mm": 1450,
        "extreme_heat_days": 62,
        "flood_events_5yr": 9,
        "drought_index": 0.35,
        "coastal_elevation_m": 5.5,
        "population_density": 7800,
        "green_cover_pct": 16.0,
        "infrastructure_resilience": 50.0,
        "early_warning_coverage_pct": 64.0,
    },
    "arid_drought": {
        "name": "Arid Drought Belt",
        "region_type": "Arid",
        "avg_temp_anomaly_c": 2.9,
        "annual_rainfall_mm": 280,
        "extreme_heat_days": 94,
        "flood_events_5yr": 1,
        "drought_index": 0.88,
        "coastal_elevation_m": 320.0,
        "population_density": 420,
        "green_cover_pct": 9.0,
        "infrastructure_resilience": 42.0,
        "early_warning_coverage_pct": 48.0,
    },
    "urban_heat": {
        "name": "High-Density Urban Heat Island",
        "region_type": "Urban",
        "avg_temp_anomaly_c": 2.5,
        "annual_rainfall_mm": 980,
        "extreme_heat_days": 78,
        "flood_events_5yr": 6,
        "drought_index": 0.42,
        "coastal_elevation_m": 45.0,
        "population_density": 14200,
        "green_cover_pct": 11.0,
        "infrastructure_resilience": 62.0,
        "early_warning_coverage_pct": 74.0,
    },
    "resilient_mountain": {
        "name": "Resilient Mountain Basin",
        "region_type": "Mountain",
        "avg_temp_anomaly_c": 1.1,
        "annual_rainfall_mm": 1650,
        "extreme_heat_days": 12,
        "flood_events_5yr": 2,
        "drought_index": 0.15,
        "coastal_elevation_m": 1100.0,
        "population_density": 160,
        "green_cover_pct": 58.0,
        "infrastructure_resilience": 82.0,
        "early_warning_coverage_pct": 88.0,
    },
}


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
        "extreme_heat_days": int(float(payload.get("extreme_heat_days", 40))),
        "flood_events_5yr": int(float(payload.get("flood_events_5yr", 5))),
        "drought_index": float(payload.get("drought_index", 0.35)),
        "coastal_elevation_m": float(payload.get("coastal_elevation_m", 12.0)),
        "population_density": float(payload.get("population_density", 3500)),
        "green_cover_pct": float(payload.get("green_cover_pct", 22.0)),
        "infrastructure_resilience": float(payload.get("infrastructure_resilience", 55.0)),
        "early_warning_coverage_pct": float(payload.get("early_warning_coverage_pct", 65.0)),
    }


def predict_single(features: dict) -> dict:
    df = pd.DataFrame([features])[FEATURE_COLS]
    risk_tier = str(_classifier.predict(df)[0])
    probas = {
        str(cls): round(float(prob), 4)
        for cls, prob in zip(_classifier.classes_, _classifier.predict_proba(df)[0])
    }
    vulnerability_index = round(float(max(0.0, min(100.0, _regressor.predict(df)[0]))), 2)
    recommendations = generate_sdg13_recommendations(features, risk_tier, vulnerability_index)
    return {
        "input": features,
        "risk_tier": risk_tier,
        "vulnerability_index": vulnerability_index,
        "probabilities": probas,
        "sdg13_recommendations": recommendations,
    }


@app.route("/")
def index():
    if _metrics is None:
        load_artifacts()
    return render_template("index.html", metrics=_metrics, presets=PRESET_SCENARIOS)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "models_loaded": _classifier is not None and _regressor is not None})


@app.route("/api/metrics")
def metrics():
    if _metrics is None:
        load_artifacts()
    return jsonify(_metrics)


@app.route("/api/scenarios")
def scenarios():
    return jsonify(PRESET_SCENARIOS)


@app.route("/api/predict", methods=["POST"])
def predict():
    if _classifier is None or _regressor is None:
        load_artifacts()

    payload = request.get_json(silent=True) or request.form.to_dict()
    try:
        features = parse_input(payload)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid numeric input: {exc}"}), 400

    result = predict_single(features)
    result["assessment_id"] = db.log_assessment(features, result["risk_tier"], result["vulnerability_index"])
    return jsonify(result)


@app.route("/api/simulate", methods=["POST"])
def simulate():
    if _classifier is None or _regressor is None:
        load_artifacts()

    payload = request.get_json(silent=True) or {}
    try:
        baseline = parse_input(payload.get("baseline", payload))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400

    deltas = payload.get("interventions", {})
    simulated = dict(baseline)
    simulated["green_cover_pct"] = min(80.0, baseline["green_cover_pct"] + float(deltas.get("green_cover_delta", 15)))
    simulated["infrastructure_resilience"] = min(
        98.0, baseline["infrastructure_resilience"] + float(deltas.get("resilience_delta", 20))
    )
    simulated["early_warning_coverage_pct"] = min(
        99.0, baseline["early_warning_coverage_pct"] + float(deltas.get("early_warning_delta", 20))
    )

    base_out = predict_single(baseline)
    sim_out = predict_single(simulated)
    reduction = round(base_out["vulnerability_index"] - sim_out["vulnerability_index"], 2)

    return jsonify(
        {
            "baseline": base_out,
            "simulated": sim_out,
            "vulnerability_reduction": reduction,
        }
    )


@app.route("/api/batch-predict", methods=["POST"])
def batch_predict():
    if _classifier is None or _regressor is None:
        load_artifacts()

    if "file" not in request.files:
        return jsonify({"error": "Upload a CSV file under form field 'file'."}), 400

    raw = request.files["file"].read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        return jsonify({"error": f"Missing required columns: {missing}"}), 400

    results = [predict_single(parse_input(row.to_dict())) for _, row in df.head(200).iterrows()]
    return jsonify({"count": len(results), "results": results})


@app.route("/api/assessments")
def list_assessments():
    return jsonify({"items": db.list_assessments()})


@app.route("/api/assessments/<int:assessment_id>", methods=["DELETE"])
def delete_assessment(assessment_id: int):
    if not db.delete_assessment(assessment_id):
        return jsonify({"error": "Assessment not found"}), 404
    return "", 204


@app.route("/api/export-csv")
def export_csv():
    rows = db.list_assessments(limit=200)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Timestamp (UTC)", "Region Type", "Risk Tier", "Vulnerability Index"])
    for r in rows:
        writer.writerow([r["id"], r["created_at"], r["region_type"], r["risk_tier"], r["vulnerability_index"]])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=climate_assessments.csv"},
    )
