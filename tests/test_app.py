import io
import json
import pytest
from app.app import app, load_artifacts


@pytest.fixture(scope="module")
def client():
    load_artifacts()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health_and_metrics(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.get_json()["models_loaded"] is True

    m_res = client.get("/api/metrics")
    assert m_res.status_code == 200
    data = m_res.get_json()
    assert data["classification"]["accuracy"] >= 0.75
    assert data["regression"]["r2_score"] >= 0.80


def test_predict_and_simulate(client):
    payload = {
        "region_type": "Coastal",
        "avg_temp_anomaly_c": 2.4,
        "annual_rainfall_mm": 1600,
        "extreme_heat_days": 70,
        "flood_events_5yr": 10,
        "drought_index": 0.3,
        "coastal_elevation_m": 4.0,
        "population_density": 8500,
        "green_cover_pct": 12.0,
        "infrastructure_resilience": 40.0,
        "early_warning_coverage_pct": 50.0,
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    body = res.get_json()
    assert body["risk_tier"] in {"Low", "Moderate", "High", "Critical"}
    assert len(body["sdg13_recommendations"]) >= 1

    sim = client.post("/api/simulate", json={"baseline": payload})
    assert sim.status_code == 200
    sim_body = sim.get_json()
    assert sim_body["vulnerability_reduction"] > 0
