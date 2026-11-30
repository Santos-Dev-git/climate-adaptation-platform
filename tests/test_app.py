import io
import pytest
from app.app import app, load_artifacts


@pytest.fixture(scope="module")
def client():
    load_artifacts()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_dashboard_and_health(client):
    assert client.get("/").status_code == 200
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.get_json()["models_loaded"] is True


def test_metrics_and_benchmarks(client):
    res = client.get("/api/metrics")
    assert res.status_code == 200
    data = res.get_json()
    assert data["classification"]["accuracy"] >= 0.80
    assert data["classification"]["macro_f1"] >= 0.70
    assert data["regression"]["r2_score"] >= 0.85
    assert len(data["classifier_benchmarks"]) == 3
    assert len(data["regressor_benchmarks"]) == 3


def test_predict_persists_to_sqlite_and_exports_csv(client):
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
    assert "assessment_id" in body

    hist = client.get("/api/assessments").get_json()["items"]
    assert any(item["id"] == body["assessment_id"] for item in hist)

    csv_res = client.get("/api/export-csv")
    assert csv_res.status_code == 200
    assert "Vulnerability Index" in csv_res.get_data(as_text=True)

    del_res = client.delete(f"/api/assessments/{body['assessment_id']}")
    assert del_res.status_code == 204


def test_simulate_reduces_vulnerability(client):
    payload = {
        "region_type": "Urban",
        "avg_temp_anomaly_c": 2.5,
        "annual_rainfall_mm": 900,
        "extreme_heat_days": 80,
        "flood_events_5yr": 6,
        "drought_index": 0.5,
        "coastal_elevation_m": 50.0,
        "population_density": 14000,
        "green_cover_pct": 10.0,
        "infrastructure_resilience": 45.0,
        "early_warning_coverage_pct": 50.0,
    }
    sim = client.post("/api/simulate", json={"baseline": payload})
    assert sim.status_code == 200
    assert sim.get_json()["vulnerability_reduction"] > 0


def test_batch_predict_csv_upload(client):
    csv_body = (
        "region_type,avg_temp_anomaly_c,annual_rainfall_mm,extreme_heat_days,flood_events_5yr,"
        "drought_index,coastal_elevation_m,population_density,green_cover_pct,"
        "infrastructure_resilience,early_warning_coverage_pct\n"
        "Coastal,2.1,1400,60,8,0.3,5.0,7000,15,50,60\n"
        "Mountain,1.0,1600,10,1,0.1,1200,150,60,85,90\n"
    )
    res = client.post(
        "/api/batch-predict",
        data={"file": (io.BytesIO(csv_body.encode("utf-8")), "regions.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["count"] == 2
