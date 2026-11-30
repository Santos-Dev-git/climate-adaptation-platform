import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "climate_adaptation_data.csv"
MODELS_DIR = ROOT / "models"

CATEGORICAL_COLS = ["region_type"]
NUMERIC_COLS = [
    "avg_temp_anomaly_c",
    "annual_rainfall_mm",
    "extreme_heat_days",
    "flood_events_5yr",
    "drought_index",
    "coastal_elevation_m",
    "population_density",
    "green_cover_pct",
    "infrastructure_resilience",
    "early_warning_coverage_pct",
]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERIC_COLS),
        ]
    )


def extract_feature_importances(pipeline: Pipeline) -> list:
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    cat_names = list(prep.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_COLS))
    all_names = cat_names + NUMERIC_COLS
    importances = model.feature_importances_
    pairs = sorted(
        [{"feature": name, "importance": round(float(val), 4)} for name, val in zip(all_names, importances)],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return pairs[:10]


def train_and_save() -> dict:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run data/generate_dataset.py first.")

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS]
    y_class = df["risk_tier"]
    y_reg = df["vulnerability_index"]

    X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, random_state=42, stratify=y_class
    )

    clf_pipeline = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("model", RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)),
        ]
    )
    clf_pipeline.fit(X_train, yc_train)
    yc_pred = clf_pipeline.predict(X_test)

    reg_pipeline = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("model", GradientBoostingRegressor(n_estimators=180, max_depth=4, random_state=42)),
        ]
    )
    reg_pipeline.fit(X_train, yr_train)
    yr_pred = reg_pipeline.predict(X_test)

    metrics = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "classification": {
            "model": "RandomForestClassifier",
            "accuracy": round(float(accuracy_score(yc_test, yc_pred)), 4),
            "macro_f1": round(float(f1_score(yc_test, yc_pred, average="macro")), 4),
        },
        "regression": {
            "model": "GradientBoostingRegressor",
            "r2_score": round(float(r2_score(yr_test, yr_pred)), 4),
            "mae": round(float(mean_absolute_error(yr_test, yr_pred)), 4),
        },
        "top_features": extract_feature_importances(reg_pipeline),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf_pipeline, MODELS_DIR / "risk_classifier.joblib")
    joblib.dump(reg_pipeline, MODELS_DIR / "vulnerability_regressor.joblib")
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete. Metrics:")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train_and_save()
