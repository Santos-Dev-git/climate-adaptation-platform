import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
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
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_)
        importances = importances / (importances.sum() + 1e-9)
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

    # 1. Benchmark 3 Classifiers with 5-fold Stratified CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf_candidates = {
        "LogisticRegression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "RandomForestClassifier (Balanced)": RandomForestClassifier(
            n_estimators=220, max_depth=12, class_weight="balanced", random_state=42
        ),
        "GradientBoostingClassifier": GradientBoostingClassifier(n_estimators=160, max_depth=3, random_state=42),
    }

    clf_benchmarks = []
    best_clf_name, best_clf_pipe, best_clf_f1 = None, None, -1.0

    for name, est in clf_candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
        cv_f1 = float(cross_val_score(pipe, X_train, yc_train, cv=skf, scoring="f1_macro").mean())
        pipe.fit(X_train, yc_train)
        pred = pipe.predict(X_test)
        acc = float(accuracy_score(yc_test, pred))
        f1 = float(f1_score(yc_test, pred, average="macro"))
        clf_benchmarks.append({
            "model": name,
            "cv_macro_f1": round(cv_f1, 4),
            "test_accuracy": round(acc, 4),
            "test_macro_f1": round(f1, 4),
        })
        if cv_f1 > best_clf_f1:
            best_clf_f1, best_clf_name, best_clf_pipe = cv_f1, name, pipe

    # 2. Benchmark 3 Regressors with 5-fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    reg_candidates = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=180, max_depth=4, random_state=42),
    }

    reg_benchmarks = []
    best_reg_name, best_reg_pipe, best_reg_r2 = None, None, -999.0
    best_test_preds = None

    for name, est in reg_candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
        cv_r2 = float(cross_val_score(pipe, X_train, yr_train, cv=kf, scoring="r2").mean())
        pipe.fit(X_train, yr_train)
        pred = pipe.predict(X_test)
        r2 = float(r2_score(yr_test, pred))
        mae = float(mean_absolute_error(yr_test, pred))
        reg_benchmarks.append({
            "model": name,
            "cv_r2": round(cv_r2, 4),
            "test_r2": round(r2, 4),
            "test_mae": round(mae, 4),
        })
        if cv_r2 > best_reg_r2:
            best_reg_r2, best_reg_name, best_reg_pipe, best_test_preds = cv_r2, name, pipe, pred

    best_clf_row = next(b for b in clf_benchmarks if b["model"] == best_clf_name)
    best_reg_row = next(b for b in reg_benchmarks if b["model"] == best_reg_name)

    metrics = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "classification": {
            "model": best_clf_name,
            "accuracy": best_clf_row["test_accuracy"],
            "macro_f1": best_clf_row["test_macro_f1"],
            "cv_macro_f1": best_clf_row["cv_macro_f1"],
        },
        "regression": {
            "model": best_reg_name,
            "r2_score": best_reg_row["test_r2"],
            "mae": best_reg_row["test_mae"],
            "cv_r2": best_reg_row["cv_r2"],
        },
        "classifier_benchmarks": clf_benchmarks,
        "regressor_benchmarks": reg_benchmarks,
        "top_features": extract_feature_importances(best_reg_pipe),
        "test_sample_actual": [round(float(v), 2) for v in yr_test.iloc[:80]],
        "test_sample_pred": [round(float(v), 2) for v in best_test_preds[:80]],
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_clf_pipe, MODELS_DIR / "risk_classifier.joblib")
    joblib.dump(best_reg_pipe, MODELS_DIR / "vulnerability_regressor.joblib")
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Selected Classifier: {best_clf_name} (acc={best_clf_row['test_accuracy']}, macro_f1={best_clf_row['test_macro_f1']})")
    print(f"Selected Regressor:  {best_reg_name} (r2={best_reg_row['test_r2']}, mae={best_reg_row['test_mae']})")
    return metrics


if __name__ == "__main__":
    train_and_save()
