import numpy as np
import pandas as pd
from pathlib import Path

REGIONS = ["Coastal", "Urban", "Arid", "Agricultural", "Mountain"]


def generate_climate_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    region_type = rng.choice(REGIONS, size=n_samples, p=[0.24, 0.26, 0.18, 0.22, 0.10])
    avg_temp_anomaly_c = np.round(rng.uniform(0.4, 3.6, size=n_samples), 2)
    annual_rainfall_mm = np.round(rng.uniform(180, 3200, size=n_samples), 1)
    extreme_heat_days = rng.integers(5, 115, size=n_samples)
    flood_events_5yr = rng.integers(0, 18, size=n_samples)
    drought_index = np.round(rng.uniform(0.0, 1.0, size=n_samples), 3)
    coastal_elevation_m = np.round(
        np.where(
            region_type == "Coastal",
            rng.uniform(0.5, 18.0, size=n_samples),
            rng.uniform(25.0, 1400.0, size=n_samples),
        ),
        1,
    )
    population_density = np.round(
        np.where(
            region_type == "Urban",
            rng.uniform(2500, 18000, size=n_samples),
            rng.uniform(40, 2200, size=n_samples),
        ),
        1,
    )
    green_cover_pct = np.round(rng.uniform(4.0, 68.0, size=n_samples), 1)
    infrastructure_resilience = np.round(rng.uniform(20.0, 95.0, size=n_samples), 1)
    early_warning_coverage_pct = np.round(rng.uniform(15.0, 98.0, size=n_samples), 1)

    # Compute realistic vulnerability index (0-100)
    coastal_factor = np.where(region_type == "Coastal", np.clip((15 - coastal_elevation_m) * 1.1, 0, 16), 0)
    heat_factor = (avg_temp_anomaly_c / 3.6) * 22 + (extreme_heat_days / 115.0) * 14
    water_factor = (flood_events_5yr / 18.0) * 16 + drought_index * 16
    exposure_factor = np.log1p(population_density) / np.log1p(18000) * 14
    adaptive_offset = (
        (green_cover_pct / 68.0) * 8
        + (infrastructure_resilience / 95.0) * 15
        + (early_warning_coverage_pct / 98.0) * 10
    )

    noise = rng.normal(0, 2.8, size=n_samples)
    vulnerability_index = np.clip(
        24.0 + coastal_factor + heat_factor + water_factor + exposure_factor - adaptive_offset + noise,
        5.0,
        99.0,
    )
    vulnerability_index = np.round(vulnerability_index, 2)

    risk_tier = pd.cut(
        vulnerability_index,
        bins=[0, 35, 55, 75, 100],
        labels=["Low", "Moderate", "High", "Critical"],
    ).astype(str)

    df = pd.DataFrame(
        {
            "region_type": region_type,
            "avg_temp_anomaly_c": avg_temp_anomaly_c,
            "annual_rainfall_mm": annual_rainfall_mm,
            "extreme_heat_days": extreme_heat_days,
            "flood_events_5yr": flood_events_5yr,
            "drought_index": drought_index,
            "coastal_elevation_m": coastal_elevation_m,
            "population_density": population_density,
            "green_cover_pct": green_cover_pct,
            "infrastructure_resilience": infrastructure_resilience,
            "early_warning_coverage_pct": early_warning_coverage_pct,
            "vulnerability_index": vulnerability_index,
            "risk_tier": risk_tier,
        }
    )
    return df


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent / "climate_adaptation_data.csv"
    dataset = generate_climate_dataset()
    dataset.to_csv(out_path, index=False)
    print(f"Saved {len(dataset)} rows to {out_path}")
    print(dataset["risk_tier"].value_counts().to_dict())
