from typing import Dict, List


def generate_sdg13_recommendations(features: Dict, risk_tier: str, vulnerability_index: float) -> List[Dict]:
    """
    Generates prioritized UN SDG 13 (Climate Action) adaptation strategies
    based on predicted climate risk and input environmental indicators.
    """
    actions = []

    if features["flood_events_5yr"] >= 6 or (
        features["region_type"] == "Coastal" and features["coastal_elevation_m"] < 8
    ):
        actions.append(
            {
                "sdg_target": "SDG 13.1 — Strengthen Resilience",
                "priority": "High",
                "title": "Urban Flood & Coastal Surge Defense",
                "description": (
                    "Deploy permeable drainage corridors, mangrove/wetland buffers, "
                    "and flood-resilient stormwater retention basins."
                ),
            }
        )

    if features["extreme_heat_days"] >= 45 or features["avg_temp_anomaly_c"] >= 1.8:
        actions.append(
            {
                "sdg_target": "SDG 13.1 — Strengthen Resilience",
                "priority": "High",
                "title": "Urban Cooling & Heat Action Plan",
                "description": (
                    "Expand reflective cool-roof mandates, shaded transit corridors, "
                    "and community cooling centers for heatwave alerts."
                ),
            }
        )

    if features["drought_index"] >= 0.55 or features["annual_rainfall_mm"] < 600:
        actions.append(
            {
                "sdg_target": "SDG 13.2 — Climate Policy Integration",
                "priority": "High",
                "title": "Water Conservation & Drought Resilience",
                "description": (
                    "Incentivize rainwater harvesting, drought-tolerant crop varieties, "
                    "and groundwater recharge monitoring."
                ),
            }
        )

    if features["early_warning_coverage_pct"] < 70:
        actions.append(
            {
                "sdg_target": "SDG 13.3 — Early Warning & Capacity",
                "priority": "Medium" if risk_tier in ("Low", "Moderate") else "High",
                "title": "Multi-Hazard Early Warning Expansion",
                "description": (
                    "Integrate SMS/cell-broadcast hazard alerts and localized weather "
                    "sensor stations to reach >90% household coverage."
                ),
            }
        )

    if features["green_cover_pct"] < 25:
        actions.append(
            {
                "sdg_target": "SDG 13.2 — Climate Policy Integration",
                "priority": "Medium",
                "title": "Green Infrastructure & Urban Forestry",
                "description": (
                    "Increase urban tree canopy and bioswales to lower ambient surface "
                    "temperatures and absorb peak rainfall runoff."
                ),
            }
        )

    if not actions or vulnerability_index < 35:
        actions.append(
            {
                "sdg_target": "SDG 13.3 — Climate Monitoring",
                "priority": "Standard",
                "title": "Preventive Monitoring & Local Climate Audits",
                "description": (
                    "Maintain seasonal climate risk audits, preserve existing green "
                    "buffers, and update municipal adaptation budgets annually."
                ),
            }
        )

    return actions
