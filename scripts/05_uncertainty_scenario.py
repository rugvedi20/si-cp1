from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DATA = PROJECT_ROOT / "data" / "processed" / "model_dataset.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, ci: float = 95) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    means = np.empty(n_boot, dtype=float)
    n = len(values)
    for i in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        means[i] = sample.mean()
    lower = np.percentile(means, (100 - ci) / 2)
    upper = np.percentile(means, 100 - (100 - ci) / 2)
    return float(lower), float(upper)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MODEL_DATA)
    suitability_model = joblib.load(MODELS_DIR / "best_suitability_model.joblib")
    vulnerability_model = joblib.load(MODELS_DIR / "vulnerability_model.joblib")

    feature_cols = [
        "latitude",
        "longitude",
        "soil_ph",
        "organic_carbon_pct",
        "nitrogen_pct",
        "clay_pct",
        "annual_rainfall_mm",
        "avg_temperature_C",
        "humidity_pct",
        "district_encoded",
    ]

    X_base = df[feature_cols].copy()
    base_suit = suitability_model.predict(X_base).clip(0, 100)
    base_risk = vulnerability_model.predict_proba(X_base)[:, 1]

    # Bootstrap uncertainty around mean suitability and mean risk.
    suit_low, suit_high = bootstrap_ci(base_suit, n_boot=1000, ci=95)
    risk_low, risk_high = bootstrap_ci(base_risk, n_boot=1000, ci=95)

    uncertainty_df = pd.DataFrame(
        [
            {
                "metric": "mean_suitability_score",
                "estimate": float(base_suit.mean()),
                "ci_95_low": suit_low,
                "ci_95_high": suit_high,
            },
            {
                "metric": "mean_vulnerability_probability",
                "estimate": float(base_risk.mean()),
                "ci_95_low": risk_low,
                "ci_95_high": risk_high,
            },
        ]
    )
    uncertainty_df.to_csv(OUTPUTS_DIR / "uncertainty_summary.csv", index=False)

    # Monte Carlo-style scenario: rainfall -10%, temperature +2 C with noise.
    rng = np.random.default_rng(42)
    scenario_runs = []
    for run_id in range(300):
        X_scn = X_base.copy()
        X_scn["annual_rainfall_mm"] = X_scn["annual_rainfall_mm"] * 0.9 + rng.normal(0, 15, len(X_scn))
        X_scn["avg_temperature_C"] = X_scn["avg_temperature_C"] + 2 + rng.normal(0, 0.3, len(X_scn))

        scn_suit = suitability_model.predict(X_scn).clip(0, 100)
        scn_risk = vulnerability_model.predict_proba(X_scn)[:, 1]
        scenario_runs.append(
            {
                "run_id": run_id,
                "mean_suitability": float(scn_suit.mean()),
                "mean_vulnerability_prob": float(scn_risk.mean()),
            }
        )

    runs_df = pd.DataFrame(scenario_runs)
    runs_df.to_csv(OUTPUTS_DIR / "scenario_runs.csv", index=False)

    scenario_summary = pd.DataFrame(
        [
            {
                "scenario": "baseline",
                "mean_suitability": float(base_suit.mean()),
                "mean_vulnerability_prob": float(base_risk.mean()),
            },
            {
                "scenario": "rainfall_minus_10pct_temp_plus_2C",
                "mean_suitability": float(runs_df["mean_suitability"].mean()),
                "mean_vulnerability_prob": float(runs_df["mean_vulnerability_prob"].mean()),
            },
        ]
    )
    scenario_summary["delta_suitability"] = scenario_summary["mean_suitability"] - scenario_summary.loc[0, "mean_suitability"]
    scenario_summary["delta_vulnerability_prob"] = (
        scenario_summary["mean_vulnerability_prob"] - scenario_summary.loc[0, "mean_vulnerability_prob"]
    )
    scenario_summary.to_csv(OUTPUTS_DIR / "scenario_summary.csv", index=False)

    print("Uncertainty + scenario simulation complete.")
    print(f"Saved: {OUTPUTS_DIR / 'uncertainty_summary.csv'}")
    print(f"Saved: {OUTPUTS_DIR / 'scenario_summary.csv'}")


if __name__ == "__main__":
    main()

