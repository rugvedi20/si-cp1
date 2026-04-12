from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "maharashtra_medicinal_plants_with_soil_climate.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"

def run_hypothesis_tests(df: pd.DataFrame) -> dict:
    results = {}

    # Test 1: Rainfall (H0: Mean = 1000mm)
    rainfall = df["annual_rainfall_mm"]
    t_stat_rain, p_val_rain = stats.ttest_1samp(rainfall, 1000)
    results["rainfall_ttest"] = {
        "t_statistic": float(t_stat_rain),
        "p_value": float(p_val_rain),
        "significant_alpha_05": bool(p_val_rain < 0.05)
    }

    # Test 2: Soil pH (H0: Mean = 7)
    ph = df["soil_ph"]
    t_stat_ph, p_val_ph = stats.ttest_1samp(ph, 7)
    results["soil_ph_ttest"] = {
        "t_statistic": float(t_stat_ph),
        "p_value": float(p_val_ph),
        "significant_alpha_05": bool(p_val_ph < 0.05)
    }

    # Test 3: Correlation Rainfall vs Temperature
    corr, p_val_corr = stats.pearsonr(df["annual_rainfall_mm"], df["avg_temperature_C"])
    results["rainfall_temp_correlation"] = {
        "correlation": float(corr),
        "p_value": float(p_val_corr),
        "significant_alpha_05": bool(p_val_corr < 0.05)
    }

    # Confidence Interval for Soil pH
    mean_ph = np.mean(ph)
    std_ph = np.std(ph, ddof=1)
    n = len(ph)
    t_critical = stats.t.ppf((1 + 0.95) / 2, df=n-1)
    margin_error = t_critical * (std_ph / np.sqrt(n))
    results["soil_ph_95_ci"] = {
        "mean": float(mean_ph),
        "lower_bound": float(mean_ph - margin_error),
        "upper_bound": float(mean_ph + margin_error)
    }

    return results

def main():
    if not RAW_DATA_PATH.exists():
        print(f"Error: Data file not found at {RAW_DATA_PATH}")
        return

    df = pd.read_csv(RAW_DATA_PATH)
    print("Running Hypothesis Tests...")
    
    test_results = run_hypothesis_tests(df)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "hypothesis_testing_results.json"
    
    with open(report_path, "w") as f:
        json.dump(test_results, f, indent=4)
    
    print(f"Results saved to {report_path}")
    print("\nSummary of Results:")
    for test, res in test_results.items():
        print(f"- {test}: p-value = {res.get('p_value', 'N/A')}")

if __name__ == "__main__":
    main()
