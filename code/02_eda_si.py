from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "clean_dataset.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOT_DIR = OUTPUTS_DIR / "plots"
SUMMARY_DIR = OUTPUTS_DIR / "data_summaries"


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_PATH)

    numeric_cols = df.select_dtypes(include="number").columns
    corr = df[numeric_cols].corr(numeric_only=True)

    plt.figure(figsize=(12, 8))
    plt.imshow(corr, cmap="YlGnBu", aspect="auto")
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
    plt.yticks(range(len(corr.index)), corr.index, fontsize=8)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "correlation_heatmap.png", dpi=200)
    plt.close()

    # Distribution charts.
    for col, title in [
        ("annual_rainfall_mm", "Rainfall Distribution"),
        ("avg_temperature_C", "Temperature Distribution"),
        ("soil_ph", "Soil pH Distribution"),
        ("suitability_score", "Suitability Score Distribution"),
    ]:
        plt.figure(figsize=(8, 4))
        plt.hist(df[col].dropna(), bins=30, alpha=0.7, color="#2E7D32", edgecolor="black")
        plt.title(title)
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f"{col}_distribution.png", dpi=200)
        plt.close()

    # District-wise species richness.
    species_richness = (
        df.groupby("district")["species"]
        .nunique()
        .sort_values(ascending=False)
        .head(15)
        .reset_index(name="unique_species")
    )
    plt.figure(figsize=(10, 6))
    plt.barh(species_richness["district"], species_richness["unique_species"], color="#1565C0")
    plt.gca().invert_yaxis()
    plt.title("Top Districts by Species Richness")
    plt.xlabel("Unique Species")
    plt.ylabel("District")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "district_species_richness.png", dpi=200)
    plt.close()

    # Statistical inference outputs.
    t_rain = stats.ttest_1samp(df["annual_rainfall_mm"], popmean=1000)
    t_ph = stats.ttest_1samp(df["soil_ph"], popmean=7)
    corr_temp_rain = stats.pearsonr(df["annual_rainfall_mm"], df["avg_temperature_C"])

    conf = 0.95
    mean_suit = df["suitability_score"].mean()
    sem_suit = stats.sem(df["suitability_score"])
    ci_low, ci_high = stats.t.interval(
        confidence=conf,
        df=len(df["suitability_score"]) - 1,
        loc=mean_suit,
        scale=sem_suit,
    )

    si_rows = [
        {
            "test": "t_test_rainfall_vs_1000",
            "statistic": float(t_rain.statistic),
            "p_value": float(t_rain.pvalue),
            "interpretation": "Significant difference" if t_rain.pvalue < 0.05 else "No significant difference",
        },
        {
            "test": "t_test_soil_ph_vs_7",
            "statistic": float(t_ph.statistic),
            "p_value": float(t_ph.pvalue),
            "interpretation": "Significant difference" if t_ph.pvalue < 0.05 else "No significant difference",
        },
        {
            "test": "pearson_rainfall_temperature",
            "statistic": float(corr_temp_rain.statistic),
            "p_value": float(corr_temp_rain.pvalue),
            "interpretation": "Significant correlation" if corr_temp_rain.pvalue < 0.05 else "No significant correlation",
        },
        {
            "test": "ci_suitability_mean_95pct",
            "statistic": float(mean_suit),
            "p_value": float("nan"),
            "interpretation": f"95% CI [{ci_low:.2f}, {ci_high:.2f}]",
        },
    ]
    si_df = pd.DataFrame(si_rows)
    si_df.to_csv(SUMMARY_DIR / "si_results.csv", index=False)
    species_richness.to_csv(SUMMARY_DIR / "district_species_richness.csv", index=False)

    print("EDA + SI complete.")
    print(f"Saved results in: {SUMMARY_DIR}")
    print(f"Saved figures in: {PLOT_DIR}")


if __name__ == "__main__":
    main()
