from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PUNE_PATH = PROJECT_ROOT / "data" / "raw" / "pune_medicinal_plants_dataset.csv"
RAW_MH_PATH = PROJECT_ROOT / "data" / "raw" / "maharashtra_medicinal_plants_with_soil_climate.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def safe_minmax(series: pd.Series) -> pd.Series:
    lo = series.min()
    hi = series.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - lo) / (hi - lo)


def centered_score(series: pd.Series, center: float, half_range: float) -> pd.Series:
    score = 1 - (series - center).abs() / half_range
    return score.clip(lower=0, upper=1)


def clip_iqr(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0 or pd.isna(iqr):
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = RAW_PUNE_PATH if RAW_PUNE_PATH.exists() else RAW_MH_PATH
    df = pd.read_csv(raw_path)
    original_rows = len(df)
    original_cols = len(df.columns)

    # Standardize column names for cleaner downstream handling.
    rename_map = {
        "plant_name": "species",
        "organic_carbon_%": "organic_carbon_pct",
        "organic_carbon": "organic_carbon_pct",
        "nitrogen_%": "nitrogen_pct",
        "nitrogen": "nitrogen_pct",
        "clay_%": "clay_pct",
        "humidity_%": "humidity_pct",
        "humidity": "humidity_pct",
        "rainfall_mm": "annual_rainfall_mm",
        "temperature_c": "avg_temperature_C",
    }
    df = df.rename(columns=rename_map)

    if "species" not in df.columns and "scientific_name" in df.columns:
        df["species"] = df["scientific_name"]

    df = df.drop_duplicates().copy()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in numeric_cols]

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        mode_val = df[col].mode(dropna=True)
        fill_val = mode_val.iloc[0] if not mode_val.empty else "unknown"
        df[col] = df[col].fillna(fill_val)

    if "clay_pct" not in df.columns:
        df["clay_pct"] = 30.0
    if "district" not in df.columns:
        df["district"] = "unknown"

    required_numeric = [
        "soil_ph",
        "organic_carbon_pct",
        "nitrogen_pct",
        "clay_pct",
        "annual_rainfall_mm",
        "avg_temperature_C",
        "humidity_pct",
        "latitude",
        "longitude",
    ]
    for col in required_numeric:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median() if not df[col].dropna().empty else 0.0)

    df = clip_iqr(df, numeric_cols)

    if "suitability_score" in df.columns:
        df["suitability_score"] = pd.to_numeric(df["suitability_score"], errors="coerce").fillna(df["suitability_score"].median())
        df["suitability_score"] = df["suitability_score"].clip(lower=0, upper=100).round(2)
    else:
        # Heuristic suitability score (0-100) when label is missing.
        ph_score = centered_score(df["soil_ph"], center=6.5, half_range=3.0)
        oc_score = safe_minmax(df["organic_carbon_pct"])
        n_score = safe_minmax(df["nitrogen_pct"])
        clay_score = centered_score(df["clay_pct"], center=30.0, half_range=30.0)
        rain_score = centered_score(df["annual_rainfall_mm"], center=1350.0, half_range=900.0)
        temp_score = centered_score(df["avg_temperature_C"], center=26.0, half_range=10.0)
        humid_score = centered_score(df["humidity_pct"], center=70.0, half_range=30.0)

        suitability = (
            0.20 * ph_score
            + 0.15 * oc_score
            + 0.15 * n_score
            + 0.10 * clay_score
            + 0.20 * rain_score
            + 0.10 * temp_score
            + 0.10 * humid_score
        ) * 100
        df["suitability_score"] = suitability.round(2)

    if "vulnerability_probability" in df.columns:
        df["vulnerability_probability"] = pd.to_numeric(df["vulnerability_probability"], errors="coerce").fillna(0.0).clip(0, 1)
        df["vulnerability_flag"] = (df["vulnerability_probability"] >= 0.5).astype(int)
    else:
        # Rule-based vulnerability label for supervised baseline.
        risk_points = pd.Series(np.zeros(len(df)), index=df.index)
        risk_points += ((df["soil_ph"] < 5.5) | (df["soil_ph"] > 8.0)).astype(int)
        risk_points += ((df["annual_rainfall_mm"] < 700) | (df["annual_rainfall_mm"] > 2500)).astype(int)
        risk_points += ((df["avg_temperature_C"] < 15) | (df["avg_temperature_C"] > 35)).astype(int)
        risk_points += (df["humidity_pct"] < 35).astype(int)
        risk_points += (df["suitability_score"] < 45).astype(int)
        df["vulnerability_flag"] = (risk_points >= 2).astype(int)

    district_encoder = LabelEncoder()
    species_encoder = LabelEncoder()
    df["district_encoded"] = district_encoder.fit_transform(df["district"])
    df["species_encoded"] = species_encoder.fit_transform(df["species"])

    clean_path = PROCESSED_DIR / "clean_dataset.csv"
    model_path = PROCESSED_DIR / "model_dataset.csv"
    df.to_csv(clean_path, index=False)
    df.to_csv(model_path, index=False)

    summary = {
        "raw_file": str(raw_path),
        "rows_before": int(original_rows),
        "cols_before": int(original_cols),
        "rows_after": int(len(df)),
        "cols_after": int(len(df.columns)),
        "suitability_mean": float(df["suitability_score"].mean()),
        "vulnerability_rate": float(df["vulnerability_flag"].mean()),
        "saved_clean_dataset": str(clean_path),
        "saved_model_dataset": str(model_path),
    }
    summary_path = OUTPUTS_DIR / "preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Preprocessing complete.")
    print(f"Saved: {clean_path}")
    print(f"Saved: {model_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
