from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "pune_medicinal_plants_dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_PATH)

    df = df.rename(columns={
        "plant_name": "species",
        "nitrogen": "nitrogen_pct",
        "organic_carbon": "organic_carbon_pct",
        "rainfall_mm": "annual_rainfall_mm",
        "rainfall": "annual_rainfall_mm",
        "temperature_c": "avg_temperature_C",
        "temperature": "avg_temperature_C",
        "humidity": "humidity_pct",
        "altitude": "altitude_m",
    })

    df = df.drop_duplicates()

    if "district" not in df.columns:
        df["district"] = "Pune"


    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna(df[col].mode()[0])


    numeric_cols = [
        "soil_ph", "nitrogen_pct", "organic_carbon_pct",
        "annual_rainfall_mm", "avg_temperature_C",
        "humidity_pct", "latitude", "longitude", "altitude_m"
    ]

    for col in numeric_cols:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    # create vulnerability flag
    df["vulnerability_probability"] = pd.to_numeric(df["vulnerability_probability"], errors="coerce").fillna(0.0)
    df["vulnerability_flag"] = (df["vulnerability_probability"] >= 0.5).astype(int)


    df["district_encoded"] = LabelEncoder().fit_transform(df["district"])
    df["species_encoded"] = LabelEncoder().fit_transform(df["species"])

    output_path = PROCESSED_DIR / "model_dataset.csv"
    clean_path = PROCESSED_DIR / "clean_dataset.csv"
    df.to_csv(output_path, index=False)
    df.to_csv(clean_path, index=False)

    print("Preprocessing complete.")
    print(f"Saved: {output_path}")
    print(f"Saved: {clean_path}")


if __name__ == "__main__":
    main()
