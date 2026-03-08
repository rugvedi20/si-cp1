# Short Project Report
## Sustainable Medicinal Plant Cultivation Management Using ML and GIS

## 1. Project Overview
This project builds a decision-support system to identify suitable and vulnerable medicinal plant cultivation locations using spatial, soil, and climate features. It combines:
- Statistical Inference (SI)
- Machine Learning (ML)
- GIS map visualization

## 2. Problem
Manual identification of suitable/risky cultivation areas is slow and inconsistent. Stakeholders need faster, data-driven, map-based guidance.

## 3. Objective
1. Predict suitability score (0-100).
2. Predict vulnerability probability (0-1).
3. Visualize actionable results on an interactive map.

## 4. Dataset
- File: `data/raw/pune_medicinal_plants_dataset.csv`
- Records: 400
- Key features: latitude, longitude, district, soil pH, nitrogen, organic carbon, rainfall, temperature, humidity, altitude, plant name.

## 5. Workflow Performed
1. Data loading and schema normalization.
2. Missing value handling, duplicate removal, outlier treatment.
3. Feature engineering + categorical encoding.
4. EDA and SI tests.
5. Model training:
- Suitability: Linear + Ridge Regression
- Vulnerability: Logistic Regression
6. Validation using train-test split + 5-fold CV.
7. Uncertainty analysis using bootstrap.
8. Scenario simulation: rainfall -10%, temperature +2 C.
9. Interactive GIS map generation with thematic layers.

## 6. Key Results
### SI Results
- Rainfall mean differs significantly from benchmark (p << 0.05).
- Soil pH mean differs significantly from neutral pH 7 (p << 0.05).
- Rainfall and temperature show significant negative correlation.
- Mean suitability 95% CI: [60.81, 63.62].

### Model Performance
- Suitability (Ridge): R2 = 0.813, RMSE = 5.749, CV-R2 = 0.824
- Vulnerability (Logistic): Accuracy = 0.925, F1 = 0.955, ROC-AUC = 0.970, CV ROC-AUC = 0.928

### Scenario Impact
- Suitability decreases by 3.15 points.
- Vulnerability probability increases by 0.152.

Interpretation: adverse climate conditions reduce cultivation quality and increase risk.

## 7. Deliverables
- Interactive map: `outputs/suitability_risk_map.html`
- Metrics: `outputs/model_metrics.csv`
- SI tests: `outputs/si_results.csv`
- Scenario summary: `outputs/scenario_summary.csv`

## 8. Current Status
Phase-1 prototype is complete (~40-50% of final vision):
- End-to-end pipeline is working.
- SI + ML + GIS integration completed.
- Output is reproducible and presentation-ready.

## 9. Limitations
1. Current data is Pune-focused.
2. Some targets/thresholds still need stronger field validation.
3. Statewide external API integration is pending.

## 10. Future Work
1. Add Mumbai and full Maharashtra coverage.
2. Integrate GBIF + SoilGrids + NASA POWER automatically.
3. Add temporal forecasting and stronger spatial boundary overlays.
4. Build a user-facing app for planners/farmers.

## 11. Run Command
```powershell
cd C:\Users\lenovo\Desktop\TY_AIDS\SI\CP
C:\Users\lenovo\AppData\Local\Programs\Python\Python313\python.exe scripts\run_all.py
```

