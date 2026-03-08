# Sustainable Medicinal Plant Cultivation Management Using Machine Learning on a Spatial Platform for Site Selection

## 1. Abstract
This project develops a GIS-enabled machine learning decision-support system for medicinal plant cultivation and conservation. The system analyzes geospatial, soil, and climate attributes to estimate cultivation suitability and vulnerability risk, and visualizes these predictions on an interactive map. The current phase uses a Pune-focused dataset and implements an end-to-end pipeline including preprocessing, statistical inference, model training, uncertainty analysis, climate scenario simulation, and spatial visualization.

## 2. Introduction
Medicinal plant cultivation requires location-aware decisions because plant growth and stress are strongly influenced by environmental conditions. Traditional manual assessment is slow and inconsistent across regions. This project aims to provide a faster, data-driven alternative by integrating machine learning predictions with map-based outputs.

## 3. Problem Statement
Stakeholders such as cultivators, planners, and conservation teams lack a reliable method to identify:
- which locations are suitable for medicinal plant cultivation, and
- which locations are vulnerable and need mitigation or conservation planning.

The project addresses this by creating a GIS + ML system that takes soil-climate-location information and produces suitability/risk outputs with map-based interpretation.

## 4. Objectives
1. Build a clean and reusable data pipeline for medicinal plant records.
2. Perform exploratory data analysis and statistical inference (SI-oriented validation).
3. Train predictive models for suitability and vulnerability.
4. Validate model performance using proper metrics and cross-validation.
5. Quantify uncertainty and simulate future climate scenarios.
6. Provide interactive GIS visualization with thematic layers and filters.

## 5. Dataset
### 5.1 Current Dataset Used
- File: `data/raw/pune_medicinal_plants_dataset.csv`
- Region focus: Pune district records
- Rows: 400
- Input columns include:
  - `latitude`, `longitude`, `district`
  - `soil_type`, `soil_ph`, `nitrogen`, `organic_carbon`
  - `rainfall_mm`, `temperature_c`, `humidity`, `altitude_m`
  - `plant_name`, `scientific_name`
  - `suitability_score`, `vulnerability_probability`

### 5.2 Data Preprocessing Summary
From `outputs/preprocessing_summary.json`:
- Rows before cleaning: 400
- Rows after cleaning: 400
- Columns before: 15
- Columns after feature engineering: 19
- Mean suitability in processed data: 62.22
- Vulnerability rate (binary flag): 0.8775

## 6. Methodology
### Step 1: Data Ingestion
Load raw CSV and standardize schema (column name harmonization for downstream scripts).

### Step 2: Data Cleaning and Preparation
- Missing value handling
- Duplicate removal
- Outlier clipping (IQR-based)
- Categorical encoding (`species`, `district`)
- Generation/normalization of targets:
  - `suitability_score` (0-100)
  - `vulnerability_flag` from vulnerability probability threshold

### Step 3: Exploratory Data Analysis
- Distribution plots for rainfall, temperature, pH, suitability
- Correlation heatmap
- District/species pattern plots

### Step 4: Statistical Inference (SI Core)
Hypothesis tests and confidence interval were applied:
1. Rainfall mean vs 1000 mm (one-sample t-test)
2. Soil pH mean vs neutral pH 7 (one-sample t-test)
3. Rainfall-temperature relationship (Pearson correlation)
4. 95% CI for mean suitability

### Step 5: Machine Learning Models
Model A (Suitability prediction):
- Linear Regression
- Ridge Regression

Model B (Vulnerability prediction):
- Logistic Regression

### Step 6: Validation
- Train-test split
- 5-fold cross-validation
- Metrics:
  - Regression: RMSE, MAE, R2, CV-R2
  - Classification: Accuracy, Precision, Recall, F1, ROC-AUC, CV ROC-AUC

### Step 7: Uncertainty Analysis
Bootstrap confidence intervals for mean predicted suitability and risk.

### Step 8: Scenario Simulation
Climate stress scenario:
- Rainfall reduced by 10%
- Temperature increased by 2 C
Evaluate mean suitability/risk shift compared to baseline.

### Step 9: GIS Visualization
Interactive Leaflet map with:
- base map selector
- suitability/risk thematic overlays
- high vulnerability and priority site layers
- plant-wise layer control
- map legend and scale

## 7. Implementation Details
### Scripts
- `scripts/01_preprocess.py`
- `scripts/02_eda_si.py`
- `scripts/03_train_models.py`
- `scripts/04_gis_map.py`
- `scripts/05_uncertainty_scenario.py`
- `scripts/run_all.py` (single-command execution)

### Main Outputs
- Processed datasets:
  - `data/processed/clean_dataset.csv`
  - `data/processed/model_dataset.csv`
- Evaluation outputs:
  - `outputs/model_metrics.csv`
  - `outputs/si_results.csv`
  - `outputs/vulnerability_confusion_matrix.csv`
  - `outputs/scenario_summary.csv`
  - `outputs/uncertainty_summary.csv`
- GIS output:
  - `outputs/suitability_risk_map.html`

## 8. Results
### 8.1 Statistical Inference Results
From `outputs/si_results.csv`:
1. Rainfall vs 1000 mm:
   - t = -13.293, p = 1.23e-33
   - Interpretation: significant difference
2. Soil pH vs 7:
   - t = -20.415, p = 6.08e-64
   - Interpretation: significant difference
3. Rainfall vs temperature correlation:
   - r = -0.408, p = 1.95e-17
   - Interpretation: significant correlation
4. Mean suitability 95% CI:
   - 62.22 with CI [60.81, 63.62]

### 8.2 Model Performance
From `outputs/model_metrics.csv`:
1. Linear Regression (Suitability):
   - RMSE = 5.756
   - MAE = 4.665
   - R2 = 0.812
   - CV-R2 = 0.824
2. Ridge Regression (Suitability):
   - RMSE = 5.749
   - MAE = 4.658
   - R2 = 0.813
   - CV-R2 = 0.824
3. Logistic Regression (Vulnerability):
   - Accuracy = 0.925
   - Precision = 1.000
   - Recall = 0.914
   - F1 = 0.955
   - ROC-AUC = 0.970
   - CV ROC-AUC = 0.928

### 8.3 Scenario Simulation Result
From `outputs/scenario_summary.csv`:
- Baseline mean suitability: 62.33
- Scenario mean suitability: 59.18
- Suitability change: -3.15

- Baseline vulnerability probability: 0.739
- Scenario vulnerability probability: 0.891
- Vulnerability change: +0.152

Interpretation: the climate stress scenario reduces cultivation suitability and increases vulnerability risk substantially.

## 9. Discussion
The prototype demonstrates that a combined SI + ML + GIS approach can convert environmental records into actionable cultivation intelligence. Strong model metrics suggest useful predictive capability on the available dataset. Statistical tests support non-random environmental patterns. Scenario analysis further strengthens planning relevance by showing sensitivity to climate stress.

## 10. Limitations
1. Current dataset is Pune-focused and not yet fully statewide.
2. Some labels/assumptions are proxy-driven and need deeper field validation.
3. External live integrations (GBIF, SoilGrids, NASA POWER APIs) are planned but not fully automated in this phase.
4. Spatial layers (district/taluka shapefiles and hydrology masks) can be further strengthened.

## 11. Future Work
1. Expand from Pune to multi-district Maharashtra coverage.
2. Integrate live data ingestion from GBIF, SoilGrids, and NASA POWER.
3. Add temporal modeling for seasonal suitability shifts.
4. Add robust exclusion layers using real water-body and protected-area polygons.
5. Build end-user app interface for decision support at field level.

## 12. Conclusion
This project successfully delivers a mid-phase, end-to-end implementation of medicinal plant site-selection intelligence. The system combines preprocessing, SI-driven validation, supervised ML prediction, uncertainty quantification, scenario simulation, and GIS visualization in one reproducible workflow. It is suitable for mid-semester demonstration and forms a strong base for final-stage expansion.

## 13. Reproducibility (How to Run)
From project root:

```powershell
C:\Users\lenovo\AppData\Local\Programs\Python\Python313\python.exe scripts\run_all.py
```

Then open:
- `outputs/suitability_risk_map.html`
- `outputs/model_metrics.csv`
- `outputs/si_results.csv`
- `outputs/scenario_summary.csv`

