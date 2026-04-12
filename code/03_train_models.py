from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DATA = PROJECT_ROOT / "data" / "processed" / "model_dataset.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MODEL_DATA)

    feature_cols = [
        "latitude",
        "longitude",
        "soil_ph",
        "organic_carbon_pct",
        "nitrogen_pct",
        "annual_rainfall_mm",
        "avg_temperature_C",
        "humidity_pct",
        "district_encoded",
    ]

    X = df[feature_cols].copy()
    y_suit = df["suitability_score"].copy()
    y_vul = df["vulnerability_flag"].copy()

    X_train, X_test, y_suit_train, y_suit_test, y_vul_train, y_vul_test = train_test_split(
        X, y_suit, y_vul, test_size=0.2, random_state=42, stratify=y_vul
    )

    # =========================
    # SUSTAINABILITY PREDICTION
    # =========================

    lin_model = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    ridge_model = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=42))])

    lin_model.fit(X_train, y_suit_train)
    ridge_model.fit(X_train, y_suit_train)

    lin_pred = lin_model.predict(X_test)
    ridge_pred = ridge_model.predict(X_test)

    lin_metrics = regression_metrics(y_suit_test, lin_pred)
    ridge_metrics = regression_metrics(y_suit_test, ridge_pred)

    lin_cv_r2 = cross_val_score(lin_model, X, y_suit, cv=5, scoring="r2").mean()
    ridge_cv_r2 = cross_val_score(ridge_model, X, y_suit, cv=5, scoring="r2").mean()

    best_suitability_name = "ridge" if ridge_metrics["r2"] >= lin_metrics["r2"] else "linear"
    best_suitability_model = ridge_model if best_suitability_name == "ridge" else lin_model

    joblib.dump(best_suitability_model, MODELS_DIR / "sustainability_model.joblib")

    # =========================
    # VULNERABILITY PREDICTION
    # =========================

    log_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ]
    )

    log_model.fit(X_train, y_vul_train)

    vul_pred = log_model.predict(X_test)
    vul_prob = log_model.predict_proba(X_test)[:, 1]

    vul_metrics = {
        "accuracy": float(accuracy_score(y_vul_test, vul_pred)),
        "precision": float(precision_score(y_vul_test, vul_pred, zero_division=0)),
        "recall": float(recall_score(y_vul_test, vul_pred, zero_division=0)),
        "f1": float(f1_score(y_vul_test, vul_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_vul_test, vul_prob)),
    }

    vul_cv_roc_auc = cross_val_score(log_model, X, y_vul, cv=5, scoring="roc_auc").mean()

    joblib.dump(log_model, MODELS_DIR / "vulnerability_model.joblib")

    # =========================
    # OUTPUTS
    # =========================

    metrics_rows = [
        {"model": "linear_regression", **lin_metrics, "cv_r2": float(lin_cv_r2)},
        {"model": "ridge_regression", **ridge_metrics, "cv_r2": float(ridge_cv_r2)},
        {"model": "logistic_regression", **vul_metrics, "cv_roc_auc": float(vul_cv_roc_auc)},
    ]

    pd.DataFrame(metrics_rows).to_csv(OUTPUTS_DIR / "model_metrics.csv", index=False)

    cm = confusion_matrix(y_vul_test, vul_pred)
    pd.DataFrame(cm, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]).to_csv(
        OUTPUTS_DIR / "vulnerability_confusion_matrix.csv"
    )

    test_predictions = X_test.copy()
    test_predictions["actual_suitability"] = y_suit_test.values
    test_predictions["pred_suitability_linear"] = lin_pred
    test_predictions["pred_suitability_ridge"] = ridge_pred
    test_predictions["actual_vulnerability"] = y_vul_test.values
    test_predictions["pred_vulnerability"] = vul_pred
    test_predictions["pred_vulnerability_prob"] = vul_prob
    test_predictions.to_csv(OUTPUTS_DIR / "test_predictions.csv", index=False)

    model_info = pd.DataFrame(
        [
            {"target": "suitability_score", "best_model": best_suitability_name},
            {"target": "vulnerability_flag", "best_model": "logistic_regression"},
        ]
    )
    model_info.to_csv(OUTPUTS_DIR / "selected_models.csv", index=False)

    print("Training complete.")
    print(f"Sustainability model: {best_suitability_name}")
    print(f"Models saved in: {MODELS_DIR}")

    # Models Validation
    print("\n===== Model Validation =====\n")
    print("Suitability Models:")
    print(f"Linear Regression -> R2: {lin_metrics['r2']:.4f}, RMSE: {lin_metrics['rmse']:.4f}, MAE: {lin_metrics['mae']:.4f}, CV R2: {lin_cv_r2:.4f}")
    print(f"Ridge Regression  -> R2: {ridge_metrics['r2']:.4f}, RMSE: {ridge_metrics['rmse']:.4f}, MAE: {ridge_metrics['mae']:.4f}, CV R2: {ridge_cv_r2:.4f}")
    print(f"\nBest Suitability Model: {best_suitability_name}")
    print("\nVulnerability Model:")
    print(f"Logistic Regression -> Accuracy: {vul_metrics['accuracy']:.4f}, Precision: {vul_metrics['precision']:.4f}, Recall: {vul_metrics['recall']:.4f}, F1: {vul_metrics['f1']:.4f}, ROC-AUC: {vul_metrics['roc_auc']:.4f}, CV ROC-AUC: {vul_cv_roc_auc:.4f}")

    print("\n============================\n")
if __name__ == "__main__":
    main()