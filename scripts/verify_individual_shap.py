"""Verify per-input TreeSHAP additivity for all four saved SleepLens models.

Run after installing the exact requirements.txt in Python 3.13:
    python scripts/verify_individual_shap.py

The script uses synthetic example inputs only; it does not load respondent-level data.
"""
from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

FILES = {
    "E1 Phone Only CatBoost": "E1_Phone_Only_CatBoost.joblib",
    "E1 Combined CatBoost": "E1_Combined_CV_Selected.joblib",
    "E2 Combined Random Forest": "E2_Combined_RandomForest.joblib",
    "E3 Combined + C2 CatBoost": "E3_Combined_C2_CatBoost.joblib",
}

BASE_INPUT = {
    "A2": "Public university",
    "A4": "21 - 23",
    "A5": "Man",
    "A6": "3rd year",
    "A7": "With family",
    "A8": "No",
    "A9": "2 to less than 4 hours",
    "A10": "3-4 days per week",
    "E1": "Moderate",
    "E2": "1 - 2 nights a week",
    "B1_nights": 5.0,
    "B2_active_minutes_midpoint": 8.0,
    "B3_nights": 2.0,
    "B4_nights": 2.0,
    "B5_nights": 1.0,
    "B6_notifications": "It varies",
    "B7_primary_use": "Social media scrolling",
    "B8_screen_hours_midpoint": 5.0,
    "B9_bedtime_sin": math.sin(2 * math.pi * (23 * 60 + 30) / 1440),
    "B9_bedtime_cos": math.cos(2 * math.pi * (23 * 60 + 30) / 1440),
    "B9_no_consistent_time": 0.0,
    "C2_numeric": 7.0,
}

CASES = {
    "observed-midpoint": BASE_INPUT,
    "missing-category": {
        **BASE_INPUT,
        "B8_screen_hours_midpoint": np.nan,
        "B9_bedtime_sin": np.nan,
        "B9_bedtime_cos": np.nan,
        "B9_no_consistent_time": 1.0,
    },
}


def select_shap_output(shap_output, expected_value, experiment, prediction, probabilities, classes):
    if experiment == "E2":
        class_index = next(i for i, value in enumerate(classes) if int(value) == int(round(prediction)))
        if isinstance(shap_output, list):
            arr = np.asarray(shap_output[class_index], dtype=float)
            values = arr[0] if arr.ndim == 2 else arr.reshape(-1)
        else:
            arr = np.asarray(shap_output, dtype=float)
            if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[-1] == len(classes):
                values = arr[0, :, class_index]
            elif arr.ndim == 3 and arr.shape[0] == len(classes) and arr.shape[1] == 1:
                values = arr[class_index, 0, :]
            elif arr.ndim == 2 and arr.shape[0] == 1:
                values = arr[0]
            else:
                raise RuntimeError(f"Unsupported E2 SHAP array shape: {arr.shape}")
        base = float(np.asarray(expected_value, dtype=float).reshape(-1)[class_index])
        target = float(np.asarray(probabilities, dtype=float)[class_index])
    else:
        arr = np.asarray(shap_output[0] if isinstance(shap_output, list) else shap_output, dtype=float)
        values = arr[0] if arr.ndim == 2 else arr.reshape(-1)
        base = float(np.asarray(expected_value, dtype=float).reshape(-1)[0])
        target = float(prediction)
    return np.asarray(values, dtype=float).reshape(-1), base, target


for label, filename in FILES.items():
    model = joblib.load(MODEL_DIR / filename)
    preprocessor = model.named_steps["preprocess"]
    estimator = model.named_steps["model"]
    explainer = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
    experiment = "E2" if label.startswith("E2") else ("E3" if label.startswith("E3") else "E1")

    for case_name, raw in CASES.items():
        frame = pd.DataFrame(
            [{column: raw[column] for column in model.feature_names_in_}],
            columns=list(model.feature_names_in_),
        )
        transformed = preprocessor.transform(frame)
        prediction = float(np.asarray(model.predict(frame)).reshape(-1)[0])
        probabilities = model.predict_proba(frame)[0] if hasattr(model, "predict_proba") else None
        classes = list(model.classes_) if hasattr(model, "classes_") else None

        values = explainer.shap_values(transformed, check_additivity=True)
        contributions, base, target = select_shap_output(
            values, explainer.expected_value, experiment, prediction, probabilities, classes
        )
        if len(contributions) != transformed.shape[1]:
            raise RuntimeError(
                f"{label} [{case_name}]: {len(contributions)} SHAP values for {transformed.shape[1]} transformed features."
            )
        residual = abs(base + float(contributions.sum()) - target)
        tolerance = 5e-3 if experiment == "E2" else 5e-4
        if residual > tolerance:
            raise RuntimeError(
                f"{label} [{case_name}]: SHAP additivity residual {residual:.6g} exceeds {tolerance:g}."
            )
        print(
            f"PASS | {label} | {case_name} | output={target:.6f} | "
            f"baseline={base:.6f} | additivity residual={residual:.3e}"
        )

print("\nAll four models passed individual SHAP additivity checks for both input cases.")
