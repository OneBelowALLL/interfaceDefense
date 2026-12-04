"""Smoke-test all four saved research pipelines with observed training inputs.
Run after installing requirements.txt in Python 3.13.
"""
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

FILES = {
    "E1 Phone Only CatBoost": "E1_Phone_Only_CatBoost.joblib",
    "E1 Combined CatBoost": "E1_Combined_CV_Selected.joblib",
    "E2 Combined Random Forest": "E2_Combined_RandomForest.joblib",
    "E3 Combined + C2 CatBoost": "E3_Combined_C2_CatBoost.joblib",
}

# B2/B8 values and B9 times are the exact observed midpoint values from the
# final research data, not arbitrary values invented for the public form.
base = {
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

# Also test the documented missing-value paths: B8 "Not sure" and B9
# "No consistent bedtime". The saved numeric preprocessing pipeline imputes
# the missing sine/cosine and screen-time midpoint values.
missing_case = {
    **base,
    "B8_screen_hours_midpoint": np.nan,
    "B9_bedtime_sin": np.nan,
    "B9_bedtime_cos": np.nan,
    "B9_no_consistent_time": 1.0,
}

for label, filename in FILES.items():
    model = joblib.load(MODEL_DIR / filename)
    columns = list(model.feature_names_in_)
    for case_name, raw in [("observed-midpoint", base), ("missing-category", missing_case)]:
        missing = [column for column in columns if column not in raw]
        if missing:
            raise RuntimeError(f"{label} ({case_name}): missing features: {missing}")
        frame = pd.DataFrame([{column: raw[column] for column in columns}], columns=columns)
        prediction = float(model.predict(frame)[0])
        if not np.isfinite(prediction):
            raise RuntimeError(f"{label} ({case_name}): prediction is not finite")
        print(f"{label} [{case_name}]: prediction={prediction:.4f}")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(frame)[0]
            if not np.isfinite(probabilities).all():
                raise RuntimeError(f"{label} ({case_name}): probability output is not finite")
            print(f"  classes={list(model.classes_)} probabilities={probabilities.tolist()}")

print("\nAll four saved pipelines passed both observed-midpoint and missing-value smoke tests.")
