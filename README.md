# SleepLens — Updated Research Demonstration

A public Streamlit interface for the research project on sleep duration, short-sleep classification, and study-related exhaustion among university students in Bangladesh.

## What is updated in this package

- Reworked visual theme inspired by the supplied reference: warm cream, blush pink, and sage green in Light mode; deep forest green with soft sage and blush accents in Dark mode.
- Added a clean horizontal pill-style navigation and an in-app Light/Dark switch.
- Removed the app's Streamlit header toolbar where the hosting environment allows it; host-owner controls such as a platform-provided **Manage app** button are outside the app and may remain visible to the repository/app owner.
- Updated the E1, E2, and E3 forms to use the exact observed B2 and B8 interval midpoint values recovered from the saved research preprocessing pipeline.
- Added the B8 **Not sure** option, passed as a missing value for the saved pipeline's imputer.
- Updated B9 to the five observed bedtime midpoint choices and a separate **No consistent bedtime** indicator.
- Restricted the E3 C2 input to the observed research range of 4–10 hours.
- Improved prediction output formatting and range notices without clipping model predictions.
- Replaced the SHAP bar chart's encoded feature labels with human-readable question-level labels.
- Added theme-matched SHAP beeswarm visualizations generated from the original saved SHAP results. Row-level SHAP CSVs and the raw respondent dataset are not included in this public package.
- Added nested-CV standard deviations, the separate E1 Phone Only fixed-CatBoost result, E2 class-level metrics, repeated-CV tables, university GroupKFold summaries, and preliminary E3 measurement checks.
- Added a dataset profile and short-sleep class distribution to the Overview page.
- Kept the four original saved model pipelines unchanged.

## Research scope

- Final dataset: 466 responses, 41 source columns, and 39 normalized university labels.
- E1 predicts average self-reported sleep duration (C2, hours), comparing Phone Only and Combined predictors.
- E2 predicts the project-defined short-sleep class (C2 < 7 hours) using Combined predictors. C2 is excluded from the E2 inputs.
- E3 predicts the exploratory six-item composite mean of D1, D2, D3, D5, D6, and D7 using Combined predictors plus C2. D4 is excluded from the primary composite.
- A3 (university name) is used only as a grouping label for supplementary GroupKFold validation; it is never a model predictor.
- Primary validation: nested 5-fold outer / 3-fold inner cross-validation. Supplementary analyses: repeated 5-fold CV (two repetitions) and university-wise GroupKFold.
- The SHAP page preserves the precomputed global explanations from the original research run. Each submitted E1, E2, or E3 prediction also receives an on-demand individual TreeSHAP explanation from the corresponding saved estimator.

## Feature inputs and conversion

- B1, B3, B4, and B5 are represented as nights per week.
- B2 active phone use uses the observed midpoint values: 0, 8, 23, 38, and 53 minutes.
- B8 daily screen time uses the observed midpoint values: 1, 3, 5, 7, and 9 hours. **Not sure** is represented as missing and handled by the saved preprocessing pipeline.
- B9 uses the observed cyclic bedtime midpoints 12:30 AM, 1:30 AM, 9:30 PM, 10:30 PM, and 11:30 PM. **No consistent bedtime** is represented by a separate indicator.
- The midpoint choices were recovered by inverse-transforming the saved model's fitted numeric scaler against the archived transformed research inputs; they were not guessed from generic questionnaire conventions.
- E3 C2 input is limited to the observed dataset range, 4–10 hours.

## Primary nested-CV results

| Experiment | Mean outer-fold result | Additional metrics |
|---|---:|---|
| E1 Combined | R² 0.1712 ± 0.0992 | MAE 0.7430 ± 0.0526 h; RMSE 0.9609 ± 0.0442 h |
| E1 Phone Only model-family selection | R² 0.1136 ± 0.0791 | MAE 0.7659 ± 0.0615 h; RMSE 0.9944 ± 0.0328 h |
| E1 Phone Only fixed CatBoost | R² 0.1792 ± 0.1056 | MAE 0.7467 ± 0.0669 h; RMSE 0.9560 ± 0.0507 h |
| E2 Combined Random Forest | ROC-AUC 0.7506 | Accuracy 0.7103 ± 0.0728; Macro-F1 0.7051 ± 0.0749 |
| E3 Combined + C2 | R² 0.1198 ± 0.0853 | MAE 0.3079 ± 0.0268; RMSE 0.4643 ± 0.0394 |

The E1 Phone Only model-family-selection result and the separate fixed-CatBoost result answer different evaluation questions and must not be conflated.

## Deploy to Streamlit Community Cloud

1. Download and extract this ZIP.
2. Upload **all extracted files and folders** to the root of your GitHub repository (not the ZIP file itself).
3. Confirm that `streamlit_app.py`, `requirements.txt`, `.python-version`, `.streamlit/`, `models/`, `assets/`, and `scripts/` are at the repository root.
4. In Streamlit Community Cloud, create or update the app and select `streamlit_app.py` as the entrypoint.
5. Use Python 3.13. The saved pipelines were serialized with scikit-learn 1.6.1 and CatBoost 1.2.10. SHAP 0.54.1 is pinned for per-input TreeSHAP; keep the supplied dependencies in `requirements.txt` unchanged.
6. Redeploy the app.

If the repository already contains the older SleepLens version, replace its files with the extracted package contents. Do not upload the ZIP as a nested file inside the repository.

## Local run and verification

Use Python 3.13 in a clean virtual environment:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python scripts/verify_models.py
python scripts/verify_individual_shap.py
streamlit run streamlit_app.py
```

The model verification script checks all four saved pipelines with a typical observed-midpoint input and with the documented missing-value paths. The individual-SHAP verification script checks that the SHAP contributions for each of the four models add back to the model output for both an observed-midpoint case and the documented missing-value case.

## Important limitations and privacy

This is an academic research demonstration, not a medical, diagnostic, or screening tool. Predictions are exploratory and must not be used for health decisions. Do not enter names, email addresses, student IDs, or other identifying information. The app does not store submitted form values. The raw respondent dataset and row-level SHAP/transformed-input CSVs are deliberately excluded.

The contact form, personal profile, and unrelated portfolio content are not part of this SleepLens application.


## Individual SHAP explanations

After each E1, E2, or E3 prediction, SleepLens calculates a per-input TreeSHAP explanation using the saved model's fitted preprocessing pipeline and tree estimator. The explainer is cached per model after its first use.

- E1 and E3 explain the regression output in its original units.
- E2 explains the probability of the predicted class, with contributions displayed in percentage points.
- One-hot encoded columns are summed within their original questionnaire item, and B9's cyclic components are grouped together. These grouped contributions remain additive to the same model output.
- The page displays the baseline, model output, an individual waterfall-style contribution path, and the strongest question-level contributions.
- The explanation is model attribution, not causality. It does not imply that changing a questionnaire answer would cause the predicted outcome to change.

The app's `scripts/verify_individual_shap.py` checks the additive reconstruction for all four saved models.
