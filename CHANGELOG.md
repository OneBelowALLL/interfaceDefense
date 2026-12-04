# SleepLens update — 4 December 2026

## Visual refresh
- Replaced the navy/violet interface with the reference-inspired warm cream, blush and sage Light theme.
- Added a forest-green Dark theme with a working in-app toggle.
- Added a horizontal pill-style navigation bar and hid the Streamlit app header/toolbar where the host permits.
- Refined cards, metric blocks, forms, buttons, spacing and typography.

## Research and input corrections
- B2 and B8 controls now use the exact observed training midpoint values.
- B8 includes the "Not sure" missing-value path.
- B9 uses the observed bedtime midpoint choices and a separate no-consistent-time flag.
- E3 C2 is constrained to the observed 4–10 hour range.
- E1 prediction time formatting handles minute rollover correctly; out-of-range predictions are warned about, never clipped.

## Research presentation additions
- SHAP feature labels are human-readable and question-level.
- SHAP beeswarm plots and performance diagnostics have Light and Dark variants.
- Added E1 fixed-CatBoost nested-CV metrics separately from Phone Only model-family selection.
- Added repeated-CV benchmarks, university GroupKFold fold summaries, E2 class-level report, precision–recall plot, and preliminary E3 reliability checks.
- Added dataset and short-sleep class profile to Overview.

## Model preservation
- The four original `.joblib` model files are included unchanged. No model was retrained or modified.
- The raw respondent dataset and row-level SHAP/transformed-input CSVs remain excluded.


## Individual explainability enhancement
- Added per-submission TreeSHAP explanations to E1 Phone Only, E1 Combined, E2 Combined Random Forest, and E3 Combined + C2 predictions.
- Explanations are computed on the exact transformed row produced by each saved pipeline's fitted preprocessor; model files and fitted weights remain unchanged.
- E2 explanations target the probability of the predicted class and are displayed in percentage points.
- One-hot encoded categories are grouped by original questionnaire item; B9 sine/cosine/no-consistent-time components are grouped as one bedtime question.
- Added a model-output additivity check and a separate verification script for all four models.
- Added SHAP 0.54.1 to the pinned deployment requirements.
- Updated the Global SHAP page and About section to distinguish precomputed global explanations from per-input explanations.
