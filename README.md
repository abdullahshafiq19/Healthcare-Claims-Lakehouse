# Healthcare Claims Lakehouse & Readmission Risk

A local, synthetic-data prototype that turns simulated hospital encounters and claims into a discharge-level dataset and evaluates a 30-day readmission classifier. It is designed to run without Airflow, a cloud account, or a database. **No real patient data is included.** The model and synthetic relationships are illustrative and are not suitable for clinical decisions.

## What it does

1. Generates reproducible synthetic admissions with associated claim amounts.
2. Writes bronze (raw), silver (validated and deduplicated), and gold (features and outcome) CSV layers locally. Required fields, dates, amounts, and duplicate encounter IDs are validated; conflicting duplicates fail the run.
3. Builds features available by discharge, including previous admission count and prior claim spending. A positive label means the next recorded admission is within 30 days after discharge; discharges without a complete 30-day observation window are excluded.
4. Trains XGBoost using an earlier period and evaluates a later period. A 30-day gap prevents training labels from reaching into the test period. Outputs include average precision, ROC AUC, Brier score, a precision–recall curve, calibration plot, and SHAP explanations.

```
Synthetic encounters + claim amounts
          ↓
 bronze CSV → validation / deduplication → silver CSV
          ↓
 discharge-level features + 30-day label → gold CSV
          ↓
  temporal split → XGBoost → evaluation + SHAP
```

## Quick start

Requires Python 3.9+ and pip. On macOS, XGBoost may also need `brew install libomp` if its library cannot load.

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.pipeline
python -m src.train
python -m pytest -q
```

Generated files are excluded from Git. Inspect `data/bronze`, `data/silver`, `data/gold`, and `reports/` after a run. `reports/metrics.json` holds the measured results; charts and the trained model are saved beside it. Change the random seed with `python -m src.pipeline --seed 123`.

## Design and limitations

- The observation window ends on 2025-12-31; the last 30 days are excluded from labeling. Train discharges precede 2024-12-02, test discharges start 2025-01-01, and the intervening period is purged. Patients may appear in both periods, matching a future-discharge use case, but this is not a test of generalization to new patients.
- Data are simulated, not realistic EHR or claims feeds. Claims are available at discharge by assumption, which may not hold in production. There is no enrollment, death, planned admission, transfer, or out-of-network capture logic. The label is a demonstration, not a validated clinical definition.
- Features reflect the current encounter and earlier records. No post-discharge outcomes are used as predictors. The model is not externally validated, calibrated with a separate fitting set, or evaluated for fairness.
- This is a **local CSV lakehouse-style prototype**, not a transactional lakehouse. It performs full refreshes, not incremental ingestion. It does not currently use PySpark, dbt, or Airflow. These are possible next steps, not implemented capabilities.
- SHAP describes model associations, not causal effects. Synthetic test metrics should not be presented as real-world performance.

## Project layout

- `src/pipeline.py` — data generation, validation, deduplication, features and labels
- `src/train.py` — temporal evaluation, XGBoost, calibration and SHAP
- `tests/` — reproducibility, deduplication, leakage and split checks
- `.github/workflows/ci.yml` — runs the pipeline and tests on GitHub Actions

## Next steps

Add incremental ingestion with watermarks and idempotent merges; migrate the layers to Spark and an open table format; implement dbt transformations and data tests; add an Airflow DAG once an Airflow environment is available; evaluate patient-disjoint splits and calibration on a separate validation period. Use properly governed, de-identified data before exploring any real-world application.
