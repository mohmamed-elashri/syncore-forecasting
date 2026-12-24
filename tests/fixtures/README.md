# Test Fixtures Attribution & Licensing

## `online_retail_real_sample.csv`

- **Source Dataset:** Online Retail II, UCI Machine Learning Repository
- **Author / Citation:** Daqing Chen (2019). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
- **DOI:** `10.24432/C5CG6D` (https://doi.org/10.24432/C5CG6D)
- **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)** — https://creativecommons.org/licenses/by/4.0/
- **Contents & Scope:** A **497-row unmodified invoice slice** (1 header row + 497 transaction rows) taken verbatim from the Online Retail II dataset for deterministic, never-skipped end-to-end Part A CI testing (`tests/test_real_ci_pipeline.py`).

## Note on Excluded Datasets

Full raw datasets (`data/raw/`) and derived Parquet panels (`data/processed/*.parquet`) are excluded from Git via `.gitignore`:
- **Kaggle M5 Walmart:** Real raw Kaggle M5 files (`sales_train_*.csv`, `calendar.csv`, `sell_prices.csv`) and full derived panels cannot be committed to Git due to Kaggle competition license terms and repository size limits. CI verifies the M5 pipeline using a deterministic M5-format synthetic fixture constructed at runtime in `tests/test_real_ci_pipeline.py`, while `tests/test_real_panel.py` runs local 2M-row regression checks when the gitignored Parquet panel is present.
- **Full Online Retail II:** Delivered/generated out-of-band (e.g. GitHub Release or local build from `data/raw/online_retail/`).
