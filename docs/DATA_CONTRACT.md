# SYNCORE Data Contract (`syncore-forecasting`)

> **Status:** Draft v0.1 — Pending joint review & sign-off by Part A and Part B  
> **Repository:** `mohmamed-elashri/syncore-forecasting`  
> **Reference Implementation:** `src/forecasting/schemas.py`  
> **Last Synced Commit:** `cb4e1f0` (`main`, 2026-12-21)

This document is the single source of truth for the data interface between **Part A (Data Engineering & ERP Integration)** and **Part B (ML Engineering & Forecasting)**. Any change to column names, data types, validation rules, or semantics must be agreed upon via a GitHub Pull Request updating both this file and `src/forecasting/schemas.py`.

---

## 1. Ownership & Boundaries

| Track | Owner | Responsibilities | Primary Datasets (Planned) |
| :--- | :--- | :--- | :--- |
| **Part A** | Mohamed Awad | Repo & environment setup, raw data ingestion, cleaning, schema enforcement, Parquet export, and API/ERP integration layer | Primary: **M5 Walmart**<br>Supporting: **Favorita Grocery**, **Online Retail II**, **Rossmann** |
| **Part B** | Mohamed Elashri | Feature engineering, forecasting models (V1 candidates: LightGBM, XGBoost), backtesting, anomaly detection (candidate: Isolation Forest), reorder point & stock depletion logic | Consumes validated Parquet artifacts produced by Part A |

**Exchange Format:** Apache Parquet via `pyarrow` (`index=False`). Raw and processed data files (`data/raw/`, `data/processed/`, `*.parquet`, `*.csv`) are excluded from Git via `.gitignore`.

---

## 2. Environment Baseline

Both tracks should install the pinned dependencies from `requirements.txt` inside a local `.venv` (verified on **Python 3.11**, Windows PowerShell):

```text
pandas==3.1.2
pyarrow==27.0.0
numpy==2.4.6
python-dateutil==4.0.0
tzdata==2026.6
```

Setup command (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 3. Input Contract: `STANDARD_SALES_SCHEMA` (Part A -> Part B)

Every standardized sales & inventory dataset handed off from Part A to Part B must contain these **10 required columns** with **no nulls**.

- **Grain / Primary Key (`PRIMARY_KEY_COLUMNS`):** `["date", "product_id", "warehouse_id"]` (must be unique per row).
- **Extra Columns:** Allowed when `strict_columns=False` (default). Contract columns are ordered first; extra dataset-specific feature columns (e.g., promotions, holidays, calendar flags) follow after.

| Column | Declared Dtype (`schemas.py`) | Runtime Dtype (`pandas 3.1.2`) | Nullable | Validation Rule | Description / Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `date` | `datetime64[ns]` | `datetime64[us]` *(see Open Decision #2)* | No | Valid datetime (`errors="raise"`) | Transaction / aggregation date |
| `product_id` | `string` | `string` | No | Cast to pandas `string` | Unique product / SKU identifier |
| `warehouse_id` | `string` | `string` | No | Cast to pandas `string` | Store / warehouse identifier |
| `category_id` | `string` | `string` | No | Cast to pandas `string` | Product category identifier |
| `gross_sales_qty` | `float64` | `float64` | No | `>= 0` | Gross units sold before returns |
| `returned_qty` | `float64` | `float64` | No | `>= 0` | Units returned on that date |
| `net_sales_qty` | `float64` | `float64` | No | `abs(net - (gross - returned)) <= 1e-6` | Net units sold *(negatives currently allowed — see Open Decision #4)* |
| `unit_price` | `float64` | `float64` | No | `>= 0` | Unit selling price |
| `stockout_flag` | `bool` | `bool` | No | Cast to `bool` | Whether the SKU was out of stock *(proxy rule TBD per dataset)* |
| `availability` | `float64` | `float64` | No | `>= 0` | **TBD:** Ratio `0.0–1.0` vs. on-hand unit count *(see Open Decision #1)* |

### Implemented Validation & I/O Functions (`src/forecasting/schemas.py`)

- `validate_sales_df(df: pd.DataFrame, strict_columns: bool = False) -> pd.DataFrame`
  - Rejects empty DataFrames, missing required columns, null values in required columns, negative values in `gross_sales_qty` / `returned_qty` / `unit_price` / `availability`, mismatches in `net_sales_qty == gross_sales_qty - returned_qty` (tolerance `1e-6`), and duplicate `(date, product_id, warehouse_id)` rows.
  - Note: Does **not** verify `currency`, `stockout_flag` consistency with `availability`, `net_sales_qty >= 0`, or sorted date order.
- `save_sales_parquet(df: pd.DataFrame, output_path: str | Path) -> Path`
  - Runs `validate_sales_df(df)`, creates parent directories if needed, and writes Parquet via `pyarrow` with `index=False`.
- `load_sales_parquet(input_path: str | Path) -> pd.DataFrame`
  - Reads Parquet via `pyarrow` and re-runs `validate_sales_df(df)`.

---

## 4. Output Contract: `FORECAST_OUTPUT_SCHEMA` (Part B -> API / ERP)

Defined as a schema dictionary in `src/forecasting/schemas.py`. Validation and Parquet I/O helpers are **not yet implemented**.

| Column | Declared Dtype (`schemas.py`) | Expected Semantics |
| :--- | :--- | :--- |
| `date` | `datetime64[ns]` | Forecast target date *(resolution subject to Open Decision #2)* |
| `product_id` | `string` | Product / SKU identifier |
| `warehouse_id` | `string` | Store / warehouse identifier |
| `predicted_demand` | `float64` | Point demand forecast |
| `lower_bound` | `float64` | Lower prediction interval bound |
| `upper_bound` | `float64` | Upper prediction interval bound |
| `reorder_point` | `float64` | Recommended reorder threshold |
| `is_anomaly` | `bool` | Anomaly flag from anomaly detection |

---

## 5. Implementation & Test Status

| Item | Status | Notes |
| :--- | :--- | :--- |
| `src/forecasting/__init__.py` | Done | Empty package marker (`0 bytes`) |
| `STANDARD_SALES_SCHEMA` + `validate_sales_df` | Implemented | Passed in-memory smoke test via `python src/forecasting/schemas.py` |
| `save_sales_parquet` / `load_sales_parquet` | Implemented / Untested | No disk round-trip test executed yet |
| `FORECAST_OUTPUT_SCHEMA` dict | Defined | Missing `validate_forecast_df`, `save_forecast_parquet`, `load_forecast_parquet` |
| Synthetic sample Parquet generator | Not started | Needed to unblock Part B before full dataset ingestion |
| Dataset ingestion adapters (M5, Favorita, Online Retail II, Rossmann) | Not started | Column mapping & proxy rules still open |
| Automated test suite (`pytest`) | Not started | Planned under `tests/` |

---

## 6. Open Decisions (Resolve Before Locking v1.0)

Both Part A and Part B should comment on an Issue or PR to lock down each item below:

1. **`availability` definition:** Is it a normalized fraction (`0.0` to `1.0`, representing share of time/fulfillment in stock) or an on-hand stock count (`>= 0` units)? Update `validate_sales_df` once decided (e.g., add `<= 1.0` check if it is a fraction).
2. **`date` dtype resolution:** With `pandas==3.1.2`, `pd.to_datetime()` produces `datetime64[us]` even though `STANDARD_SALES_SCHEMA` declares `datetime64[ns]`. Decide whether to standardize on `datetime64[us]` or explicitly cast `.astype("datetime64[ns]")` inside `validate_sales_df`.
3. **Negative `net_sales_qty` policy:** Return-heavy days (e.g., in Online Retail II where `returned_qty > gross_sales_qty`) yield negative `net_sales_qty`. Decide whether Part A should allow negative values, clip at `0`, or aggregate/flag them separately.
4. **Proxy rules for datasets without inventory/returns:** Agree on deterministic values or derivation rules for `returned_qty`, `stockout_flag`, and `availability` on datasets that lack them (such as M5 Walmart and Rossmann), and whether a separate `is_imputed` / source flag is needed.
5. **Output validation rules (`FORECAST_OUTPUT_SCHEMA`):** Confirm constraints for `validate_forecast_df()`, including primary key uniqueness, non-nulls, `lower_bound <= predicted_demand <= upper_bound`, non-negative forecasts/reorder points, and forecast horizon metadata (e.g., `model_version` or `generated_at` if needed by API/ERP).
6. **File naming & artifact sharing:** Agree on standard paths under `data/processed/` (e.g., `data/processed/<dataset>_sales.parquet` and `data/processed/<dataset>_forecast.parquet`) and how large Parquet files are shared outside Git.
7. **Extra columns & feature ownership:** Decide which calendar/promotion features (e.g., Favorita holidays, M5 SNAP/events) belong in Part A's exported Parquet vs. being joined by Part B. Also confirm whether `strict_columns=True` should be the default at the handoff boundary.

---

## 7. Change Control & Git Workflow

- **No direct pushes to `main`** after initial setup (`cb4e1f0`).
- **Branch naming:**
  - Part A: `feat/part-a-<short-topic>` (e.g., `feat/part-a-ingestion`)
  - Part B: `feat/part-b-<short-topic>` (e.g., `feat/part-b-modeling`)
  - Contract / docs updates: `docs/<short-topic>` or inside the PR that modifies `schemas.py`
- **Breaking schema changes** (renaming/removing columns, changing types or semantics, tightening validation) require:
  1. Updating `src/forecasting/schemas.py` and this `docs/DATA_CONTRACT.md` in the **same PR**.
  2. Documenting the change in the Changelog below and bumping the contract version (`v0.1` -> `v0.2` / `v1.0`).
  3. Review/approval from the other track owner before merging to `main`.

---

## 8. Changelog

| Version | Date | Commit / PR | Summary |
| :--- | :--- | :--- | :--- |
| `v0.1` (Draft) | 2026-12-21 | `cb4e1f0` | Initial `STANDARD_SALES_SCHEMA`, `FORECAST_OUTPUT_SCHEMA`, `validate_sales_df`, Parquet I/O helpers, and `requirements.txt` baseline. |
