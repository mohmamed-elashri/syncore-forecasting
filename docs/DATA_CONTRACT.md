# SYNCORE Data Contract (`syncore-forecasting`)

> **Status:** Draft v0.2 — Pending Part B sign-off  
> **Repository:** `mohmamed-elashri/syncore-forecasting`  
> **Reference Implementation:** `src/forecasting/schemas.py`  
> **Last Synced Commit:** `cb4e1f0` + uncommitted `v0.2` working tree changes (2026-12-21)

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

Both tracks should install the pinned dependencies from `requirements.txt` inside a local `.venv`:

```text
numpy==2.2.6
pandas==2.3.3
pyarrow==25.0.1
pytest==9.2.0
python-dateutil==3.0.0
tzdata==2026.6
```

These are the versions Part B actually installed from a clean environment and ran the full suite on (2026-12-21, Linux, Python 3.10.12, 145 tests passing). The previous pins (`numpy==2.4.6`, `pandas==3.1.2`, `pyarrow==27.0.0`, `python-dateutil==4.0.0`) do not resolve on PyPI, so `pip install -r requirements.txt` failed for anyone who followed this section as written. `requirements.txt` is shared with Part A: this change needs Part A's agreement before it counts as settled.

Note on pandas 3: `pd.to_datetime` returns `datetime64[us]` from pandas 3.0 onward, which is the contract's `date` dtype. On pandas 2.3.3 the default is still `datetime64[ns]`, so every place Part B builds a date casts to `datetime64[us]` explicitly instead of relying on the default.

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
| `date` | `datetime64[us]` | `datetime64[us]` | No | Valid datetime (`errors="raise"`), cast via `.astype("datetime64[us]")` | Transaction / aggregation date |
| `product_id` | `string` | `string` | No | Cast to pandas `string` | Unique product / SKU identifier |
| `warehouse_id` | `string` | `string` | No | Cast to pandas `string` | Store / warehouse identifier |
| `category_id` | `string` | `string` | No | Cast to pandas `string` | Product category identifier |
| `gross_sales_qty` | `float64` | `float64` | No | `>= 0` | Gross units sold before returns |
| `returned_qty` | `float64` | `float64` | No | `>= 0` | Units returned on that date |
| `net_sales_qty` | `float64` | `float64` | No | `abs(net - (gross - returned)) <= 1e-6` | Net units sold *(negatives currently allowed — see Open Decision #3)* |
| `unit_price` | `float64` | `float64` | No | `>= 0` | Unit selling price |
| `stockout_flag` | `bool` | `bool` | No | `stockout_flag == (availability == 0.0)` | Whether the SKU was out of stock *(proxy rule TBD per dataset)* |
| `availability` | `float64` | `float64` | No | `0.0 <= availability <= 1.0` | Normalized in-stock fraction *(pending Part B confirmation — see Open Decision #1)* |

### Implemented Validation & I/O Functions (`src/forecasting/schemas.py`)

- `_raise_on_nulls(df: pd.DataFrame, columns: list[str]) -> None`
  - Shared helper invoked **before** dtype casting so nulls are never silently coerced (e.g., `NaN`/`None` to `True` on `bool` or `"nan"` on `string`).
- `validate_sales_df(df: pd.DataFrame, strict_columns: bool = False) -> pd.DataFrame`
  - Checks: non-empty DataFrame, all required columns present, optional `strict_columns` filtering, non-null check **before** type casts, dtype enforcement (`date` parsed with `errors="raise"` and cast to `datetime64[us]`), `gross_sales_qty >= 0`, `returned_qty >= 0`, `unit_price >= 0`, `0.0 <= availability <= 1.0`, `stockout_flag == (availability == 0.0)`, `abs(net_sales_qty - (gross_sales_qty - returned_qty)) <= 1e-6`, and unique `(date, product_id, warehouse_id)` primary key.
  - Note: Does **not** verify `currency`, `net_sales_qty >= 0`, or sorted date order.
- `save_sales_parquet(df: pd.DataFrame, output_path: str | Path) -> Path`
  - Runs `validate_sales_df(df)`, creates parent directories if needed, and writes Parquet via `pyarrow` with `index=False` (writes nothing if validation fails).
- `load_sales_parquet(input_path: str | Path) -> pd.DataFrame`
  - Reads Parquet via `pyarrow` and re-runs `validate_sales_df(df)`.

---

## 4. Output Contract: `FORECAST_OUTPUT_SCHEMA` (Part B -> API / ERP)

Every forecast artifact handed off from Part B to the API/ERP layer must contain these **8 required columns** with **no nulls**.

- **Grain / Primary Key (`FORECAST_PRIMARY_KEY_COLUMNS`):** `["date", "product_id", "warehouse_id"]` (must be unique per row).
- **Extra Columns:** Allowed when `strict_columns=False` (default). Contract columns are ordered first; extra metadata columns (e.g., `model_version`) follow after.

| Column | Declared Dtype (`schemas.py`) | Runtime Dtype (`pandas 3.1.2`) | Nullable | Validation Rule | Expected Semantics |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `date` | `datetime64[us]` | `datetime64[us]` | No | Valid datetime (`errors="raise"`), cast via `.astype("datetime64[us]")` | Forecast target date |
| `product_id` | `string` | `string` | No | Cast to pandas `string` | Product / SKU identifier |
| `warehouse_id` | `string` | `string` | No | Cast to pandas `string` | Store / warehouse identifier |
| `predicted_demand` | `float64` | `float64` | No | `lower_bound <= predicted_demand <= upper_bound` | Point demand forecast |
| `lower_bound` | `float64` | `float64` | No | `0 <= lower_bound <= predicted_demand` | Lower prediction interval bound |
| `upper_bound` | `float64` | `float64` | No | `upper_bound >= predicted_demand` | Upper prediction interval bound |
| `reorder_point` | `float64` | `float64` | No | `>= 0` | Recommended reorder threshold |
| `is_anomaly` | `bool` | `bool` | No | Cast to `bool` | Anomaly flag from anomaly detection |

### Implemented Validation & I/O Functions (`src/forecasting/schemas.py`)

- `validate_forecast_df(df: pd.DataFrame, strict_columns: bool = False) -> pd.DataFrame`
  - Checks: non-empty DataFrame, all required columns present, optional `strict_columns` filtering, non-null check **before** type casts, dtype enforcement (`date` parsed with `errors="raise"` and cast to `datetime64[us]`), `0 <= lower_bound <= predicted_demand <= upper_bound`, `reorder_point >= 0`, and unique `(date, product_id, warehouse_id)` primary key.
- `save_forecast_parquet(df: pd.DataFrame, output_path: str | Path) -> Path`
  - Runs `validate_forecast_df(df)`, creates parent directories if needed, and writes Parquet via `pyarrow` with `index=False` (writes nothing if validation fails).
- `load_forecast_parquet(input_path: str | Path) -> pd.DataFrame`
  - Reads Parquet via `pyarrow` and re-runs `validate_forecast_df(df)`.

---

## 5. Implementation & Test Status

| Item | Status | Notes |
| :--- | :--- | :--- |
| `src/forecasting/__init__.py` | Done | Empty package marker (`0 bytes`) |
| `STANDARD_SALES_SCHEMA` + `validate_sales_df` | Implemented & Tested | Enforces `datetime64[us]`, pre-cast null checks, `0.0 <= availability <= 1.0`, and `stockout_flag == (availability == 0.0)` |
| `save_sales_parquet` / `load_sales_parquet` | Implemented & Tested | Covered by `tmp_path` round-trip and invalid-save/load tests in `tests/test_schemas.py` |
| `FORECAST_OUTPUT_SCHEMA` + `validate_forecast_df` + `save_forecast_parquet` / `load_forecast_parquet` | Implemented & Tested | Covered by `tmp_path` round-trip and invalid edge-case tests in `tests/test_schemas.py` |
| Synthetic sample Parquet generator | Not started | Needed to unblock Part B before full dataset ingestion |
| Dataset ingestion adapters (M5, Favorita, Online Retail II, Rossmann) | Not started | Column mapping & proxy rules still open |
| Automated test suite (`pytest`) | Done (`schemas.py`) | `pytest.ini` (`pythonpath = src`, `testpaths = tests`), `pytest==9.2.0` in `requirements.txt` (UTF-8), **51 passing tests** in `tests/test_schemas.py` (including Parquet round-trips; 1 expected warning from `test_sales_bad_date`) |

---

## 6. Open Decisions (Resolve Before Locking v1.0)

Both Part A and Part B should comment on an Issue or PR to lock down each item below:

1. **`availability` definition — Implemented in v0.2 (pending Part B confirmation):** Standardized as a normalized fraction (`0.0 <= availability <= 1.0`) with `stockout_flag == (availability == 0.0)` enforced in `validate_sales_df`.
2. **`date` dtype resolution — Implemented in v0.2 (pending Part B confirmation):** Standardized on `datetime64[us]` in both `STANDARD_SALES_SCHEMA` and `FORECAST_OUTPUT_SCHEMA`, with explicit `.astype("datetime64[us]")` in both validators (matching `pandas==3.1.2` default).
3. **Negative `net_sales_qty` policy:** Return-heavy days (e.g., in Online Retail II where `returned_qty > gross_sales_qty`) yield negative `net_sales_qty`. Decide whether Part A should allow negative values, clip at `0`, or aggregate/flag them separately.
4. **Proxy rules for datasets without inventory/returns:** Agree on deterministic values or derivation rules for `returned_qty`, `stockout_flag`, and `availability` on datasets that lack them (such as M5 Walmart and Rossmann), and whether a separate `is_imputed` / source flag is needed.
5. **Output validation rules (`FORECAST_OUTPUT_SCHEMA`) — Implemented in v0.2 (pending Part B confirmation):** `validate_forecast_df`, `save_forecast_parquet`, and `load_forecast_parquet` enforce non-empty, required columns, pre-cast non-nulls, unique `(date, product_id, warehouse_id)` primary key, `0 <= lower_bound <= predicted_demand <= upper_bound`, and `reorder_point >= 0`. Forecast horizon metadata (e.g., `model_version` or `generated_at`) remains optional as extra columns unless required later.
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
| `v0.2.1` (Draft) | 2026-12-21 | Part B branch `feat/part-b-backtest-integrity-v2` | `requirements.txt` re-pinned to versions that install and pass (numpy 2.2.6, pandas 2.3.3, pyarrow 25.0.1, python-dateutil 3.0.0, pytest 9.2.0, tzdata 2026.6). Part B additions marked in `schemas.py` as needing joint agreement: optional `is_returns_observed` / `is_inventory_observed` columns, preserved by `strict_columns` when present. Pending Part A sign-off. |
| `v0.2` (Draft) | 2026-12-21 | Uncommitted | Standardized `date` to `datetime64[us]`, moved null checks before type casts, enforced `0.0 <= availability <= 1.0` and `stockout_flag == (availability == 0.0)`, added `validate_forecast_df` / `save_forecast_parquet` / `load_forecast_parquet`, added `pytest==9.2.0` (`requirements.txt` in UTF-8 without BOM), `pytest.ini`, and 51 tests in `tests/test_schemas.py`. Pending Part B sign-off. |
