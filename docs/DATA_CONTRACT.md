# SYNCORE Data Contract (`syncore-forecasting`)

> **Status:** Draft v0.3 — Proposed in PR #1 (`feat/part-a-contract-v0.3-m5`), pending Part B approval before merge  
> **Repository:** `mohmamed-elashri/syncore-forecasting`  
> **Reference Implementation:** `src/forecasting/schemas.py` (`CONTRACT_VERSION = "0.3"`)  
> **Base Commit:** `a405013` (`main`, 2026-12-23)

This document is the single source of truth for the data interface between **Part A (Data Engineering & ERP Integration)** and **Part B (ML Engineering & Forecasting)**. Any change to column names, data types, validation rules, or semantics must be agreed upon via a GitHub Pull Request updating both this file and `src/forecasting/schemas.py`.

> [!IMPORTANT]
> **Supersede note (v0.3 replaces v0.2 static defaults).** v0.2 (and the original Stage 1 M5 adapter) filled unobserved signals with static defaults: `returned_qty = 0.0`, `net_sales_qty = gross_sales_qty`, `availability = 1.0`, `stockout_flag = False`. **These defaults are now rejected by `validate_sales_df`.** In v0.3, any signal a source does not observe is **NULL**, the per-row nullable-boolean flags `is_returns_observed` / `is_inventory_observed` (`boolean` dtype, never null on valid rows) say so explicitly, and `SchemaCapabilities` summarises them per source. `unit_price` and `category_id` remain in the 12-column core schema, and `is_returns_observed` / `is_inventory_observed` become mandatory core columns.

---

## 1. Ownership & Boundaries

| Track | Owner | Responsibilities | Primary Datasets |
| :--- | :--- | :--- | :--- |
| **Part A** | Mohamed Awad | Repo & environment setup, raw data ingestion, cleaning, schema enforcement, Parquet export, `dataset_builder`, and API/ERP integration layer | Primary: **M5 Walmart** (CA_1 + TX_1, last 730 days)<br>Next: **Online Retail II** (PR #3) |
| **Part B** | Mohamed Elashri | Feature engineering, baselines & backtesting, forecasting models (Ridge first, LightGBM only if it beats Ridge), decision engine & explainer | Consumes validated Parquet panels produced by Part A |

**Exchange Format:** Apache Parquet via `pyarrow` (`index=False`). Data and model files (`data/raw/*`, `data/processed/*`, `artifacts/*`, `*.parquet`, `*.csv`, model weights) are excluded from Git via `.gitignore`; only the `.gitkeep` placeholders are tracked. Sources are **never merged** into one training table (one panel per source).

---

## 2. Environment Baseline

Both tracks install the pinned dependencies from `requirements.txt` inside a local `.venv` (verified on **Python 3.11.9**, Windows PowerShell):

```text
numpy==2.4.6
pandas==3.1.2
pyarrow==27.0.0
pytest==9.2.0
python-dateutil==4.0.0
tzdata==2026.6
```

Setup and test commands (Windows PowerShell). Always use the venv interpreter — never the global `python`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\pytest.exe -q
.\.venv\Scripts\python.exe -m pytest -q
```

`pytest.ini` sets `pythonpath = . src` and `testpaths = tests`: `src` serves the canonical `from forecasting...` imports (Part A), `.` serves the `from src.forecasting...` imports used by Part B tests, so both commands collect the identical test set.

---

## 3. Input Contract: `DAILY_PANEL_COLUMNS` / `STANDARD_SALES_SCHEMA` (Part A -> Part B)

`STANDARD_SALES_SCHEMA` **is** `DAILY_PANEL_COLUMNS`: **12 mandatory columns**, one row per **(date, product_id, warehouse_id)**.

- **Primary Key (`PRIMARY_KEY_COLUMNS`):** `["date", "product_id", "warehouse_id"]` — unique per row (matches `FORECAST_PRIMARY_KEY_COLUMNS`).
- **Target (`TARGET_COLUMN`):** **`gross_sales_qty`** (always non-null). `net_sales_qty` is not a valid target across sources because it is NULL whenever returns are unobserved. Rows with `stockout_flag == True` are **censored** demand.
- **Extra Columns:** `validate_sales_df(strict_columns=False)` (library default) keeps extra columns after the 12 contract columns. The hand-off boundary (`dataset_builder.build_daily_panel`, `ingest_m5`) uses `strict_columns=True` and exports exactly the 12 columns.

| Column | Dtype | Nullable | Validation Rule | Semantics |
| :--- | :--- | :--- | :--- | :--- |
| `date` | `datetime64[us]` | Never | Parsed with `errors="raise"`, cast via `.astype("datetime64[us]")` | Closed business day |
| `product_id` | `string` | Never | Cast to pandas `string` | Product / SKU identifier |
| `warehouse_id` | `string` | Never | Cast to pandas `string` | Store / warehouse identifier (never fabricated) |
| `category_id` | `string` | Never | Cast to pandas `string` | Product category identifier (e.g. M5 `cat_id`) |
| `gross_sales_qty` | `float64` | Never | `>= 0` | **Target.** Units sold before returns; `0.0` = confirmed zero sales |
| `returned_qty` | `float64` | Iff `is_returns_observed == False` | Observed: non-null, `>= 0` | Units returned that day |
| `net_sales_qty` | `float64` | Iff `is_returns_observed == False` | Observed: non-null, `np.isclose(net, gross - returned, atol=1e-6)`; **negative allowed** (no clipping) | Net units sold |
| `unit_price` | `float64` | Never | `>= 0` | Unit selling price (rows without a known price are not emitted) |
| `stockout_flag` | `boolean` (nullable: `True` / `False` / `pd.NA`) | Iff `is_inventory_observed == False` | Observed: non-null, `stockout_flag == (availability == 0.0)` | Shelf empty (censored demand) |
| `availability` | `float64` | Iff `is_inventory_observed == False` | Observed: non-null, `0.0 <= availability <= 1.0` | Fraction of the day in stock |
| `is_returns_observed` | `boolean` (nullable dtype; never null on valid rows) | Never | Strict boolean values only (junk strings rejected), cast to `boolean` | Row-level: source observes returns |
| `is_inventory_observed` | `boolean` (nullable dtype; never null on valid rows) | Never | Strict boolean values only (junk strings rejected), cast to `boolean` | Row-level: source observes inventory |

### 3.1 Conditional Nullability Rules (enforced by `validate_sales_df`)

| Flag value | Columns | Rule |
| :--- | :--- | :--- |
| `is_inventory_observed == False` | `availability`, `stockout_flag` | **Both MUST be NULL.** Fake defaults (`availability = 1.0`, `stockout_flag = False`, or any value) are rejected. |
| `is_inventory_observed == True` | `availability`, `stockout_flag` | Both non-null; `0.0 <= availability <= 1.0`; `stockout_flag == (availability == 0.0)`. |
| `is_returns_observed == False` | `returned_qty`, `net_sales_qty` | **Both MUST be NULL.** Fake defaults (`returned_qty = 0.0`, `net = gross`, or any value) are rejected. |
| `is_returns_observed == True` | `returned_qty`, `net_sales_qty` | Both non-null; `returned_qty >= 0`; `np.isclose(net_sales_qty, gross_sales_qty - returned_qty, atol=1e-6)`; negative `net_sales_qty` allowed. |

Rules are evaluated **per row**, so mixed panels (observed and unobserved rows in one DataFrame) are valid.

### 3.2 Zero vs. NULL Semantics & Observed Closed Sales Rows

- **Confirmed operating zero = `0.0`** (store open, product launched, nothing sold).
- **Closed / missing / unlaunched = no row** (or NULL for conditional columns). Days before a product's launch (M5: no `sell_price` that week) are **dropped**, never zero-filled, and price is never imputed.
- **Stockout = flagged censored** (`stockout_flag == True`), only when inventory is observed. M5 zeros mean "no purchase", **not** "empty shelf", so M5 `stockout_flag` is `pd.NA`.
- **Observed closed sales row (definition for `origin`):** a panel row whose `date` is a fully closed business day (no partial / intraday data), whose product was launched at that warehouse (known `unit_price`), and whose `gross_sales_qty` is non-null. A forecast **origin** `t` for a (product_id, warehouse_id) series is the date of such a row; every lag / rolling / price / availability feature may only use rows with `date <= t`, and evaluation targets are the rows with `t < date <= t + h`.

### 3.3 Contract Symbols (`src/forecasting/schemas.py`)

- `DAILY_PANEL_COLUMNS: dict[str, str]` — the 12 columns and dtypes above; `STANDARD_SALES_SCHEMA = DAILY_PANEL_COLUMNS`.
- `PRIMARY_KEY_COLUMNS = ["date", "product_id", "warehouse_id"]`, `TARGET_COLUMN = "gross_sales_qty"`, `OBSERVATION_FLAG_COLUMNS = {"is_inventory_observed": ("availability", "stockout_flag"), "is_returns_observed": ("returned_qty", "net_sales_qty")}`, `ALWAYS_REQUIRED_SALES_COLUMNS` (aliased as `ALWAYS_NON_NULL_COLUMNS`), `INVENTORY_COLUMNS`, `RETURNS_COLUMNS`, `CONTRACT_VERSION = "0.3"`.
- `contract_columns(df) -> list[str]` — returns `list(REQUIRED_SALES_COLUMNS)` (the 12 canonical contract columns in order).
- `@dataclass(frozen=True) SchemaCapabilities(returns_observed: bool, inventory_observed: bool, source_name: str = "")`
  - `SchemaCapabilities.from_dataframe(df, source_name="")` derives capabilities from the row flags using `.any()` (uniform or mixed panels); raises `ValueError` if a flag column is missing or contains nulls.
  - Declared per source, e.g. `M5_CAPABILITIES = SchemaCapabilities(returns_observed=False, inventory_observed=False, source_name="m5")`.
- `@dataclass(frozen=True) ForecastOutputRow` — typed row of `FORECAST_OUTPUT_SCHEMA` (see Section 4).
- `missing_vs_zero_report(df) -> pd.DataFrame` — indexed by `column`, with `n_rows`, `n_missing`, `pct_missing`, `n_zero`, `pct_zero` (percentages in `[0, 100]`) for every numeric / boolean / flag column (contract columns first, extras after). For boolean flags `n_zero` counts `False`.

### 3.4 Validation & I/O Functions

- `validate_sales_df(df, strict_columns: bool = False) -> pd.DataFrame`, in order:
  1. Rejects empty DataFrames and missing contract columns; applies `strict_columns` filtering.
  2. Null check on `ALWAYS_REQUIRED_SALES_COLUMNS` **before** any type cast (nulls are never silently coerced).
  3. Exact dtype enforcement, including the **PyArrow all-null round-trip safeguard**: `date` -> `datetime64[us]`, IDs & `category_id` -> `string`, float columns -> `float64` (via `pd.to_numeric`, tolerating all-null `object` / `null` columns), `stockout_flag` -> `boolean`, `is_returns_observed` / `is_inventory_observed` -> `boolean` (non-boolean junk such as `"yes"` is rejected rather than truth-coerced).
  4. `gross_sales_qty >= 0`, `unit_price >= 0`.
  5. Inventory and returns conditional rules (Section 3.1): unobserved rows with non-null values raise `ValueError` with `"{col} must be null where {flag} == False: ..."`.
  6. Unique `(date, product_id, warehouse_id)`.
  7. Returns contract columns first (`contract_columns(validated)`), extras after.
- `save_sales_parquet(df, output_path, strict_columns: bool = False) -> Path` — validates, creates parent directories, writes Parquet (`pyarrow`, `index=False`); writes nothing if validation fails.
- `load_sales_parquet(input_path, strict_columns: bool = False) -> pd.DataFrame` — reads Parquet, re-casts all nullable boolean columns (`stockout_flag`, `is_returns_observed`, `is_inventory_observed`) to `boolean` and float columns to `float64` (all-null columns can come back as `object` / `null`), then re-runs `validate_sales_df`. Round-trips preserve the exact v0.3 dtypes (`stockout_flag` comes back as `boolean` with `pd.NA`, not `object`).

---

## 4. Output Contract: `FORECAST_OUTPUT_SCHEMA` (Part B -> API / ERP)

Unchanged from v0.2. Every forecast artifact must contain these **8 required columns** with **no nulls**.

- **Primary Key (`FORECAST_PRIMARY_KEY_COLUMNS`):** `["date", "product_id", "warehouse_id"]`.
- **Extra Columns:** Allowed when `strict_columns=False` (default), e.g. `model_version`, `generated_at`.

| Column | Dtype | Validation Rule | Semantics |
| :--- | :--- | :--- | :--- |
| `date` | `datetime64[us]` | Parsed with `errors="raise"`, cast to `datetime64[us]` | Forecast target date |
| `product_id` | `string` | Cast to pandas `string` | Product / SKU identifier |
| `warehouse_id` | `string` | Cast to pandas `string` | Store / warehouse identifier |
| `predicted_demand` | `float64` | `lower_bound <= predicted_demand <= upper_bound` | Point demand forecast (of `gross_sales_qty`) |
| `lower_bound` | `float64` | `0 <= lower_bound` | Lower prediction interval bound |
| `upper_bound` | `float64` | `upper_bound >= predicted_demand` | Upper prediction interval bound |
| `reorder_point` | `float64` | `>= 0` | Recommended reorder threshold |
| `is_anomaly` | `bool` | Cast to `bool` | Anomaly flag |

- `validate_forecast_df(df, strict_columns: bool = False)` — non-empty, required columns, non-null **before** casts, dtype enforcement, `0 <= lower_bound <= predicted_demand <= upper_bound`, `reorder_point >= 0`, unique primary key.
- `save_forecast_parquet(df, output_path)` / `load_forecast_parquet(input_path)` — validate on write and on read.
- `ForecastOutputRow(date, product_id, warehouse_id, predicted_demand, lower_bound, upper_bound, reorder_point, is_anomaly=False, model_version=None, generated_at=None)` — frozen dataclass; coerces `date` / `generated_at` to `pd.Timestamp`, rejects non-finite values, enforces the bound and `reorder_point` rules on construction; `to_dict()` rows build a DataFrame that passes `validate_forecast_df` (`model_version` / `generated_at` become extra columns). `is_anomaly` is included so the dataclass covers every schema column.

---

## 5. Ingestion & Dataset Builder

### 5.1 M5 adapter — `src/forecasting/ingestion/m5.py`

- Defaults: `DEFAULT_STORES = ("CA_1", "TX_1")`, `DEFAULT_CATEGORIES = ("FOODS",)`, `lookback_days = 730`, output `data/processed/m5_sample_panel.parquet`.
- **Pre-melt slicing (memory rule):** reads only the sales header first, maps the `d_*` columns present in the sales file to `calendar.csv` dates, keeps the last `lookback_days` inclusive days (`cutoff = max_date - pd.Timedelta(days=lookback_days - 1)`), then reads only those columns (`usecols`) in chunks filtered by `store_id` / `cat_id` — all **before** `pd.melt()`. `lookback_days=None` keeps full history.
- Calendar and price merges use `validate="m:1"` plus row-count guards; duplicate calendar `d` keys raise `MergeError`. `sell_prices.csv` is pre-filtered by store, item, and week.
- Pre-launch rows (`sell_price` is NaN) are dropped.
- Output: the 12 contract columns with `category_id = cat_id`, `unit_price = sell_price`, `returned_qty = net_sales_qty = availability = NaN`, `stockout_flag = pd.NA` (`boolean`), `is_returns_observed = is_inventory_observed = False` (`boolean`); capabilities `M5_CAPABILITIES`.
- CLI: `python -m forecasting.ingestion.m5 --raw-dir data/raw/m5 [--output|--output-path PATH] [--stores ...] [--categories ...] [--lookback-days N|none]`.

### 5.2 Dataset builder — `src/forecasting/dataset_builder.py`

- `build_daily_panel(source, raw_dir, *, stores=None, categories=None, lookback_days=730, output_path=None, strict_columns=True) -> tuple[pd.DataFrame, SchemaCapabilities]`
  - `source="m5"`: delegates to `build_m5_sales`, validates with `validate_sales_df`, checks `(date, product_id, warehouse_id)` uniqueness, verifies the row flags agree with `M5_CAPABILITIES`, computes `missing_vs_zero_report`, and optionally saves via `save_sales_parquet`.
  - `source="online_retail"`: raises `NotImplementedError` (upcoming in PR #3). Unknown sources raise `ValueError`.
- CLI (prints shape, date range, `SchemaCapabilities`, and `missing_vs_zero_report`):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m forecasting.dataset_builder --source m5 --raw-dir data/raw/m5 --output data/processed/m5_sample_panel.parquet
```

Reference run on the full local M5 files (CA_1 + TX_1, FOODS, 730 days): **2,065,736 rows × 12 columns**, `2014-05-24 -> 2016-05-22`, 1.67 MB Parquet, ~13 s.

---

## 6. Implementation & Test Status

| Item | Status | Notes |
| :--- | :--- | :--- |
| `DAILY_PANEL_COLUMNS` / `STANDARD_SALES_SCHEMA` + `validate_sales_df` (v0.3) | Implemented & Tested | Conditional nullability, mixed panels, negative net, fake-default rejection |
| `SchemaCapabilities`, `ForecastOutputRow`, `missing_vs_zero_report` | Implemented & Tested | `tests/test_schemas.py` |
| `save_sales_parquet` / `load_sales_parquet` | Implemented & Tested | Round-trips incl. all-null M5-style panel and pyarrow `null`-typed columns |
| `FORECAST_OUTPUT_SCHEMA` + forecast validation / Parquet I/O | Implemented & Tested | Unchanged rules from v0.2 |
| M5 adapter (`ingestion/m5.py`) | Implemented & Tested | 730-day pre-melt slicing, CA_1 + TX_1 defaults, `lookback_days=None`, merge safety (`tests/test_m5_ingestion.py`) |
| `dataset_builder.py` | Implemented & Tested | End-to-end on synthetic M5 fixtures (`tests/test_dataset_builder.py`, fixtures in `tests/conftest.py`) |
| Online Retail II adapter (`ingestion/online_retail.py`) | Upcoming (PR #3) | First source with `is_returns_observed = True` |
| Calendar features (`calendar_features.py`) | Upcoming PR | Calendar / event / SNAP features kept out of the 12-column hand-off |
| Test suite | Green | `pytest.ini`: `pythonpath = . src`, `testpaths = tests`; `pytest==9.2.0`; identical results with `.\.venv\Scripts\pytest.exe -q` and `.\.venv\Scripts\python.exe -m pytest -q` |

---

## 7. Decisions (all 7 resolved in v0.3)

1. **`availability` definition — Resolved:** normalized in-stock fraction `0.0 <= availability <= 1.0`, only when `is_inventory_observed == True` (with `stockout_flag == (availability == 0.0)`); NULL otherwise.
2. **`date` dtype — Resolved:** `datetime64[us]` in both schemas, enforced with `.astype("datetime64[us]")` in validators and preserved through Parquet round-trips.
3. **Negative `net_sales_qty` — Resolved:** allowed (no clipping) when `is_returns_observed == True` and `net == gross - returned`; NULL when returns are unobserved. Forecast target is `gross_sales_qty`.
4. **Proxy rules for datasets without inventory / returns — Resolved:** **no proxies.** Unobserved fields are NULL, flagged per row, and declared via `SchemaCapabilities`; fabricated defaults are rejected (supersedes v0.2 / Stage 1 constants). No separate `is_imputed` flag is needed because nothing is imputed.
5. **Output validation rules — Resolved:** `validate_forecast_df` rules as in Section 4; `ForecastOutputRow` adds optional `model_version` / `generated_at` metadata (extra columns, not mandatory).
6. **File naming & artifact sharing — Resolved:** one panel per source at `data/processed/<source>_sample_panel.parquet` (M5: `data/processed/m5_sample_panel.parquet`). Data, panels, and model artifacts are never committed; panels are regenerated deterministically with the CLI from local raw files (or shared out-of-band).
7. **Extra columns & feature ownership — Resolved:** the hand-off is exactly the 12 mandatory columns (`strict_columns=True` in `dataset_builder` / `ingest_m5`; `validate_sales_df` keeps `strict_columns=False` as its library default). Calendar / event / SNAP features will come from the upcoming `calendar_features.py` and are joined on `date`, never baked into the panel. `category_id` and `unit_price` remain in the 12-column core schema.

---

## 8. Change Control & Git Workflow

- **No direct pushes to `main`.** `main` only takes green code (`pytest -q`).
- **Branch naming:** Part A: `feat/part-a-<topic>` / `feat/data-*`; Part B: `feat/part-b-<topic>`, `feat/ml-*`, `feat/decision-*`.
- **Breaking schema changes** (renaming/removing columns, changing types or semantics, tightening validation) require:
  1. Updating `src/forecasting/schemas.py` and this `docs/DATA_CONTRACT.md` in the **same PR**.
  2. Documenting the change in the Changelog below and bumping the contract version.
  3. Review/approval from the other track owner before merging to `main`.

---

## 9. Changelog

| Version | Date | Commit / PR | Summary |
| :--- | :--- | :--- | :--- |
| `v0.1` (Draft) | 2026-12-21 | `cb4e1f0` | Initial `STANDARD_SALES_SCHEMA`, `FORECAST_OUTPUT_SCHEMA`, `validate_sales_df`, Parquet I/O helpers, and `requirements.txt` baseline. |
| `v0.2` (Draft) | 2026-12-21 | `027bee6` | Standardized `date` to `datetime64[us]`, null checks before type casts, `0.0 <= availability <= 1.0` and `stockout_flag == (availability == 0.0)`, forecast validation / Parquet I/O, `pytest==9.2.0`, `pytest.ini`. |
| `v0.3` (Draft) | 2026-12-23 | PR #1 (`feat/part-a-contract-v0.3-m5`) | Unified 12-column `DAILY_PANEL_COLUMNS` (`category_id`, `unit_price`, nullable `boolean` `stockout_flag` / `is_returns_observed` / `is_inventory_observed`); conditional nullability superseding v0.2 static defaults; `OBSERVATION_FLAG_COLUMNS`, `ALWAYS_REQUIRED_SALES_COLUMNS`, `contract_columns`, `SchemaCapabilities`, `ForecastOutputRow`, `missing_vs_zero_report`; PyArrow all-null round-trip safeguard; PK `(date, product_id, warehouse_id)`; target `gross_sales_qty`; M5 CA_1 + TX_1 730-day pre-melt slice with `M5_CAPABILITIES`; `dataset_builder.py`; `pytest.ini` `pythonpath = . src`; `.gitkeep` data/artifact folders; all 7 open decisions resolved. |
