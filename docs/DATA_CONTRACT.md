# SYNCORE Data Contract (`syncore-forecasting`)

> **Status:** Active v0.3 — Merged on `main` (PR #8, PR #9, PR #11)  
> **Repository:** `mohmamed-elashri/syncore-forecasting`  
> **Reference Implementation:** `src/forecasting/schemas.py` (`CONTRACT_VERSION = "0.3"`)  
> **Synced With:** `78ba230` (`main`, 2026-12-24, PR #24) + `feat/part-a-final-hardening`

This document is the single source of truth for the data interface between **Part A (Data Engineering & ERP Integration)** and **Part B (ML Engineering & Forecasting)**. Any change to column names, data types, validation rules, or semantics must be agreed upon via a GitHub Pull Request updating both this file and `src/forecasting/schemas.py`.

> [!IMPORTANT]
> **Supersede note (v0.3 replaces v0.2 static defaults).** v0.2 (and the original Stage 1 M5 adapter) filled unobserved signals with static defaults: `returned_qty = 0.0`, `net_sales_qty = gross_sales_qty`, `availability = 1.0`, `stockout_flag = False`. **These defaults are now rejected by `validate_sales_df`.** In v0.3, any signal a source does not observe is **NULL**, the per-row nullable-boolean flags `is_returns_observed` / `is_inventory_observed` (`boolean` dtype, never null on valid rows) say so explicitly, and `SchemaCapabilities` summarises them per source. `unit_price` and `category_id` remain in the 12-column core schema, and `is_returns_observed` / `is_inventory_observed` become mandatory core columns.

---

## 1. Ownership & Boundaries

| Track | Owner | Responsibilities | Primary Datasets |
| :--- | :--- | :--- | :--- |
| **Part A** | Mohamed Awad | Repo & environment setup, raw data ingestion, cleaning, schema enforcement, Parquet export, `dataset_builder`, standalone `calendar_features`, and API/ERP integration layer | Primary: **M5 Walmart** (CA_1 + TX_1, last 730 days)<br>Secondary: **Online Retail II** (UK_MAIN, returns observed, last 730 days) |
| **Part B** | Mohamed Elashri | Feature engineering, baselines & backtesting, forecasting models (Ridge first, LightGBM only if it beats Ridge), decision engine & explainer | Consumes validated Parquet panels produced by Part A |

**Exchange Format:** Apache Parquet via `pyarrow` (`index=False`). Full raw data, derived `.parquet` panels, and model artifacts (`data/raw/*`, `data/processed/*`, `artifacts/*`, `*.parquet`, `*.csv`, model weights) are gitignored and delivered out-of-band (e.g., GitHub Release / shared artifacts or regenerated locally from raw sources); only `.gitkeep` placeholders, `data/reference/egypt_holidays.csv`, and the 497-row CI slice `tests/fixtures/online_retail_real_sample.csv` are tracked in Git. Sources are **never merged** into one training table (one panel per source).

---

## 2. Environment Baseline

Both tracks install the pinned dependencies from `requirements.txt` inside a local `.venv` (verified on **Python 3.11.9**, Windows PowerShell):

```text
numpy==2.4.6
openpyxl==3.1.5
pandas==3.1.2
pyarrow==27.0.0
pytest==9.2.0
python-dateutil==4.0.0
tzdata==2026.6
```

> [!NOTE]
> `openpyxl==3.1.5` is pinned in `requirements.txt` for reading multi-sheet Online Retail II `.xlsx` workbooks. Collaborators should run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` after pulling from `main`.

Setup and test commands (Windows PowerShell). Always use the venv interpreter — never the global `python`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\pytest.exe -q
.\.venv\Scripts\python.exe -m pytest -q
```

`pytest.ini` sets `pythonpath = . src` and `testpaths = tests`: `src` serves the canonical `from forecasting...` imports across Part A and Part B, and `.` exposes repo-root helpers such as `scripts.check_private_imports` identically under `pytest` and `python -m pytest`.

---

## 3. Input Contract: `DAILY_PANEL_COLUMNS` / `STANDARD_SALES_SCHEMA` (Part A -> Part B)

`STANDARD_SALES_SCHEMA` **is** `DAILY_PANEL_COLUMNS`: **12 mandatory columns**, one row per **(date, product_id, warehouse_id)**.

- **Primary Key (`PRIMARY_KEY_COLUMNS`):** `["date", "product_id", "warehouse_id"]` — unique per row (matches `FORECAST_PRIMARY_KEY_COLUMNS`).
- **Target (`TARGET_COLUMN`):** **`gross_sales_qty`** (always non-null). `net_sales_qty` is not a valid target across sources because it is NULL whenever returns are unobserved. Rows with `stockout_flag == True` are **censored** demand.
- **Extra Columns:** `validate_sales_df(strict_columns=False)` (library default) keeps extra columns after the 12 contract columns. The hand-off boundary (`dataset_builder.build_daily_panel`, `ingest_m5`, `ingest_online_retail`) uses `strict_columns=True` and exports exactly the 12 columns.

| Column | Dtype | Nullable | Validation Rule | Semantics |
| :--- | :--- | :--- | :--- | :--- |
| `date` | `datetime64[us]` | Never | Parsed with `errors="raise"`, cast via `.astype("datetime64[us]")`; whole-day midnight (`00:00:00`) only (non-zero time components rejected) | Closed business day |
| `product_id` | `string` | Never | Cast to pandas `string` | Product / SKU identifier |
| `warehouse_id` | `string` | Never | Cast to pandas `string` | Store / warehouse identifier (never fabricated) |
| `category_id` | `string` | Never | Cast to pandas `string` | Product category identifier (e.g. M5 `cat_id`) |
| `gross_sales_qty` | `float64` | Never | Finite (`np.isfinite`), `>= 0` | **Target.** Units sold before returns; `0.0` = confirmed zero sales |
| `returned_qty` | `float64` | Iff `is_returns_observed == False` | Observed: non-null, finite, `>= 0` | Units returned that day |
| `net_sales_qty` | `float64` | Iff `is_returns_observed == False` | Observed: non-null, finite, `np.isclose(net, gross - returned, atol=1e-6)`; **negative allowed** (no clipping) | Net units sold |
| `unit_price` | `float64` | Never | Finite (`np.isfinite`), `>= 0` | Unit selling price (rows without a known price are not emitted) |
| `stockout_flag` | `boolean` (nullable: `True` / `False` / `pd.NA`) | Iff `is_inventory_observed == False` | Observed: non-null, `stockout_flag == (availability == 0.0)` | Shelf empty (censored demand) |
| `availability` | `float64` | Iff `is_inventory_observed == False` | Observed: non-null, finite, `0.0 <= availability <= 1.0` | Fraction of the day in stock (explicitly observed; never fabricated from point-in-time stock counts) |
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
  - Declared per source:
    - `M5_CAPABILITIES = SchemaCapabilities(returns_observed=False, inventory_observed=False, source_name="m5")`
    - `ONLINE_RETAIL_CAPABILITIES = SchemaCapabilities(returns_observed=True, inventory_observed=False, source_name="online_retail")`
- `@dataclass(frozen=True) ForecastOutputRow` — typed row of `FORECAST_OUTPUT_SCHEMA` (see Section 4).
- `missing_vs_zero_report(df) -> pd.DataFrame` — indexed by `column`, with `n_rows`, `n_missing`, `pct_missing`, `n_zero`, `pct_zero` (percentages in `[0, 100]`) for every numeric / boolean / flag column (contract columns first, extras after). For boolean flags `n_zero` counts `False`.

### 3.4 Validation & I/O Functions

- `validate_sales_df(df, strict_columns: bool = False) -> pd.DataFrame`, in order:
  1. Rejects empty DataFrames and missing contract columns; applies `strict_columns` filtering.
  2. Null check on `ALWAYS_REQUIRED_SALES_COLUMNS` **before** any type cast (nulls are never silently coerced).
  3. Exact dtype enforcement, including the **PyArrow all-null round-trip safeguard**: `date` -> `datetime64[us]` (rejecting non-midnight timestamps with non-zero time components), IDs & `category_id` -> `string`, float columns -> `float64` (via `pd.to_numeric`, tolerating all-null `object` / `null` columns, and rejecting `+inf` / `-inf` on all non-null values), `stockout_flag` -> `boolean`, `is_returns_observed` / `is_inventory_observed` -> `boolean` (non-boolean junk such as `"yes"` is rejected rather than truth-coerced).
  4. `gross_sales_qty >= 0`, `unit_price >= 0`.
  5. Inventory and returns conditional rules (Section 3.1): unobserved rows with non-null values raise `ValueError` with `"{col} must be null where {flag} == False: ..."`.
  6. Unique `(date, product_id, warehouse_id)`.
  7. Returns contract columns first (`contract_columns(validated)`), extras after.
- `save_sales_parquet(df, output_path, strict_columns: bool = False, metadata=None) -> Path` — validates DataFrame (and optional `metadata["currency"]` as a 3-letter uppercase ASCII ISO-4217 code `^[A-Z]{3}$` when present), creates parent directories, and writes Parquet **atomically** via a same-directory temp file + `os.replace` (`pyarrow`, `index=False`); leaves existing target files intact and removes temp files on any failure.

#### Per-Dataset ISO-4217 `currency` Provenance Metadata

Parquet provenance metadata (`b"syncore_metadata"`, read via `read_sales_parquet_metadata`) and ERP policy defaults use explicit 3-letter uppercase ISO-4217 currency codes:

| Dataset / Layer | Currency Code | Where Set |
| :--- | :--- | :--- |
| **M5 Walmart** | `USD` | Automatically stamped as `metadata["currency"] = "USD"` by `dataset_builder.py` |
| **Online Retail II** | `GBP` | Automatically stamped as `metadata["currency"] = "GBP"` by `dataset_builder.py` |
| **Egypt ERP (`erp/` & `db/`)** | `EGP` (default) | Default `currency` in `item_policies` / `ItemReplenishmentParams` (overridable per SKU/warehouse) |
- `load_sales_parquet(input_path, strict_columns: bool = False) -> pd.DataFrame` — reads Parquet, re-casts all nullable boolean columns (`stockout_flag`, `is_returns_observed`, `is_inventory_observed`) to `boolean` and float columns to `float64` (all-null columns can come back as `object` / `null`), then re-runs `validate_sales_df`. Round-trips preserve the exact v0.3 dtypes (`stockout_flag` comes back as `boolean` with `pd.NA`, not `object`).

### 3.5 Dataset Capability Matrix (All 12 Contract v0.3 Columns)

The table below declares explicitly which Contract v0.3 columns are populated vs. structurally unavailable (`NULL` / `False`) for each supported dataset class.

| Column | M5 Walmart (`M5_CAPABILITIES`) | Online Retail II (`ONLINE_RETAIL_CAPABILITIES`) | ERP-Enriched Panels (`attach_inventory_snapshots` / Native ERP) |
| :--- | :--- | :--- | :--- |
| `date` | Observed (`datetime64[us]`) | Observed (`datetime64[us]`) | Observed (`datetime64[us]`) |
| `product_id` | Observed (`item_id`) | Observed (`StockCode`, upper/trimmed) | Observed |
| `warehouse_id` | Observed (`store_id`, e.g. `CA_1`, `TX_1`) | Observed (`UK_MAIN`, single warehouse) | Observed |
| `category_id` | Observed (`cat_id`)* | Observed (`GENERAL`, single category) | Observed |
| `gross_sales_qty` | Observed (`>= 0`, **target**) | Observed (`>= 0`, **target**) | Observed (`>= 0`, **target**) |
| `returned_qty` | **Unavailable (`NaN`)** | Observed (`>= 0`, from `C*` / `< 0` rows) | Observed (`>= 0`, when returns source observed) |
| `net_sales_qty` | **Unavailable (`NaN`)** | Observed (`gross - returned`, negative allowed) | Observed (`gross - returned`, when returns source observed) |
| `unit_price` | Observed (`sell_price`, `>= 0`) | Observed (daily median `Price`, `> 0`) | Observed (`>= 0`) |
| `stockout_flag` | **Unavailable (`pd.NA`)** | **Unavailable (`pd.NA`)** | Observed (`availability == 0.0` on rows with explicit daily `availability`) |
| `availability` | **Unavailable (`NaN`)** | **Unavailable (`NaN`)** | Observed (`0.0 <= availability <= 1.0` when explicit daily `availability` is provided; `NaN` for point-in-time stock counts without explicit `availability`) |
| `is_returns_observed` | **`False`** (structurally unobserved) | **`True`** | **`True`** (when source observes returns; `False` if M5-backed) |
| `is_inventory_observed` | **`False`** (structurally unobserved) | **`False`** (structurally unobserved) | **`True`** ONLY on matched rows with explicit daily `availability` (`False` / `NULL` on unmatched rows or point-in-time snapshots without explicit `availability`) |

> [!NOTE]
> **M5 `category_id` sample-subset note (*):** `category_id == "FOODS"` on `data/processed/m5_sample_panel.parquet` is a **deliberate sample-subset filter** (`DEFAULT_CATEGORIES = ("FOODS",)` in `src/forecasting/ingestion/m5.py` to keep the V1 sample compact), **not** a structural limitation of M5 itself. Raw M5 also includes `HOBBIES` and `HOUSEHOLD`, which can be included via `--categories`. By contrast, `returned_qty`, `net_sales_qty`, `availability`, and `stockout_flag` are genuinely absent from the M5 Walmart dataset and therefore remain `NULL` with `is_returns_observed = False` and `is_inventory_observed = False`.

---

## 4. Output Contract: `FORECAST_OUTPUT_SCHEMA` (Part B -> API / ERP)

Unchanged from v0.2. Every forecast artifact must contain these **8 required columns** with **no nulls**.

- **Primary Key (`FORECAST_PRIMARY_KEY_COLUMNS`):** `["date", "product_id", "warehouse_id"]`.
- **Extra Columns:** Allowed when `strict_columns=False` (default), e.g. `model_version`, `generated_at`.

| Column | Dtype | Validation Rule | Semantics |
| :--- | :--- | :--- | :--- |
| `date` | `datetime64[us]` | Parsed with `errors="raise"`, cast to `datetime64[us]`; whole-day midnight (`00:00:00`) only | Forecast target date |
| `product_id` | `string` | Cast to pandas `string` | Product / SKU identifier |
| `warehouse_id` | `string` | Cast to pandas `string` | Store / warehouse identifier |
| `predicted_demand` | `float64` | Finite (`np.isfinite`), `lower_bound <= predicted_demand <= upper_bound` | Point demand forecast (of `gross_sales_qty`) |
| `lower_bound` | `float64` | Finite (`np.isfinite`), `0 <= lower_bound` | Lower prediction interval bound |
| `upper_bound` | `float64` | Finite (`np.isfinite`), `upper_bound >= predicted_demand` | Upper prediction interval bound |
| `reorder_point` | `float64` | Finite (`np.isfinite`), `>= 0` | Recommended reorder threshold |
| `is_anomaly` | `bool` | Strict boolean values only (`bool` / `np.bool_` / non-null pandas `boolean`; strings such as `"False"`/`"True"`, floats, and arbitrary objects rejected) | Anomaly flag |

- `validate_forecast_df(df, strict_columns: bool = False)` — non-empty, required columns, non-null **before** casts, whole-day midnight `date` check, finite numeric values (`np.isfinite`), strict boolean validation on `is_anomaly`, dtype enforcement, `0 <= lower_bound <= predicted_demand <= upper_bound`, `reorder_point >= 0`, unique primary key.
- `save_forecast_parquet(df, output_path)` / `load_forecast_parquet(input_path)` — validate on write and on read; `save_forecast_parquet` writes **atomically** via a same-directory temp file + `os.replace`.
- `ForecastOutputRow(date, product_id, warehouse_id, predicted_demand, lower_bound, upper_bound, reorder_point, is_anomaly=False, model_version=None, generated_at=None)` — frozen dataclass; coerces `date` / `generated_at` to `pd.Timestamp`, rejects non-finite values, enforces the bound and `reorder_point` rules on construction; `to_dict()` rows build a DataFrame that passes `validate_forecast_df` (`model_version` / `generated_at` become extra columns). `is_anomaly` is included so the dataclass covers every schema column.

---

## 5. Ingestion & Dataset Builder

### 5.1 M5 adapter — `src/forecasting/ingestion/m5.py`

- Defaults: `DEFAULT_STORES = ("CA_1", "TX_1")`, `DEFAULT_CATEGORIES = ("FOODS",)`, `lookback_days = 730`, output `data/processed/m5_sample_panel.parquet`.
- **Pre-melt slicing (memory rule):** reads only the sales header first, maps the `d_*` columns present in the sales file to `calendar.csv` dates, keeps the last `lookback_days` inclusive days (`cutoff = max_date - pd.Timedelta(days=lookback_days - 1)`), then reads only those columns (`usecols`) in chunks filtered by `store_id` / `cat_id` — all **before** `pd.melt()`. `lookback_days=None` keeps full history.
- Calendar and price merges use `validate="m:1"` plus row-count guards; duplicate calendar `d` keys raise `MergeError`. `sell_prices.csv` is pre-filtered by store, item, and week.
- Rows without a `sell_price` are dropped and audited via `M5CleaningReport` (`build_m5_sales(..., return_report=True)`), which classifies drops into `rows_dropped_missing_price_pre_launch` (before the item's first observed price week or never priced) vs. `rows_dropped_missing_price_mid_life` (missing price after first launch), stamped under `"cleaning_report"` in Parquet metadata by `dataset_builder.py`.
- Output: the 12 contract columns with `category_id = cat_id`, `unit_price = sell_price`, `returned_qty = net_sales_qty = availability = NaN`, `stockout_flag = pd.NA` (`boolean`), `is_returns_observed = is_inventory_observed = False` (`boolean`); capabilities `M5_CAPABILITIES`.
- CLI: `python -m forecasting.ingestion.m5 --raw-dir data/raw/m5 [--output|--output-path PATH] [--stores ...] [--categories ...] [--lookback-days N|none]`.

### 5.2 Online Retail II adapter — `src/forecasting/ingestion/online_retail.py`

- Defaults: `DEFAULT_WAREHOUSE_ID = "UK_MAIN"`, `DEFAULT_CATEGORY_ID = "GENERAL"`, `DEFAULT_COUNTRIES = ("United Kingdom",)` (default UK-only filter matching `UK_MAIN`; pass `countries=None` or `countries="all"` to disable filtering), `DEFAULT_LOOKBACK_DAYS = 730`, output `data/processed/online_retail_sample_panel.parquet`.
- **Input discovery & multi-sheet `.xlsx` overlap handling (`load_online_retail_raw`):** auto-discovers `.xlsx` (read via `openpyxl==3.1.5`) or `.csv` in `--raw-dir` (or accepts a direct file path) and normalizes column aliases (`InvoiceNo -> Invoice`, `UnitPrice -> Price`, `CustomerID -> Customer ID`). For multi-sheet `.xlsx` workbooks, non-empty sheets are sorted chronologically by minimum parsed `InvoiceDate`, and each earlier sheet keeps only rows with `InvoiceDate.dt.floor("D") < next_sheet_min_date` so overlapping dates (e.g. `2010-12-01` through `2010-12-09`) are never double-counted and the later sheet is authoritative.
- **Cleaning, cleaning audit report, & returns separation (`build_online_retail_sales`, `OnlineRetailCleaningReport`):** drops missing/blank keys or unparseable dates, applies the country filter (default `DEFAULT_COUNTRIES = ("United Kingdom",)`; pass `countries=None` or `countries="all"` to disable filtering, recorded under `"countries"` in Parquet metadata by `dataset_builder.py`), drops adjustment invoices (`A*`), non-product stock codes/prefixes (`NON_PRODUCT_STOCK_CODES`, `NON_PRODUCT_STOCK_PREFIXES`), invalid/non-finite quantities, zero-quantity rows, invalid/non-positive prices (`Price <= 0`), anomalous positive-quantity cancellations (`C*` with `Quantity > 0`), and rows outside the inclusive `lookback_days` window anchored on `max(date)`. Separates sales vs returns (`Invoice` starting with `"C"` or `Quantity < 0`) **before** daily aggregation. Passing `return_report=True` returns `(panel, OnlineRetailCleaningReport)` with exact per-rule drop counts, `rows_input`, `rows_after_cleaning`, `rows_output_panel`, and `.as_dict()` (default `return_report=False` returns `DataFrame` only for backward compatibility). Public file discovery helper `discover_raw_file(raw_path)` resolves direct `.xlsx`/`.csv` paths or directories.
- **Daily aggregation, Active-Span Open-Days Densification, & Contract v0.3 output:** aggregates by `["date", "product_id"]` with `gross_sales_qty` (`sum`), `returned_qty` (`sum`), and daily `median` `unit_price` (never `sum`). By default (`densify=True`; opt out via `--no-densify`), applies vectorized **Active-Span Open-Days Densification** to eliminate sparse-row gap bias:
  - `store_open_dates` is defined as the sorted unique dates with at least one storewide transaction (after cleaning, filtering, and lookback slicing) — closed store days (e.g., Saturdays and UK holidays with zero storewide transactions) are never fabricated.
  - Each `product_id` is expanded strictly across `store_open_dates` within its own active span `[min_date, max_date]` (never before first appearance or after last appearance).
  - Inserted zero-activity rows receive `gross_sales_qty = 0.0`, `returned_qty = 0.0`, `net_sales_qty = 0.0`, and per-product forward-filled `unit_price` (`groupby("product_id")["unit_price"].ffill()` only — never `bfill`, preventing future price leakage).
  - Computes `net_sales_qty = gross_sales_qty - returned_qty` with **unclipped negative values preserved**. Sets `is_returns_observed = True`, `is_inventory_observed = False` (`boolean`), `availability = NaN`, and `stockout_flag = pd.NA` (`boolean`); declares `ONLINE_RETAIL_CAPABILITIES`.
- CLI: `python -m forecasting.ingestion.online_retail --raw-dir data/raw/online_retail [--output|--output-path PATH] [--warehouse-id UK_MAIN] [--category-id GENERAL] [--countries "United Kingdom" | all | ...] [--lookback-days N|none] [--no-densify]`.

### 5.3 Dataset builder — `src/forecasting/dataset_builder.py`

- `SUPPORTED_SOURCES = ("m5", "online_retail")`, `UPCOMING_SOURCES = {}`, `SOURCE_CURRENCIES = {"m5": "USD", "online_retail": "GBP"}`. Unknown sources raise `ValueError`.
- `build_daily_panel(source, raw_dir, *, stores=None, categories=None, countries=<unset>, lookback_days=730, output_path=None, strict_columns=True, densify=True) -> tuple[pd.DataFrame, SchemaCapabilities]`
  - `countries` is a keyword-only sentinel: when omitted it resolves to `("United Kingdom",)` for `source="online_retail"` (pass `None` or `"all"` to disable country filtering); for `source="m5"` **any** explicit `countries` argument (including `None`) raises `ValueError`.
  - `source="m5"`: delegates to `build_m5_sales(..., return_report=True)`, validates with `validate_sales_df`, checks `(date, product_id, warehouse_id)` uniqueness, verifies the row flags agree with `M5_CAPABILITIES`, computes `missing_vs_zero_report`, and optionally saves via `save_sales_parquet` with `"currency": "USD"` and `"cleaning_report": m5_cleaning_report.as_dict()` embedded in Parquet provenance metadata (rejects `densify=False` and any explicit `countries` argument).
  - `source="online_retail"`: enforces single-warehouse / single-category inputs when `stores` / `categories` are provided (never fabricating multiple warehouses), delegates to `build_online_retail_sales(..., countries=resolved_countries, densify=densify, return_report=True)` (default `countries=("United Kingdom",)`; pass `countries=None` or `"all"` / `--countries all` to disable country filtering), validates with `validate_sales_df`, verifies the row flags agree with `ONLINE_RETAIL_CAPABILITIES`, computes `missing_vs_zero_report`, and optionally saves via `save_sales_parquet` with `"currency": "GBP"`, `"countries"` (`list[str] | None`), `"densified": bool(densify)`, and `"cleaning_report": report.as_dict()` embedded in the Parquet provenance metadata (`--countries` and `--no-densify` options in CLI).
- CLI (`[--countries "United Kingdom" | all | ...]` for `online_retail`; prints shape, date range, `SchemaCapabilities`, and `missing_vs_zero_report`):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m forecasting.dataset_builder --source m5 --raw-dir data/raw/m5 --output data/processed/m5_sample_panel.parquet
.\.venv\Scripts\python.exe -m forecasting.dataset_builder --source online_retail --raw-dir data/raw/online_retail --output data/processed/online_retail_sample_panel.parquet
```

Reference run on the full local M5 files (CA_1 + TX_1, FOODS, 730 days): **2,065,736 rows × 12 columns**, `2014-05-24 -> 2016-05-22`, 1.67 MB Parquet, ~13 s.

### 5.4 Standalone calendar features — `src/forecasting/calendar_features.py`

- Standalone exogenous feature module (`load_m5_calendar`, `build_calendar_features`, `attach_calendar_features`) kept strictly **outside** the 12-column `DAILY_PANEL_COLUMNS` hand-off.
- Produces one row per unique `date` (`datetime64[us]`, ascending) with calendar cyclical encodings (`day_of_week`, `is_weekend`, `day_of_month`, `month`, `is_month_start`, `is_month_end`, `dow_sin`/`cos`, `month_sin`/`cos`), M5 event flags/names (`has_event`, `event_name_1/2`, `event_type_1/2` with missing values kept as `pd.NA`), validated `snap_*` booleans, and optional external Egypt holidays (`holidays_path` -> `is_egypt_holiday`, `egypt_holiday_name`). Future calendar rows are preserved.
- **Explicit regional weekend requirement (no silent Egyptian default):** `COUNTRY_WEEKEND_DAYS = {"EG": (4, 5), "US": (5, 6), "UK": (5, 6), "GB": (5, 6)}`. Both `build_calendar_features` and `attach_calendar_features` (as well as the CLI) **require** the caller to specify either `country` (e.g. `country="EG"`, `"US"`, `"UK"`, `"GB"`) or `weekend_days` explicitly, raising `ValueError` if neither is provided or if both are provided inconsistently. `attach_calendar_features` also validates that `calendar_features["is_weekend"]` matches the requested schedule.
- **Egypt Holidays Reference CSV (`data/reference/egypt_holidays.csv`, exported as `DEFAULT_EGYPT_HOLIDAYS_PATH`):** tracked in Git via an explicit `.gitignore` negation rule (`!data/reference/egypt_holidays.csv`). Columns: `date,holiday_name,holiday_type,source`. Contains **125** Egyptian public holidays: **118** `official_decree` rows covering `2014–2016` (M5 coverage) and `2024–2026` (current coverage) — including movable religious holidays (Eid al-Fitr, Eid al-Adha, Arafat Day, Islamic New Year, Mawlid), Sham El-Nessim, and Cabinet-shifted fixed holidays — plus **7** `statutory_fixed_projection` rows for `2027` fixed national dates. Callers can filter provenance via `build_calendar_features(..., holiday_sources=("official_decree",))` to exclude projected dates cleanly (CSVs without a `source` column remain backward-compatible when `holiday_sources=None`). **Known coverage gaps:** `2009–2013`, `2017–2023`, and `2027` movable dates are intentionally omitted due to lack of an official decree source. **Policy:** movable religious/lunar holiday dates and Cabinet shifts are never guessed or hardcoded — they are added only from official Egyptian Cabinet decrees.
- **Online Retail II holiday behavior (intentional):** Online Retail II covers UK transactions (`2009-12-01` to `2011-12-09`), outside the Egypt holidays CSV range, so `is_egypt_holiday` is intentionally `False` on all Online Retail II rows.
- `attach_calendar_features(panel_df, calendar_features, *, include_store_snap=True, weekend_days=None, country=None)` left-merges on `date` (`validate="m:1"`) without mutating inputs, rejects missing panel dates, mismatched weekend schedules, or overlapping feature columns, and optionally derives nullable `boolean` `is_snap_day` from the `warehouse_id` state prefix (`CA_1 -> snap_CA`).
- CLI: `.\.venv\Scripts\python.exe src/forecasting/calendar_features.py --calendar-path data/raw/m5/calendar.csv --country US [--holidays-path data/reference/egypt_holidays.csv] [--weekend-days 5,6] [--output PATH]`.

### 5.5 ERP Inventory Interface — `src/forecasting/erp/`

> [!NOTE]
> **Verification scope:** All ERP adapters (`DataFrameERPAdapter`, `FileERPAdapter`, `SQLiteERPAdapter`) and `attach_inventory_snapshots` are currently verified against **synthetic and fixture DataFrames/files** in automated tests; no live vendor ERP export has been tested yet. Default ERP policy currency is `EGP` (overridable per item/warehouse).

Bridges ERP stock snapshots, scheduled movements, GRN lead-time history, and item replenishment policies cleanly to **both** Part B's untouched `decision_engine.RecommendationRequest` (importing all engine dataclasses directly from `forecasting.decision_engine` with zero duplication and 4-decimal `Decimal` precision via `to_decimal`/`q4`) and Contract v0.3 daily sales panels.

- **Public API (`src/forecasting/erp/__init__.py`):** `ERPDataProvider`, `OpenMovements`, `ItemReplenishmentParams`, `DataFrameERPAdapter`, `FileERPAdapter`, `build_recommendation_request`, `attach_inventory_snapshots`.
- **4 standardized ERP tables** (loaded from DataFrames via `DataFrameERPAdapter` or from `.parquet`/`.csv` files via `FileERPAdapter.from_dir(erp_dir)`):
  1. `inventory_snapshots` (required): `date, product_id, warehouse_id, on_hand, reserved, quarantined, expired_non_sellable` (plus optional `availability` and `stockout_flag`, validated and preserved on `InventorySnapshotRecord` / `DataFrameERPAdapter.load_inventory_snapshots()` and `get_inventory_snapshot_record()`, rejecting contradictory `available_to_sell == 0` / `availability` / `stockout_flag` combinations). Unique PK `(date, product_id, warehouse_id)`; rejects negative stock and `reserved + quarantined + expired_non_sellable > on_hand`. `get_inventory_snapshot` returns only the exact `as_of_date` snapshot (or `None`, never looking forward).
  2. `stock_movements` (optional): `event_date, product_id, warehouse_id, event_type, quantity, reference`. Valid `event_type` values: `confirmed_receipt`, `transfer_in`, `transfer_out`, `other_outflow`. `reference` is **required non-null and non-blank** after `.strip()` consistently across `DataFrameERPAdapter`, `FileERPAdapter`, and `SyncoreDB` (matching SQLite `CHECK(length(trim(reference)) > 0)`). Only events with `1 <= (event_date - as_of_date).days <= horizon_days` enter the projection (same-day stock belongs in `InventorySnapshot`).
  3. `grn_history` (optional): `po_date, grn_date, product_id, warehouse_id, supplier_id` plus optional `grn_reference` (nullable/blank normalized to `None` when optional in `DataFrameERPAdapter`/`FileERPAdapter`, and **required non-empty** for `SyncoreDB.save_grn_history`) and optional `quantity` (nullable, validated `>= 0` with 4-decimal `Decimal` precision when non-null). Both `DataFrameERPAdapter`/`FileERPAdapter` and `SyncoreDB` deduplicate GRNs on the natural key `(grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id)`. Rejects `grn_date < po_date` and strictly filters `grn_date <= as_of_date` (zero future leakage). Computes `empirical_days` as the exact 4-decimal median of `(grn_date - po_date).days` when `grn_sample_size > 0`, else `empirical_days=None` with `grn_sample_size=0` (`STATIC_FALLBACK`, `LOW` confidence).
  4. `item_policies` (required): `product_id, warehouse_id, static_lead_time_days` plus optional replenishment columns (`supplier_id`, `pack_size`, `min_order_qty`, `max_order_qty`, `min_target_stock`, `max_target_stock`, `review_period_days`, `unit_cost`, `currency`). Unique PK `(product_id, warehouse_id)`.
- **`build_recommendation_request(...)`:** requires a pure `datetime.date` `start_date`, rejects missing snapshots (`None`) without fabricating zero stock, and assembles a validated `RecommendationRequest` ready for `decision_engine.build_recommendation`.
- **`attach_inventory_snapshots(panel_df, snapshots_df, *, strict_columns=True)`:** aligns strictly with Section 3 (no fabricated proxies from point-in-time stock counts). Validates all snapshot rows (required columns, unique PK, non-negative stock, non-sellable <= `on_hand`), and enables observed inventory (`is_inventory_observed=True`, `availability`, and `stockout_flag`) **only** on matched `(date, product_id, warehouse_id)` rows whose snapshot provides an **explicit non-null daily `availability` fraction** in `[0.0, 1.0]` (enforcing `available_to_sell == 0 => availability == 0.0`, and populating `stockout_flag` from an explicit boolean `stockout_flag` validated against `availability == 0.0` or deriving `availability == 0.0`). When explicit `availability` is absent or null on a point-in-time snapshot row (or on unmatched panel rows), `availability = NaN`, `stockout_flag = pd.NA`, and `is_inventory_observed = False` remain untouched, preserving mixed-panel Contract v0.3 conditional nullability.

### 5.6 SQLite Persistence & Repository Layer — `src/forecasting/db/`

Zero-dependency (Python stdlib `sqlite3`) persistence layer (`DB_SCHEMA_VERSION = "0.3.4"`, `DB_USER_VERSION = 4`) storing and querying Contract v0.3 daily sales panels, the 4 standardized ERP tables, run metadata (`runs`), Part B `FORECAST_OUTPUT_SCHEMA` tables, and `decision_engine.Recommendation` payloads. Local SQLite files (`*.db`, `*.sqlite`, `*.sqlite3`, `*.db-wal`, `*.db-shm`) are excluded from Git via `.gitignore`.

- **Public API (`src/forecasting/db/__init__.py`):** `DB_SCHEMA_VERSION`, `DB_USER_VERSION`, `DB_DDL_SHA256`, `DEFAULT_QUERY_LIMIT`, `SchemaVersionError`, `connect_db`, `init_db`, `migrate_db`, `SyncoreDB`, `SQLiteERPAdapter`.
- **Schema & Multi-Table Migration (`src/forecasting/db/schema.py`):** idempotent DDL (`init_db(db_path)`) with `PRAGMA user_version = 4` version guarding plus **two-layer DDL drift verification** — checking both `schema_meta.ddl_sha256 == DB_DDL_SHA256` and a canonical SHA-256 fingerprint of the **live `sqlite_master` schema** against a fresh ephemeral `:memory:` v4 reference schema (raising `SchemaVersionError` even if a live table or constraint is altered without touching `schema_meta`). Adds the `runs` metadata table (`run_id TEXT PRIMARY KEY`, `created_at TEXT NOT NULL`, `model_version`, `params_json`, `dataset_id`, `notes`, indexed via `idx_runs_created_at`) and links `forecasts.run_id` and `recommendations.run_id` via `FOREIGN KEY (run_id) REFERENCES runs(run_id)`. Atomic `migrate_db(db_path)` upgrades legacy (`v0/v1/v2/v3`) DBs to v4 by inspecting **all** managed tables against canonical v4 DDL and `PRAGMA table_info` (rebuilding any table whose columns or constraints changed, backfilling distinct `run_id` values from existing `forecasts` and `recommendations` into `runs` before rebuilding those tables with the FK, and validating `PRAGMA foreign_key_check`), `PRAGMA busy_timeout = 5000`, `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL` (file DBs), DB-level Contract v0.3 (`unit_price >= 0`) and forecast `CHECK` constraints, hardened natural `UNIQUE` constraints on `stock_movements (event_date, product_id, warehouse_id, event_type, reference)` and `grn_history (grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id)`, and item-first index `idx_inventory_snapshots_item`.
- **Repository (`src/forecasting/db/repository.py` — `SyncoreDB`):** validates all inputs before writing in chunked atomic batches (`batch_size=100_000`), provides run metadata management (`create_run`, `get_run`, `list_runs`) with backward-compatible auto-registration (`INSERT OR IGNORE` placeholder row in `runs` when `save_forecasts` or `save_recommendations` is called without `create_run` first), provides true streaming Parquet-to-SQLite ingestion via `import_sales_parquet` (`pyarrow.parquet.ParquetFile.iter_batches`, never materializing the full panel DataFrame), enforces authoritative `CONTRACT_VERSION` in `panel_runs`, supports explicit conflict handling via `on_conflict: Literal["ignore", "update", "error"] = "ignore"` on `save_stock_movements` and `save_grn_history` (`"ignore"` uses targeted `ON CONFLICT (...) DO NOTHING` and emits a `UserWarning` with the exact skipped count suggesting `on_conflict="update"` for corrected re-imports; `"update"` updates `quantity` on conflict; `"error"` raises `sqlite3.IntegrityError`), guards `:memory:` shared connections with `threading.RLock`, preserves Contract v0.3 conditional NULLs (`NaN` / `pd.NA`) and exact dtypes, stores ERP/recommendation `Decimal` values as exact 4-decimal `TEXT` (`str(q4(...))`), defaults `limit=None` (no silent truncation) across `load_sales_panel`, `load_forecasts`, `load_recommendations`, and `query_sales_aggregates` while keeping `DEFAULT_QUERY_LIMIT = 10_000` and explicit `limit` + `offset` pagination (fetching `limit + 1` rows, trimming to `limit`, setting `df.attrs["truncated"]` and `df.attrs["limit"]`, and emitting a `UserWarning` whenever an explicit `limit` truncates additional rows; `validate=False` default on `load_sales_panel`, rejecting partial `columns` projections when `validate=True` with `ValueError`, and `start_date >=` filtering on `load_recommendations`), and provides direct SQL weekly/monthly rollups via `query_sales_aggregates` with **strict partial-observation handling**: `returns_observed_days` and `inventory_observed_days` are always reported alongside `n_days`, while `total_returned_qty` and `total_net_sales_qty` are populated **only** when `returns_observed_days == n_days` (otherwise `NULL`) and `stockout_days` is populated **only** when `inventory_observed_days == n_days` (otherwise `pd.NA`).
- **Direct ERP Provider (`src/forecasting/db/erp_adapter.py` — `SQLiteERPAdapter`):** implements `ERPDataProvider` directly over indexed, parameterized SQL queries (exact parity with `DataFrameERPAdapter`, including zero-leakage date boundaries, natural-key deduplication, 4-decimal median GRN lead times, and shared-lock thread safety for `:memory:` DBs).
- **CI Quality Gates (`.github/workflows/tests.yml`, `scripts/check_private_imports.py`, `ruff.toml`):** CI enforces (1) standalone AST private-import/attribute guard (`python scripts/check_private_imports.py`), (2) `ruff check` on Part A paths, (3) `mypy --ignore-missing-imports` on Part A source paths, and (4) `pytest -q` with Part A coverage threshold (`--cov-fail-under=85`).
- **Reproducible Real-Data Benchmark (`scripts/benchmark_db.py`, results in `docs/BENCHMARKS.md`):** CLI measuring `import_sales_parquet` (and optional `--include-dataframe-save` comparison) wall time, `tracemalloc` peak Python memory, SQLite DB size, `load_sales_panel` page-100 latency, and weekly `query_sales_aggregates(freq="W")` latencies (single-SKU and full-dataset), cleaning up temporary SQLite files automatically unless `--keep-db` is passed:

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_db.py --parquet-path data/processed/m5_sample_panel.parquet
```

---

## 6. Implementation & Test Status

| Item | Status | Notes |
| :--- | :--- | :--- |
| `DAILY_PANEL_COLUMNS` / `STANDARD_SALES_SCHEMA` + `validate_sales_df` (v0.3) | Implemented & Tested | Conditional nullability, mixed panels, negative net, fake-default rejection |
| `SchemaCapabilities`, `ForecastOutputRow`, `missing_vs_zero_report` | Implemented & Tested | `tests/test_schemas.py` |
| `save_sales_parquet` / `load_sales_parquet` | Implemented & Tested | Round-trips incl. all-null M5-style panel and pyarrow `null`-typed columns |
| `FORECAST_OUTPUT_SCHEMA` + forecast validation / Parquet I/O | Implemented & Tested | Unchanged rules from v0.2 |
| M5 adapter (`ingestion/m5.py`) | Implemented & Tested | 730-day pre-melt slicing, CA_1 + TX_1 defaults, `lookback_days=None`, merge safety (`tests/test_m5_ingestion.py`) |
| `dataset_builder.py` | Implemented & Tested | Supports both `m5` and `online_retail` (`UPCOMING_SOURCES = {}`), end-to-end tests (`tests/test_dataset_builder.py`, fixtures in `tests/conftest.py`) |
| Online Retail II adapter (`ingestion/online_retail.py`) | Implemented & Tested | First source with `is_returns_observed = True`, `is_inventory_observed = False`; multi-sheet `.xlsx` overlap handling (`openpyxl==3.1.5`), daily `median` `unit_price`, unclipped negative `net_sales_qty`, `ONLINE_RETAIL_CAPABILITIES` (`tests/test_online_retail_ingestion.py`) |
| Calendar features (`calendar_features.py`) | Implemented & Tested | Standalone calendar / event / SNAP / optional Egypt holiday features kept out of the 12-column hand-off (`tests/test_calendar_features.py`) |
| ERP Inventory Interface (`erp/`) | Implemented & Tested (Synthetic/Fixture) | 4-table `DataFrameERPAdapter` / `FileERPAdapter`, Part A -> Part B `build_recommendation_request` bridge, and `attach_inventory_snapshots` mixed-panel enrichment (`tests/test_erp_interface.py`); verified against synthetic/fixture DataFrames and files (no live vendor ERP export tested yet) |
| SQLite Persistence & Repository (`db/`) | Implemented & Tested | Stdlib `sqlite3` schema (`DB_SCHEMA_VERSION = "0.3.4"`, `user_version=4`, `runs` metadata table + `forecasts`/`recommendations` FKs, `schema_meta` DDL hash + live `sqlite_master` drift guard, full multi-table `migrate_db` for `v0..v3 -> v4`, DB-level `unit_price >= 0` & hardened ERP natural keys), `SyncoreDB` (`create_run`/`get_run`/`list_runs` + auto-registering backward compatibility, streaming `import_sales_parquet`, targeted `ON CONFLICT` modes, `limit=None` default with explicit pagination truncation flags/warnings, strict full-bucket SQL `W`/`M` aggregates with observation coverage counts, thread-safe `:memory:`), `SQLiteERPAdapter`, and `scripts/benchmark_db.py` (`tests/test_db_layer.py`; verified Windows measurements in `docs/BENCHMARKS.md`) |
| Real-Data & M5 CI Pipelines (`tests/test_real_ci_pipeline.py`) | Implemented & Tested | Never-skipped end-to-end Part A CI tests covering BOTH (a) the committed 497-row real UCI Online Retail II slice (`tests/fixtures/online_retail_real_sample.csv`, CC BY 4.0) and (b) a deterministic M5-format raw CSV pipeline (`sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv` incl. `sell_price=0.0`, SNAP, events, `currency="USD"`): ingestion -> v0.3 validation -> calendar features -> Parquet -> streaming SQLite import -> paginated reads & weekly SQL rollups. Full `.parquet` panels remain gitignored and delivered separately; `tests/test_real_panel.py` runs local 2M-row M5 verification when present. |
| Test suite | Green | `pytest.ini`: `pythonpath = . src`, `testpaths = tests`; `pytest==9.2.0`; identical results with `.\.venv\Scripts\pytest.exe -q` and `.\.venv\Scripts\python.exe -m pytest -q` |

---

## 7. Decisions (all 7 resolved in v0.3)

1. **`availability` definition — Resolved:** normalized in-stock fraction `0.0 <= availability <= 1.0`, only when `is_inventory_observed == True` (with `stockout_flag == (availability == 0.0)`); NULL otherwise.
2. **`date` dtype — Resolved:** `datetime64[us]` in both schemas, enforced with `.astype("datetime64[us]")` in validators and preserved through Parquet round-trips.
3. **Negative `net_sales_qty` — Resolved:** allowed (no clipping) when `is_returns_observed == True` and `net == gross - returned`; NULL when returns are unobserved. Forecast target is `gross_sales_qty`.
4. **Proxy rules for datasets without inventory / returns — Resolved:** **no proxies.** Unobserved fields are NULL, flagged per row, and declared via `SchemaCapabilities`; fabricated defaults are rejected (supersedes v0.2 / Stage 1 constants). No separate `is_imputed` flag is needed because nothing is imputed.
5. **Output validation rules — Resolved:** `validate_forecast_df` rules as in Section 4; `ForecastOutputRow` adds optional `model_version` / `generated_at` metadata (extra columns, not mandatory).
6. **File naming & artifact sharing — Resolved:** one panel per source at `data/processed/<source>_sample_panel.parquet` (M5: `data/processed/m5_sample_panel.parquet`). Data, panels, and model artifacts are never committed; panels are regenerated deterministically with the CLI from local raw files (or shared out-of-band).
7. **Extra columns & feature ownership — Resolved:** the hand-off is exactly the 12 mandatory columns (`strict_columns=True` in `dataset_builder` / `ingest_m5` / `ingest_online_retail`; `validate_sales_df` keeps `strict_columns=False` as its library default). Calendar / event / SNAP / holiday features are provided by the standalone `calendar_features.py` module and joined on `date` via `attach_calendar_features`, never baked into the panel. `category_id` and `unit_price` remain in the 12-column core schema.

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
| `v0.3` | 2026-12-23 | PR #8 (`b37976a`, `feat/part-a-contract-v0.3-m5`) | Unified 12-column `DAILY_PANEL_COLUMNS` (`category_id`, `unit_price`, nullable `boolean` `stockout_flag` / `is_returns_observed` / `is_inventory_observed`); conditional nullability superseding v0.2 static defaults; `OBSERVATION_FLAG_COLUMNS`, `ALWAYS_REQUIRED_SALES_COLUMNS`, `contract_columns`, `SchemaCapabilities`, `ForecastOutputRow`, `missing_vs_zero_report`; PyArrow all-null round-trip safeguard; PK `(date, product_id, warehouse_id)`; target `gross_sales_qty`; M5 CA_1 + TX_1 730-day pre-melt slice with `M5_CAPABILITIES`; `dataset_builder.py`; `pytest.ini` `pythonpath = . src`; `.gitkeep` data/artifact folders; all 7 open decisions resolved. |
| `v0.3` (Part A) | 2026-12-23 | PR #9 (`af1f4bf`, `feat/part-a-calendar-features`) | Added standalone `calendar_features.py` (`load_m5_calendar`, `build_calendar_features`, `attach_calendar_features`) for calendar, event, SNAP, and optional external Egypt holiday features outside the 12-column hand-off; unit tests in `tests/test_calendar_features.py`. |
| `v0.3` (Part A) | 2026-12-23 | PR #11 (`3ba6f06`, `feat/part-a-online-retail`) | Added Online Retail II adapter (`ingestion/online_retail.py`, `ONLINE_RETAIL_CAPABILITIES`, `is_returns_observed=True`, `is_inventory_observed=False`, multi-sheet `.xlsx` overlap trimming, daily `median` `unit_price`, unclipped negative `net_sales_qty`); wired `online_retail` into `dataset_builder.py` (`UPCOMING_SOURCES = {}`); pinned `openpyxl==3.1.5` in `requirements.txt`; unit tests in `tests/test_online_retail_ingestion.py` (full suite: 244 passed). |
| `v0.3` (Part A) | 2026-12-23 | PRs #12–#17 | Docs sync; Online Retail II Active-Span Open-Days Densification; ERP inventory interface (`forecasting.erp`: `ERPDataProvider`, `DataFrameERPAdapter`, `FileERPAdapter`, `build_recommendation_request`, `attach_inventory_snapshots`); official Egypt holidays CSV (`data/reference/egypt_holidays.csv`: decree holidays incl. movable lunar dates + statutory projections). |
| `v0.3` (Part A) | 2026-12-23 – 2026-12-24 | PRs #18–#22 | SQLite persistence layer (`forecasting.db`: `SyncoreDB`, `SQLiteERPAdapter`, streaming `import_sales_parquet`); hardened natural keys and `on_conflict` modes; schema `0.3.4` / `DB_USER_VERSION = 4` with `runs` table, `forecasts`/`recommendations` FKs, live `sqlite_master` drift guard, and atomic multi-table `migrate_db`; `limit=None` default reads with truncation warnings; partial-observation `NULL` aggregates in `query_sales_aggregates`; real-data CI pipeline and benchmarks. |
| `v0.3` (Part A) | 2026-12-24 | PRs #23–#24 | Calendar features require explicit `country` or `weekend_days` (no silent weekend default); Online Retail II defaults to UK-only (`countries=("United Kingdom",)`); `M5CleaningReport` embedded as `cleaning_report` in M5 Parquet metadata; currency provenance; ERP `availability`/`stockout_flag` preservation; repo-wide AST private-import guard. |
| `v0.3` (Part A) | 2026-12-24 | `feat/part-a-final-hardening` | Numeric ERP dates rejected before parsing; `save_forecasts` rejects mismatched `run_id` column / blank `generated_at` and records single `model_version` on auto-registered runs; generator-safe `save_recommendations`; `panel_runs` provenance preserved on append; `migrate_db` verifies the live schema fingerprint before `COMMIT`; ERP natural keys whitespace-stripped with dedupe `UserWarning`s. |
