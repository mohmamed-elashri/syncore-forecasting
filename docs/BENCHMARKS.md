# SYNCORE Part A — Real-Data SQLite Benchmark Report

> **Environment:** Windows, Python 3.11 (`.venv`, stdlib `sqlite3`, `pyarrow==27.0.0`, `pandas==3.1.2`)  
> **Benchmark Script:** `scripts/benchmark_db.py`  
> **Persistence Layer:** `SyncoreDB` (`src/forecasting/db/repository.py`, `batch_size = 100,000`). Timings below were measured on `DB_SCHEMA_VERSION = "0.3.3"`; the current persistence schema is `DB_SCHEMA_VERSION = "0.3.4"` (`DB_USER_VERSION = 4`, which adds the `runs` table and `forecasts`/`recommendations` FKs and does not change the `daily_sales_panel` ingestion/query paths benchmarked here).

This report records verified Windows measurements of SYNCORE's streaming Parquet-to-SQLite ingestion (`SyncoreDB.import_sales_parquet`) and indexed read/aggregation queries (`load_sales_panel`, `query_sales_aggregates(freq="W")`) on the locally generated real-data Part A panels.

> **Measurement Scope (`tracemalloc` vs. Process RSS):** All memory numbers below (`62.69 MiB`, `62.61 MiB`, `323.22 MiB`, and the **`5.16x`** reduction ratio) measure **Python heap peak via `tracemalloc`** — NOT full OS process RSS. Native C/C++ buffers allocated outside Python's allocator (PyArrow Arrow buffers, NumPy/pandas C arrays, and SQLite's native page cache) are not captured by `tracemalloc`.
>
> **Non-Equivalent Dataset Shapes:** M5 and Online Retail II are shown side-by-side for observability, not as a like-for-like benchmark comparison. They differ materially in cardinality, warehouse count, and column density (M5: `2,065,736` rows across 2 warehouses `CA_1`/`TX_1` and `2,874` `(product_id, warehouse_id)` pairs with 100% NULL returns/inventory columns; Online Retail II: `1,790,380` rows in a single warehouse `UK_MAIN` under the default UK-only country filter `countries=("United Kingdom",)` with `4,687` unique SKUs and non-null `returned_qty` and `net_sales_qty` on every row).

---

## 1. Summary Table

| Metric | M5 Walmart (`m5_sample_panel.parquet`) | Online Retail II (`online_retail_sample_panel.parquet`) |
| :--- | ---: | ---: |
| **Input rows** | `2,065,736` | `1,790,380` |
| **Streaming `import_sales_parquet` wall time** | `144.73 s` (`14,272.7 rows/s`) | `91.39 s` (`19,590.4 rows/s`) |
| **Streaming `import_sales_parquet` Python heap peak (`tracemalloc`, not RSS)** | `62.69 MiB` | `62.61 MiB` |
| **Full-DataFrame `save_sales_panel` Python heap peak (`tracemalloc`, not RSS)** | — | `323.22 MiB` |
| **Python heap peak reduction (DataFrame / streaming, `tracemalloc`)** | — | **`5.16x`** (`323.22 MiB` -> `62.61 MiB`) |
| **SQLite DB size on disk (after WAL checkpoint)** | `338.77 MiB` | `285.11 MiB` |
| **`load_sales_panel` page-100 latency (`limit=100, offset=0`)** | `5.18 ms` | `7.53 ms` |
| **Single-SKU weekly SQL (`query_sales_aggregates(freq="W")`)** | `4.56 ms` | `8.66 ms` |
| **Full-dataset weekly SQL (`query_sales_aggregates(freq="W")`)** | `4.89 s` (`297,158` rows) | `11.82 s` (`311,640` rows) |

---

## 2. Dataset Details & Key Findings

### 2.1 M5 Walmart (`data/processed/m5_sample_panel.parquet`, `2,065,736` rows)
- **Dataset shape:** 2 warehouses (`CA_1`, `TX_1`), `FOODS` category, `2,874` `(product_id, warehouse_id)` pairs over 730 days (`2014-05-24` to `2016-05-22`); returns and inventory columns are 100% `NULL`.
- **Streaming import (`import_sales_parquet`):** `144.73 s` wall time (`14,272.7 rows/s`) with a bounded **Python heap peak of `62.69 MiB` (`tracemalloc`, excluding Arrow/pandas/SQLite C buffers)**, writing a **`338.77 MiB`** SQLite database on disk after WAL checkpoint.
- **API-style paginated reads (`load_sales_panel`, page 100):** **`5.18 ms`**.
- **Weekly SQL rollups (`query_sales_aggregates(freq="W")`):**
  - Single-SKU filtered query: **`4.56 ms`**.
  - Full-dataset rollup across all SKUs: **`4.89 s`** returning **`297,158`** weekly rows directly from SQLite.

### 2.2 Online Retail II (`data/processed/online_retail_sample_panel.parquet`, `1,790,380` rows)
- **Dataset shape:** Single warehouse (`UK_MAIN`), `GENERAL` category, default UK-only filter (`countries=("United Kingdom",)`), `4,687` unique SKUs across `595` open days (`2009-12-10` to `2011-12-09`), active-span open-days densified panel with non-null `returned_qty` and `net_sales_qty` on every row (inventory columns 100% `NULL`); not directly comparable like-for-like against M5's multi-warehouse sparse-return layout (`2,065,736` rows).
- **Streaming import (`import_sales_parquet`):** `91.39 s` wall time (`19,590.4 rows/s`), writing a **`285.11 MiB`** SQLite database on disk after WAL checkpoint.
- **Python heap peak comparison (streaming vs. full-DataFrame load, `tracemalloc`):** `import_sales_parquet` peaked at **`62.61 MiB`** Python heap (`tracemalloc`), compared to **`323.22 MiB`** when materializing the full panel via `load_sales_parquet` + `save_sales_panel` (`85.46 s` wall time) — a **`5.16x` Python heap peak reduction** (Arrow/pandas C buffers and SQLite C page cache are outside `tracemalloc` and not included in these figures).
- **API-style paginated reads (`load_sales_panel`, page 100):** **`7.53 ms`**.
- **Weekly SQL rollups (`query_sales_aggregates(freq="W")`):**
  - Single-SKU filtered query: **`8.66 ms`**.
  - Full-dataset rollup across all SKUs: **`11.82 s`** returning **`311,640`** weekly rows directly from SQLite.

---

## 3. Scope, Verification & Deferred Items

- **CI vs. local real-panel verification:** In CI, `tests/test_real_ci_pipeline.py` runs end-to-end against the real 497-row UCI Online Retail II fixture and a deterministic **synthetic M5-format fixture** (never skipped). Local `tests/test_real_panel.py` verifies the real 2M-row M5 Parquet panel (`2,065,736` rows) whenever it is generated locally (Kaggle M5 raw files are gitignored per license terms).
- **Deferred layers:** The `runs` metadata table plus `FOREIGN KEY (run_id)` links from `forecasts` and `recommendations` are implemented in `DB_USER_VERSION = 4` (`DB_SCHEMA_VERSION = "0.3.4"`, upgraded via `migrate_db`). Only the FastAPI serving layer remains intentionally deferred until Part B V1 outputs stabilize (per `docs/PART_A_PLAYBOOK.md` Section 2).

---

## 4. Reproducing Locally

Generate the gitignored real-data panels locally under `data/processed/` first (see `docs/DATA_CONTRACT.md` §5.3), then run `scripts/benchmark_db.py` from the repository root:

```powershell
# Default (M5: data/processed/m5_sample_panel.parquet)
python scripts/benchmark_db.py

# Windows .venv explicit interpreter
.\.venv\Scripts\python.exe scripts/benchmark_db.py

# Online Retail II with full-DataFrame save_sales_panel comparison
.\.venv\Scripts\python.exe scripts/benchmark_db.py `
    --parquet-path data/processed/online_retail_sample_panel.parquet `
    --include-dataframe-save
```

Temporary SQLite files (`*.db`, `*-wal`, `*-shm`) are created in a temporary directory and cleaned up automatically unless `--keep-db` is passed. Pass `--json` for machine-readable output.
