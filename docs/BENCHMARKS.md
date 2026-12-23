# SYNCORE Part A — Real-Data SQLite Benchmark Report

> **Environment:** Windows, Python 3.11 (`.venv`, stdlib `sqlite3`, `pyarrow==27.0.0`, `pandas==3.1.2`)  
> **Benchmark Script:** `scripts/benchmark_db.py`  
> **Persistence Layer:** `SyncoreDB` (`src/forecasting/db/repository.py`, `DB_SCHEMA_VERSION = "0.3.3"`, `batch_size = 100,000`)

This report records verified Windows measurements of SYNCORE's streaming Parquet-to-SQLite ingestion (`SyncoreDB.import_sales_parquet`) and indexed read/aggregation queries (`load_sales_panel`, `query_sales_aggregates(freq="W")`) on the full real-data Part A panels.

---

## 1. Summary Table

| Metric | M5 Walmart (`m5_sample_panel.parquet`) | Online Retail II (`online_retail_sample_panel.parquet`) |
| :--- | ---: | ---: |
| **Input rows** | `2,065,736` | `1,796,015` |
| **Streaming `import_sales_parquet` wall time** | `144.73 s` (`14,272.7 rows/s`) | — |
| **Streaming `import_sales_parquet` peak Python memory (`tracemalloc`)** | `62.69 MiB` | `62.60 MiB` |
| **Full-DataFrame `save_sales_panel` peak Python memory (`tracemalloc`)** | — | `324.03 MiB` |
| **Peak memory reduction (DataFrame / streaming)** | — | **`5.18x`** (`324.03 MiB` -> `62.60 MiB`) |
| **SQLite DB size on disk (after WAL checkpoint)** | `338.77 MiB` | — |
| **`load_sales_panel` page-100 latency (`limit=100, offset=0`)** | `5.18 ms` | `9.43 ms` |
| **Single-SKU weekly SQL (`query_sales_aggregates(freq="W")`)** | `4.56 ms` | `9.50 ms` |
| **Full-dataset weekly SQL (`query_sales_aggregates(freq="W")`)** | `4.89 s` (`297,158` rows) | — |

---

## 2. Dataset Details & Key Findings

### 2.1 M5 Walmart (`data/processed/m5_sample_panel.parquet`, `2,065,736` rows)
- **Streaming import (`import_sales_parquet`):** `144.73 s` wall time (`14,272.7 rows/s`) with a bounded Python heap peak of **`62.69 MiB`** (`tracemalloc`), writing a **`338.77 MiB`** SQLite database on disk after WAL checkpoint.
- **API-style paginated reads (`load_sales_panel`, page 100):** **`5.18 ms`**.
- **Weekly SQL rollups (`query_sales_aggregates(freq="W")`):**
  - Single-SKU filtered query: **`4.56 ms`**.
  - Full-dataset rollup across all SKUs: **`4.89 s`** returning **`297,158`** weekly rows directly from SQLite.

### 2.2 Online Retail II (`data/processed/online_retail_sample_panel.parquet`, `1,796,015` rows)
- **Memory comparison (streaming vs. full-DataFrame load):** `import_sales_parquet` peaked at **`62.60 MiB`** (`tracemalloc`), compared to **`324.03 MiB`** when materializing the full panel via `load_sales_parquet` + `save_sales_panel` — a **`5.18x` peak Python memory reduction**, staying flat at ~`62.6 MiB` regardless of panel size (matching M5's `62.69 MiB` despite 2M+ rows).
- **API-style paginated reads (`load_sales_panel`, page 100):** **`9.43 ms`**.
- **Single-SKU weekly SQL (`query_sales_aggregates(freq="W")`):** **`9.50 ms`**.

---

## 3. Reproducing Locally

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
