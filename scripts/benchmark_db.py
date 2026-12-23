"""Reproducible real-data SQLite ingestion and query benchmark for SYNCORE Part A.

Benchmarks streaming ``SyncoreDB.import_sales_parquet`` (default) and optional full-DataFrame
``load_sales_parquet`` + ``SyncoreDB.save_sales_panel`` comparison, measuring:

* Wall-clock time (seconds / milliseconds)
* Peak Python heap memory via ``tracemalloc`` (MiB)
* SQLite database file size on disk (MiB, after WAL checkpoint)
* ``load_sales_panel`` page-100 latency (``limit=100, offset=0``)
* ``query_sales_aggregates(freq="W")`` latency (both single-SKU filtered and full-dataset)

Temporary SQLite files are removed automatically unless ``--keep-db`` is passed.

Usage (Windows PowerShell from repo root)::

    .\\.venv\\Scripts\\python.exe scripts/benchmark_db.py
    .\\.venv\\Scripts\\python.exe scripts/benchmark_db.py --parquet-path data/processed/m5_sample_panel.parquet --include-dataframe-save
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import gc
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import tracemalloc
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from forecasting.db import SyncoreDB, connect_db  # noqa: E402
from forecasting.schemas import load_sales_parquet  # noqa: E402

DEFAULT_PARQUET_PATH = Path("data/processed/m5_sample_panel.parquet")
MIB = 1024 * 1024


def _db_disk_bytes(db_path: Path) -> int:
    """Checkpoint WAL and return total on-disk bytes for ``db_path`` and sidecar files."""
    conn = connect_db(db_path)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        conn.close()

    total = 0
    for candidate in (
        db_path,
        Path(f"{db_path}-wal"),
        Path(f"{db_path}-shm"),
    ):
        if candidate.is_file():
            total += candidate.stat().st_size
    return total


def _remove_db_files(db_path: Path) -> None:
    for candidate in (
        db_path,
        Path(f"{db_path}-wal"),
        Path(f"{db_path}-shm"),
    ):
        if candidate.is_file():
            candidate.unlink()


def _measure_streaming_import(
    parquet_path: Path,
    db_path: Path,
    *,
    dataset_id: str,
    batch_size: int,
) -> dict[str, Any]:
    gc.collect()
    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    try:
        with SyncoreDB(db_path) as db:
            rows_written = db.import_sales_parquet(
                parquet_path,
                dataset_id=dataset_id,
                replace_dataset=True,
                batch_size=batch_size,
            )
        wall_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    db_bytes = _db_disk_bytes(db_path)
    return {
        "rows": rows_written,
        "wall_seconds": round(wall_s, 4),
        "rows_per_second": round(rows_written / wall_s, 1) if wall_s > 0 else 0.0,
        "peak_python_mib": round(peak_bytes / MIB, 2),
        "db_size_mib": round(db_bytes / MIB, 2),
        "db_path": str(db_path),
    }


def _measure_dataframe_save(
    parquet_path: Path,
    db_path: Path,
    *,
    dataset_id: str,
    batch_size: int,
) -> dict[str, Any]:
    gc.collect()
    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    try:
        df = load_sales_parquet(parquet_path, strict_columns=True)
        t_loaded = time.perf_counter()
        with SyncoreDB(db_path) as db:
            rows_written = db.save_sales_panel(
                df,
                dataset_id=dataset_id,
                replace_dataset=True,
                batch_size=batch_size,
            )
        wall_s = time.perf_counter() - t0
        load_s = t_loaded - t0
        save_s = wall_s - load_s
        _, peak_bytes = tracemalloc.get_traced_memory()
        del df
    finally:
        tracemalloc.stop()

    gc.collect()
    db_bytes = _db_disk_bytes(db_path)
    return {
        "rows": rows_written,
        "wall_seconds": round(wall_s, 4),
        "parquet_load_seconds": round(load_s, 4),
        "db_save_seconds": round(save_s, 4),
        "rows_per_second": round(rows_written / wall_s, 1) if wall_s > 0 else 0.0,
        "peak_python_mib": round(peak_bytes / MIB, 2),
        "db_size_mib": round(db_bytes / MIB, 2),
        "db_path": str(db_path),
    }


def _measure_queries(db_path: Path, *, dataset_id: str) -> dict[str, Any]:
    with SyncoreDB(db_path) as db:
        t0 = time.perf_counter()
        page = db.load_sales_panel(dataset_id=dataset_id, limit=100, offset=0)
        page_ms = (time.perf_counter() - t0) * 1000.0

        sample_pid = str(page.iloc[0]["product_id"])
        sample_wid = str(page.iloc[0]["warehouse_id"])

        t0 = time.perf_counter()
        sku_weekly = db.query_sales_aggregates(
            dataset_id=dataset_id,
            freq="W",
            product_id=sample_pid,
            warehouse_id=sample_wid,
            limit=None,
        )
        sku_weekly_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        full_weekly = db.query_sales_aggregates(
            dataset_id=dataset_id,
            freq="W",
            limit=None,
        )
        full_weekly_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "page_100_ms": round(page_ms, 2),
        "page_100_rows": len(page),
        "sample_sku": {"product_id": sample_pid, "warehouse_id": sample_wid},
        "weekly_single_sku_ms": round(sku_weekly_ms, 2),
        "weekly_single_sku_rows": len(sku_weekly),
        "weekly_full_dataset_ms": round(full_weekly_ms, 2),
        "weekly_full_dataset_rows": len(full_weekly),
    }


def run_benchmark(
    parquet_path: Path,
    *,
    dataset_id: str = "benchmark",
    batch_size: int = 100_000,
    include_dataframe_save: bool = False,
    keep_db: bool = False,
    db_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the streaming (and optional DataFrame-save) SQLite benchmark and return structured metrics."""
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Parquet input file not found: {parquet_path}")

    created_temp_dir = db_dir is None
    work_dir = Path(tempfile.mkdtemp(prefix="syncore_db_bench_")) if db_dir is None else Path(db_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    stream_db = work_dir / "bench_streaming.db"
    df_db = work_dir / "bench_dataframe.db"

    try:
        parquet_size_mib = round(parquet_path.stat().st_size / MIB, 2)
        streaming_metrics = _measure_streaming_import(
            parquet_path,
            stream_db,
            dataset_id=dataset_id,
            batch_size=batch_size,
        )
        query_metrics = _measure_queries(stream_db, dataset_id=dataset_id)

        result: dict[str, Any] = {
            "parquet_path": str(parquet_path),
            "parquet_size_mib": parquet_size_mib,
            "dataset_id": dataset_id,
            "batch_size": batch_size,
            "streaming_import": streaming_metrics,
            "queries": query_metrics,
            "kept_db": keep_db,
        }

        if include_dataframe_save:
            df_metrics = _measure_dataframe_save(
                parquet_path,
                df_db,
                dataset_id=dataset_id,
                batch_size=batch_size,
            )
            result["dataframe_save"] = df_metrics
            if streaming_metrics["peak_python_mib"] > 0:
                result["peak_memory_ratio_df_over_stream"] = round(
                    df_metrics["peak_python_mib"] / streaming_metrics["peak_python_mib"], 2
                )

        return result
    finally:
        if not keep_db:
            _remove_db_files(stream_db)
            _remove_db_files(df_db)
            if created_temp_dir and work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)


def _print_summary(result: dict[str, Any]) -> None:
    st = result["streaming_import"]
    q = result["queries"]
    sku = q["sample_sku"]

    print(f"SYNCORE DB Benchmark — {result['parquet_path']} ({result['parquet_size_mib']:.2f} MiB)")
    print(f"  dataset_id: {result['dataset_id']} | batch_size: {result['batch_size']:,}")
    print("\n[1] Streaming import_sales_parquet:")
    print(f"  Rows imported:      {st['rows']:,}")
    print(f"  Wall time:          {st['wall_seconds']:.4f} s ({st['rows_per_second']:,.1f} rows/s)")
    print(f"  Peak Python memory: {st['peak_python_mib']:.2f} MiB (tracemalloc)")
    print(f"  SQLite DB size:     {st['db_size_mib']:.2f} MiB")

    print("\n[2] Query latencies (on streaming DB):")
    print(f"  load_sales_panel (page 100):               {q['page_100_ms']:.2f} ms ({q['page_100_rows']} rows)")
    print(
        f"  query_sales_aggregates(W, single SKU {sku['product_id']}@{sku['warehouse_id']}): "
        f"{q['weekly_single_sku_ms']:.2f} ms ({q['weekly_single_sku_rows']} rows)"
    )
    print(
        f"  query_sales_aggregates(W, full dataset):   "
        f"{q['weekly_full_dataset_ms']:.2f} ms ({q['weekly_full_dataset_rows']:,} rows)"
    )

    if "dataframe_save" in result:
        dfm = result["dataframe_save"]
        print("\n[3] Comparison — load_sales_parquet + save_sales_panel:")
        print(
            f"  Wall time:          {dfm['wall_seconds']:.4f} s "
            f"(load={dfm['parquet_load_seconds']:.4f} s, save={dfm['db_save_seconds']:.4f} s)"
        )
        print(f"  Peak Python memory: {dfm['peak_python_mib']:.2f} MiB (tracemalloc)")
        print(f"  SQLite DB size:     {dfm['db_size_mib']:.2f} MiB")
        if "peak_memory_ratio_df_over_stream" in result:
            print(
                f"  Peak memory ratio (dataframe / streaming): "
                f"{result['peak_memory_ratio_df_over_stream']:.2f}x"
            )

    if result["kept_db"]:
        print(f"\nKept temporary DB at: {st['db_path']}")
    else:
        print("\nTemporary SQLite files cleaned up.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark SYNCORE SQLite streaming Parquet ingestion and API query latencies."
    )
    parser.add_argument(
        "--parquet-path",
        type=Path,
        default=DEFAULT_PARQUET_PATH,
        help=f"Input Contract v0.3 sales Parquet path (default: {DEFAULT_PARQUET_PATH}).",
    )
    parser.add_argument(
        "--dataset-id",
        default="benchmark",
        help="Target dataset_id in SyncoreDB (default: 'benchmark').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100_000,
        help="Batch size for streaming/chunked writes (default: 100000).",
    )
    parser.add_argument(
        "--include-dataframe-save",
        action="store_true",
        help="Also benchmark full-DataFrame load_sales_parquet + save_sales_panel for comparison.",
    )
    parser.add_argument(
        "--keep-db",
        action="store_true",
        help="Keep temporary SQLite database files after the benchmark completes.",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=None,
        help="Optional directory for temporary SQLite files (defaults to system temp dir).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON instead of human-readable summary.",
    )
    args = parser.parse_args(argv)

    result = run_benchmark(
        args.parquet_path,
        dataset_id=args.dataset_id,
        batch_size=args.batch_size,
        include_dataframe_save=args.include_dataframe_save,
        keep_db=args.keep_db,
        db_dir=args.db_dir,
    )
    if args.as_json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
