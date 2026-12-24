"""SQLite repository layer (:class:`SyncoreDB`) for SYNCORE Part A persistence."""

from __future__ import annotations

import json
import sqlite3
import threading
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from itertools import islice
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from forecasting.db.erp_adapter import SQLiteERPAdapter
from forecasting.db.schema import connect_db, init_connection, init_db, is_memory_path
from forecasting.decision_engine import Recommendation, q4
from forecasting.erp.adapters import (
    validate_grn_history_df,
    validate_inventory_snapshots_df,
    validate_item_policies_df,
    validate_stock_movements_df,
)
from forecasting.erp.interface import is_null_scalar
from forecasting.schemas import (
    CONTRACT_VERSION,
    DAILY_PANEL_COLUMNS,
    FORECAST_OUTPUT_SCHEMA,
    STRING_DTYPE,
    read_sales_parquet_metadata,
    validate_forecast_df,
    validate_sales_df,
)

__all__ = ["DEFAULT_QUERY_LIMIT", "SyncoreDB"]

DEFAULT_BATCH_SIZE: int = 100_000
DEFAULT_QUERY_LIMIT: int = 10_000
_SALES_PANEL_ALLOWLIST: frozenset[str] = frozenset(DAILY_PANEL_COLUMNS.keys())
_AGGREGATE_COLUMNS: dict[str, str] = {
    "period_start": "datetime64[us]",
    "product_id": STRING_DTYPE,
    "warehouse_id": STRING_DTYPE,
    "n_days": "int64",
    "returns_observed_days": "int64",
    "inventory_observed_days": "int64",
    "total_gross_sales_qty": "float64",
    "total_returned_qty": "float64",
    "total_net_sales_qty": "float64",
    "avg_unit_price": "float64",
    "stockout_days": "Int64",
}
_VALID_CONFLICT_MODES: frozenset[str] = frozenset({"ignore", "update", "error"})


def _require_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _validate_batch_size(batch_size: int) -> int:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an int.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1 (got {batch_size}).")
    return batch_size


def _build_limit_offset_sql(limit: int | None, offset: int) -> tuple[str, list[object]]:
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise TypeError("offset must be an int.")
    if offset < 0:
        raise ValueError(f"offset must be >= 0 (got {offset}).")
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an int or None.")
        if limit < 0:
            raise ValueError(f"limit must be >= 0 (got {limit}).")

    if limit is not None and offset > 0:
        return " LIMIT ? OFFSET ?", [limit, offset]
    if limit is not None:
        return " LIMIT ?", [limit]
    if offset > 0:
        return " LIMIT -1 OFFSET ?", [offset]
    return "", []


def _build_query_limit_offset_sql(
    limit: int | None, offset: int
) -> tuple[str, list[object]]:
    """Build LIMIT/OFFSET SQL fetching ``limit + 1`` rows to detect truncation."""
    _build_limit_offset_sql(limit, offset)
    fetch_limit = None if limit is None else limit + 1
    return _build_limit_offset_sql(fetch_limit, offset)


def _finalize_truncated_rows(
    rows: list[sqlite3.Row],
    *,
    limit: int | None,
    method_name: str,
) -> tuple[list[sqlite3.Row], bool]:
    truncated = limit is not None and len(rows) > limit
    if truncated:
        assert limit is not None
        rows = rows[:limit]
        warnings.warn(
            f"{method_name} returned the first {limit} row(s) because additional matching "
            f"rows exist (truncated at limit={limit}). Pass limit=None to fetch all rows "
            "or paginate using offset.",
            UserWarning,
            stacklevel=3,
        )
    return rows, truncated


def _validate_on_conflict(on_conflict: str) -> str:
    if on_conflict not in _VALID_CONFLICT_MODES:
        raise ValueError(
            f"Invalid on_conflict mode {on_conflict!r}; "
            "expected one of 'ignore', 'update', or 'error'."
        )
    return on_conflict


def _iter_batches(
    rows: Iterator[tuple[object, ...]], batch_size: int
) -> Iterator[list[tuple[object, ...]]]:
    while True:
        batch = list(islice(rows, batch_size))
        if not batch:
            return
        yield batch


def _format_date_filter(value: date | str | None, name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError(f"{name} must not be NaT.")
        return value.date().isoformat()
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        parsed = pd.Timestamp(value)
        if pd.isna(parsed):
            raise ValueError(f"Invalid date string for {name}: {value!r}.")
        return parsed.date().isoformat()
    raise TypeError(f"{name} must be a date or ISO date string, got {type(value).__name__}.")


def _format_optional_timestamp(value: object) -> str | None:
    if is_null_scalar(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _validate_selected_sales_columns(columns: Sequence[str] | None) -> list[str]:
    if columns is None:
        return list(DAILY_PANEL_COLUMNS.keys())
    if isinstance(columns, (str, bytes)):
        raise TypeError("columns must be a sequence of column names, not str/bytes.")
    selected = list(columns)
    if not selected:
        raise ValueError("columns must not be empty.")
    if len(set(selected)) != len(selected):
        raise ValueError(f"Duplicate column names in columns: {selected}.")
    unknown = [c for c in selected if c not in _SALES_PANEL_ALLOWLIST]
    if unknown:
        raise ValueError(
            f"Unknown sales panel column(s): {unknown}. "
            f"Allowed columns: {list(DAILY_PANEL_COLUMNS.keys())}."
        )
    return selected


def _empty_sales_panel_df(columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({col: pd.Series([], dtype=DAILY_PANEL_COLUMNS[col]) for col in columns})


def _empty_forecasts_df(*, strict_columns: bool) -> pd.DataFrame:
    cols: dict[str, pd.Series] = {
        col: pd.Series([], dtype=dtype) for col, dtype in FORECAST_OUTPUT_SCHEMA.items()
    }
    if not strict_columns:
        cols["model_version"] = pd.Series([], dtype=STRING_DTYPE)
        cols["generated_at"] = pd.Series([], dtype=STRING_DTYPE)
    return pd.DataFrame(cols)


def _empty_snapshots_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.Series([], dtype="datetime64[us]"),
            "product_id": pd.Series([], dtype=STRING_DTYPE),
            "warehouse_id": pd.Series([], dtype=STRING_DTYPE),
            "on_hand": pd.Series([], dtype="object"),
            "reserved": pd.Series([], dtype="object"),
            "quarantined": pd.Series([], dtype="object"),
            "expired_non_sellable": pd.Series([], dtype="object"),
            "availability": pd.Series([], dtype="float64"),
        }
    )


def _empty_aggregates_df() -> pd.DataFrame:
    return pd.DataFrame({col: pd.Series([], dtype=dtype) for col, dtype in _AGGREGATE_COLUMNS.items()})


def _build_sales_column_series(rows: list[sqlite3.Row], col: str) -> object:
    if col == "date":
        return pd.to_datetime([r["date"] for r in rows], format="%Y-%m-%d").astype("datetime64[us]")
    if col in ("product_id", "warehouse_id", "category_id"):
        return pd.Series([r[col] for r in rows], dtype=STRING_DTYPE)
    if col in ("gross_sales_qty", "unit_price"):
        return pd.Series([float(r[col]) for r in rows], dtype="float64")
    if col in ("returned_qty", "net_sales_qty", "availability"):
        return pd.Series(
            [np.nan if r[col] is None else float(r[col]) for r in rows],
            dtype="float64",
        )
    if col == "stockout_flag":
        return pd.array(
            [pd.NA if r["stockout_flag"] is None else bool(r["stockout_flag"]) for r in rows],
            dtype="boolean",
        )
    if col in ("is_returns_observed", "is_inventory_observed"):
        return pd.array([bool(r[col]) for r in rows], dtype="boolean")
    raise ValueError(f"Unsupported sales panel column: {col!r}.")


def _prepare_panel_metadata(
    metadata: Mapping[str, Any] | None,
    *,
    defaults: Mapping[str, Any] | None = None,
) -> tuple[str | None, str | None, str]:
    """Merge metadata defaults with caller metadata while keeping ``CONTRACT_VERSION`` authoritative."""
    meta_payload: dict[str, Any] = dict(defaults) if defaults is not None else {}
    if metadata is not None:
        meta_payload.update(metadata)

    caller_cv = meta_payload.get("contract_version")
    if caller_cv is not None and str(caller_cv) != CONTRACT_VERSION:
        meta_payload["caller_contract_version"] = str(caller_cv)
    meta_payload["contract_version"] = CONTRACT_VERSION

    source = None if meta_payload.get("source") is None else str(meta_payload["source"])
    source_file = (
        None if meta_payload.get("source_file") is None else str(meta_payload["source_file"])
    )
    metadata_json = json.dumps(meta_payload, sort_keys=True, default=str)
    return source, source_file, metadata_json


def _resolve_panel_metadata(
    cursor: sqlite3.Cursor,
    ds_id: str,
    metadata: Mapping[str, Any] | None,
    *,
    defaults: Mapping[str, Any] | None = None,
    replace_dataset: bool,
) -> tuple[str | None, str | None, str]:
    """Resolve ``panel_runs`` provenance, preserving existing values on append.

    When appending (``replace_dataset=False``) to an existing ``dataset_id``, existing
    provenance (``source``, ``source_file``, and every ``metadata_json`` key such as
    ``currency`` or ``cleaning_report``) is kept and only overlaid with non-``None``
    values from ``defaults`` and ``metadata``. Fresh datasets and ``replace_dataset=True``
    use the new metadata verbatim.
    """
    if replace_dataset:
        return _prepare_panel_metadata(metadata, defaults=defaults)
    row = cursor.execute(
        "SELECT source, source_file, metadata_json FROM panel_runs WHERE dataset_id = ?",
        (ds_id,),
    ).fetchone()
    if row is None:
        return _prepare_panel_metadata(metadata, defaults=defaults)

    try:
        decoded = json.loads(row[2]) if row[2] else {}
    except (TypeError, ValueError):
        decoded = {}
    merged: dict[str, Any] = dict(decoded) if isinstance(decoded, dict) else {}
    if merged.get("source") is None and row[0] is not None:
        merged["source"] = row[0]
    if merged.get("source_file") is None and row[1] is not None:
        merged["source_file"] = row[1]
    for overlay in (defaults, metadata):
        if overlay is not None:
            merged.update({k: v for k, v in overlay.items() if v is not None})
    return _prepare_panel_metadata(merged)


def _sales_chunk_to_rows(chunk: pd.DataFrame, ds_id: str) -> list[tuple[object, ...]]:
    return [
        (
            ds_id,
            d_str,
            str(pid),
            str(wid),
            str(cid),
            float(gross),
            None if pd.isna(ret) else float(ret),
            None if pd.isna(net) else float(net),
            float(price),
            None if pd.isna(so) else int(bool(so)),
            None if pd.isna(avail) else float(avail),
            int(bool(ret_obs)),
            int(bool(inv_obs)),
        )
        for d_str, pid, wid, cid, gross, ret, net, price, so, avail, ret_obs, inv_obs in zip(
            chunk["date"].dt.strftime("%Y-%m-%d").tolist(),
            chunk["product_id"].tolist(),
            chunk["warehouse_id"].tolist(),
            chunk["category_id"].tolist(),
            chunk["gross_sales_qty"].tolist(),
            chunk["returned_qty"].tolist(),
            chunk["net_sales_qty"].tolist(),
            chunk["unit_price"].tolist(),
            chunk["stockout_flag"].tolist(),
            chunk["availability"].tolist(),
            chunk["is_returns_observed"].tolist(),
            chunk["is_inventory_observed"].tolist(),
            strict=True,
        )
    ]


class SyncoreDB:
    """SQLite persistence repository for Contract v0.3 panels, ERP tables, forecasts, and recommendations."""

    def __init__(self, db_path: Path | str) -> None:
        self._is_memory = is_memory_path(db_path)
        self.db_path = Path(":memory:") if self._is_memory else Path(db_path)
        self._memory_conn: sqlite3.Connection | None = None
        self._memory_lock: threading.RLock | None = None

        if self._is_memory:
            self._memory_lock = threading.RLock()
            self._memory_conn = connect_db(":memory:", check_same_thread=False)
            init_connection(self._memory_conn, is_memory=True)
        else:
            init_db(self.db_path)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Close any held connection (primarily for ``:memory:`` databases)."""
        if self._memory_lock is not None:
            with self._memory_lock:
                if self._memory_conn is not None:
                    self._memory_conn.close()
                    self._memory_conn = None
        elif self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            assert self._memory_lock is not None
            with self._memory_lock:
                if self._memory_conn is None:
                    raise RuntimeError("In-memory SyncoreDB connection is closed.")
                with self._memory_conn:
                    yield self._memory_conn
            return

        conn = connect_db(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @contextmanager
    def _read_connection(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            assert self._memory_lock is not None
            with self._memory_lock:
                if self._memory_conn is None:
                    raise RuntimeError("In-memory SyncoreDB connection is closed.")
                yield self._memory_conn
            return

        conn = connect_db(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # 1. Sales panel methods (Contract v0.3)
    # ------------------------------------------------------------------
    def save_sales_panel(
        self,
        df: pd.DataFrame,
        *,
        dataset_id: str = "default",
        metadata: Mapping[str, Any] | None = None,
        replace_dataset: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        """Validate a v0.3 daily sales panel and persist it atomically in bounded batches."""
        ds_id = _require_non_empty_str(dataset_id, "dataset_id")
        chunk_size = _validate_batch_size(batch_size)
        validated = validate_sales_df(df, strict_columns=True)

        now_iso = datetime.now(UTC).isoformat()

        insert_sql = """
            INSERT INTO daily_sales_panel (
                dataset_id, date, product_id, warehouse_id, category_id,
                gross_sales_qty, returned_qty, net_sales_qty, unit_price,
                stockout_flag, availability, is_returns_observed, is_inventory_observed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dataset_id, date, product_id, warehouse_id) DO UPDATE SET
                category_id = excluded.category_id,
                gross_sales_qty = excluded.gross_sales_qty,
                returned_qty = excluded.returned_qty,
                net_sales_qty = excluded.net_sales_qty,
                unit_price = excluded.unit_price,
                stockout_flag = excluded.stockout_flag,
                availability = excluded.availability,
                is_returns_observed = excluded.is_returns_observed,
                is_inventory_observed = excluded.is_inventory_observed
        """

        n_written = len(validated)
        with self._transaction() as conn:
            cursor = conn.cursor()
            source, source_file, metadata_json = _resolve_panel_metadata(
                cursor, ds_id, metadata, replace_dataset=replace_dataset
            )
            # Use ON CONFLICT DO UPDATE (never INSERT OR REPLACE) so ON DELETE CASCADE
            # on daily_sales_panel is NOT triggered during incremental upserts.
            cursor.execute(
                """
                INSERT INTO panel_runs (
                    dataset_id, contract_version, source, source_file,
                    row_count, updated_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    contract_version = excluded.contract_version,
                    source = excluded.source,
                    source_file = excluded.source_file,
                    updated_at = excluded.updated_at,
                    metadata_json = excluded.metadata_json
                """,
                (
                    ds_id,
                    CONTRACT_VERSION,
                    source,
                    source_file,
                    n_written,
                    now_iso,
                    metadata_json,
                ),
            )

            if replace_dataset:
                cursor.execute("DELETE FROM daily_sales_panel WHERE dataset_id = ?", (ds_id,))

            for start in range(0, n_written, chunk_size):
                chunk = validated.iloc[start : start + chunk_size]
                cursor.executemany(insert_sql, _sales_chunk_to_rows(chunk, ds_id))

            total_rows = int(
                cursor.execute(
                    "SELECT COUNT(*) FROM daily_sales_panel WHERE dataset_id = ?", (ds_id,)
                ).fetchone()[0]
            )
            cursor.execute(
                "UPDATE panel_runs SET row_count = ?, updated_at = ? WHERE dataset_id = ?",
                (total_rows, now_iso, ds_id),
            )

        return n_written

    def import_sales_parquet(
        self,
        parquet_path: Path | str,
        *,
        dataset_id: str = "default",
        metadata: Mapping[str, Any] | None = None,
        replace_dataset: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        """Stream a Contract v0.3 sales Parquet file into SQLite incrementally without loading the full panel."""
        ds_id = _require_non_empty_str(dataset_id, "dataset_id")
        chunk_size = _validate_batch_size(batch_size)
        path = Path(parquet_path)

        pf = pq.ParquetFile(path)
        if pf.metadata.num_rows == 0:
            raise ValueError(f"Parquet file is empty (0 rows): {path}")

        parquet_meta = read_sales_parquet_metadata(path)
        now_iso = datetime.now(UTC).isoformat()

        # Plain INSERT (without ON CONFLICT DO UPDATE) ensures duplicate primary keys
        # across Parquet batches raise sqlite3.IntegrityError and roll back atomically.
        insert_sql = """
            INSERT INTO daily_sales_panel (
                dataset_id, date, product_id, warehouse_id, category_id,
                gross_sales_qty, returned_qty, net_sales_qty, unit_price,
                stockout_flag, availability, is_returns_observed, is_inventory_observed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        n_written = 0
        with self._transaction() as conn:
            cursor = conn.cursor()
            source, source_file, metadata_json = _resolve_panel_metadata(
                cursor,
                ds_id,
                metadata,
                defaults=parquet_meta,
                replace_dataset=replace_dataset,
            )
            cursor.execute(
                """
                INSERT INTO panel_runs (
                    dataset_id, contract_version, source, source_file,
                    row_count, updated_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    contract_version = excluded.contract_version,
                    source = excluded.source,
                    source_file = excluded.source_file,
                    updated_at = excluded.updated_at,
                    metadata_json = excluded.metadata_json
                """,
                (
                    ds_id,
                    CONTRACT_VERSION,
                    source,
                    source_file,
                    0,
                    now_iso,
                    metadata_json,
                ),
            )

            if replace_dataset:
                cursor.execute("DELETE FROM daily_sales_panel WHERE dataset_id = ?", (ds_id,))

            for record_batch in pf.iter_batches(batch_size=chunk_size):
                batch_df = record_batch.to_pandas()
                if batch_df.empty:
                    continue
                validated = validate_sales_df(batch_df, strict_columns=True)
                cursor.executemany(insert_sql, _sales_chunk_to_rows(validated, ds_id))
                n_written += len(validated)

            if n_written == 0:
                raise ValueError(f"Parquet file is empty (0 rows): {path}")

            total_rows = int(
                cursor.execute(
                    "SELECT COUNT(*) FROM daily_sales_panel WHERE dataset_id = ?", (ds_id,)
                ).fetchone()[0]
            )
            cursor.execute(
                "UPDATE panel_runs SET row_count = ?, updated_at = ? WHERE dataset_id = ?",
                (total_rows, now_iso, ds_id),
            )

        return n_written

    def load_sales_panel(
        self,
        *,
        dataset_id: str = "default",
        product_id: str | None = None,
        warehouse_id: str | None = None,
        start_date: date | str | None = None,
        end_date: date | str | None = None,
        columns: Sequence[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
        validate: bool = False,
        strict_columns: bool = True,
    ) -> pd.DataFrame:
        """Query a stored daily sales panel, restoring exact v0.3 dtypes and nullability."""
        ds_id = _require_non_empty_str(dataset_id, "dataset_id")
        selected_cols = _validate_selected_sales_columns(columns)
        is_full_schema = set(selected_cols) == _SALES_PANEL_ALLOWLIST
        if validate and not is_full_schema:
            missing_cols = [c for c in DAILY_PANEL_COLUMNS if c not in selected_cols]
            raise ValueError(
                "validate=True requires all 12 Contract v0.3 sales panel columns; "
                f"missing columns: {missing_cols}. Pass validate=False for partial projections."
            )
        start_iso = _format_date_filter(start_date, "start_date")
        end_iso = _format_date_filter(end_date, "end_date")
        limit_sql, limit_params = _build_query_limit_offset_sql(limit, offset)

        clauses = ["dataset_id = ?"]
        params: list[object] = [ds_id]
        if product_id is not None:
            clauses.append("product_id = ?")
            params.append(str(product_id))
        if warehouse_id is not None:
            clauses.append("warehouse_id = ?")
            params.append(str(warehouse_id))
        if start_iso is not None:
            clauses.append("date >= ?")
            params.append(start_iso)
        if end_iso is not None:
            clauses.append("date <= ?")
            params.append(end_iso)

        select_sql = ", ".join(selected_cols)
        sql = (
            f"SELECT {select_sql} "
            "FROM daily_sales_panel "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY date ASC, product_id ASC, warehouse_id ASC"
            f"{limit_sql}"
        )
        with self._read_connection() as conn:
            rows = conn.execute(sql, [*params, *limit_params]).fetchall()

        rows, truncated = _finalize_truncated_rows(
            rows, limit=limit, method_name="load_sales_panel"
        )
        if not rows:
            df = _empty_sales_panel_df(selected_cols)
        else:
            df = pd.DataFrame({col: _build_sales_column_series(rows, col) for col in selected_cols})
            if validate:
                df = validate_sales_df(df, strict_columns=strict_columns)
        df.attrs["truncated"] = truncated
        df.attrs["limit"] = limit
        return df

    def query_sales_aggregates(
        self,
        *,
        dataset_id: str = "default",
        freq: str = "W",
        product_id: str | None = None,
        warehouse_id: str | None = None,
        start_date: date | str | None = None,
        end_date: date | str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> pd.DataFrame:
        """Aggregate daily sales panel directly in SQL by weekly (Monday-anchored) or monthly period."""
        ds_id = _require_non_empty_str(dataset_id, "dataset_id")
        if freq == "W":
            period_expr = "date(date, '-6 days', 'weekday 1')"
        elif freq == "M":
            period_expr = "strftime('%Y-%m-01', date)"
        else:
            raise ValueError(f"Unsupported freq {freq!r}; expected 'W' or 'M'.")

        start_iso = _format_date_filter(start_date, "start_date")
        end_iso = _format_date_filter(end_date, "end_date")
        limit_sql, limit_params = _build_query_limit_offset_sql(limit, offset)

        clauses = ["dataset_id = ?"]
        params: list[object] = [ds_id]
        if product_id is not None:
            clauses.append("product_id = ?")
            params.append(str(product_id))
        if warehouse_id is not None:
            clauses.append("warehouse_id = ?")
            params.append(str(warehouse_id))
        if start_iso is not None:
            clauses.append("date >= ?")
            params.append(start_iso)
        if end_iso is not None:
            clauses.append("date <= ?")
            params.append(end_iso)

        sql = (
            f"SELECT {period_expr} AS period_start, "
            "product_id, "
            "warehouse_id, "
            "COUNT(*) AS n_days, "
            "SUM(is_returns_observed) AS returns_observed_days, "
            "SUM(is_inventory_observed) AS inventory_observed_days, "
            "SUM(gross_sales_qty) AS total_gross_sales_qty, "
            "CASE WHEN SUM(is_returns_observed) = COUNT(*) THEN SUM(returned_qty) ELSE NULL END "
            "AS total_returned_qty, "
            "CASE WHEN SUM(is_returns_observed) = COUNT(*) THEN SUM(net_sales_qty) ELSE NULL END "
            "AS total_net_sales_qty, "
            "AVG(unit_price) AS avg_unit_price, "
            "CASE WHEN SUM(is_inventory_observed) = COUNT(*) THEN SUM(stockout_flag) ELSE NULL END "
            "AS stockout_days "
            "FROM daily_sales_panel "
            f"WHERE {' AND '.join(clauses)} "
            "GROUP BY product_id, warehouse_id, period_start "
            "ORDER BY period_start ASC, product_id ASC, warehouse_id ASC"
            f"{limit_sql}"
        )
        with self._read_connection() as conn:
            rows = conn.execute(sql, [*params, *limit_params]).fetchall()

        rows, truncated = _finalize_truncated_rows(
            rows, limit=limit, method_name="query_sales_aggregates"
        )
        if not rows:
            df = _empty_aggregates_df()
        else:
            df = pd.DataFrame(
                {
                    "period_start": pd.to_datetime(
                        [r["period_start"] for r in rows], format="%Y-%m-%d"
                    ).astype("datetime64[us]"),
                    "product_id": pd.Series([r["product_id"] for r in rows], dtype=STRING_DTYPE),
                    "warehouse_id": pd.Series(
                        [r["warehouse_id"] for r in rows], dtype=STRING_DTYPE
                    ),
                    "n_days": pd.Series([int(r["n_days"]) for r in rows], dtype="int64"),
                    "returns_observed_days": pd.Series(
                        [int(r["returns_observed_days"]) for r in rows], dtype="int64"
                    ),
                    "inventory_observed_days": pd.Series(
                        [int(r["inventory_observed_days"]) for r in rows], dtype="int64"
                    ),
                    "total_gross_sales_qty": pd.Series(
                        [float(r["total_gross_sales_qty"]) for r in rows], dtype="float64"
                    ),
                    "total_returned_qty": pd.Series(
                        [
                            np.nan
                            if r["total_returned_qty"] is None
                            else float(r["total_returned_qty"])
                            for r in rows
                        ],
                        dtype="float64",
                    ),
                    "total_net_sales_qty": pd.Series(
                        [
                            np.nan
                            if r["total_net_sales_qty"] is None
                            else float(r["total_net_sales_qty"])
                            for r in rows
                        ],
                        dtype="float64",
                    ),
                    "avg_unit_price": pd.Series(
                        [float(r["avg_unit_price"]) for r in rows], dtype="float64"
                    ),
                    "stockout_days": pd.array(
                        [
                            pd.NA if r["stockout_days"] is None else int(r["stockout_days"])
                            for r in rows
                        ],
                        dtype="Int64",
                    ),
                }
            )
        df.attrs["truncated"] = truncated
        df.attrs["limit"] = limit
        return df

    def get_panel_metadata(self, dataset_id: str = "default") -> dict[str, Any]:
        """Return stored provenance metadata for ``dataset_id``."""
        ds_id = _require_non_empty_str(dataset_id, "dataset_id")
        with self._read_connection() as conn:
            row = conn.execute(
                """
                SELECT dataset_id, contract_version, source, source_file,
                       row_count, updated_at, metadata_json
                FROM panel_runs
                WHERE dataset_id = ?
                """,
                (ds_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"No panel dataset found for dataset_id={dataset_id!r}.")
        decoded = json.loads(row["metadata_json"])
        result: dict[str, Any] = dict(decoded) if isinstance(decoded, dict) else {}
        result["dataset_id"] = row["dataset_id"]
        result["contract_version"] = row["contract_version"]
        if row["source"] is not None:
            result["source"] = row["source"]
        if row["source_file"] is not None:
            result["source_file"] = row["source_file"]
        result["row_count"] = int(row["row_count"])
        result["updated_at"] = row["updated_at"]
        return result

    def list_datasets(self) -> list[str]:
        """Return all stored sales panel ``dataset_id`` values in sorted order."""
        with self._read_connection() as conn:
            rows = conn.execute(
                "SELECT dataset_id FROM panel_runs ORDER BY dataset_id ASC"
            ).fetchall()
        return [row["dataset_id"] for row in rows]

    # ------------------------------------------------------------------
    # 2. ERP table methods
    # ------------------------------------------------------------------
    def save_inventory_snapshots(
        self,
        df: pd.DataFrame,
        *,
        replace: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        """Validate and persist ERP inventory snapshots with exact 4-decimal TEXT quantities."""
        chunk_size = _validate_batch_size(batch_size)
        records = validate_inventory_snapshots_df(df, validate_availability=True)

        row_iter = (
            (
                rec.date.isoformat(),
                rec.product_id,
                rec.warehouse_id,
                str(rec.snapshot.on_hand),
                str(rec.snapshot.reserved),
                str(rec.snapshot.quarantined),
                str(rec.snapshot.expired_non_sellable),
                rec.availability,
            )
            for rec in records
        )

        insert_sql = """
            INSERT INTO inventory_snapshots (
                date, product_id, warehouse_id, on_hand, reserved,
                quarantined, expired_non_sellable, availability
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(date, product_id, warehouse_id) DO UPDATE SET
                on_hand = excluded.on_hand,
                reserved = excluded.reserved,
                quarantined = excluded.quarantined,
                expired_non_sellable = excluded.expired_non_sellable,
                availability = excluded.availability
        """

        with self._transaction() as conn:
            cursor = conn.cursor()
            if replace:
                cursor.execute("DELETE FROM inventory_snapshots")
            for batch in _iter_batches(row_iter, chunk_size):
                cursor.executemany(insert_sql, batch)
        return len(records)

    def save_item_policies(
        self,
        df: pd.DataFrame,
        *,
        replace: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        """Validate via :func:`validate_item_policies_df` and persist item policies."""
        chunk_size = _validate_batch_size(batch_size)
        policies = validate_item_policies_df(df)

        row_iter = (
            (
                pid,
                wid,
                str(rec.static_lead_time_days),
                rec.params.supplier_id,
                str(rec.params.pack_size),
                str(rec.params.min_order_qty),
                None if rec.params.max_order_qty is None else str(rec.params.max_order_qty),
                None if rec.params.min_target_stock is None else str(rec.params.min_target_stock),
                None if rec.params.max_target_stock is None else str(rec.params.max_target_stock),
                str(rec.params.review_period_days),
                None if rec.params.unit_cost is None else str(rec.params.unit_cost),
                rec.params.currency,
            )
            for (pid, wid), rec in policies.items()
        )

        insert_sql = """
            INSERT INTO item_policies (
                product_id, warehouse_id, static_lead_time_days, supplier_id,
                pack_size, min_order_qty, max_order_qty, min_target_stock,
                max_target_stock, review_period_days, unit_cost, currency
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(product_id, warehouse_id) DO UPDATE SET
                static_lead_time_days = excluded.static_lead_time_days,
                supplier_id = excluded.supplier_id,
                pack_size = excluded.pack_size,
                min_order_qty = excluded.min_order_qty,
                max_order_qty = excluded.max_order_qty,
                min_target_stock = excluded.min_target_stock,
                max_target_stock = excluded.max_target_stock,
                review_period_days = excluded.review_period_days,
                unit_cost = excluded.unit_cost,
                currency = excluded.currency
        """

        with self._transaction() as conn:
            cursor = conn.cursor()
            if replace:
                cursor.execute("DELETE FROM item_policies")
            for batch in _iter_batches(row_iter, chunk_size):
                cursor.executemany(insert_sql, batch)
        return len(policies)

    def save_stock_movements(
        self,
        df: pd.DataFrame,
        *,
        replace: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
        on_conflict: Literal["ignore", "update", "error"] = "ignore",
    ) -> int:
        """Validate and persist stock movements with explicit natural-key conflict handling."""
        mode = _validate_on_conflict(on_conflict)
        chunk_size = _validate_batch_size(batch_size)
        records = validate_stock_movements_df(df)

        row_iter = (
            (
                rec.event_date.isoformat(),
                rec.product_id,
                rec.warehouse_id,
                rec.event_type,
                str(rec.quantity),
                rec.reference,
            )
            for rec in records
        )

        base_insert = """
            INSERT INTO stock_movements (
                event_date, product_id, warehouse_id, event_type, quantity, reference
            ) VALUES (?, ?, ?, ?, ?, ?)
        """
        if mode == "ignore":
            insert_sql = (
                base_insert
                + " ON CONFLICT (event_date, product_id, warehouse_id, event_type, reference)"
                + " DO NOTHING"
            )
        elif mode == "update":
            insert_sql = (
                base_insert
                + " ON CONFLICT (event_date, product_id, warehouse_id, event_type, reference)"
                + " DO UPDATE SET quantity = excluded.quantity"
            )
        else:
            insert_sql = base_insert

        with self._transaction() as conn:
            cursor = conn.cursor()
            if replace:
                cursor.execute("DELETE FROM stock_movements")
            changes_before = conn.total_changes
            for batch in _iter_batches(row_iter, chunk_size):
                cursor.executemany(insert_sql, batch)
            affected = conn.total_changes - changes_before

        if mode == "ignore":
            skipped = len(records) - affected
            if skipped > 0:
                warnings.warn(
                    f"save_stock_movements skipped {skipped} duplicate row(s) under "
                    "on_conflict='ignore'; pass on_conflict='update' for corrected re-imports.",
                    UserWarning,
                    stacklevel=2,
                )
        return int(affected)

    def save_grn_history(
        self,
        df: pd.DataFrame,
        *,
        replace: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
        on_conflict: Literal["ignore", "update", "error"] = "ignore",
    ) -> int:
        """Validate and persist GRN history with explicit natural-key conflict handling."""
        mode = _validate_on_conflict(on_conflict)
        chunk_size = _validate_batch_size(batch_size)
        records = validate_grn_history_df(df, require_grn_reference=True)

        row_iter = (
            (
                rec.grn_reference,
                rec.po_date.isoformat(),
                rec.grn_date.isoformat(),
                rec.product_id,
                rec.warehouse_id,
                rec.supplier_id,
                None if rec.quantity is None else str(rec.quantity),
            )
            for rec in records
        )

        base_insert = """
            INSERT INTO grn_history (
                grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id, quantity
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        if mode == "ignore":
            insert_sql = (
                base_insert
                + " ON CONFLICT (grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id)"
                + " DO NOTHING"
            )
        elif mode == "update":
            insert_sql = (
                base_insert
                + " ON CONFLICT (grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id)"
                + " DO UPDATE SET quantity = excluded.quantity"
            )
        else:
            insert_sql = base_insert

        with self._transaction() as conn:
            cursor = conn.cursor()
            if replace:
                cursor.execute("DELETE FROM grn_history")
            changes_before = conn.total_changes
            for batch in _iter_batches(row_iter, chunk_size):
                cursor.executemany(insert_sql, batch)
            affected = conn.total_changes - changes_before

        if mode == "ignore":
            skipped = len(records) - affected
            if skipped > 0:
                warnings.warn(
                    f"save_grn_history skipped {skipped} duplicate row(s) under "
                    "on_conflict='ignore'; pass on_conflict='update' for corrected re-imports.",
                    UserWarning,
                    stacklevel=2,
                )
        return int(affected)

    def load_inventory_snapshots(
        self,
        *,
        product_id: str | None = None,
        warehouse_id: str | None = None,
        start_date: date | str | None = None,
        end_date: date | str | None = None,
    ) -> pd.DataFrame:
        """Load stored ERP inventory snapshots with exact ``Decimal`` quantities and string IDs."""
        start_iso = _format_date_filter(start_date, "start_date")
        end_iso = _format_date_filter(end_date, "end_date")

        clauses: list[str] = []
        params: list[object] = []
        if product_id is not None:
            clauses.append("product_id = ?")
            params.append(str(product_id))
        if warehouse_id is not None:
            clauses.append("warehouse_id = ?")
            params.append(str(warehouse_id))
        if start_iso is not None:
            clauses.append("date >= ?")
            params.append(start_iso)
        if end_iso is not None:
            clauses.append("date <= ?")
            params.append(end_iso)

        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        sql = (
            "SELECT date, product_id, warehouse_id, on_hand, reserved, "
            "quarantined, expired_non_sellable, availability "
            f"FROM inventory_snapshots {where_sql}"
            "ORDER BY date ASC, product_id ASC, warehouse_id ASC"
        )
        with self._read_connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return _empty_snapshots_df()

        return pd.DataFrame(
            {
                "date": pd.to_datetime(
                    [r["date"] for r in rows], format="%Y-%m-%d"
                ).astype("datetime64[us]"),
                "product_id": pd.Series([r["product_id"] for r in rows], dtype=STRING_DTYPE),
                "warehouse_id": pd.Series([r["warehouse_id"] for r in rows], dtype=STRING_DTYPE),
                "on_hand": pd.Series([q4(r["on_hand"]) for r in rows], dtype="object"),
                "reserved": pd.Series([q4(r["reserved"]) for r in rows], dtype="object"),
                "quarantined": pd.Series([q4(r["quarantined"]) for r in rows], dtype="object"),
                "expired_non_sellable": pd.Series(
                    [q4(r["expired_non_sellable"]) for r in rows], dtype="object"
                ),
                "availability": pd.Series(
                    [np.nan if r["availability"] is None else float(r["availability"]) for r in rows],
                    dtype="float64",
                ),
            }
        )

    def as_erp_provider(self) -> SQLiteERPAdapter:
        """Return a :class:`SQLiteERPAdapter` querying this database directly."""
        if self._is_memory:
            assert self._memory_lock is not None
            with self._memory_lock:
                if self._memory_conn is None:
                    raise RuntimeError("In-memory SyncoreDB connection is closed.")
                return SQLiteERPAdapter(
                    ":memory:",
                    connection=self._memory_conn,
                    lock=self._memory_lock,
                )
        return SQLiteERPAdapter(self.db_path)

    # ------------------------------------------------------------------
    # 3. Run metadata, Forecast & Recommendation methods
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_run_dict(row: sqlite3.Row) -> dict[str, Any]:
        raw_params_json = row["params_json"]
        decoded_params = None if raw_params_json is None else json.loads(raw_params_json)
        return {
            "run_id": row["run_id"],
            "created_at": row["created_at"],
            "model_version": row["model_version"],
            "params_json": raw_params_json,
            "params": decoded_params,
            "dataset_id": row["dataset_id"],
            "notes": row["notes"],
        }

    def create_run(
        self,
        run_id: str,
        *,
        model_version: str | None = None,
        params: Mapping[str, Any] | None = None,
        params_json: str | None = None,
        dataset_id: str | None = None,
        notes: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Register a forecast/recommendation run in the ``runs`` metadata table."""
        r_id = _require_non_empty_str(run_id, "run_id")
        if params is not None and params_json is not None:
            raise ValueError("Provide either 'params' or 'params_json', not both.")

        serialized_params: str | None
        if params is not None:
            serialized_params = json.dumps(dict(params), sort_keys=True, default=str)
        elif params_json is not None:
            if not isinstance(params_json, str):
                raise TypeError("params_json must be a JSON string or None.")
            json.loads(params_json)  # validate JSON syntax
            serialized_params = params_json
        else:
            serialized_params = None

        ds_id = None if dataset_id is None else _require_non_empty_str(dataset_id, "dataset_id")
        mv = None if model_version is None else str(model_version)
        note_str = None if notes is None else str(notes)
        if created_at is None:
            ts_str = datetime.now(UTC).isoformat()
        else:
            ts_str = _require_non_empty_str(
                _format_optional_timestamp(created_at) or "", "created_at"
            )

        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, created_at, model_version, params_json, dataset_id, notes
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (r_id, ts_str, mv, serialized_params, ds_id, note_str),
            )
            row = conn.execute(
                """
                SELECT run_id, created_at, model_version, params_json, dataset_id, notes
                FROM runs
                WHERE run_id = ?
                """,
                (r_id,),
            ).fetchone()
        assert row is not None
        return self._row_to_run_dict(row)

    def get_run(self, run_id: str) -> dict[str, Any]:
        """Return stored run metadata for ``run_id`` (raises ``KeyError`` if absent)."""
        r_id = _require_non_empty_str(run_id, "run_id")
        with self._read_connection() as conn:
            row = conn.execute(
                """
                SELECT run_id, created_at, model_version, params_json, dataset_id, notes
                FROM runs
                WHERE run_id = ?
                """,
                (r_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"No run found for run_id={run_id!r}.")
        return self._row_to_run_dict(row)

    def list_runs(
        self,
        *,
        dataset_id: str | None = None,
        model_version: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List registered runs ordered newest-first by ``(created_at DESC, run_id ASC)``."""
        limit_sql, limit_params = _build_query_limit_offset_sql(limit, offset)
        clauses: list[str] = []
        params: list[object] = []
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(str(dataset_id))
        if model_version is not None:
            clauses.append("model_version = ?")
            params.append(str(model_version))

        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        sql = (
            "SELECT run_id, created_at, model_version, params_json, dataset_id, notes "
            f"FROM runs {where_sql}"
            "ORDER BY created_at DESC, run_id ASC"
            f"{limit_sql}"
        )
        with self._read_connection() as conn:
            rows = conn.execute(sql, [*params, *limit_params]).fetchall()
        rows, _ = _finalize_truncated_rows(rows, limit=limit, method_name="list_runs")
        return [self._row_to_run_dict(row) for row in rows]

    def save_forecasts(
        self,
        df: pd.DataFrame,
        *,
        run_id: str = "default",
        model_version: str | None = None,
        generated_at: str | None = None,
        replace_run: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        """Validate against :data:`FORECAST_OUTPUT_SCHEMA` and persist forecast rows in batches."""
        r_id = _require_non_empty_str(run_id, "run_id")
        chunk_size = _validate_batch_size(batch_size)
        validated = validate_forecast_df(df, strict_columns=False)

        if "run_id" in validated.columns:
            row_run_ids = validated["run_id"].tolist()
            bad_run_ids = sorted(
                {
                    "<null>" if is_null_scalar(v) else repr(v)
                    for v in row_run_ids
                    if is_null_scalar(v) or str(v) != r_id
                }
            )
            if bad_run_ids:
                raise ValueError(
                    f"df contains a 'run_id' column whose values {bad_run_ids[:5]} do not "
                    f"match run_id={r_id!r}; pass the matching run_id parameter or drop "
                    "the 'run_id' column."
                )

        has_mv_col = "model_version" in validated.columns
        has_ga_col = "generated_at" in validated.columns
        explicit_ga: str | None = None
        if generated_at is not None:
            explicit_ga = _format_optional_timestamp(generated_at)
            if explicit_ga is None or not explicit_ga.strip():
                raise ValueError("generated_at must be a non-empty timestamp string or None.")
        if has_ga_col:
            blank_ga = [
                v
                for v in validated["generated_at"].tolist()
                if not is_null_scalar(v) and not str(v).strip()
            ]
            if blank_ga:
                raise ValueError(
                    f"df column 'generated_at' contains {len(blank_ga)} blank/whitespace-only "
                    "value(s); use a timestamp string or null."
                )

        run_model_version: str | None = None
        if model_version is not None:
            run_model_version = str(model_version)
        elif has_mv_col:
            distinct_mv = {
                str(v).strip()
                for v in validated["model_version"].tolist()
                if not is_null_scalar(v) and str(v).strip()
            }
            if len(distinct_mv) == 1:
                run_model_version = next(iter(distinct_mv))
        now_iso = datetime.now(UTC).isoformat()

        insert_sql = """
            INSERT INTO forecasts (
                run_id, date, product_id, warehouse_id, predicted_demand,
                lower_bound, upper_bound, reorder_point, is_anomaly,
                model_version, generated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, date, product_id, warehouse_id) DO UPDATE SET
                predicted_demand = excluded.predicted_demand,
                lower_bound = excluded.lower_bound,
                upper_bound = excluded.upper_bound,
                reorder_point = excluded.reorder_point,
                is_anomaly = excluded.is_anomaly,
                model_version = excluded.model_version,
                generated_at = excluded.generated_at
        """

        n_written = len(validated)
        with self._transaction() as conn:
            cursor = conn.cursor()
            # Backward-compatible placeholder registration for callers not calling create_run first.
            cursor.execute(
                """
                INSERT OR IGNORE INTO runs (
                    run_id, created_at, model_version, params_json, dataset_id, notes
                ) VALUES (?, ?, ?, NULL, NULL, NULL)
                """,
                (
                    r_id,
                    explicit_ga if explicit_ga is not None else now_iso,
                    run_model_version,
                ),
            )
            if replace_run:
                cursor.execute("DELETE FROM forecasts WHERE run_id = ?", (r_id,))
            for start in range(0, n_written, chunk_size):
                chunk = validated.iloc[start : start + chunk_size]
                mv_vals = chunk["model_version"].tolist() if has_mv_col else [None] * len(chunk)
                ga_vals = chunk["generated_at"].tolist() if has_ga_col else [None] * len(chunk)
                batch = [
                    (
                        r_id,
                        d_str,
                        str(pid),
                        str(wid),
                        float(pred),
                        float(lb),
                        float(ub),
                        float(rop),
                        int(bool(anom)),
                        (
                            str(model_version)
                            if model_version is not None
                            else (None if is_null_scalar(row_mv) else str(row_mv))
                        ),
                        (
                            explicit_ga
                            if explicit_ga is not None
                            else _format_optional_timestamp(row_ga)
                        ),
                    )
                    for d_str, pid, wid, pred, lb, ub, rop, anom, row_mv, row_ga in zip(
                        chunk["date"].dt.strftime("%Y-%m-%d").tolist(),
                        chunk["product_id"].tolist(),
                        chunk["warehouse_id"].tolist(),
                        chunk["predicted_demand"].tolist(),
                        chunk["lower_bound"].tolist(),
                        chunk["upper_bound"].tolist(),
                        chunk["reorder_point"].tolist(),
                        chunk["is_anomaly"].tolist(),
                        mv_vals,
                        ga_vals,
                        strict=True,
                    )
                ]
                cursor.executemany(insert_sql, batch)
        return n_written

    def load_forecasts(
        self,
        *,
        run_id: str = "default",
        product_id: str | None = None,
        warehouse_id: str | None = None,
        start_date: date | str | None = None,
        end_date: date | str | None = None,
        limit: int | None = None,
        offset: int = 0,
        strict_columns: bool = True,
    ) -> pd.DataFrame:
        """Query stored forecasts, restoring exact :data:`FORECAST_OUTPUT_SCHEMA` dtypes."""
        r_id = _require_non_empty_str(run_id, "run_id")
        start_iso = _format_date_filter(start_date, "start_date")
        end_iso = _format_date_filter(end_date, "end_date")
        limit_sql, limit_params = _build_query_limit_offset_sql(limit, offset)

        clauses = ["run_id = ?"]
        params: list[object] = [r_id]
        if product_id is not None:
            clauses.append("product_id = ?")
            params.append(str(product_id))
        if warehouse_id is not None:
            clauses.append("warehouse_id = ?")
            params.append(str(warehouse_id))
        if start_iso is not None:
            clauses.append("date >= ?")
            params.append(start_iso)
        if end_iso is not None:
            clauses.append("date <= ?")
            params.append(end_iso)

        sql = (
            "SELECT date, product_id, warehouse_id, predicted_demand, "
            "lower_bound, upper_bound, reorder_point, is_anomaly, "
            "model_version, generated_at "
            "FROM forecasts "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY date ASC, product_id ASC, warehouse_id ASC"
            f"{limit_sql}"
        )
        with self._read_connection() as conn:
            rows = conn.execute(sql, [*params, *limit_params]).fetchall()

        rows, truncated = _finalize_truncated_rows(
            rows, limit=limit, method_name="load_forecasts"
        )
        if not rows:
            df = _empty_forecasts_df(strict_columns=strict_columns)
        else:
            data: dict[str, object] = {
                "date": pd.to_datetime(
                    [r["date"] for r in rows], format="%Y-%m-%d"
                ).astype("datetime64[us]"),
                "product_id": pd.Series([r["product_id"] for r in rows], dtype=STRING_DTYPE),
                "warehouse_id": pd.Series([r["warehouse_id"] for r in rows], dtype=STRING_DTYPE),
                "predicted_demand": pd.Series(
                    [float(r["predicted_demand"]) for r in rows], dtype="float64"
                ),
                "lower_bound": pd.Series(
                    [float(r["lower_bound"]) for r in rows], dtype="float64"
                ),
                "upper_bound": pd.Series(
                    [float(r["upper_bound"]) for r in rows], dtype="float64"
                ),
                "reorder_point": pd.Series(
                    [float(r["reorder_point"]) for r in rows], dtype="float64"
                ),
                "is_anomaly": pd.Series([bool(r["is_anomaly"]) for r in rows], dtype="bool"),
            }
            if not strict_columns:
                data["model_version"] = pd.Series(
                    [pd.NA if r["model_version"] is None else r["model_version"] for r in rows],
                    dtype=STRING_DTYPE,
                )
                data["generated_at"] = pd.Series(
                    [pd.NA if r["generated_at"] is None else r["generated_at"] for r in rows],
                    dtype=STRING_DTYPE,
                )

            df = validate_forecast_df(pd.DataFrame(data), strict_columns=strict_columns)
        df.attrs["truncated"] = truncated
        df.attrs["limit"] = limit
        return df

    def save_recommendations(
        self,
        recommendations: Iterable[Recommendation],
        *,
        run_id: str = "default",
        replace_run: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        """Persist :class:`Recommendation` records atomically with full JSON payloads.

        ``recommendations`` may be any iterable (including a generator); it is fully
        materialized and validated BEFORE the write transaction opens, so a
        ``replace_run=True`` delete can never run against a half-consumed input.
        """
        r_id = _require_non_empty_str(run_id, "run_id")
        chunk_size = _validate_batch_size(batch_size)
        recommendations = list(recommendations)
        now_iso = datetime.now(UTC).isoformat()

        seen_keys: set[tuple[str, str, str]] = set()
        for idx, rec in enumerate(recommendations):
            if not isinstance(rec, Recommendation):
                raise TypeError(
                    f"recommendations[{idx}] must be a Recommendation, got {type(rec).__name__}."
                )
            start_iso = rec.start_date.isoformat()
            key = (rec.item_id, rec.warehouse_id, start_iso)
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate recommendation key (item_id={rec.item_id!r}, "
                    f"warehouse_id={rec.warehouse_id!r}, start_date={start_iso!r}) in batch."
                )
            seen_keys.add(key)

        row_iter = (
            (
                r_id,
                rec.item_id,
                rec.warehouse_id,
                rec.start_date.isoformat(),
                rec.review_state,
                rec.risk_level,
                str(q4(rec.suggested_order_quantity)),
                str(q4(rec.available_to_sell)),
                str(q4(rec.inventory_position)),
                str(q4(rec.reorder_point)),
                str(q4(rec.target_stock)),
                None if rec.days_of_cover is None else str(q4(rec.days_of_cover)),
                None if rec.first_stockout_date is None else rec.first_stockout_date.isoformat(),
                str(q4(rec.lead_time_days)),
                rec.lead_time_source,
                rec.lead_time_confidence,
                (
                    None
                    if rec.estimated_order_value is None
                    else str(q4(rec.estimated_order_value))
                ),
                json.dumps(list(rec.reason_codes)),
                json.dumps(rec.as_dict(), sort_keys=True),
                now_iso,
            )
            for rec in recommendations
        )

        insert_sql = """
            INSERT INTO recommendations (
                run_id, item_id, warehouse_id, start_date, review_state,
                risk_level, suggested_order_quantity, available_to_sell,
                inventory_position, reorder_point, target_stock,
                days_of_cover, first_stockout_date, lead_time_days,
                lead_time_source, lead_time_confidence, estimated_order_value,
                reason_codes_json, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, item_id, warehouse_id, start_date) DO UPDATE SET
                review_state = excluded.review_state,
                risk_level = excluded.risk_level,
                suggested_order_quantity = excluded.suggested_order_quantity,
                available_to_sell = excluded.available_to_sell,
                inventory_position = excluded.inventory_position,
                reorder_point = excluded.reorder_point,
                target_stock = excluded.target_stock,
                days_of_cover = excluded.days_of_cover,
                first_stockout_date = excluded.first_stockout_date,
                lead_time_days = excluded.lead_time_days,
                lead_time_source = excluded.lead_time_source,
                lead_time_confidence = excluded.lead_time_confidence,
                estimated_order_value = excluded.estimated_order_value,
                reason_codes_json = excluded.reason_codes_json,
                payload_json = excluded.payload_json,
                created_at = excluded.created_at
        """

        with self._transaction() as conn:
            cursor = conn.cursor()
            # Backward-compatible placeholder registration for callers not calling create_run first.
            cursor.execute(
                """
                INSERT OR IGNORE INTO runs (
                    run_id, created_at, model_version, params_json, dataset_id, notes
                ) VALUES (?, ?, NULL, NULL, NULL, NULL)
                """,
                (r_id, now_iso),
            )
            if replace_run:
                cursor.execute("DELETE FROM recommendations WHERE run_id = ?", (r_id,))
            for batch in _iter_batches(row_iter, chunk_size):
                cursor.executemany(insert_sql, batch)
        return len(recommendations)

    def load_recommendations(
        self,
        *,
        run_id: str = "default",
        item_id: str | None = None,
        warehouse_id: str | None = None,
        risk_level: str | None = None,
        start_date: date | str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Load decoded recommendation payloads ordered by ``(start_date, warehouse_id, item_id)``."""
        r_id = _require_non_empty_str(run_id, "run_id")
        start_iso = _format_date_filter(start_date, "start_date")
        limit_sql, limit_params = _build_query_limit_offset_sql(limit, offset)

        clauses = ["run_id = ?"]
        params: list[object] = [r_id]
        if item_id is not None:
            clauses.append("item_id = ?")
            params.append(str(item_id))
        if warehouse_id is not None:
            clauses.append("warehouse_id = ?")
            params.append(str(warehouse_id))
        if risk_level is not None:
            clauses.append("risk_level = ?")
            params.append(str(risk_level))
        if start_iso is not None:
            clauses.append("start_date >= ?")
            params.append(start_iso)

        sql = (
            "SELECT payload_json FROM recommendations "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY start_date ASC, warehouse_id ASC, item_id ASC"
            f"{limit_sql}"
        )
        with self._read_connection() as conn:
            rows = conn.execute(sql, [*params, *limit_params]).fetchall()
        rows, _ = _finalize_truncated_rows(
            rows, limit=limit, method_name="load_recommendations"
        )
        return [json.loads(row["payload_json"]) for row in rows]
