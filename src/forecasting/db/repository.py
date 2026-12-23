"""SQLite repository layer (:class:`SyncoreDB`) for SYNCORE Part A persistence."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from forecasting.db.erp_adapter import SQLiteERPAdapter
from forecasting.db.schema import _connect_db, _init_connection, _is_memory_path, init_db
from forecasting.decision_engine import ZERO, InventorySnapshot, Recommendation, q4
from forecasting.erp.adapters import DataFrameERPAdapter
from forecasting.erp.interface import (
    SNAPSHOT_KEY_COLUMNS,
    SNAPSHOT_REQUIRED_COLUMNS,
    _coerce_q4,
    _is_null_scalar,
    _normalize_date_series,
    _normalize_id_series,
    _parse_availability_value,
)
from forecasting.schemas import (
    CONTRACT_VERSION,
    DAILY_PANEL_COLUMNS,
    FORECAST_OUTPUT_SCHEMA,
    STRING_DTYPE,
    validate_forecast_df,
    validate_sales_df,
)

__all__ = ["SyncoreDB"]


def _require_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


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
    if _is_null_scalar(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _empty_sales_panel_df() -> pd.DataFrame:
    return pd.DataFrame(
        {col: pd.Series([], dtype=dtype) for col, dtype in DAILY_PANEL_COLUMNS.items()}
    )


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


class SyncoreDB:
    """SQLite persistence repository for Contract v0.3 panels, ERP tables, forecasts, and recommendations."""

    def __init__(self, db_path: Path | str) -> None:
        self._is_memory = _is_memory_path(db_path)
        self.db_path = Path(":memory:") if self._is_memory else Path(db_path)
        self._memory_conn: sqlite3.Connection | None = None

        if self._is_memory:
            self._memory_conn = sqlite3.connect(":memory:")
            _init_connection(self._memory_conn, is_memory=True)
        else:
            init_db(self.db_path)

    def __enter__(self) -> SyncoreDB:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Close any held connection (primarily for ``:memory:`` databases)."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            if self._memory_conn is None:
                raise RuntimeError("In-memory SyncoreDB connection is closed.")
            with self._memory_conn:
                yield self._memory_conn
            return

        conn = _connect_db(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @contextmanager
    def _read_connection(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            if self._memory_conn is None:
                raise RuntimeError("In-memory SyncoreDB connection is closed.")
            yield self._memory_conn
            return

        conn = _connect_db(self.db_path)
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
    ) -> int:
        """Validate a v0.3 daily sales panel and persist it atomically."""
        ds_id = _require_non_empty_str(dataset_id, "dataset_id")
        validated = validate_sales_df(df, strict_columns=True)

        now_iso = datetime.now(timezone.utc).isoformat()
        meta_payload: dict[str, Any] = dict(metadata) if metadata is not None else {}
        contract_version = str(meta_payload.get("contract_version") or CONTRACT_VERSION)
        meta_payload.setdefault("contract_version", contract_version)
        source = None if meta_payload.get("source") is None else str(meta_payload["source"])
        source_file = (
            None if meta_payload.get("source_file") is None else str(meta_payload["source_file"])
        )
        metadata_json = json.dumps(meta_payload, sort_keys=True, default=str)

        rows = [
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
                validated["date"].dt.strftime("%Y-%m-%d").tolist(),
                validated["product_id"].tolist(),
                validated["warehouse_id"].tolist(),
                validated["category_id"].tolist(),
                validated["gross_sales_qty"].tolist(),
                validated["returned_qty"].tolist(),
                validated["net_sales_qty"].tolist(),
                validated["unit_price"].tolist(),
                validated["stockout_flag"].tolist(),
                validated["availability"].tolist(),
                validated["is_returns_observed"].tolist(),
                validated["is_inventory_observed"].tolist(),
            )
        ]

        with self._transaction() as conn:
            # Use ON CONFLICT DO UPDATE (never INSERT OR REPLACE) so ON DELETE CASCADE
            # on daily_sales_panel is NOT triggered during incremental upserts.
            conn.execute(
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
                    contract_version,
                    source,
                    source_file,
                    len(rows),
                    now_iso,
                    metadata_json,
                ),
            )

            if replace_dataset:
                conn.execute("DELETE FROM daily_sales_panel WHERE dataset_id = ?", (ds_id,))

            conn.executemany(
                """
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
                """,
                rows,
            )

            total_rows = int(
                conn.execute(
                    "SELECT COUNT(*) FROM daily_sales_panel WHERE dataset_id = ?", (ds_id,)
                ).fetchone()[0]
            )
            conn.execute(
                "UPDATE panel_runs SET row_count = ?, updated_at = ? WHERE dataset_id = ?",
                (total_rows, now_iso, ds_id),
            )

        return len(rows)

    def load_sales_panel(
        self,
        *,
        dataset_id: str = "default",
        product_id: str | None = None,
        warehouse_id: str | None = None,
        start_date: date | str | None = None,
        end_date: date | str | None = None,
        strict_columns: bool = True,
    ) -> pd.DataFrame:
        """Query a stored daily sales panel, restoring exact v0.3 dtypes and nullability."""
        ds_id = _require_non_empty_str(dataset_id, "dataset_id")
        start_iso = _format_date_filter(start_date, "start_date")
        end_iso = _format_date_filter(end_date, "end_date")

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
            "SELECT date, product_id, warehouse_id, category_id, "
            "gross_sales_qty, returned_qty, net_sales_qty, unit_price, "
            "stockout_flag, availability, is_returns_observed, is_inventory_observed "
            "FROM daily_sales_panel "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY date ASC, product_id ASC, warehouse_id ASC"
        )
        with self._read_connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return _empty_sales_panel_df()

        df = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    [r["date"] for r in rows], format="%Y-%m-%d"
                ).astype("datetime64[us]"),
                "product_id": pd.Series([r["product_id"] for r in rows], dtype=STRING_DTYPE),
                "warehouse_id": pd.Series([r["warehouse_id"] for r in rows], dtype=STRING_DTYPE),
                "category_id": pd.Series([r["category_id"] for r in rows], dtype=STRING_DTYPE),
                "gross_sales_qty": pd.Series(
                    [float(r["gross_sales_qty"]) for r in rows], dtype="float64"
                ),
                "returned_qty": pd.Series(
                    [np.nan if r["returned_qty"] is None else float(r["returned_qty"]) for r in rows],
                    dtype="float64",
                ),
                "net_sales_qty": pd.Series(
                    [np.nan if r["net_sales_qty"] is None else float(r["net_sales_qty"]) for r in rows],
                    dtype="float64",
                ),
                "unit_price": pd.Series(
                    [float(r["unit_price"]) for r in rows], dtype="float64"
                ),
                "stockout_flag": pd.array(
                    [pd.NA if r["stockout_flag"] is None else bool(r["stockout_flag"]) for r in rows],
                    dtype="boolean",
                ),
                "availability": pd.Series(
                    [np.nan if r["availability"] is None else float(r["availability"]) for r in rows],
                    dtype="float64",
                ),
                "is_returns_observed": pd.array(
                    [bool(r["is_returns_observed"]) for r in rows], dtype="boolean"
                ),
                "is_inventory_observed": pd.array(
                    [bool(r["is_inventory_observed"]) for r in rows], dtype="boolean"
                ),
            }
        )
        return validate_sales_df(df, strict_columns=strict_columns)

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
    def save_inventory_snapshots(self, df: pd.DataFrame, *, replace: bool = False) -> int:
        """Validate and persist ERP inventory snapshots with exact 4-decimal TEXT quantities."""
        missing = [c for c in SNAPSHOT_REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"inventory_snapshots is missing required columns: {missing}")

        rows: list[tuple[object, ...]] = []
        if not df.empty:
            dates = _normalize_date_series(df["date"], "date", "inventory_snapshots")
            product_ids = _normalize_id_series(
                df["product_id"], "product_id", "inventory_snapshots"
            )
            warehouse_ids = _normalize_id_series(
                df["warehouse_id"], "warehouse_id", "inventory_snapshots"
            )
            key_frame = pd.DataFrame(
                {
                    "date": dates,
                    "product_id": product_ids,
                    "warehouse_id": warehouse_ids,
                }
            )
            dup_count = int(key_frame.duplicated(subset=list(SNAPSHOT_KEY_COLUMNS)).sum())
            if dup_count > 0:
                raise ValueError(
                    f"inventory_snapshots contains {dup_count} duplicate key(s) on "
                    f"{list(SNAPSHOT_KEY_COLUMNS)}."
                )

            has_avail = "availability" in df.columns
            avail_vals = df["availability"].tolist() if has_avail else [None] * len(df)

            for idx, (d_str, pid, wid, oh, res, quar, exp, raw_avail) in enumerate(
                zip(
                    dates.dt.strftime("%Y-%m-%d").tolist(),
                    product_ids.tolist(),
                    warehouse_ids.tolist(),
                    df["on_hand"].tolist(),
                    df["reserved"].tolist(),
                    df["quarantined"].tolist(),
                    df["expired_non_sellable"].tolist(),
                    avail_vals,
                )
            ):
                snap = InventorySnapshot(
                    on_hand=_coerce_q4(oh, "on_hand"),
                    reserved=_coerce_q4(res, "reserved"),
                    quarantined=_coerce_q4(quar, "quarantined"),
                    expired_non_sellable=_coerce_q4(exp, "expired_non_sellable"),
                )
                avail_val: float | None = None
                if has_avail and not _is_null_scalar(raw_avail):
                    avail_val = _parse_availability_value(raw_avail, idx)
                    if snap.available_to_sell == ZERO and avail_val != 0.0:
                        raise ValueError(
                            f"Contradictory snapshot at row {idx}: available_to_sell is 0.0000 "
                            f"but availability is {avail_val} (must be 0.0)."
                        )
                rows.append(
                    (
                        d_str,
                        str(pid),
                        str(wid),
                        str(snap.on_hand),
                        str(snap.reserved),
                        str(snap.quarantined),
                        str(snap.expired_non_sellable),
                        avail_val,
                    )
                )

        with self._transaction() as conn:
            if replace:
                conn.execute("DELETE FROM inventory_snapshots")
            if rows:
                conn.executemany(
                    """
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
                    """,
                    rows,
                )
        return len(rows)

    def save_item_policies(self, df: pd.DataFrame, *, replace: bool = False) -> int:
        """Validate via :class:`DataFrameERPAdapter` rules and persist item policies."""
        policies = DataFrameERPAdapter._load_item_policies(df)
        rows = [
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
        ]

        with self._transaction() as conn:
            if replace:
                conn.execute("DELETE FROM item_policies")
            if rows:
                conn.executemany(
                    """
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
                    """,
                    rows,
                )
        return len(rows)

    def save_stock_movements(self, df: pd.DataFrame, *, replace: bool = False) -> int:
        """Validate via :class:`DataFrameERPAdapter` rules and persist stock movements."""
        grouped = DataFrameERPAdapter._load_stock_movements(df)
        rows = [
            (
                rec.event_date.isoformat(),
                pid,
                wid,
                rec.event_type,
                str(rec.quantity),
                rec.reference,
            )
            for (pid, wid), records in grouped.items()
            for rec in records
        ]

        with self._transaction() as conn:
            if replace:
                conn.execute("DELETE FROM stock_movements")
            if rows:
                conn.executemany(
                    """
                    INSERT INTO stock_movements (
                        event_date, product_id, warehouse_id, event_type, quantity, reference
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        return len(rows)

    def save_grn_history(self, df: pd.DataFrame, *, replace: bool = False) -> int:
        """Validate via :class:`DataFrameERPAdapter` rules and persist GRN history."""
        grouped = DataFrameERPAdapter._load_grn_history(df)
        rows = [
            (
                rec.po_date.isoformat(),
                rec.grn_date.isoformat(),
                pid,
                wid,
                rec.supplier_id,
            )
            for (pid, wid), records in grouped.items()
            for rec in records
        ]

        with self._transaction() as conn:
            if replace:
                conn.execute("DELETE FROM grn_history")
            if rows:
                conn.executemany(
                    """
                    INSERT INTO grn_history (
                        po_date, grn_date, product_id, warehouse_id, supplier_id
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        return len(rows)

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
            if self._memory_conn is None:
                raise RuntimeError("In-memory SyncoreDB connection is closed.")
            return SQLiteERPAdapter(":memory:", _connection=self._memory_conn)
        return SQLiteERPAdapter(self.db_path)

    # ------------------------------------------------------------------
    # 3. Forecast & Recommendation methods
    # ------------------------------------------------------------------
    def save_forecasts(
        self,
        df: pd.DataFrame,
        *,
        run_id: str = "default",
        model_version: str | None = None,
        generated_at: str | None = None,
        replace_run: bool = False,
    ) -> int:
        """Validate against :data:`FORECAST_OUTPUT_SCHEMA` and persist forecast rows."""
        r_id = _require_non_empty_str(run_id, "run_id")
        validated = validate_forecast_df(df, strict_columns=False)

        has_mv_col = "model_version" in validated.columns
        has_ga_col = "generated_at" in validated.columns
        mv_vals = validated["model_version"].tolist() if has_mv_col else [None] * len(validated)
        ga_vals = validated["generated_at"].tolist() if has_ga_col else [None] * len(validated)
        explicit_ga = _format_optional_timestamp(generated_at) if generated_at is not None else None

        rows = [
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
                    else (None if _is_null_scalar(row_mv) else str(row_mv))
                ),
                (
                    explicit_ga
                    if explicit_ga is not None
                    else _format_optional_timestamp(row_ga)
                ),
            )
            for d_str, pid, wid, pred, lb, ub, rop, anom, row_mv, row_ga in zip(
                validated["date"].dt.strftime("%Y-%m-%d").tolist(),
                validated["product_id"].tolist(),
                validated["warehouse_id"].tolist(),
                validated["predicted_demand"].tolist(),
                validated["lower_bound"].tolist(),
                validated["upper_bound"].tolist(),
                validated["reorder_point"].tolist(),
                validated["is_anomaly"].tolist(),
                mv_vals,
                ga_vals,
            )
        ]

        with self._transaction() as conn:
            if replace_run:
                conn.execute("DELETE FROM forecasts WHERE run_id = ?", (r_id,))
            conn.executemany(
                """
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
                """,
                rows,
            )
        return len(rows)

    def load_forecasts(
        self,
        *,
        run_id: str = "default",
        product_id: str | None = None,
        warehouse_id: str | None = None,
        start_date: date | str | None = None,
        end_date: date | str | None = None,
        strict_columns: bool = True,
    ) -> pd.DataFrame:
        """Query stored forecasts, restoring exact :data:`FORECAST_OUTPUT_SCHEMA` dtypes."""
        r_id = _require_non_empty_str(run_id, "run_id")
        start_iso = _format_date_filter(start_date, "start_date")
        end_iso = _format_date_filter(end_date, "end_date")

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
        )
        with self._read_connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return _empty_forecasts_df(strict_columns=strict_columns)

        data: dict[str, object] = {
            "date": pd.to_datetime(
                [r["date"] for r in rows], format="%Y-%m-%d"
            ).astype("datetime64[us]"),
            "product_id": pd.Series([r["product_id"] for r in rows], dtype=STRING_DTYPE),
            "warehouse_id": pd.Series([r["warehouse_id"] for r in rows], dtype=STRING_DTYPE),
            "predicted_demand": pd.Series(
                [float(r["predicted_demand"]) for r in rows], dtype="float64"
            ),
            "lower_bound": pd.Series([float(r["lower_bound"]) for r in rows], dtype="float64"),
            "upper_bound": pd.Series([float(r["upper_bound"]) for r in rows], dtype="float64"),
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

        df = pd.DataFrame(data)
        return validate_forecast_df(df, strict_columns=strict_columns)

    def save_recommendations(
        self,
        recommendations: Sequence[Recommendation],
        *,
        run_id: str = "default",
        replace_run: bool = False,
    ) -> int:
        """Persist :class:`Recommendation` records atomically with full JSON payloads."""
        r_id = _require_non_empty_str(run_id, "run_id")
        now_iso = datetime.now(timezone.utc).isoformat()

        seen_keys: set[tuple[str, str, str]] = set()
        rows: list[tuple[object, ...]] = []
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

            payload = rec.as_dict()
            rows.append(
                (
                    r_id,
                    rec.item_id,
                    rec.warehouse_id,
                    start_iso,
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
                    json.dumps(payload, sort_keys=True),
                    now_iso,
                )
            )

        with self._transaction() as conn:
            if replace_run:
                conn.execute("DELETE FROM recommendations WHERE run_id = ?", (r_id,))
            if rows:
                conn.executemany(
                    """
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
                    """,
                    rows,
                )
        return len(rows)

    def load_recommendations(
        self,
        *,
        run_id: str = "default",
        item_id: str | None = None,
        warehouse_id: str | None = None,
        risk_level: str | None = None,
        start_date: date | str | None = None,
    ) -> list[dict[str, Any]]:
        """Load decoded recommendation payloads ordered by ``(start_date, warehouse_id, item_id)``."""
        r_id = _require_non_empty_str(run_id, "run_id")
        start_iso = _format_date_filter(start_date, "start_date")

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
            clauses.append("start_date = ?")
            params.append(start_iso)

        sql = (
            "SELECT payload_json FROM recommendations "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY start_date ASC, warehouse_id ASC, item_id ASC"
        )
        with self._read_connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]
