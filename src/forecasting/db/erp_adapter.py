"""Direct SQLite implementation of :class:`forecasting.erp.interface.ERPDataProvider`."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
import sqlite3
import threading

from forecasting.db.schema import connect_db, is_memory_path
from forecasting.decision_engine import (
    ConfirmedReceipt,
    InventorySnapshot,
    LeadTimePolicy,
    OtherOutflow,
    TransferIn,
    TransferOut,
    q4,
)
from forecasting.erp.adapters import EVENT_TYPE_TO_CLASS, median_decimal_days
from forecasting.erp.interface import (
    ItemReplenishmentParams,
    OpenMovements,
    validate_pure_date,
)

__all__ = ["SQLiteERPAdapter"]


class SQLiteERPAdapter:
    """SQLite-backed :class:`ERPDataProvider` using indexed, parameterized SQL queries."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        connection: sqlite3.Connection | None = None,
        lock: threading.RLock | None = None,
    ) -> None:
        self._is_memory = is_memory_path(db_path)
        self._db_path = Path(":memory:") if self._is_memory else Path(db_path)
        self._shared_conn = connection
        self._lock = lock
        if self._is_memory and self._shared_conn is None:
            raise ValueError(
                "SQLiteERPAdapter requires an existing connection for ':memory:' databases; "
                "use SyncoreDB(':memory:').as_erp_provider()."
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._shared_conn is not None:
            if self._lock is not None:
                with self._lock:
                    yield self._shared_conn
            else:
                yield self._shared_conn
            return
        conn = connect_db(self._db_path)
        try:
            yield conn
        finally:
            conn.close()

    def get_inventory_snapshot(
        self, item_id: str, warehouse_id: str, as_of_date: date
    ) -> InventorySnapshot | None:
        """Return the exact ``as_of_date`` snapshot or ``None`` (never looks ahead)."""
        validate_pure_date(as_of_date, "as_of_date")
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT on_hand, reserved, quarantined, expired_non_sellable
                FROM inventory_snapshots
                WHERE date = ? AND product_id = ? AND warehouse_id = ?
                """,
                (as_of_date.isoformat(), str(item_id), str(warehouse_id)),
            ).fetchone()
        if row is None:
            return None
        return InventorySnapshot(
            on_hand=q4(row["on_hand"]),
            reserved=q4(row["reserved"]),
            quarantined=q4(row["quarantined"]),
            expired_non_sellable=q4(row["expired_non_sellable"]),
        )

    def get_open_movements(
        self,
        item_id: str,
        warehouse_id: str,
        as_of_date: date,
        horizon_days: int = 14,
    ) -> OpenMovements:
        """Return scheduled movements with ``as_of_date < event_date <= as_of_date + horizon_days``."""
        validate_pure_date(as_of_date, "as_of_date")
        if isinstance(horizon_days, bool) or not isinstance(horizon_days, int):
            raise TypeError("horizon_days must be an int.")
        if horizon_days < 1:
            raise ValueError("horizon_days must be at least 1.")

        end_date = as_of_date + timedelta(days=horizon_days)
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT event_date, event_type, quantity, reference
                FROM stock_movements
                WHERE product_id = ?
                  AND warehouse_id = ?
                  AND event_date > ?
                  AND event_date <= ?
                ORDER BY event_date ASC, event_type ASC, reference ASC, movement_id ASC
                """,
                (
                    str(item_id),
                    str(warehouse_id),
                    as_of_date.isoformat(),
                    end_date.isoformat(),
                ),
            ).fetchall()

        confirmed_receipts: list[ConfirmedReceipt] = []
        transfer_ins: list[TransferIn] = []
        transfer_outs: list[TransferOut] = []
        other_outflows: list[OtherOutflow] = []

        for row in rows:
            ev_date = date.fromisoformat(row["event_date"])
            offset_days = (ev_date - as_of_date).days
            event_cls = EVENT_TYPE_TO_CLASS[row["event_type"]]
            event = event_cls(
                offset_days=offset_days,
                quantity=q4(row["quantity"]),
                reference=row["reference"],
            )
            if isinstance(event, ConfirmedReceipt):
                confirmed_receipts.append(event)
            elif isinstance(event, TransferIn):
                transfer_ins.append(event)
            elif isinstance(event, TransferOut):
                transfer_outs.append(event)
            elif isinstance(event, OtherOutflow):
                other_outflows.append(event)

        return OpenMovements(
            confirmed_receipts=tuple(confirmed_receipts),
            transfer_ins=tuple(transfer_ins),
            transfer_outs=tuple(transfer_outs),
            other_outflows=tuple(other_outflows),
        )

    def get_lead_time_policy(
        self, item_id: str, warehouse_id: str, as_of_date: date
    ) -> LeadTimePolicy:
        """Return empirical GRN lead time (median of ``grn_date <= as_of_date``) or static fallback."""
        validate_pure_date(as_of_date, "as_of_date")
        pid = str(item_id)
        wid = str(warehouse_id)
        with self._connection() as conn:
            policy_row = conn.execute(
                """
                SELECT static_lead_time_days, supplier_id
                FROM item_policies
                WHERE product_id = ? AND warehouse_id = ?
                """,
                (pid, wid),
            ).fetchone()
            if policy_row is None:
                raise KeyError(
                    f"No item policy found for item_id={item_id!r}, "
                    f"warehouse_id={warehouse_id!r}."
                )

            grn_rows = conn.execute(
                """
                SELECT po_date, grn_date, supplier_id
                FROM grn_history
                WHERE product_id = ?
                  AND warehouse_id = ?
                  AND grn_date <= ?
                ORDER BY grn_date ASC, po_date ASC, grn_id ASC
                """,
                (pid, wid, as_of_date.isoformat()),
            ).fetchall()

        lead_days = [
            (date.fromisoformat(row["grn_date"]) - date.fromisoformat(row["po_date"])).days
            for row in grn_rows
        ]
        sample_size = len(lead_days)
        empirical_days = median_decimal_days(lead_days) if sample_size > 0 else None

        supplier_id = policy_row["supplier_id"] or ""
        if not supplier_id and grn_rows:
            for row in reversed(grn_rows):
                if row["supplier_id"]:
                    supplier_id = row["supplier_id"]
                    break

        return LeadTimePolicy(
            static_days=q4(policy_row["static_lead_time_days"]),
            empirical_days=empirical_days,
            supplier_id=supplier_id,
            grn_sample_size=sample_size,
        )

    def get_replenishment_params(
        self, item_id: str, warehouse_id: str
    ) -> ItemReplenishmentParams:
        """Return ERP replenishment master-data parameters for ``(item_id, warehouse_id)``."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT supplier_id, pack_size, min_order_qty, max_order_qty,
                       min_target_stock, max_target_stock, review_period_days,
                       unit_cost, currency
                FROM item_policies
                WHERE product_id = ? AND warehouse_id = ?
                """,
                (str(item_id), str(warehouse_id)),
            ).fetchone()
        if row is None:
            raise KeyError(
                f"No item policy found for item_id={item_id!r}, "
                f"warehouse_id={warehouse_id!r}."
            )
        return ItemReplenishmentParams(
            pack_size=q4(row["pack_size"]),
            min_order_qty=q4(row["min_order_qty"]),
            max_order_qty=None if row["max_order_qty"] is None else q4(row["max_order_qty"]),
            min_target_stock=(
                None if row["min_target_stock"] is None else q4(row["min_target_stock"])
            ),
            max_target_stock=(
                None if row["max_target_stock"] is None else q4(row["max_target_stock"])
            ),
            review_period_days=q4(row["review_period_days"]),
            unit_cost=None if row["unit_cost"] is None else q4(row["unit_cost"]),
            currency=row["currency"],
            supplier_id=row["supplier_id"],
        )
