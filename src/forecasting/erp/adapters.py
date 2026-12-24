"""DataFrame and File ERP adapters implementing :class:`ERPDataProvider`.

Standardized 4-table ERP schema:
1. ``inventory_snapshots``:
   ``date, product_id, warehouse_id, on_hand, reserved, quarantined, expired_non_sellable``
2. ``stock_movements`` (optional):
   ``event_date, product_id, warehouse_id, event_type, quantity, reference``
3. ``grn_history`` (optional):
   ``po_date, grn_date, product_id, warehouse_id, supplier_id``
4. ``item_policies``:
   ``product_id, warehouse_id, static_lead_time_days`` (+ optional replenishment columns)

Strict zero-leakage guarantees:
* ``get_inventory_snapshot`` returns ONLY the exact ``as_of_date`` snapshot (or ``None``).
* ``get_open_movements`` includes ONLY events with ``1 <= (event_date - as_of_date).days <= horizon_days``.
* ``get_lead_time_policy`` strictly filters ``grn_date <= as_of_date``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.decision_engine import (
    ZERO,
    ConfirmedReceipt,
    InventorySnapshot,
    LeadTimePolicy,
    OtherOutflow,
    TimedQuantity,
    TransferIn,
    TransferOut,
    q4,
)
from forecasting.erp.interface import (
    SNAPSHOT_KEY_COLUMNS,
    SNAPSHOT_REQUIRED_COLUMNS,
    ItemReplenishmentParams,
    OpenMovements,
    coerce_q4,
    is_null_scalar,
    normalize_date_series,
    normalize_id_series,
    parse_availability_value,
    validate_pure_date,
)

__all__ = [
    "EVENT_TYPE_TO_CLASS",
    "GRN_HISTORY_REQUIRED_COLUMNS",
    "ITEM_POLICY_REQUIRED_COLUMNS",
    "STOCK_MOVEMENT_REQUIRED_COLUMNS",
    "VALID_EVENT_TYPES",
    "DataFrameERPAdapter",
    "FileERPAdapter",
    "GRNRecord",
    "InventorySnapshotRecord",
    "MovementRecord",
    "PolicyRecord",
    "median_decimal_days",
    "validate_grn_history_df",
    "validate_inventory_snapshots_df",
    "validate_item_policies_df",
    "validate_stock_movements_df",
]

STOCK_MOVEMENT_REQUIRED_COLUMNS: tuple[str, ...] = (
    "event_date",
    "product_id",
    "warehouse_id",
    "event_type",
    "quantity",
    "reference",
)
GRN_HISTORY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "po_date",
    "grn_date",
    "product_id",
    "warehouse_id",
    "supplier_id",
)
ITEM_POLICY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "product_id",
    "warehouse_id",
    "static_lead_time_days",
)

EVENT_TYPE_TO_CLASS: Mapping[str, type[TimedQuantity]] = {
    "confirmed_receipt": ConfirmedReceipt,
    "transfer_in": TransferIn,
    "transfer_out": TransferOut,
    "other_outflow": OtherOutflow,
}
VALID_EVENT_TYPES: tuple[str, ...] = tuple(EVENT_TYPE_TO_CLASS.keys())

_CSV_STRING_COLUMNS: dict[str, str] = {
    "product_id": "string",
    "warehouse_id": "string",
    "supplier_id": "string",
    "reference": "string",
    "grn_reference": "string",
    "currency": "string",
    "event_type": "string",
}


@dataclass(frozen=True)
class InventorySnapshotRecord:
    """Validated ERP inventory snapshot row."""

    date: date
    product_id: str
    warehouse_id: str
    snapshot: InventorySnapshot
    availability: float | None = None
    stockout_flag: bool | None = None


@dataclass(frozen=True)
class MovementRecord:
    """Validated ERP scheduled stock movement row."""

    event_date: date
    product_id: str
    warehouse_id: str
    event_type: str
    quantity: Decimal
    reference: str


@dataclass(frozen=True)
class GRNRecord:
    """Validated ERP GRN lead-time history row."""

    po_date: date
    grn_date: date
    product_id: str
    warehouse_id: str
    lead_days: int
    supplier_id: str
    grn_reference: str | None = None
    quantity: Decimal | None = None


@dataclass(frozen=True)
class PolicyRecord:
    """Validated ERP item policy row."""

    product_id: str
    warehouse_id: str
    static_lead_time_days: Decimal
    params: ItemReplenishmentParams


def _coerce_filter_date(value: date | str | None, name: str) -> date | None:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError(f"{name} must not be NaT.")
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        parsed = pd.Timestamp(value)
        if pd.isna(parsed):
            raise ValueError(f"Invalid date string for {name}: {value!r}.")
        return parsed.date()
    raise TypeError(
        f"{name} must be a date or ISO date string, got {type(value).__name__}."
    )


def _optional_str(value: object, default: str = "") -> str:
    if is_null_scalar(value):
        return default
    return str(value)


def _normalize_key_series(series: pd.Series, col_name: str, table_name: str) -> pd.Series:
    """Normalize a required natural-key identifier and strip surrounding whitespace.

    Stripping keeps ERP keys such as ``"PO1"`` and ``"PO1 "`` consistent for joins and
    natural-key deduplication across every ERP table.
    """
    return normalize_id_series(series, col_name, table_name).str.strip()


def median_decimal_days(days: list[int]) -> Decimal:
    """Compute exact 4-decimal median of a non-empty list of integer day counts."""
    ordered = sorted(days)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return q4(Decimal(ordered[mid]))
    return q4((Decimal(ordered[mid - 1]) + Decimal(ordered[mid])) / Decimal(2))


def validate_inventory_snapshots_df(
    df: pd.DataFrame, *, validate_availability: bool = True
) -> list[InventorySnapshotRecord]:
    """Validate an ERP ``inventory_snapshots`` DataFrame into typed records."""
    missing = [c for c in SNAPSHOT_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"inventory_snapshots is missing required columns: {missing}"
        )
    if df.empty:
        return []

    dates = normalize_date_series(df["date"], "date", "inventory_snapshots")
    product_ids = _normalize_key_series(
        df["product_id"], "product_id", "inventory_snapshots"
    )
    warehouse_ids = _normalize_key_series(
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
    has_stockout = "stockout_flag" in df.columns
    avail_vals = df["availability"].tolist() if has_avail else [None] * len(df)
    stockout_vals = df["stockout_flag"].tolist() if has_stockout else [None] * len(df)

    records: list[InventorySnapshotRecord] = []
    for idx, (snap_date, pid, wid, oh, res, quar, exp, raw_avail, raw_stockout) in enumerate(
        zip(
            dates.dt.date.tolist(),
            product_ids.tolist(),
            warehouse_ids.tolist(),
            df["on_hand"].tolist(),
            df["reserved"].tolist(),
            df["quarantined"].tolist(),
            df["expired_non_sellable"].tolist(),
            avail_vals,
            stockout_vals,
            strict=True,
        )
    ):
        snap = InventorySnapshot(
            on_hand=coerce_q4(oh, "on_hand"),
            reserved=coerce_q4(res, "reserved"),
            quarantined=coerce_q4(quar, "quarantined"),
            expired_non_sellable=coerce_q4(exp, "expired_non_sellable"),
        )
        avail_val: float | None = None
        stockout_val: bool | None = None
        if validate_availability:
            if has_avail and not is_null_scalar(raw_avail):
                avail_val = parse_availability_value(raw_avail, idx)
                if snap.available_to_sell == ZERO and avail_val != 0.0:
                    raise ValueError(
                        f"Contradictory snapshot at row {idx}: available_to_sell is 0.0000 "
                        f"but availability is {avail_val} (must be 0.0)."
                    )
                if has_stockout and not is_null_scalar(raw_stockout):
                    if not isinstance(raw_stockout, (bool, np.bool_)):
                        raise ValueError(
                            f"stockout_flag at row {idx} must be a boolean, "
                            f"got {raw_stockout!r}."
                        )
                    expected_stockout = avail_val == 0.0
                    if bool(raw_stockout) != expected_stockout:
                        raise ValueError(
                            f"Contradictory snapshot at row {idx}: "
                            f"stockout_flag={bool(raw_stockout)} conflicts with "
                            f"availability={avail_val} (Contract v0.3 requires "
                            "stockout_flag == (availability == 0.0))."
                        )
                    stockout_val = bool(raw_stockout)
            elif has_stockout and not is_null_scalar(raw_stockout):
                raise ValueError(
                    f"Contradictory snapshot at row {idx}: stockout_flag cannot be set "
                    "when explicit availability is absent or null."
                )
        records.append(
            InventorySnapshotRecord(
                date=snap_date,
                product_id=str(pid),
                warehouse_id=str(wid),
                snapshot=snap,
                availability=avail_val,
                stockout_flag=stockout_val,
            )
        )
    return records


def validate_item_policies_df(df: pd.DataFrame) -> dict[tuple[str, str], PolicyRecord]:
    """Validate an ERP ``item_policies`` DataFrame into keyed :class:`PolicyRecord` objects."""
    missing = [c for c in ITEM_POLICY_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"item_policies is missing required columns: {missing}")
    if df.empty:
        return {}

    product_ids = _normalize_key_series(
        df["product_id"], "product_id", "item_policies"
    )
    warehouse_ids = _normalize_key_series(
        df["warehouse_id"], "warehouse_id", "item_policies"
    )
    key_frame = pd.DataFrame(
        {"product_id": product_ids, "warehouse_id": warehouse_ids}
    )
    dup_count = int(key_frame.duplicated(subset=["product_id", "warehouse_id"]).sum())
    if dup_count > 0:
        raise ValueError(
            f"item_policies contains {dup_count} duplicate key(s) on "
            "['product_id', 'warehouse_id']."
        )

    cols = set(df.columns)
    n = len(df)

    def _col_values(name: str) -> list[object]:
        return df[name].tolist() if name in cols else [None] * n

    policies: dict[tuple[str, str], PolicyRecord] = {}
    for (
        pid,
        wid,
        static_lt,
        supplier_id,
        pack_size,
        min_order_qty,
        max_order_qty,
        min_target_stock,
        max_target_stock,
        review_period_days,
        unit_cost,
        currency,
    ) in zip(
        product_ids.tolist(),
        warehouse_ids.tolist(),
        df["static_lead_time_days"].tolist(),
        _col_values("supplier_id"),
        _col_values("pack_size"),
        _col_values("min_order_qty"),
        _col_values("max_order_qty"),
        _col_values("min_target_stock"),
        _col_values("max_target_stock"),
        _col_values("review_period_days"),
        _col_values("unit_cost"),
        _col_values("currency"),
        strict=True,
    ):
        static_days = coerce_q4(static_lt, "static_lead_time_days")
        if static_days < 0:
            raise ValueError(
                f"static_lead_time_days must be >= 0 (got {static_days})."
            )
        params = ItemReplenishmentParams(
            pack_size=(
                Decimal(1)
                if is_null_scalar(pack_size)
                else coerce_q4(pack_size, "pack_size")
            ),
            min_order_qty=(
                Decimal(0)
                if is_null_scalar(min_order_qty)
                else coerce_q4(min_order_qty, "min_order_qty")
            ),
            max_order_qty=(
                None
                if is_null_scalar(max_order_qty)
                else coerce_q4(max_order_qty, "max_order_qty")
            ),
            min_target_stock=(
                None
                if is_null_scalar(min_target_stock)
                else coerce_q4(min_target_stock, "min_target_stock")
            ),
            max_target_stock=(
                None
                if is_null_scalar(max_target_stock)
                else coerce_q4(max_target_stock, "max_target_stock")
            ),
            review_period_days=(
                Decimal(7)
                if is_null_scalar(review_period_days)
                else coerce_q4(review_period_days, "review_period_days")
            ),
            unit_cost=(
                None
                if is_null_scalar(unit_cost)
                else coerce_q4(unit_cost, "unit_cost")
            ),
            currency=_optional_str(currency, default="EGP"),
            supplier_id=_optional_str(supplier_id, default=""),
        )
        policies[(str(pid), str(wid))] = PolicyRecord(
            product_id=str(pid),
            warehouse_id=str(wid),
            static_lead_time_days=static_days,
            params=params,
        )
    return policies


def validate_stock_movements_df(df: pd.DataFrame | None) -> list[MovementRecord]:
    """Validate an ERP ``stock_movements`` DataFrame into sorted :class:`MovementRecord` rows."""
    if df is None:
        return []
    missing = [c for c in STOCK_MOVEMENT_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"stock_movements is missing required columns: {missing}")
    if df.empty:
        return []

    event_dates = normalize_date_series(
        df["event_date"], "event_date", "stock_movements"
    )
    product_ids = _normalize_key_series(
        df["product_id"], "product_id", "stock_movements"
    )
    warehouse_ids = _normalize_key_series(
        df["warehouse_id"], "warehouse_id", "stock_movements"
    )
    references = _normalize_key_series(
        df["reference"], "reference", "stock_movements"
    )

    records: list[MovementRecord] = []
    for ev_date, pid, wid, raw_type, qty_raw, ref in zip(
        event_dates.dt.date.tolist(),
        product_ids.tolist(),
        warehouse_ids.tolist(),
        df["event_type"].tolist(),
        df["quantity"].tolist(),
        references.tolist(),
        strict=True,
    ):
        if is_null_scalar(raw_type):
            raise ValueError("stock_movements contains null event_type.")
        ev_type = str(raw_type).strip()
        if ev_type not in EVENT_TYPE_TO_CLASS:
            raise ValueError(
                f"Unknown stock_movements event_type {raw_type!r}; expected one of "
                f"{VALID_EVENT_TYPES}."
            )
        qty = coerce_q4(qty_raw, "quantity")
        if qty < 0:
            raise ValueError(
                f"stock_movements quantity must be >= 0 (got {qty})."
            )
        records.append(
            MovementRecord(
                event_date=ev_date,
                product_id=str(pid),
                warehouse_id=str(wid),
                event_type=ev_type,
                quantity=qty,
                reference=str(ref),
            )
        )
    records.sort(
        key=lambda r: (r.product_id, r.warehouse_id, r.event_date, r.event_type, r.reference)
    )
    return records


def validate_grn_history_df(
    df: pd.DataFrame | None, *, require_grn_reference: bool = False
) -> list[GRNRecord]:
    """Validate an ERP ``grn_history`` DataFrame into sorted :class:`GRNRecord` rows."""
    if df is None:
        return []
    missing = [c for c in GRN_HISTORY_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"grn_history is missing required columns: {missing}")
    has_grn_ref = "grn_reference" in df.columns
    if require_grn_reference and not has_grn_ref:
        raise ValueError("grn_history is missing required column 'grn_reference'.")
    if df.empty:
        return []

    po_dates = normalize_date_series(df["po_date"], "po_date", "grn_history")
    grn_dates = normalize_date_series(df["grn_date"], "grn_date", "grn_history")
    product_ids = _normalize_key_series(df["product_id"], "product_id", "grn_history")
    warehouse_ids = _normalize_key_series(
        df["warehouse_id"], "warehouse_id", "grn_history"
    )
    has_qty = "quantity" in df.columns
    ref_vals = df["grn_reference"].tolist() if has_grn_ref else [None] * len(df)
    qty_vals = df["quantity"].tolist() if has_qty else [None] * len(df)

    records: list[GRNRecord] = []
    for idx, (po_d, grn_d, pid, wid, sup_raw, ref_raw, qty_raw) in enumerate(
        zip(
            po_dates.dt.date.tolist(),
            grn_dates.dt.date.tolist(),
            product_ids.tolist(),
            warehouse_ids.tolist(),
            df["supplier_id"].tolist(),
            ref_vals,
            qty_vals,
            strict=True,
        )
    ):
        if grn_d < po_d:
            raise ValueError(
                f"Invalid grn_history row for ({pid!r}, {wid!r}): "
                f"grn_date ({grn_d.isoformat()}) precedes po_date ({po_d.isoformat()})."
            )
        grn_ref: str | None = None
        if has_grn_ref:
            if is_null_scalar(ref_raw) or not str(ref_raw).strip():
                if require_grn_reference:
                    raise ValueError(
                        f"grn_history row {idx} has missing or blank 'grn_reference'; "
                        "a non-empty grn_reference is required."
                    )
                grn_ref = None
            else:
                grn_ref = str(ref_raw).strip()

        qty_dec: Decimal | None = None
        if has_qty and not is_null_scalar(qty_raw):
            qty_dec = coerce_q4(qty_raw, "quantity")
            if qty_dec < 0:
                raise ValueError(
                    f"grn_history quantity must be >= 0 (got {qty_dec})."
                )

        records.append(
            GRNRecord(
                po_date=po_d,
                grn_date=grn_d,
                product_id=str(pid),
                warehouse_id=str(wid),
                lead_days=(grn_d - po_d).days,
                supplier_id=_optional_str(sup_raw, default="").strip(),
                grn_reference=grn_ref,
                quantity=qty_dec,
            )
        )
    records.sort(
        key=lambda r: (
            r.product_id,
            r.warehouse_id,
            r.grn_date,
            r.po_date,
            r.grn_reference or "",
        )
    )
    return records


class DataFrameERPAdapter:
    """In-memory :class:`ERPDataProvider` backed by 4 validated ERP DataFrames."""

    def __init__(
        self,
        inventory_snapshots: pd.DataFrame,
        item_policies: pd.DataFrame,
        stock_movements: pd.DataFrame | None = None,
        grn_history: pd.DataFrame | None = None,
    ) -> None:
        self._snapshot_records: dict[tuple[date, str, str], InventorySnapshotRecord] = (
            self._load_snapshots(inventory_snapshots)
        )
        self._policies: dict[tuple[str, str], PolicyRecord] = self._load_item_policies(
            item_policies
        )
        self._movements: dict[tuple[str, str], tuple[MovementRecord, ...]] = (
            self._load_stock_movements(stock_movements)
        )
        self._grns: dict[tuple[str, str], tuple[GRNRecord, ...]] = (
            self._load_grn_history(grn_history)
        )

    # ------------------------------------------------------------------
    # Table loaders & validators (never mutate caller DataFrames)
    # ------------------------------------------------------------------
    @staticmethod
    def _load_snapshots(
        df: pd.DataFrame,
    ) -> dict[tuple[date, str, str], InventorySnapshotRecord]:
        records = validate_inventory_snapshots_df(df, validate_availability=True)
        return {(r.date, r.product_id, r.warehouse_id): r for r in records}

    @staticmethod
    def _load_item_policies(df: pd.DataFrame) -> dict[tuple[str, str], PolicyRecord]:
        return validate_item_policies_df(df)

    @staticmethod
    def _load_stock_movements(
        df: pd.DataFrame | None,
    ) -> dict[tuple[str, str], tuple[MovementRecord, ...]]:
        grouped: dict[tuple[str, str], list[MovementRecord]] = {}
        seen_keys: set[tuple[date, str, str, str, str]] = set()
        dropped = 0
        for rec in validate_stock_movements_df(df):
            natural_key = (
                rec.event_date,
                rec.product_id,
                rec.warehouse_id,
                rec.event_type,
                rec.reference,
            )
            if natural_key in seen_keys:
                dropped += 1
                continue
            seen_keys.add(natural_key)
            grouped.setdefault((rec.product_id, rec.warehouse_id), []).append(rec)
        if dropped > 0:
            warnings.warn(
                f"DataFrameERPAdapter dropped {dropped} duplicate stock_movements row(s) on "
                "natural key (event_date, product_id, warehouse_id, event_type, reference).",
                UserWarning,
                stacklevel=3,
            )
        return {key: tuple(records) for key, records in grouped.items()}

    @staticmethod
    def _load_grn_history(
        df: pd.DataFrame | None,
    ) -> dict[tuple[str, str], tuple[GRNRecord, ...]]:
        grouped: dict[tuple[str, str], list[GRNRecord]] = {}
        seen_keys: set[tuple[str | None, date, date, str, str, str]] = set()
        dropped = 0
        for rec in validate_grn_history_df(df):
            natural_key = (
                rec.grn_reference,
                rec.po_date,
                rec.grn_date,
                rec.product_id,
                rec.warehouse_id,
                rec.supplier_id,
            )
            if natural_key in seen_keys:
                dropped += 1
                continue
            seen_keys.add(natural_key)
            grouped.setdefault((rec.product_id, rec.warehouse_id), []).append(rec)
        if dropped > 0:
            warnings.warn(
                f"DataFrameERPAdapter dropped {dropped} duplicate grn_history row(s) on "
                "natural key (grn_reference, po_date, grn_date, product_id, warehouse_id, "
                "supplier_id).",
                UserWarning,
                stacklevel=3,
            )
        return {key: tuple(records) for key, records in grouped.items()}

    # ------------------------------------------------------------------
    # ERPDataProvider methods
    # ------------------------------------------------------------------
    def _require_policy(self, item_id: str, warehouse_id: str) -> PolicyRecord:
        key = (str(item_id), str(warehouse_id))
        policy = self._policies.get(key)
        if policy is None:
            raise KeyError(
                f"No item policy found for item_id={item_id!r}, "
                f"warehouse_id={warehouse_id!r}."
            )
        return policy

    def get_inventory_snapshot_record(
        self, item_id: str, warehouse_id: str, as_of_date: date
    ) -> InventorySnapshotRecord | None:
        """Return the exact ``as_of_date`` snapshot record (preserving ``availability`` / ``stockout_flag``)."""
        validate_pure_date(as_of_date, "as_of_date")
        return self._snapshot_records.get((as_of_date, str(item_id), str(warehouse_id)))

    def get_inventory_snapshot(
        self, item_id: str, warehouse_id: str, as_of_date: date
    ) -> InventorySnapshot | None:
        """Return the exact ``as_of_date`` snapshot or ``None`` (never looks ahead)."""
        record = self.get_inventory_snapshot_record(item_id, warehouse_id, as_of_date)
        return None if record is None else record.snapshot

    def load_inventory_snapshots(
        self,
        *,
        product_id: str | None = None,
        warehouse_id: str | None = None,
        start_date: date | str | None = None,
        end_date: date | str | None = None,
    ) -> pd.DataFrame:
        """Return validated snapshots as a DataFrame preserving ``availability`` and ``stockout_flag``."""
        start_d = _coerce_filter_date(start_date, "start_date")
        end_d = _coerce_filter_date(end_date, "end_date")
        pid_filter = None if product_id is None else str(product_id)
        wid_filter = None if warehouse_id is None else str(warehouse_id)

        matched = [
            rec
            for rec in self._snapshot_records.values()
            if (pid_filter is None or rec.product_id == pid_filter)
            and (wid_filter is None or rec.warehouse_id == wid_filter)
            and (start_d is None or rec.date >= start_d)
            and (end_d is None or rec.date <= end_d)
        ]
        matched.sort(key=lambda r: (r.date, r.product_id, r.warehouse_id))

        if not matched:
            return pd.DataFrame(
                {
                    "date": pd.Series([], dtype="datetime64[us]"),
                    "product_id": pd.Series([], dtype="string"),
                    "warehouse_id": pd.Series([], dtype="string"),
                    "on_hand": pd.Series([], dtype="object"),
                    "reserved": pd.Series([], dtype="object"),
                    "quarantined": pd.Series([], dtype="object"),
                    "expired_non_sellable": pd.Series([], dtype="object"),
                    "availability": pd.Series([], dtype="float64"),
                    "stockout_flag": pd.array([], dtype="boolean"),
                }
            )

        return pd.DataFrame(
            {
                "date": pd.to_datetime([r.date for r in matched]).astype("datetime64[us]"),
                "product_id": pd.Series([r.product_id for r in matched], dtype="string"),
                "warehouse_id": pd.Series([r.warehouse_id for r in matched], dtype="string"),
                "on_hand": pd.Series([r.snapshot.on_hand for r in matched], dtype="object"),
                "reserved": pd.Series([r.snapshot.reserved for r in matched], dtype="object"),
                "quarantined": pd.Series([r.snapshot.quarantined for r in matched], dtype="object"),
                "expired_non_sellable": pd.Series(
                    [r.snapshot.expired_non_sellable for r in matched], dtype="object"
                ),
                "availability": pd.Series(
                    [np.nan if r.availability is None else r.availability for r in matched],
                    dtype="float64",
                ),
                "stockout_flag": pd.array(
                    [pd.NA if r.stockout_flag is None else r.stockout_flag for r in matched],
                    dtype="boolean",
                ),
            }
        )

    def get_open_movements(
        self,
        item_id: str,
        warehouse_id: str,
        as_of_date: date,
        horizon_days: int = 14,
    ) -> OpenMovements:
        """Return scheduled movements with ``1 <= (event_date - as_of_date).days <= horizon_days``."""
        validate_pure_date(as_of_date, "as_of_date")
        if isinstance(horizon_days, bool) or not isinstance(horizon_days, int):
            raise TypeError("horizon_days must be an int.")
        if horizon_days < 1:
            raise ValueError("horizon_days must be at least 1.")

        records = self._movements.get((str(item_id), str(warehouse_id)), ())
        confirmed_receipts: list[ConfirmedReceipt] = []
        transfer_ins: list[TransferIn] = []
        transfer_outs: list[TransferOut] = []
        other_outflows: list[OtherOutflow] = []

        for rec in records:
            offset_days = (rec.event_date - as_of_date).days
            if offset_days < 1 or offset_days > horizon_days:
                continue
            event_cls = EVENT_TYPE_TO_CLASS[rec.event_type]
            event = event_cls(
                offset_days=offset_days,
                quantity=rec.quantity,
                reference=rec.reference,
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
        policy = self._require_policy(item_id, warehouse_id)

        eligible = [
            rec
            for rec in self._grns.get((str(item_id), str(warehouse_id)), ())
            if rec.grn_date <= as_of_date
        ]
        sample_size = len(eligible)
        empirical_days = (
            median_decimal_days([rec.lead_days for rec in eligible])
            if sample_size > 0
            else None
        )

        supplier_id = policy.params.supplier_id
        if not supplier_id and eligible:
            for rec in reversed(eligible):
                if rec.supplier_id:
                    supplier_id = rec.supplier_id
                    break

        return LeadTimePolicy(
            static_days=policy.static_lead_time_days,
            empirical_days=empirical_days,
            supplier_id=supplier_id,
            grn_sample_size=sample_size,
        )

    def get_replenishment_params(
        self, item_id: str, warehouse_id: str
    ) -> ItemReplenishmentParams:
        """Return ERP replenishment master-data parameters for ``(item_id, warehouse_id)``."""
        return self._require_policy(item_id, warehouse_id).params


class FileERPAdapter:
    """Factory that loads a :class:`DataFrameERPAdapter` from Parquet or CSV files in a directory."""

    @staticmethod
    def _read_table(
        base_dir: Path, table_name: str, *, required: bool
    ) -> pd.DataFrame | None:
        parquet_path = base_dir / f"{table_name}.parquet"
        csv_path = base_dir / f"{table_name}.csv"

        if parquet_path.is_file():
            return pd.read_parquet(parquet_path, engine="pyarrow")
        if csv_path.is_file():
            return pd.read_csv(csv_path, dtype=_CSV_STRING_COLUMNS)
        if required:
            raise FileNotFoundError(
                f"Required ERP table '{table_name}' not found in {base_dir} "
                f"(expected '{table_name}.parquet' or '{table_name}.csv')."
            )
        return None

    @classmethod
    def from_dir(cls, erp_dir: Path | str) -> DataFrameERPAdapter:
        """Load ``inventory_snapshots``, ``item_policies``, and optional tables from ``erp_dir``.

        For each table, ``<name>.parquet`` is preferred over ``<name>.csv`` when both exist.
        ``stock_movements`` and ``grn_history`` are optional and default to empty when absent.
        """
        base_dir = Path(erp_dir)
        if not base_dir.exists() or not base_dir.is_dir():
            raise FileNotFoundError(f"ERP directory does not exist: {base_dir}")

        inventory_snapshots = cls._read_table(
            base_dir, "inventory_snapshots", required=True
        )
        item_policies = cls._read_table(base_dir, "item_policies", required=True)
        stock_movements = cls._read_table(base_dir, "stock_movements", required=False)
        grn_history = cls._read_table(base_dir, "grn_history", required=False)

        assert inventory_snapshots is not None
        assert item_policies is not None
        return DataFrameERPAdapter(
            inventory_snapshots=inventory_snapshots,
            item_policies=item_policies,
            stock_movements=stock_movements,
            grn_history=grn_history,
        )
