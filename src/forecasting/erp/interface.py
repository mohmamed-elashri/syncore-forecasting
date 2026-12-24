"""ERP inventory interface and Part A -> Part B bridge (Contract v0.3).

This module defines the typed ERP provider protocol, replenishment parameter
containers, the bridge to Part B's untouched ``decision_engine`` objects, and
:func:`attach_inventory_snapshots` for enriching daily sales panels with
observed inventory availability without fabricating defaults on unobserved rows.

All inventory, movement, lead-time, safety-stock, and recommendation request
dataclasses are imported directly from :mod:`forecasting.decision_engine` so
Part A and Part B share a single source of truth with zero duplicated types.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import ROUND_CEILING, Decimal
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from forecasting.decision_engine import (
    ZERO,
    ConfirmedReceipt,
    InventorySnapshot,
    LeadTimePolicy,
    OtherOutflow,
    RecommendationRequest,
    SafetyStockPolicy,
    TransferIn,
    TransferOut,
    q4,
    to_decimal,
)
from forecasting.schemas import validate_sales_df

__all__ = [
    "SNAPSHOT_KEY_COLUMNS",
    "SNAPSHOT_REQUIRED_COLUMNS",
    "SNAPSHOT_STOCK_COLUMNS",
    "ERPDataProvider",
    "ItemReplenishmentParams",
    "OpenMovements",
    "attach_inventory_snapshots",
    "build_recommendation_request",
    "coerce_q4",
    "is_null_scalar",
    "normalize_date_series",
    "normalize_id_series",
    "parse_availability_value",
    "validate_pure_date",
]

DATE_DTYPE = "datetime64[us]"
SNAPSHOT_STOCK_COLUMNS: tuple[str, ...] = (
    "on_hand",
    "reserved",
    "quarantined",
    "expired_non_sellable",
)
SNAPSHOT_KEY_COLUMNS: tuple[str, ...] = ("date", "product_id", "warehouse_id")
SNAPSHOT_REQUIRED_COLUMNS: tuple[str, ...] = (
    *SNAPSHOT_KEY_COLUMNS,
    *SNAPSHOT_STOCK_COLUMNS,
)


# ---------------------------------------------------------------------------
# Validation & conversion helpers (shared with adapters.py and db layer)
# ---------------------------------------------------------------------------
def validate_pure_date(value: object, name: str = "start_date") -> date:
    """Require an exact ``datetime.date`` (reject ``datetime`` and ``pd.Timestamp``)."""
    if isinstance(value, datetime) or not isinstance(value, date):
        raise TypeError(
            f"{name} must be a pure datetime.date (not datetime.datetime or "
            f"pandas.Timestamp), got {type(value).__name__}."
        )
    return value


def is_null_scalar(value: object) -> bool:
    """Return True if ``value`` is None, NaN, pd.NA, or pd.NaT (safe for Decimals)."""
    if value is None:
        return True
    if isinstance(value, Decimal):
        return False
    try:
        res = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(res)


def coerce_q4(value: object, name: str) -> Decimal:
    """Convert any supported numeric scalar to 4-decimal ``Decimal`` safely."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a numeric value, not bool.")
    if is_null_scalar(value):
        raise ValueError(f"{name} must not be null or NaN.")
    if isinstance(value, np.integer):
        raw: object = int(value)
    elif isinstance(value, np.floating):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        # Use shortest decimal representation so float32/float64 values carry no
        # binary rounding artifacts into Decimal.
        raw = str(value)
    else:
        raw = value
    try:
        return q4(to_decimal(raw))
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"Invalid {name}: {exc}") from exc


def normalize_date_series(
    series: pd.Series, col_name: str, table_name: str
) -> pd.Series:
    """Parse ``series`` to midnight ``datetime64[us]``; reject nulls and bad values.

    Numeric dtypes (e.g. integer ``20240101``) are rejected explicitly because
    :func:`pandas.to_datetime` would silently interpret them as nanoseconds since
    the Unix epoch (``1970-01-01``).
    """
    if series.empty:
        return pd.Series([], index=series.index, dtype=DATE_DTYPE)
    if pd.api.types.is_numeric_dtype(series):
        raise ValueError(
            f"{table_name} column '{col_name}' is numeric (dtype={series.dtype}); "
            "pass ISO date strings or datetimes."
        )
    if series.isna().any():
        raise ValueError(
            f"{table_name} has {int(series.isna().sum())} null value(s) in '{col_name}'."
        )
    if series.dtype == object and any(
        isinstance(v, (bool, int, float, np.number)) for v in series.tolist()
    ):
        raise ValueError(
            f"{table_name} column '{col_name}' contains numeric value(s); "
            "pass ISO date strings or datetimes."
        )
    parsed = pd.to_datetime(series, errors="raise")
    if parsed.isna().any():
        raise ValueError(f"{table_name} has unparseable date(s) in '{col_name}'.")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed.dt.normalize().astype(DATE_DTYPE)


def normalize_id_series(
    series: pd.Series, col_name: str, table_name: str
) -> pd.Series:
    """Normalize a required identifier column to non-null, non-blank pandas ``string``."""
    if series.empty:
        return pd.Series([], index=series.index, dtype="string")
    if series.isna().any():
        raise ValueError(
            f"{table_name} has {int(series.isna().sum())} null value(s) in '{col_name}'."
        )
    out = series.astype("string")
    if (out.str.strip() == "").any():
        raise ValueError(f"{table_name} contains blank string(s) in '{col_name}'.")
    return out


# Backward-compatible internal aliases
_validate_pure_date = validate_pure_date
_is_null_scalar = is_null_scalar
_coerce_q4 = coerce_q4
_normalize_date_series = normalize_date_series
_normalize_id_series = normalize_id_series


# ---------------------------------------------------------------------------
# ERP data containers & protocol
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OpenMovements:
    """Scheduled non-demand stock movements inside the planning horizon."""

    confirmed_receipts: tuple[ConfirmedReceipt, ...] = ()
    transfer_ins: tuple[TransferIn, ...] = ()
    transfer_outs: tuple[TransferOut, ...] = ()
    other_outflows: tuple[OtherOutflow, ...] = ()

    def __post_init__(self) -> None:
        for field_name, expected_type in (
            ("confirmed_receipts", ConfirmedReceipt),
            ("transfer_ins", TransferIn),
            ("transfer_outs", TransferOut),
            ("other_outflows", OtherOutflow),
        ):
            items = tuple(getattr(self, field_name))
            for item in items:
                if not isinstance(item, expected_type):
                    raise TypeError(
                        f"{field_name} elements must be {expected_type.__name__}, "
                        f"got {type(item).__name__}."
                    )
            object.__setattr__(self, field_name, items)


@dataclass(frozen=True)
class ItemReplenishmentParams:
    """ERP master-data replenishment settings for an (item, warehouse) pair."""

    pack_size: Decimal = Decimal(1)
    min_order_qty: Decimal = Decimal(0)
    max_order_qty: Decimal | None = None
    min_target_stock: Decimal | None = None
    max_target_stock: Decimal | None = None
    review_period_days: Decimal = Decimal(7)
    unit_cost: Decimal | None = None
    currency: str = "EGP"
    supplier_id: str = ""

    def __post_init__(self) -> None:
        pack = _coerce_q4(self.pack_size, "pack_size")
        if pack <= 0:
            raise ValueError(f"pack_size must be > 0 (got {pack}).")
        object.__setattr__(self, "pack_size", pack)

        min_qty = _coerce_q4(self.min_order_qty, "min_order_qty")
        if min_qty < 0:
            raise ValueError(f"min_order_qty must be >= 0 (got {min_qty}).")
        object.__setattr__(self, "min_order_qty", min_qty)

        if self.max_order_qty is not None:
            max_qty = _coerce_q4(self.max_order_qty, "max_order_qty")
            if max_qty < 0:
                raise ValueError(f"max_order_qty must be >= 0 (got {max_qty}).")
            # Intentionally allow min_order_qty > max_order_qty so decision_engine
            # surfaces PENDING_SETTINGS_CONFLICT for human review.
            object.__setattr__(self, "max_order_qty", max_qty)

        for name in ("min_target_stock", "max_target_stock"):
            raw = getattr(self, name)
            if raw is None:
                continue
            val = _coerce_q4(raw, name)
            if val < 0:
                raise ValueError(f"{name} must be >= 0 (got {val}).")
            object.__setattr__(self, name, val)
        if (
            self.min_target_stock is not None
            and self.max_target_stock is not None
            and self.max_target_stock < self.min_target_stock
        ):
            raise ValueError("max_target_stock must be >= min_target_stock.")

        review_days = _coerce_q4(self.review_period_days, "review_period_days")
        if review_days < 0:
            raise ValueError(f"review_period_days must be >= 0 (got {review_days}).")
        object.__setattr__(self, "review_period_days", review_days)

        if self.unit_cost is not None:
            cost = _coerce_q4(self.unit_cost, "unit_cost")
            if cost < 0:
                raise ValueError(f"unit_cost must be >= 0 (got {cost}).")
            object.__setattr__(self, "unit_cost", cost)

        object.__setattr__(self, "currency", str(self.currency or ""))
        object.__setattr__(self, "supplier_id", str(self.supplier_id or ""))


@runtime_checkable
class ERPDataProvider(Protocol):
    """Contract any ERP backend (DataFrame, files, SQL, REST) must implement."""

    def get_inventory_snapshot(
        self, item_id: str, warehouse_id: str, as_of_date: date
    ) -> InventorySnapshot | None: ...

    def get_open_movements(
        self,
        item_id: str,
        warehouse_id: str,
        as_of_date: date,
        horizon_days: int = 14,
    ) -> OpenMovements: ...

    def get_lead_time_policy(
        self, item_id: str, warehouse_id: str, as_of_date: date
    ) -> LeadTimePolicy: ...

    def get_replenishment_params(
        self, item_id: str, warehouse_id: str
    ) -> ItemReplenishmentParams: ...


# ---------------------------------------------------------------------------
# Bridge: Part A ERPDataProvider -> Part B RecommendationRequest
# ---------------------------------------------------------------------------
def build_recommendation_request(
    provider: ERPDataProvider,
    item_id: str,
    warehouse_id: str,
    start_date: date,
    daily_forecast: Sequence[Decimal | int | float | str],
    horizon_days: int | None = None,
    safety_stock: SafetyStockPolicy | None = None,
    forecast_quality_flags: Sequence[str] = (),
    order_gate: str = "reorder_point",
) -> RecommendationRequest:
    """Assemble a validated Part B :class:`RecommendationRequest` from an ERP provider.

    Refuses to fabricate a zero snapshot when the provider returns ``None``.
    All numeric values are converted cleanly through :func:`decision_engine.to_decimal`
    and :func:`decision_engine.q4`, and ``start_date`` must be a pure ``datetime.date``.
    """
    _validate_pure_date(start_date, "start_date")

    if not str(item_id).strip():
        raise ValueError("item_id is required.")
    if not str(warehouse_id).strip():
        raise ValueError("warehouse_id is required.")
    if isinstance(daily_forecast, (str, bytes)):
        raise TypeError("daily_forecast must be a sequence of numbers, not str/bytes.")

    forecast_decimals = tuple(
        _coerce_q4(value, f"daily_forecast[{idx}]")
        for idx, value in enumerate(daily_forecast)
    )
    if not forecast_decimals:
        raise ValueError("daily_forecast must contain at least 1 day.")

    if horizon_days is None:
        effective_horizon = len(forecast_decimals)
    else:
        if isinstance(horizon_days, bool) or not isinstance(horizon_days, int):
            raise TypeError("horizon_days must be an int.")
        if horizon_days < 1:
            raise ValueError("horizon_days must be at least 1.")
        if horizon_days > len(forecast_decimals):
            raise ValueError(
                f"horizon_days ({horizon_days}) exceeds daily_forecast length "
                f"({len(forecast_decimals)}); refusing to silently extend the forecast."
            )
        effective_horizon = horizon_days

    snapshot = provider.get_inventory_snapshot(item_id, warehouse_id, start_date)
    if snapshot is None:
        raise ValueError(
            f"Missing inventory snapshot for item_id={item_id!r}, "
            f"warehouse_id={warehouse_id!r} on {start_date.isoformat()}. "
            "Refusing to fabricate a zero snapshot."
        )

    movements = provider.get_open_movements(
        item_id, warehouse_id, start_date, horizon_days=effective_horizon
    )
    lead_time = provider.get_lead_time_policy(item_id, warehouse_id, start_date)
    params = provider.get_replenishment_params(item_id, warehouse_id)
    review_period_days = _coerce_q4(params.review_period_days, "review_period_days")

    needed_review = int(review_period_days.to_integral_value(rounding=ROUND_CEILING))
    if needed_review > len(forecast_decimals):
        raise ValueError(
            f"review_period_days ({review_period_days}) requires at least "
            f"{needed_review} forecast day(s), but daily_forecast only covers "
            f"{len(forecast_decimals)} day(s)."
        )
    needed_lead = int(lead_time.days.to_integral_value(rounding=ROUND_CEILING))
    if needed_lead > len(forecast_decimals):
        raise ValueError(
            f"lead_time ({lead_time.days} days) requires at least "
            f"{needed_lead} forecast day(s), but daily_forecast only covers "
            f"{len(forecast_decimals)} day(s)."
        )

    return RecommendationRequest(
        item_id=str(item_id),
        warehouse_id=str(warehouse_id),
        start_date=start_date,
        snapshot=snapshot,
        daily_forecast=forecast_decimals,
        lead_time=lead_time,
        horizon_days=effective_horizon,
        review_period_days=review_period_days,
        safety_stock=safety_stock if safety_stock is not None else SafetyStockPolicy(),
        pack_size=_coerce_q4(params.pack_size, "pack_size"),
        min_order_qty=_coerce_q4(params.min_order_qty, "min_order_qty"),
        max_order_qty=(
            None
            if params.max_order_qty is None
            else _coerce_q4(params.max_order_qty, "max_order_qty")
        ),
        min_target_stock=(
            None
            if params.min_target_stock is None
            else _coerce_q4(params.min_target_stock, "min_target_stock")
        ),
        max_target_stock=(
            None
            if params.max_target_stock is None
            else _coerce_q4(params.max_target_stock, "max_target_stock")
        ),
        confirmed_receipts=movements.confirmed_receipts,
        transfer_ins=movements.transfer_ins,
        transfer_outs=movements.transfer_outs,
        other_outflows=movements.other_outflows,
        forecast_quality_flags=tuple(forecast_quality_flags),
        unit_cost=(
            None
            if params.unit_cost is None
            else _coerce_q4(params.unit_cost, "unit_cost")
        ),
        currency=params.currency,
        order_gate=order_gate,
    )


# ---------------------------------------------------------------------------
# Panel enrichment: attach observed inventory snapshots to Contract v0.3 panel
# ---------------------------------------------------------------------------
def parse_availability_value(value: object, row_idx: int) -> float:
    """Parse a non-null explicit ``availability`` value and enforce ``[0.0, 1.0]``."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"availability at row {row_idx} must be a float in [0.0, 1.0], not bool.")
    if not isinstance(value, (int, float, str, Decimal, np.number)):
        raise ValueError(f"Invalid availability value {value!r} at row {row_idx}.")
    try:
        avail = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid availability value {value!r} at row {row_idx}.") from exc
    if not np.isfinite(avail) or not (0.0 <= avail <= 1.0):
        raise ValueError(
            f"availability must satisfy 0.0 <= availability <= 1.0 (got {avail!r} at row {row_idx})."
        )
    return avail


_parse_availability_value = parse_availability_value


def _prepare_snapshots_for_panel(snapshots_df: pd.DataFrame) -> pd.DataFrame:
    """Validate snapshot rows and extract explicit daily ``availability`` / ``stockout_flag``.

    Point-in-time stock counts (``on_hand``, ``available_to_sell``) are validated but are
    NEVER used to fabricate a daily ``availability`` fraction or ``stockout_flag``. Rows
    without an explicit non-null ``availability`` remain ``NaN`` / ``pd.NA`` here so
    :func:`attach_inventory_snapshots` leaves them unobserved.
    """
    missing = [c for c in SNAPSHOT_REQUIRED_COLUMNS if c not in snapshots_df.columns]
    if missing:
        raise ValueError(f"snapshots_df is missing required columns: {missing}")

    if snapshots_df.empty:
        return pd.DataFrame(
            {
                "date": pd.Series([], dtype=DATE_DTYPE),
                "product_id": pd.Series([], dtype="string"),
                "warehouse_id": pd.Series([], dtype="string"),
                "_resolved_availability": pd.Series([], dtype="float64"),
                "_resolved_stockout": pd.Series([], dtype="boolean"),
            }
        )

    dates = _normalize_date_series(snapshots_df["date"], "date", "snapshots_df")
    product_ids = _normalize_id_series(snapshots_df["product_id"], "product_id", "snapshots_df")
    warehouse_ids = _normalize_id_series(
        snapshots_df["warehouse_id"], "warehouse_id", "snapshots_df"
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
            f"snapshots_df contains {dup_count} duplicate key(s) on "
            f"{list(SNAPSHOT_KEY_COLUMNS)}."
        )

    has_explicit_avail = "availability" in snapshots_df.columns
    has_explicit_stockout = "stockout_flag" in snapshots_df.columns
    on_hand_vals = snapshots_df["on_hand"].tolist()
    reserved_vals = snapshots_df["reserved"].tolist()
    quarantined_vals = snapshots_df["quarantined"].tolist()
    expired_vals = snapshots_df["expired_non_sellable"].tolist()
    avail_vals = (
        snapshots_df["availability"].tolist()
        if has_explicit_avail
        else [None] * len(snapshots_df)
    )
    stockout_vals = (
        snapshots_df["stockout_flag"].tolist()
        if has_explicit_stockout
        else [None] * len(snapshots_df)
    )

    resolved_avail: list[float] = []
    resolved_stockout: list[object] = []
    for idx, (oh, res, quar, exp, explicit_avail, explicit_stockout) in enumerate(
        zip(
            on_hand_vals,
            reserved_vals,
            quarantined_vals,
            expired_vals,
            avail_vals,
            stockout_vals,
            strict=True,
        )
    ):
        snap = InventorySnapshot(
            on_hand=_coerce_q4(oh, "on_hand"),
            reserved=_coerce_q4(res, "reserved"),
            quarantined=_coerce_q4(quar, "quarantined"),
            expired_non_sellable=_coerce_q4(exp, "expired_non_sellable"),
        )
        ats = snap.available_to_sell
        if has_explicit_avail and not _is_null_scalar(explicit_avail):
            avail = _parse_availability_value(explicit_avail, idx)
            if ats == ZERO and avail != 0.0:
                raise ValueError(
                    f"Contradictory snapshot at row {idx}: available_to_sell is 0.0000 "
                    f"but availability is {avail} (must be 0.0)."
                )
            expected_stockout = avail == 0.0
            if has_explicit_stockout and not _is_null_scalar(explicit_stockout):
                if not isinstance(explicit_stockout, (bool, np.bool_)):
                    raise ValueError(
                        f"stockout_flag at row {idx} must be a boolean, "
                        f"got {explicit_stockout!r}."
                    )
                if bool(explicit_stockout) != expected_stockout:
                    raise ValueError(
                        f"Contradictory snapshot at row {idx}: stockout_flag={bool(explicit_stockout)} "
                        f"conflicts with availability={avail} (Contract v0.3 requires "
                        "stockout_flag == (availability == 0.0))."
                    )
                stockout = bool(explicit_stockout)
            else:
                stockout = expected_stockout
            resolved_avail.append(avail)
            resolved_stockout.append(stockout)
        else:
            if has_explicit_stockout and not _is_null_scalar(explicit_stockout):
                raise ValueError(
                    f"Contradictory snapshot at row {idx}: stockout_flag cannot be set "
                    "when explicit availability is absent or null."
                )
            resolved_avail.append(np.nan)
            resolved_stockout.append(pd.NA)

    key_frame["_resolved_availability"] = pd.Series(resolved_avail, dtype="float64")
    key_frame["_resolved_stockout"] = pd.array(resolved_stockout, dtype="boolean")
    return key_frame.reset_index(drop=True)


def attach_inventory_snapshots(
    panel_df: pd.DataFrame,
    snapshots_df: pd.DataFrame,
    *,
    strict_columns: bool = True,
) -> pd.DataFrame:
    """Attach observed ERP daily availability onto a Contract v0.3 daily sales panel.

    * Validates ``panel_df`` via :func:`validate_sales_df` without mutating inputs.
    * Validates ``snapshots_df`` for required columns, unique ``(date, product_id,
      warehouse_id)`` keys, non-negative stock values, and
      ``reserved + quarantined + expired_non_sellable <= on_hand``.
    * Updates ONLY matched ``(date, product_id, warehouse_id)`` rows whose snapshot
      provides an explicit non-null ``availability`` fraction in ``[0.0, 1.0]``
      (enforcing ``available_to_sell == 0 => availability == 0.0``):
      - Populates ``availability`` and sets ``is_inventory_observed = True``.
      - Sets ``stockout_flag`` from explicit ``stockout_flag`` (validated against
        ``availability == 0.0``) or derives ``availability == 0.0``.
    * Never fabricates ``availability`` or ``stockout_flag`` from point-in-time
      ``available_to_sell`` / ``on_hand`` snapshots when explicit ``availability`` is
      absent or null; those rows (and unmatched rows) remain strictly unobserved
      (``availability=NaN``, ``stockout_flag=pd.NA``, ``is_inventory_observed=False``).
    * Re-validates and returns :func:`validate_sales_df` output.
    """
    out = validate_sales_df(panel_df, strict_columns=strict_columns)
    prepared = _prepare_snapshots_for_panel(snapshots_df)

    if not prepared.empty:
        merged = out[list(SNAPSHOT_KEY_COLUMNS)].merge(
            prepared,
            on=list(SNAPSHOT_KEY_COLUMNS),
            how="left",
            validate="1:1",
        )
        matched = merged["_resolved_availability"].notna().to_numpy(dtype=bool)
        if matched.any():
            matched_avail = merged.loc[matched, "_resolved_availability"].to_numpy(
                dtype="float64"
            )
            matched_stockout = pd.array(
                merged.loc[matched, "_resolved_stockout"].tolist(), dtype="boolean"
            )
            out.loc[matched, "availability"] = matched_avail
            out.loc[matched, "stockout_flag"] = matched_stockout
            out.loc[matched, "is_inventory_observed"] = True

    return validate_sales_df(out, strict_columns=strict_columns)
