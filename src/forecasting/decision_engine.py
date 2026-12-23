"""Deterministic inventory decision engine for SYNCORE Hyper Model V1 (Part B).

The engine is a *review-only* decision aid. It never creates purchase orders,
stock movements or accounting entries: every recommendation comes back with
``review_state = "PENDING"`` for a human planner to approve or reject.

Design rules (see ``.cursorrules`` section 4):

* Pure and deterministic - no I/O, no randomness, no network, no database.
  The same input always produces byte-identical evidence.
* Every quantity and money value is a ``Decimal`` quantised to 4 decimal
  places (``Decimal(18, 4)`` at the persistence boundary).
* Coverage starts from ``available_to_sell``, never from ``on_hand``.
* ML predicts daily demand only; this module turns that forecast into a
  reorder point, a target stock and a suggested order quantity.
* A missing GRN history falls back to the static supplier lead time instead
  of stopping, and the choice is recorded as ``lead_time_source``.

Documented defaults for values the written specification leaves open. They are
parameters, and the operational ones are experimental values awaiting testing
on real data, not approved operating policy.

============================  =========================  ======================
Parameter                     Default                    Why
============================  =========================  ======================
``horizon_days``              ``14``                     Two review periods of
                                                         daily projection
                                                         (experimental).
``review_period_days``        ``7``                      Weekly replenishment
                                                         review cycle
                                                         (experimental).
``SafetyStockPolicy.method``  ``"safety_days"``          Does not assume a
                                                         normal demand error.
``SafetyStockPolicy.
safety_days``                 ``3``                      Three days of average
                                                         forecast as buffer
                                                         (experimental).
``pack_size``                 ``1``                      No rounding when the
                                                         item has no pack.
``min_order_qty``             ``0``                      No minimum.
``max_order_qty``             ``None``                   No cap.
``order_gate``                ``"reorder_point"``        No order while the
                                                         position is above the
                                                         reorder point.
``supply_horizon_days``       ``horizon_days``           Only supply that lands
                                                         inside the projection
                                                         counts as open supply.
============================  =========================  ======================

The three operational defaults marked *experimental* (horizon, review period,
safety days) are starting points for testing on real data, not approved
operating policy.

All of them are explicit keyword arguments, so a caller can override any of
them without editing this module.

Decision rules applied in order
-------------------------------
``inventory_position``
    ``available_to_sell + confirmed open supply + approved transfer-ins
    - approved outflows - approved transfer-outs``. Only supply and outflows
    landing inside the projection horizon count, so a purchase order promised
    for next year cannot mask a shortage next week.
``raw_order_need``
    ``max(0, target_stock - inventory_position)``, computed only when the
    inventory position is at or below the reorder point. Above the reorder
    point no quantity is suggested at all. ``order_gate="target_stock"`` is
    kept as an experimental mode that always orders up to target stock.
``suggested_order_quantity``
    ``ceil(clamp(raw_need, min_order_qty, max_order_qty) / pack_size) *
    pack_size``, then a hard cap: the final quantity never exceeds
    ``max_order_qty``, applied after pack rounding by stepping down to whole
    packs (need 20, cap 15, pack 6 gives 12). When the cap is smaller than one
    pack the result is zero and the evidence says why.
``settings conflict``
    ``min_order_qty`` above ``max_order_qty`` is never resolved by silently
    honouring one of them: the recommendation comes back with
    ``review_state = "PENDING_SETTINGS_CONFLICT"``, no quantity and the
    conflicting settings in the evidence.
``risk_level``
    ``CRITICAL`` when nothing is sellable or the projection reaches zero on or
    before the lead-time ceiling; ``HIGH`` when the reorder point is breached
    but the lead time can still cover demand; ``MEDIUM`` when a stockout falls
    inside the horizon but after the lead time; ``LOW`` otherwise.
``lead time confidence``
    An empirical GRN lead time is ``HIGH`` confidence (``MEDIUM`` below five
    GRNs); a static supplier lead time is ``LOW`` and flagged
    ``LEAD_TIME_ASSUMED``, never presented as if it had been measured.
``days_of_cover``
    Fractional days until the first day whose closing stock is at or below
    zero: whole days before that day plus the part of the day the opening
    stock covers. ``None`` when the projection never reaches zero, in which
    case ``first_stockout_date`` is also ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import (
    Decimal,
    InvalidOperation,
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_UP,
)
from typing import Iterable, Sequence

__all__ = [
    "DECIMAL_PLACES",
    "Q4",
    "ZERO",
    "ReasonCode",
    "RiskLevel",
    "ReviewState",
    "LeadTimeSource",
    "InventorySnapshot",
    "TimedQuantity",
    "ConfirmedReceipt",
    "TransferIn",
    "TransferOut",
    "OtherOutflow",
    "LeadTimePolicy",
    "SafetyStockPolicy",
    "DayProjection",
    "RecommendationRequest",
    "Recommendation",
    "to_decimal",
    "q4",
    "project_daily_stock",
    "build_recommendation",
]

DECIMAL_PLACES = 4
Q4 = Decimal("0.0001")
ZERO = Decimal("0.0000")


# ---------------------------------------------------------------------------
# Decimal helpers
# ---------------------------------------------------------------------------
def to_decimal(value: object) -> Decimal:
    """Convert ``value`` to ``Decimal`` without binary float noise.

    Floats are converted through their shortest repr (``Decimal(str(x))``) so
    ``0.1`` becomes ``Decimal("0.1")`` rather than the binary expansion.
    Booleans, ``None``, NaN and infinities are rejected: silently treating
    them as zero would fabricate stock.
    """
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, bool):
        raise TypeError("bool is not a valid quantity; pass a number.")
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, float):
        result = Decimal(str(value))
    elif isinstance(value, str):
        try:
            result = Decimal(value.strip())
        except InvalidOperation as exc:  # pragma: no cover - defensive
            raise ValueError(f"{value!r} is not a valid decimal number.") from exc
    else:
        raise TypeError(f"Unsupported numeric type: {type(value).__name__}")
    if not result.is_finite():
        raise ValueError("Quantities must be finite numbers.")
    return result


def q4(value: object) -> Decimal:
    """Quantise to the 4-decimal storage precision used across SYNCORE."""
    return to_decimal(value).quantize(Q4, rounding=ROUND_HALF_UP)


def _q4_up(value: object) -> Decimal:
    return to_decimal(value).quantize(Q4, rounding=ROUND_CEILING)


def _sqrt(value: Decimal) -> Decimal:
    """Square root with enough precision for a 4-decimal result."""
    if value < 0:
        raise ValueError("Cannot take the square root of a negative number.")
    if value == 0:
        return Decimal("0")
    return value.sqrt()


# ---------------------------------------------------------------------------
# Enumerations expressed as string constants (JSON-friendly, no I/O)
# ---------------------------------------------------------------------------
class RiskLevel:
    """Coverage risk for the reviewed item/warehouse pair."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    ALL = (LOW, MEDIUM, HIGH, CRITICAL)


class ReviewState:
    """A recommendation is always produced for human review, never executed.

    ``PENDING`` is the normal state. ``PENDING_SETTINGS_CONFLICT`` marks a
    recommendation the engine refuses to size because the supplier settings
    contradict each other; it still goes to a human, it is never resolved by
    picking one of the two settings silently.
    """

    PENDING = "PENDING"
    PENDING_SETTINGS_CONFLICT = "PENDING_SETTINGS_CONFLICT"


class LeadTimeSource:
    """Where the lead time used for this recommendation came from."""

    EMPIRICAL_GRN = "EMPIRICAL_GRN"
    STATIC_FALLBACK = "STATIC_FALLBACK"


class ReasonCode:
    """Auditable reason codes attached to every recommendation."""

    BREACHED_ROP = "BREACHED_ROP"
    STOCKOUT_WITHIN_LEAD_TIME = "STOCKOUT_WITHIN_LEAD_TIME"
    COLD_START_ESTIMATE = "COLD_START_ESTIMATE"
    LEAD_TIME_EMPIRICAL_GRN = "LEAD_TIME_EMPIRICAL_GRN"
    LEAD_TIME_STATIC_FALLBACK = "LEAD_TIME_STATIC_FALLBACK"
    # Additional codes that make the decision easier to audit.
    ORDER_REQUIRED = "ORDER_REQUIRED"
    NO_ORDER_REQUIRED = "NO_ORDER_REQUIRED"
    NON_SELLABLE_STOCK_EXCLUDED = "NON_SELLABLE_STOCK_EXCLUDED"
    STOCKOUT_WITHIN_HORIZON = "STOCKOUT_WITHIN_HORIZON"
    PACK_ROUNDING_APPLIED = "PACK_ROUNDING_APPLIED"
    MIN_ORDER_QTY_APPLIED = "MIN_ORDER_QTY_APPLIED"
    MAX_ORDER_QTY_CAPPED = "MAX_ORDER_QTY_CAPPED"
    TARGET_STOCK_CLAMPED = "TARGET_STOCK_CLAMPED"
    OPEN_SUPPLY_INCLUDED = "OPEN_SUPPLY_INCLUDED"
    TRANSFERS_INCLUDED = "TRANSFERS_INCLUDED"
    ORDER_GATE_NOT_BREACHED = "ORDER_GATE_NOT_BREACHED"
    LEAD_TIME_ASSUMED = "LEAD_TIME_ASSUMED"
    SETTINGS_CONFLICT = "SETTINGS_CONFLICT"
    ORDER_BLOCKED_BY_PACK_AND_CAP = "ORDER_BLOCKED_BY_PACK_AND_CAP"

    ALL = (
        BREACHED_ROP,
        STOCKOUT_WITHIN_LEAD_TIME,
        COLD_START_ESTIMATE,
        LEAD_TIME_EMPIRICAL_GRN,
        LEAD_TIME_STATIC_FALLBACK,
        ORDER_REQUIRED,
        NO_ORDER_REQUIRED,
        NON_SELLABLE_STOCK_EXCLUDED,
        STOCKOUT_WITHIN_HORIZON,
        PACK_ROUNDING_APPLIED,
        MIN_ORDER_QTY_APPLIED,
        MAX_ORDER_QTY_CAPPED,
        TARGET_STOCK_CLAMPED,
        OPEN_SUPPLY_INCLUDED,
        TRANSFERS_INCLUDED,
        ORDER_GATE_NOT_BREACHED,
        LEAD_TIME_ASSUMED,
        SETTINGS_CONFLICT,
        ORDER_BLOCKED_BY_PACK_AND_CAP,
    )


# ---------------------------------------------------------------------------
# Input model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InventorySnapshot:
    """Stock on hand at the review moment, split by sellability.

    Only ``available_to_sell`` may be used as coverage::

        available_to_sell = on_hand - reserved - quarantined - expired_non_sellable
    """

    on_hand: Decimal = ZERO
    reserved: Decimal = ZERO
    quarantined: Decimal = ZERO
    expired_non_sellable: Decimal = ZERO

    def __post_init__(self) -> None:
        for name in ("on_hand", "reserved", "quarantined", "expired_non_sellable"):
            raw = getattr(self, name)
            value = q4(raw)
            if value < 0:
                raise ValueError(f"{name} must be >= 0 (got {value}).")
            object.__setattr__(self, name, value)
        non_sellable = self.reserved + self.quarantined + self.expired_non_sellable
        if non_sellable > self.on_hand:
            raise ValueError(
                "reserved + quarantined + expired_non_sellable "
                f"({q4(non_sellable)}) exceeds on_hand ({self.on_hand})."
            )

    @property
    def available_to_sell(self) -> Decimal:
        """Sellable stock: the only legitimate starting point for coverage."""
        return q4(self.on_hand - self.reserved - self.quarantined - self.expired_non_sellable)

    @property
    def non_sellable_total(self) -> Decimal:
        return q4(self.reserved + self.quarantined + self.expired_non_sellable)


@dataclass(frozen=True)
class TimedQuantity:
    """A dated quantity that moves stock without being customer demand.

    ``offset_days`` is counted from the review ``start_date``: day 1 is the
    first projected day, so an event that happens *today* belongs in the
    inventory snapshot instead.
    """

    offset_days: int
    quantity: Decimal = ZERO
    reference: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.offset_days, bool) or not isinstance(self.offset_days, int):
            raise TypeError("offset_days must be an int.")
        if self.offset_days < 1:
            raise ValueError(
                "offset_days must be >= 1: stock that arrives or leaves today "
                "belongs in the inventory snapshot, not in the projection."
            )
        value = q4(self.quantity)
        if value < 0:
            raise ValueError("quantity must be >= 0; use the opposite event type.")
        object.__setattr__(self, "quantity", value)
        object.__setattr__(self, "reference", str(self.reference or ""))


class ConfirmedReceipt(TimedQuantity):
    """A confirmed purchase-order receipt (open supply) arriving on a day."""


class TransferIn(TimedQuantity):
    """An approved inter-warehouse transfer arriving on a day."""


class TransferOut(TimedQuantity):
    """An approved inter-warehouse transfer leaving on a day.

    Transfers are never demand: the receiving warehouse sees the goods, the
    sending warehouse sees a stock reduction, and customer demand is untouched.
    """


class OtherOutflow(TimedQuantity):
    """Any other approved outflow: write-off, sample, internal issue."""


@dataclass(frozen=True)
class LeadTimePolicy:
    """Supplier lead time in days, empirical first and static as fallback."""

    static_days: Decimal
    empirical_days: Decimal | None = None
    supplier_id: str = ""
    grn_sample_size: int | None = None

    def __post_init__(self) -> None:
        static = q4(self.static_days)
        if static < 0:
            raise ValueError("static_days must be >= 0.")
        object.__setattr__(self, "static_days", static)
        if self.empirical_days is not None:
            empirical = q4(self.empirical_days)
            if empirical < 0:
                raise ValueError("empirical_days must be >= 0.")
            object.__setattr__(self, "empirical_days", empirical)
        object.__setattr__(self, "supplier_id", str(self.supplier_id or ""))
        if self.grn_sample_size is not None:
            if isinstance(self.grn_sample_size, bool) or not isinstance(
                self.grn_sample_size, int
            ):
                raise TypeError("grn_sample_size must be an int.")
            if self.grn_sample_size < 0:
                raise ValueError("grn_sample_size must be >= 0.")

    @property
    def days(self) -> Decimal:
        """The lead time actually used (empirical when present)."""
        if self.empirical_days is not None:
            return self.empirical_days
        return self.static_days

    @property
    def source(self) -> str:
        if self.empirical_days is not None:
            return LeadTimeSource.EMPIRICAL_GRN
        return LeadTimeSource.STATIC_FALLBACK

    @property
    def is_measured(self) -> bool:
        """True only when the lead time was measured from real GRN history."""
        return self.empirical_days is not None

    @property
    def confidence(self) -> str:
        """Confidence in the lead time actually used.

        ``HIGH``    measured from at least five GRNs
        ``MEDIUM``  measured, but from fewer than five GRNs
        ``LOW``     an assumed static supplier lead time, not measured at all
        """
        if self.empirical_days is None:
            return "LOW"
        if self.grn_sample_size is not None and self.grn_sample_size < 5:
            return "MEDIUM"
        return "HIGH"


@dataclass(frozen=True)
class SafetyStockPolicy:
    """How the safety buffer is computed.

    ``z_sigma``      ``z * sigma * sqrt(lead_time_days)``
    ``safety_days``  ``safety_days * average daily forecast`` (default)
    """

    method: str = "safety_days"
    z: Decimal = Decimal("1.65")
    sigma: Decimal | None = None
    safety_days: Decimal = Decimal("3")

    def __post_init__(self) -> None:
        method = str(self.method).strip().lower()
        if method not in ("z_sigma", "safety_days"):
            raise ValueError("method must be 'z_sigma' or 'safety_days'.")
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "z", q4(self.z))
        if self.sigma is not None:
            sigma = q4(self.sigma)
            if sigma < 0:
                raise ValueError("sigma must be >= 0.")
            object.__setattr__(self, "sigma", sigma)
        days = q4(self.safety_days)
        if days < 0:
            raise ValueError("safety_days must be >= 0.")
        object.__setattr__(self, "safety_days", days)


# ---------------------------------------------------------------------------
# Daily projection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DayProjection:
    """One projected day. Closing stock is what day ``d`` ends with."""

    day: int
    on_date: date
    opening_stock: Decimal
    confirmed_receipts: Decimal
    transfer_in: Decimal
    demand: Decimal
    other_outflows: Decimal
    transfer_out: Decimal
    closing_stock: Decimal

    def as_evidence(self) -> dict:
        return {
            "day": self.day,
            "date": self.on_date.isoformat(),
            "opening_stock": str(self.opening_stock),
            "confirmed_receipts": str(self.confirmed_receipts),
            "transfer_in": str(self.transfer_in),
            "demand": str(self.demand),
            "other_outflows": str(self.other_outflows),
            "transfer_out": str(self.transfer_out),
            "closing_stock": str(self.closing_stock),
        }


def _sum_by_day(events: Iterable[TimedQuantity], horizon: int) -> dict[int, Decimal]:
    """Fold dated events into day -> total, ignoring anything past the horizon."""
    totals: dict[int, Decimal] = {}
    for event in events:
        if event.offset_days > horizon:
            continue
        totals[event.offset_days] = q4(
            totals.get(event.offset_days, ZERO) + event.quantity
        )
    return totals


def project_daily_stock(
    *,
    start_date: date,
    opening_stock: Decimal,
    daily_demand: Sequence[Decimal],
    horizon_days: int,
    confirmed_receipts: Sequence[TimedQuantity] = (),
    transfer_ins: Sequence[TimedQuantity] = (),
    transfer_outs: Sequence[TimedQuantity] = (),
    other_outflows: Sequence[TimedQuantity] = (),
) -> list[DayProjection]:
    """Project closing stock for each day ``d`` from 1 to ``horizon_days``.

    ``closing(d) = opening(d) + receipts(d) + transfer_in(d) - demand(d)
    - other_outflows(d) - transfer_out(d)`` and ``opening(d + 1)`` is
    ``closing(d)``.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")
    if len(daily_demand) < horizon_days:
        raise ValueError(
            f"daily_demand has {len(daily_demand)} days but the horizon is "
            f"{horizon_days}."
        )

    receipts_by_day = _sum_by_day(confirmed_receipts, horizon_days)
    transfers_in_by_day = _sum_by_day(transfer_ins, horizon_days)
    transfers_out_by_day = _sum_by_day(transfer_outs, horizon_days)
    outflows_by_day = _sum_by_day(other_outflows, horizon_days)

    projections: list[DayProjection] = []
    stock = q4(opening_stock)

    for day in range(1, horizon_days + 1):
        demand = q4(daily_demand[day - 1])
        if demand < 0:
            raise ValueError(f"daily_demand[{day - 1}] must be >= 0.")
        receipts = receipts_by_day.get(day, ZERO)
        transfer_in = transfers_in_by_day.get(day, ZERO)
        transfer_out = transfers_out_by_day.get(day, ZERO)
        outflow = outflows_by_day.get(day, ZERO)

        closing = q4(stock + receipts + transfer_in - demand - outflow - transfer_out)
        projections.append(
            DayProjection(
                day=day,
                on_date=start_date + timedelta(days=day),
                opening_stock=stock,
                confirmed_receipts=receipts,
                transfer_in=transfer_in,
                demand=demand,
                other_outflows=outflow,
                transfer_out=transfer_out,
                closing_stock=closing,
            )
        )
        stock = closing

    return projections


# ---------------------------------------------------------------------------
# Request / recommendation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RecommendationRequest:
    """Everything the engine needs for one item/warehouse recommendation."""

    item_id: str
    warehouse_id: str
    start_date: date
    snapshot: InventorySnapshot
    daily_forecast: Sequence[Decimal]
    lead_time: LeadTimePolicy
    horizon_days: int = 14
    review_period_days: Decimal = Decimal("7")
    safety_stock: SafetyStockPolicy = field(default_factory=SafetyStockPolicy)
    pack_size: Decimal = Decimal("1")
    min_order_qty: Decimal = ZERO
    max_order_qty: Decimal | None = None
    min_target_stock: Decimal | None = None
    max_target_stock: Decimal | None = None
    confirmed_receipts: Sequence[TimedQuantity] = ()
    transfer_ins: Sequence[TimedQuantity] = ()
    transfer_outs: Sequence[TimedQuantity] = ()
    other_outflows: Sequence[TimedQuantity] = ()
    forecast_quality_flags: Sequence[str] = ()
    unit_cost: Decimal | None = None
    currency: str = "EGP"
    order_gate: str = "reorder_point"

    def __post_init__(self) -> None:
        if not str(self.item_id).strip():
            raise ValueError("item_id is required.")
        if not str(self.warehouse_id).strip():
            raise ValueError("warehouse_id is required.")
        if not isinstance(self.start_date, date):
            raise TypeError("start_date must be a datetime.date.")
        if isinstance(self.horizon_days, bool) or not isinstance(self.horizon_days, int):
            raise TypeError("horizon_days must be an int.")
        if self.horizon_days < 1:
            raise ValueError("horizon_days must be at least 1.")

        object.__setattr__(self, "item_id", str(self.item_id))
        object.__setattr__(self, "warehouse_id", str(self.warehouse_id))
        object.__setattr__(
            self, "daily_forecast", tuple(q4(v) for v in self.daily_forecast)
        )
        object.__setattr__(self, "review_period_days", q4(self.review_period_days))
        if self.review_period_days < 0:
            raise ValueError("review_period_days must be >= 0.")

        pack = q4(self.pack_size)
        if pack <= 0:
            raise ValueError("pack_size must be > 0.")
        object.__setattr__(self, "pack_size", pack)

        min_qty = q4(self.min_order_qty)
        if min_qty < 0:
            raise ValueError("min_order_qty must be >= 0.")
        object.__setattr__(self, "min_order_qty", min_qty)

        if self.max_order_qty is not None:
            max_qty = q4(self.max_order_qty)
            if max_qty < 0:
                raise ValueError("max_order_qty must be >= 0.")
            # min_order_qty above max_order_qty is not rejected here: the
            # engine reports it as a settings conflict for human review
            # instead of silently honouring one of the two values.
            object.__setattr__(self, "max_order_qty", max_qty)

        for name in ("min_target_stock", "max_target_stock"):
            raw = getattr(self, name)
            if raw is None:
                continue
            value = q4(raw)
            if value < 0:
                raise ValueError(f"{name} must be >= 0.")
            object.__setattr__(self, name, value)
        if (
            self.min_target_stock is not None
            and self.max_target_stock is not None
            and self.max_target_stock < self.min_target_stock
        ):
            raise ValueError("max_target_stock must be >= min_target_stock.")

        object.__setattr__(
            self,
            "forecast_quality_flags",
            tuple(str(flag).strip() for flag in self.forecast_quality_flags if str(flag).strip()),
        )
        if self.unit_cost is not None:
            cost = q4(self.unit_cost)
            if cost < 0:
                raise ValueError("unit_cost must be >= 0.")
            object.__setattr__(self, "unit_cost", cost)
        object.__setattr__(self, "currency", str(self.currency or ""))
        gate = str(self.order_gate).strip().lower()
        if gate not in ("target_stock", "reorder_point"):
            raise ValueError(
                "order_gate must be 'reorder_point' (default: order only when "
                "the inventory position is at or below the reorder point) or "
                "'target_stock' (experimental: always order up to target stock)."
            )
        object.__setattr__(self, "order_gate", gate)


@dataclass(frozen=True)
class Recommendation:
    """A review-only replenishment recommendation with full evidence."""

    item_id: str
    warehouse_id: str
    start_date: date
    review_state: str
    risk_level: str
    available_to_sell: Decimal
    inventory_position: Decimal
    lead_time_days: Decimal
    lead_time_source: str
    lead_time_confidence: str
    lead_time_is_measured: bool
    lead_time_demand: Decimal
    safety_stock: Decimal
    reorder_point: Decimal
    review_period_demand: Decimal
    target_stock: Decimal
    raw_order_need: Decimal
    suggested_order_quantity: Decimal
    first_stockout_date: date | None
    days_of_cover: Decimal | None
    reason_codes: tuple[str, ...]
    evidence: dict
    estimated_order_value: Decimal | None = None
    settings_conflict: dict | None = None

    def as_dict(self) -> dict:
        """JSON-ready view (Decimals as strings, dates as ISO strings)."""
        return {
            "item_id": self.item_id,
            "warehouse_id": self.warehouse_id,
            "start_date": self.start_date.isoformat(),
            "review_state": self.review_state,
            "risk_level": self.risk_level,
            "available_to_sell": str(self.available_to_sell),
            "inventory_position": str(self.inventory_position),
            "lead_time_days": str(self.lead_time_days),
            "lead_time_source": self.lead_time_source,
            "lead_time_confidence": self.lead_time_confidence,
            "lead_time_is_measured": self.lead_time_is_measured,
            "settings_conflict": self.settings_conflict,
            "lead_time_demand": str(self.lead_time_demand),
            "safety_stock": str(self.safety_stock),
            "reorder_point": str(self.reorder_point),
            "review_period_demand": str(self.review_period_demand),
            "target_stock": str(self.target_stock),
            "raw_order_need": str(self.raw_order_need),
            "suggested_order_quantity": str(self.suggested_order_quantity),
            "first_stockout_date": (
                self.first_stockout_date.isoformat() if self.first_stockout_date else None
            ),
            "days_of_cover": None if self.days_of_cover is None else str(self.days_of_cover),
            "estimated_order_value": (
                None if self.estimated_order_value is None else str(self.estimated_order_value)
            ),
            "reason_codes": list(self.reason_codes),
            "evidence": self.evidence,
        }


def _prorated_demand(daily_forecast: Sequence[Decimal], days: Decimal) -> Decimal:
    """Demand over ``days`` days, prorating a fractional tail day.

    With an integral lead time or review period this is a plain sum; with a
    fractional empirical GRN lead time the last day is weighted by the
    fraction, so the number stays reproducible and explainable.

    A window longer than the forecast is refused instead of indexed past the
    end. A fractional window still needs its own tail day, so ``days`` needs
    ``ceil(days)`` forecast days, and inventing the missing ones would be a
    silent assumption about demand. ``build_recommendation`` checks the same
    bound up front for the horizon, the lead time and the review period
    together; this guard is what makes the helper safe on its own.
    """
    if days <= 0:
        return ZERO
    needed = int(days.to_integral_value(rounding=ROUND_CEILING))
    if needed > len(daily_forecast):
        raise ValueError(
            f"daily_forecast covers {len(daily_forecast)} days but {days} days "
            f"were requested; at least {needed} days are needed."
        )
    full_days = int(days)
    fraction = q4(days - Decimal(full_days))
    total = ZERO
    for index in range(full_days):
        total += q4(daily_forecast[index])
    if fraction > 0:
        total += q4(fraction * q4(daily_forecast[full_days]))
    return q4(total)


def _population_sigma(values: Sequence[Decimal]) -> Decimal:
    """Population standard deviation of the forecast series (ddof = 0)."""
    if not values:
        return ZERO
    count = Decimal(len(values))
    mean = sum((q4(v) for v in values), ZERO) / count
    variance = sum(((q4(v) - mean) ** 2 for v in values), ZERO) / count
    return q4(_sqrt(variance))


def build_recommendation(request: RecommendationRequest) -> Recommendation:
    """Turn one forecast plus current inventory state into a recommendation.

    The function is pure: it reads only its argument and returns a new
    immutable object. It never calls an ERP, a database or a model.
    """
    horizon = request.horizon_days
    lead_days = request.lead_time.days
    review_days = request.review_period_days
    # Every window the engine reads has to fit inside the forecast: the horizon,
    # the lead time and the review period. A fractional window still needs its
    # own tail day, so each one rounds up. Without the review period here a
    # review window longer than the forecast indexed past its end.
    required_forecast_days = max(
        horizon,
        int(lead_days) + (1 if lead_days % 1 else 0),
        int(review_days) + (1 if review_days % 1 else 0),
    )
    if len(request.daily_forecast) < required_forecast_days:
        raise ValueError(
            f"daily_forecast needs at least {required_forecast_days} days "
            f"(horizon {horizon}, lead time {lead_days}, review period "
            f"{review_days}); got {len(request.daily_forecast)}."
        )

    snapshot = request.snapshot
    available = snapshot.available_to_sell
    horizon_forecast = request.daily_forecast[:horizon]
    total_forecast_demand = sum((q4(v) for v in horizon_forecast), ZERO)
    average_daily_demand = q4(total_forecast_demand / Decimal(horizon))

    # --- lead time demand -------------------------------------------------
    lead_time_demand = _prorated_demand(request.daily_forecast, lead_days)

    # --- safety stock -----------------------------------------------------
    policy = request.safety_stock
    if policy.method == "z_sigma":
        sigma = policy.sigma if policy.sigma is not None else _population_sigma(horizon_forecast)
        safety_stock = q4(policy.z * sigma * _sqrt(lead_days))
        safety_stock_detail = {
            "method": "z_sigma",
            "z": str(policy.z),
            "sigma": str(q4(sigma)),
            "sigma_source": "caller" if policy.sigma is not None else "population_std_of_forecast",
            "lead_time_sqrt": str(q4(_sqrt(lead_days))),
        }
    else:
        safety_stock = q4(policy.safety_days * average_daily_demand)
        safety_stock_detail = {
            "method": "safety_days",
            "safety_days": str(policy.safety_days),
            "average_daily_demand": str(average_daily_demand),
        }

    reorder_point = q4(lead_time_demand + safety_stock)
    review_period_demand = _prorated_demand(request.daily_forecast, request.review_period_days)

    # --- inventory position ----------------------------------------------
    supply_window = horizon
    open_supply = ZERO
    for receipt in request.confirmed_receipts:
        if receipt.offset_days <= supply_window:
            open_supply += receipt.quantity
    inbound_transfers = ZERO
    for transfer in request.transfer_ins:
        if transfer.offset_days <= supply_window:
            inbound_transfers += transfer.quantity
    approved_outflows = ZERO
    for outflow in request.other_outflows:
        if outflow.offset_days <= supply_window:
            approved_outflows += outflow.quantity
    outbound_transfers = ZERO
    for transfer in request.transfer_outs:
        if transfer.offset_days <= supply_window:
            outbound_transfers += transfer.quantity

    open_supply = q4(open_supply)
    inbound_transfers = q4(inbound_transfers)
    approved_outflows = q4(approved_outflows)
    outbound_transfers = q4(outbound_transfers)

    inventory_position = q4(
        available + open_supply + inbound_transfers - approved_outflows - outbound_transfers
    )

    # --- target stock -----------------------------------------------------
    target_stock_raw = q4(lead_time_demand + review_period_demand + safety_stock)
    target_stock = target_stock_raw
    target_clamped = False
    if request.min_target_stock is not None and target_stock < request.min_target_stock:
        target_stock = request.min_target_stock
        target_clamped = True
    if request.max_target_stock is not None and target_stock > request.max_target_stock:
        target_stock = request.max_target_stock
        target_clamped = True
    target_stock = q4(target_stock)

    # --- order quantity ---------------------------------------------------
    # The reorder point is the gate. At or below it an order is due; above it
    # nothing is suggested, so a comfortable position never raises a purchase.
    breached_rop = inventory_position <= reorder_point
    gate_open = request.order_gate == "target_stock" or breached_rop
    raw_order_need = (
        q4(max(ZERO, target_stock - inventory_position)) if gate_open else ZERO
    )

    settings_conflict = None
    if (
        request.max_order_qty is not None
        and request.min_order_qty > request.max_order_qty
    ):
        settings_conflict = {
            "code": "MIN_ORDER_QTY_ABOVE_MAX_ORDER_QTY",
            "message": (
                "Supplier settings conflict: min_order_qty "
                f"{request.min_order_qty} is greater than max_order_qty "
                f"{request.max_order_qty}. No quantity satisfies both, so no "
                "quantity is suggested and the settings go to review."
            ),
            "min_order_qty": str(request.min_order_qty),
            "max_order_qty": str(request.max_order_qty),
        }

    clamped_need = raw_order_need
    min_applied = False
    max_applied = False
    pack_count = ZERO
    packs_before_cap = ZERO
    quantity_before_cap = ZERO
    suggested = ZERO
    pack_blocked = False

    if settings_conflict is None and raw_order_need > 0:
        if clamped_need < request.min_order_qty:
            clamped_need = request.min_order_qty
            min_applied = True
        if request.max_order_qty is not None and clamped_need > request.max_order_qty:
            clamped_need = request.max_order_qty
            max_applied = True
        if clamped_need > 0:
            packs_before_cap = to_decimal(
                (clamped_need / request.pack_size).quantize(
                    Decimal("1"), rounding=ROUND_CEILING
                )
            )
            quantity_before_cap = q4(packs_before_cap * request.pack_size)
            pack_count = packs_before_cap
            suggested = quantity_before_cap
            # Hard cap: the final quantity never exceeds max_order_qty. The cap
            # is applied after pack rounding by stepping down to whole packs.
            if request.max_order_qty is not None and suggested > request.max_order_qty:
                pack_count = to_decimal(
                    (request.max_order_qty / request.pack_size).quantize(
                        Decimal("1"), rounding=ROUND_FLOOR
                    )
                )
                suggested = q4(pack_count * request.pack_size)
                max_applied = True
                if suggested == 0:
                    pack_blocked = True
    pack_rounding_applied = bool(
        settings_conflict is None and quantity_before_cap != q4(clamped_need)
    )

    # --- projection -------------------------------------------------------
    projections = project_daily_stock(
        start_date=request.start_date,
        opening_stock=available,
        daily_demand=request.daily_forecast,
        horizon_days=horizon,
        confirmed_receipts=request.confirmed_receipts,
        transfer_ins=request.transfer_ins,
        transfer_outs=request.transfer_outs,
        other_outflows=request.other_outflows,
    )

    first_stockout: DayProjection | None = None
    for day in projections:
        if day.closing_stock <= 0:
            first_stockout = day
            break

    days_of_cover: Decimal | None = None
    if first_stockout is not None:
        previous_closing = first_stockout.opening_stock
        day_outflow = q4(
            first_stockout.demand
            + first_stockout.other_outflows
            + first_stockout.transfer_out
        )
        if day_outflow > 0:
            fraction = min(Decimal("1"), previous_closing / day_outflow)
        else:  # stock already at or below zero entering the day
            fraction = ZERO
        days_of_cover = q4(Decimal(first_stockout.day - 1) + fraction)

    lead_time_ceiling = int(
        lead_days.quantize(Decimal("1"), rounding=ROUND_CEILING)
    )
    stockout_within_lead_time = (
        first_stockout is not None and first_stockout.day <= lead_time_ceiling
    )
    stockout_within_horizon = first_stockout is not None

    # --- risk -------------------------------------------------------------
    if available <= 0 or stockout_within_lead_time:
        risk_level = RiskLevel.CRITICAL
    elif breached_rop:
        risk_level = RiskLevel.HIGH
    elif stockout_within_horizon:
        risk_level = RiskLevel.MEDIUM
    else:
        risk_level = RiskLevel.LOW

    # --- reason codes -----------------------------------------------------
    reason_codes: list[str] = []
    if request.lead_time.source == LeadTimeSource.EMPIRICAL_GRN:
        reason_codes.append(ReasonCode.LEAD_TIME_EMPIRICAL_GRN)
    else:
        reason_codes.append(ReasonCode.LEAD_TIME_STATIC_FALLBACK)
    if breached_rop:
        reason_codes.append(ReasonCode.BREACHED_ROP)
    if stockout_within_lead_time:
        reason_codes.append(ReasonCode.STOCKOUT_WITHIN_LEAD_TIME)
    elif stockout_within_horizon:
        reason_codes.append(ReasonCode.STOCKOUT_WITHIN_HORIZON)
    if request.forecast_quality_flags:
        reason_codes.append(ReasonCode.COLD_START_ESTIMATE)
    if snapshot.non_sellable_total > 0:
        reason_codes.append(ReasonCode.NON_SELLABLE_STOCK_EXCLUDED)
    if open_supply > 0:
        reason_codes.append(ReasonCode.OPEN_SUPPLY_INCLUDED)
    if inbound_transfers > 0 or outbound_transfers > 0:
        reason_codes.append(ReasonCode.TRANSFERS_INCLUDED)
    if target_clamped:
        reason_codes.append(ReasonCode.TARGET_STOCK_CLAMPED)
    if not gate_open:
        reason_codes.append(ReasonCode.ORDER_GATE_NOT_BREACHED)
    if request.lead_time.source == LeadTimeSource.STATIC_FALLBACK:
        reason_codes.append(ReasonCode.LEAD_TIME_ASSUMED)
    if settings_conflict is not None:
        reason_codes.append(ReasonCode.SETTINGS_CONFLICT)
    if pack_blocked:
        reason_codes.append(ReasonCode.ORDER_BLOCKED_BY_PACK_AND_CAP)
    if min_applied:
        reason_codes.append(ReasonCode.MIN_ORDER_QTY_APPLIED)
    if max_applied:
        reason_codes.append(ReasonCode.MAX_ORDER_QTY_CAPPED)
    if pack_rounding_applied:
        reason_codes.append(ReasonCode.PACK_ROUNDING_APPLIED)
    if settings_conflict is None and not pack_blocked:
        reason_codes.append(
            ReasonCode.ORDER_REQUIRED if suggested > 0 else ReasonCode.NO_ORDER_REQUIRED
        )

    estimated_order_value = None
    if request.unit_cost is not None:
        estimated_order_value = q4(suggested * request.unit_cost)

    review_state = (
        ReviewState.PENDING_SETTINGS_CONFLICT
        if settings_conflict is not None
        else ReviewState.PENDING
    )

    evidence = {
        "engine": {
            "name": "syncore-decision-engine",
            "version": "1.0.0",
            "decimal_places": DECIMAL_PLACES,
            "review_only": True,
        },
        "item": {
            "item_id": request.item_id,
            "warehouse_id": request.warehouse_id,
            "start_date": request.start_date.isoformat(),
            "currency": request.currency,
        },
        "policy": {
            "horizon_days": horizon,
            "review_period_days": str(request.review_period_days),
            "pack_size": str(request.pack_size),
            "min_order_qty": str(request.min_order_qty),
            "max_order_qty": (
                None if request.max_order_qty is None else str(request.max_order_qty)
            ),
            "min_target_stock": (
                None if request.min_target_stock is None else str(request.min_target_stock)
            ),
            "max_target_stock": (
                None if request.max_target_stock is None else str(request.max_target_stock)
            ),
            "supply_window_days": supply_window,
            "order_gate": request.order_gate,
            "order_gate_open": gate_open,
            "safety_stock": safety_stock_detail,
        },
        "inventory": {
            "on_hand": str(snapshot.on_hand),
            "reserved": str(snapshot.reserved),
            "quarantined": str(snapshot.quarantined),
            "expired_non_sellable": str(snapshot.expired_non_sellable),
            "non_sellable_total": str(snapshot.non_sellable_total),
            "available_to_sell": str(available),
            "starting_stock_rule": (
                "available_to_sell = on_hand - reserved - quarantined - expired_non_sellable"
            ),
        },
        "forecast": {
            "horizon_days": horizon,
            "total_demand": str(q4(total_forecast_demand)),
            "average_daily_demand": str(average_daily_demand),
            "daily": [str(v) for v in horizon_forecast],
            "quality_flags": list(request.forecast_quality_flags),
        },
        "lead_time": {
            "days": str(lead_days),
            "source": request.lead_time.source,
            "empirical_days": (
                None if request.lead_time.empirical_days is None
                else str(request.lead_time.empirical_days)
            ),
            "static_days": str(request.lead_time.static_days),
            "supplier_id": request.lead_time.supplier_id,
            "is_measured": request.lead_time.is_measured,
            "confidence": request.lead_time.confidence,
            "grn_sample_size": request.lead_time.grn_sample_size,
            "note": (
                "Measured from goods-receipt history for this supplier."
                if request.lead_time.is_measured
                else (
                    "ASSUMED, not measured: no GRN history for this supplier. "
                    "The static supplier lead time is a planning assumption and "
                    "must be confirmed before the quantity is trusted."
                )
            ),
        },
        "calculations": {
            "lead_time_demand": str(lead_time_demand),
            "safety_stock": str(safety_stock),
            "reorder_point": str(reorder_point),
            "review_period_demand": str(review_period_demand),
            "target_stock_raw": str(target_stock_raw),
            "target_stock": str(target_stock),
            "open_supply": str(open_supply),
            "inbound_transfers": str(inbound_transfers),
            "approved_outflows": str(approved_outflows),
            "outbound_transfers": str(outbound_transfers),
            "inventory_position": str(inventory_position),
            "inventory_position_rule": (
                "available_to_sell + confirmed open supply + approved transfer-ins "
                "- approved outflows - approved transfer-outs"
            ),
            "raw_order_need": str(raw_order_need),
            "clamped_order_need": str(q4(clamped_need)),
            "pack_count": str(pack_count),
            "packs_before_cap": str(packs_before_cap),
            "quantity_before_cap": str(quantity_before_cap),
            "suggested_order_quantity": str(suggested),
            "estimated_order_value": (
                None if estimated_order_value is None else str(estimated_order_value)
            ),
            "pack_rounding": {
                "pack_size": str(request.pack_size),
                "clamped_order_need": str(q4(clamped_need)),
                "packs_before_cap": str(packs_before_cap),
                "quantity_before_cap": str(quantity_before_cap),
                "max_order_qty": (
                    None if request.max_order_qty is None
                    else str(request.max_order_qty)
                ),
                "packs_after_cap": str(pack_count),
                "final_quantity": str(suggested),
                "blocked_by_cap": pack_blocked,
                "note": (
                    "The final quantity is capped after pack rounding, so it "
                    "never exceeds max_order_qty."
                    if max_applied and not pack_blocked
                    else (
                        "Pack rounding would give a positive quantity, but the "
                        f"hard cap of {request.max_order_qty} is smaller than one "
                        f"pack of {request.pack_size}, so whole-pack rounding "
                        "produces zero. Either raise max_order_qty or reduce "
                        "pack_size."
                        if pack_blocked
                        else "No cap applied."
                    )
                ),
            },
        },
        "coverage": {
            "risk_level": risk_level,
            "breached_reorder_point": breached_rop,
            "lead_time_ceiling_days": lead_time_ceiling,
            "first_stockout_day": None if first_stockout is None else first_stockout.day,
            "first_stockout_date": (
                None if first_stockout is None else first_stockout.on_date.isoformat()
            ),
            "days_of_cover": None if days_of_cover is None else str(days_of_cover),
            "projected_closing_stock_end": str(projections[-1].closing_stock),
            "projection": [day.as_evidence() for day in projections],
        },
        "review_state": review_state,
        "settings_conflict": settings_conflict,
        "reason_codes": list(reason_codes),
    }

    return Recommendation(
        item_id=request.item_id,
        warehouse_id=request.warehouse_id,
        start_date=request.start_date,
        review_state=review_state,
        risk_level=risk_level,
        available_to_sell=available,
        inventory_position=inventory_position,
        lead_time_days=q4(lead_days),
        lead_time_source=request.lead_time.source,
        lead_time_confidence=request.lead_time.confidence,
        lead_time_is_measured=request.lead_time.is_measured,
        lead_time_demand=lead_time_demand,
        safety_stock=safety_stock,
        reorder_point=reorder_point,
        review_period_demand=review_period_demand,
        target_stock=target_stock,
        raw_order_need=raw_order_need,
        suggested_order_quantity=suggested,
        first_stockout_date=None if first_stockout is None else first_stockout.on_date,
        days_of_cover=days_of_cover,
        reason_codes=tuple(reason_codes),
        evidence=evidence,
        estimated_order_value=estimated_order_value,
        settings_conflict=settings_conflict,
    )
