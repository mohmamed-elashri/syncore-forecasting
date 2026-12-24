"""Human-readable explanations for decision-engine recommendations.

The engine produces numbers; this module turns one recommendation into

* a headline a planner can read at a glance,
* an ordered narrative that shows how the numbers were built,
* the reason codes with their plain-English meaning, and
* an ``evidence`` structure with one auditable step per decision.

It is pure and deterministic like the engine: no I/O, no randomness, and no
formatting that depends on the machine locale.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from .decision_engine import (
    LeadTimeSource,
    ReasonCode,
    Recommendation,
    ReviewState,
    RiskLevel,
)

__all__ = [
    "REASON_CODE_TEXT",
    "REVIEW_CHECKLIST",
    "Explanation",
    "ReasonCodeNote",
    "explain",
    "explain_all",
]

REASON_CODE_TEXT: dict[str, str] = {
    ReasonCode.BREACHED_ROP: (
        "Inventory position is below the reorder point, so replenishment is due now."
    ),
    ReasonCode.STOCKOUT_WITHIN_LEAD_TIME: (
        "Projected stock runs out before the supplier can deliver, so the gap "
        "cannot be closed by a normal order."
    ),
    ReasonCode.STOCKOUT_WITHIN_HORIZON: (
        "Projected stock runs out inside the projection horizon, but after the "
        "lead time."
    ),
    ReasonCode.COLD_START_ESTIMATE: (
        "The demand forecast carries quality flags (for example a cold-start or "
        "low-history item); treat the quantity as an estimate and check the "
        "demand basis before approving."
    ),
    ReasonCode.LEAD_TIME_EMPIRICAL_GRN: (
        "Lead time is the empirical GRN lead time measured from this supplier's "
        "goods-receipt history."
    ),
    ReasonCode.LEAD_TIME_STATIC_FALLBACK: (
        "No usable GRN history for this supplier, so the static supplier lead "
        "time was used. Confirm it with the buyer if it looks stale."
    ),
    ReasonCode.ORDER_REQUIRED: "A purchase quantity is suggested for review.",
    ReasonCode.NO_ORDER_REQUIRED: "Coverage is sufficient; no purchase is suggested.",
    ReasonCode.NON_SELLABLE_STOCK_EXCLUDED: (
        "Reserved, quarantined and expired stock was excluded from available to "
        "sell, so it is not counted as coverage."
    ),
    ReasonCode.PACK_ROUNDING_APPLIED: (
        "The quantity was rounded up to whole packs; the order can exceed the "
        "raw need by less than one pack."
    ),
    ReasonCode.MIN_ORDER_QTY_APPLIED: (
        "The raw need was below the supplier minimum order quantity, so the "
        "minimum was used."
    ),
    ReasonCode.MAX_ORDER_QTY_CAPPED: (
        "The raw need was above the maximum order quantity, so it was capped."
    ),
    ReasonCode.TARGET_STOCK_CLAMPED: (
        "Target stock was clamped to the configured minimum or maximum."
    ),
    ReasonCode.OPEN_SUPPLY_INCLUDED: (
        "Confirmed open purchase orders are counted in the inventory position, "
        "so the same gap is not ordered twice."
    ),
    ReasonCode.TRANSFERS_INCLUDED: (
        "Approved transfers move stock between warehouses and are kept separate "
        "from customer demand."
    ),
    ReasonCode.ORDER_GATE_NOT_BREACHED: (
        "The inventory position is above the reorder point, so no purchase order "
        "is suggested this cycle."
    ),
    ReasonCode.LEAD_TIME_ASSUMED: (
        "The lead time is an assumed static supplier value, not measured from "
        "goods-receipt history. Treat the timing and the quantity as planning "
        "estimates and confirm the lead time with the buyer."
    ),
    ReasonCode.SETTINGS_CONFLICT: (
        "Supplier settings contradict each other (minimum order quantity above "
        "the maximum), so no quantity was calculated. Fix the settings and "
        "rerun; the engine does not choose between them."
    ),
    ReasonCode.ORDER_BLOCKED_BY_PACK_AND_CAP: (
        "The maximum order quantity is smaller than one pack, so whole-pack "
        "rounding produces zero despite a positive need. Raise the maximum or "
        "reduce the pack size."
    ),
}

REVIEW_CHECKLIST: dict[str, str] = {
    RiskLevel.CRITICAL: (
        "Escalate: stock is projected to run out within the lead time. Agree an "
        "expedite, a transfer or a substitution with the buyer."
    ),
    RiskLevel.HIGH: (
        "Place the suggested order in the ERP after checking the quantity against "
        "open supply."
    ),
    RiskLevel.MEDIUM: (
        "No reorder-point breach yet, but a stockout is projected inside the "
        "horizon. Review the next cycle."
    ),
    RiskLevel.LOW: "No action needed; keep the item on the normal review cycle.",
}


def _fmt(value: Decimal | None) -> str:
    """Format a Decimal for people: grouped thousands, exactly 4 decimals."""
    if value is None:
        return "n/a"
    return f"{Decimal(value):,.4f}"


@dataclass(frozen=True)
class ReasonCodeNote:
    """One reason code with the explanation a reviewer needs."""

    code: str
    text: str

    def as_dict(self) -> dict:
        return {"code": self.code, "text": self.text}


@dataclass(frozen=True)
class Explanation:
    """A recommendation rendered for a human reviewer."""

    headline: str
    summary: str
    steps: tuple[str, ...]
    reason_codes: tuple[str, ...]
    reason_code_notes: tuple[ReasonCodeNote, ...]
    checklist: str
    review_state: str
    evidence: dict

    def as_text(self) -> str:
        """Plain-text rendering for logs, tickets and email review."""
        lines = [self.headline, "", self.summary, "", "How the numbers were built:"]
        lines.extend(f"  {index}. {step}" for index, step in enumerate(self.steps, 1))
        lines.append("")
        lines.append("Reason codes:")
        lines.extend(f"  - {note.code}: {note.text}" for note in self.reason_code_notes)
        lines.append("")
        lines.append(f"Reviewer action: {self.checklist}")
        lines.append(f"Review state: {self.review_state} (no action is taken automatically)")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "headline": self.headline,
            "summary": self.summary,
            "steps": list(self.steps),
            "reason_codes": list(self.reason_codes),
            "reason_code_notes": [note.as_dict() for note in self.reason_code_notes],
            "checklist": self.checklist,
            "review_state": self.review_state,
            "evidence": self.evidence,
        }


def _stockout_phrase(recommendation: Recommendation) -> str:
    if recommendation.first_stockout_date is None:
        return "no stockout is projected inside the horizon"
    cover = recommendation.days_of_cover
    cover_text = f"{_fmt(cover)} days of cover" if cover is not None else "unknown cover"
    return (
        f"stock is projected to run out on "
        f"{recommendation.first_stockout_date.isoformat()} ({cover_text})"
    )


def _headline(recommendation: Recommendation) -> str:
    item = recommendation.item_id
    warehouse = recommendation.warehouse_id
    quantity = recommendation.suggested_order_quantity
    if recommendation.settings_conflict is not None:
        return (
            f"Settings conflict for {item} at {warehouse}: "
            "no quantity suggested (review required)"
        )
    if ReasonCode.ORDER_BLOCKED_BY_PACK_AND_CAP in recommendation.reason_codes:
        return (
            f"No legal quantity for {item} at {warehouse}: the maximum order "
            "quantity is below one pack (review required)"
        )
    if quantity > 0:
        return (
            f"Order {_fmt(quantity)} units of {item} for {warehouse} "
            f"({recommendation.risk_level} risk, review required)"
        )
    return (
        f"No order for {item} at {warehouse} "
        f"({recommendation.risk_level} risk, coverage sufficient)"
    )


def _summary(recommendation: Recommendation) -> str:
    evidence = recommendation.evidence
    inventory = evidence["inventory"]
    lead_source = (
        "empirical GRN lead time"
        if recommendation.lead_time_source == LeadTimeSource.EMPIRICAL_GRN
        else "static supplier lead time (no GRN history)"
    )
    position_note = (
        "at or above"
        if recommendation.inventory_position >= recommendation.reorder_point
        else "below"
    )
    parts = [
        (
            f"{recommendation.item_id} at {recommendation.warehouse_id} has "
            f"{_fmt(recommendation.available_to_sell)} units available to sell "
            f"from {_fmt(inventory['on_hand'])} on hand after excluding "
            f"{_fmt(inventory['non_sellable_total'])} reserved, quarantined or "
            f"expired units."
        ),
        (
            f"With a {_fmt(recommendation.lead_time_days)}-day {lead_source} the "
            f"reorder point is {_fmt(recommendation.reorder_point)} units, and the "
            f"inventory position of {_fmt(recommendation.inventory_position)} is "
            f"{position_note} it."
        ),
        (
            f"Target stock is {_fmt(recommendation.target_stock)} units, so the raw "
            f"need is {_fmt(recommendation.raw_order_need)} and the suggested order "
            f"is {_fmt(recommendation.suggested_order_quantity)} units; "
            f"{_stockout_phrase(recommendation)}."
        ),
    ]
    if recommendation.risk_level == RiskLevel.CRITICAL:
        parts.append("This is a critical gap: the normal lead time cannot close it.")
    if not recommendation.lead_time_is_measured:
        parts.append(
            f"The lead time is an assumed static value, not a measured one "
            f"(confidence {recommendation.lead_time_confidence}), so the quantity "
            "is a planning estimate until GRN history exists."
        )
    if recommendation.settings_conflict is not None:
        parts.append(recommendation.settings_conflict["message"])
    return " ".join(parts)


def _order_step(recommendation: Recommendation) -> str:
    """Explain the quantity, including a cap step-down, a block or a conflict."""
    calc = recommendation.evidence["calculations"]
    rounding = calc["pack_rounding"]
    pack_size = rounding["pack_size"]

    if recommendation.settings_conflict is not None:
        return (
            "Order quantity: none calculated. The supplier settings conflict "
            f"(minimum {recommendation.settings_conflict['min_order_qty']} above "
            f"maximum {recommendation.settings_conflict['max_order_qty']}), so the "
            "engine leaves the quantity empty for review instead of choosing one "
            "of the two settings."
        )
    if rounding["blocked_by_cap"]:
        return (
            f"Order quantity: none. The clamped need of "
            f"{rounding['clamped_order_need']} needs at least one pack of "
            f"{pack_size}, which already exceeds the maximum order quantity of "
            f"{rounding['max_order_qty']}, so no legal whole-pack quantity exists."
        )

    text = (
        f"Order quantity: clamped need {rounding['clamped_order_need']} rounded "
        f"up to {rounding['packs_before_cap']} pack(s) of {pack_size} = "
        f"{rounding['quantity_before_cap']} units"
    )
    if rounding["packs_after_cap"] != rounding["packs_before_cap"]:
        text += (
            f"; the hard cap of {rounding['max_order_qty']} then steps down to "
            f"{rounding['packs_after_cap']} pack(s) = "
            f"{rounding['final_quantity']} units."
        )
    else:
        text += "."
    return text


def _steps(recommendation: Recommendation) -> tuple[str, ...]:
    evidence = recommendation.evidence
    inventory = evidence["inventory"]
    forecast = evidence["forecast"]
    lead_time = evidence["lead_time"]
    calc = evidence["calculations"]
    policy = evidence["policy"]
    safety = policy["safety_stock"]

    steps = [
        (
            "Starting stock: available_to_sell = on_hand "
            f"({_fmt(inventory['on_hand'])}) - reserved "
            f"({_fmt(inventory['reserved'])}) - quarantined "
            f"({_fmt(inventory['quarantined'])}) - expired "
            f"({_fmt(inventory['expired_non_sellable'])}) = "
            f"{_fmt(recommendation.available_to_sell)}."
        ),
        (
            f"Demand basis: {_fmt(forecast['average_daily_demand'])} units per day "
            f"on average over {forecast['horizon_days']} days "
            f"({_fmt(forecast['total_demand'])} units in total)."
        ),
        (
            f"Lead time: {_fmt(recommendation.lead_time_days)} days, source "
            f"{lead_time['source']}, confidence "
            f"{recommendation.lead_time_confidence}"
            + (
                ", measured from GRN history"
                + (
                    f" ({lead_time['grn_sample_size']} receipts)."
                    if lead_time["grn_sample_size"] is not None
                    else "."
                )
                if lead_time["is_measured"]
                else (
                    ": an assumed static supplier value with no GRN history, "
                    "so it is not a measured lead time."
                )
            )
        ),
        (
            f"Lead-time demand: forecast demand over the lead time = "
            f"{_fmt(recommendation.lead_time_demand)} units."
        ),
        (
            f"Safety stock: {safety['method']} policy gives "
            f"{_fmt(recommendation.safety_stock)} units."
        ),
        (
            f"Reorder point = lead-time demand + safety stock = "
            f"{_fmt(recommendation.lead_time_demand)} + "
            f"{_fmt(recommendation.safety_stock)} = "
            f"{_fmt(recommendation.reorder_point)} units."
        ),
        (
            f"Inventory position = available to sell "
            f"({_fmt(recommendation.available_to_sell)}) + confirmed open supply "
            f"({_fmt(calc['open_supply'])}) + transfer-ins "
            f"({_fmt(calc['inbound_transfers'])}) - approved outflows "
            f"({_fmt(calc['approved_outflows'])}) - transfer-outs "
            f"({_fmt(calc['outbound_transfers'])}) = "
            f"{_fmt(recommendation.inventory_position)} units."
        ),
        (
            f"Target stock = lead-time demand "
            f"({_fmt(recommendation.lead_time_demand)}) + review-period demand "
            f"({_fmt(recommendation.review_period_demand)}) + safety stock "
            f"({_fmt(recommendation.safety_stock)}) = "
            f"{_fmt(recommendation.target_stock)} units"
            + (
                " after clamping."
                if ReasonCode.TARGET_STOCK_CLAMPED in recommendation.reason_codes
                else "."
            )
        ),
        (
            f"Raw order need = max(0, target stock - inventory position) = "
            f"max(0, {_fmt(recommendation.target_stock)} - "
            f"{_fmt(recommendation.inventory_position)}) = "
            f"{_fmt(recommendation.raw_order_need)} units."
        ),
        _order_step(recommendation),
        (
            f"Projection: {_stockout_phrase(recommendation)}; projected closing "
            f"stock at the end of the horizon is "
            f"{_fmt(evidence['coverage']['projected_closing_stock_end'])} units."
        ),
    ]
    if recommendation.estimated_order_value is not None:
        steps.append(
            f"Estimated order value at unit cost: "
            f"{_fmt(recommendation.estimated_order_value)} "
            f"{evidence['item']['currency']}."
        )
    return tuple(steps)


def _audit_evidence(recommendation: Recommendation) -> dict:
    """Structured decision trail a reviewer can walk step by step."""
    evidence = recommendation.evidence
    inventory = evidence["inventory"]
    forecast = evidence["forecast"]
    lead_time = evidence["lead_time"]
    calc = evidence["calculations"]
    policy = evidence["policy"]
    coverage = evidence["coverage"]

    trail = [
        {
            "step": 1,
            "name": "available_to_sell",
            "formula": "on_hand - reserved - quarantined - expired_non_sellable",
            "value": str(recommendation.available_to_sell),
            "operands": {
                "on_hand": inventory["on_hand"],
                "reserved": inventory["reserved"],
                "quarantined": inventory["quarantined"],
                "expired_non_sellable": inventory["expired_non_sellable"],
            },
        },
        {
            "step": 2,
            "name": "average_daily_demand",
            "formula": "sum(daily forecast over horizon) / horizon_days",
            "value": forecast["average_daily_demand"],
            "operands": {
                "horizon_days": forecast["horizon_days"],
                "total_demand": forecast["total_demand"],
            },
        },
        {
            "step": 3,
            "name": "lead_time_days",
            "formula": "empirical GRN lead time, else static supplier lead time",
            "value": str(recommendation.lead_time_days),
            "operands": {
                "source": lead_time["source"],
                "confidence": lead_time["confidence"],
                "is_measured": lead_time["is_measured"],
                "grn_sample_size": lead_time["grn_sample_size"],
                "empirical_days": lead_time["empirical_days"],
                "static_days": lead_time["static_days"],
                "note": lead_time["note"],
            },
        },
        {
            "step": 4,
            "name": "lead_time_demand",
            "formula": "sum(daily forecast over lead time days)",
            "value": str(recommendation.lead_time_demand),
            "operands": {"lead_time_days": str(recommendation.lead_time_days)},
        },
        {
            "step": 5,
            "name": "safety_stock",
            "formula": (
                "z * sigma * sqrt(lead_time_days)"
                if policy["safety_stock"]["method"] == "z_sigma"
                else "safety_days * average_daily_demand"
            ),
            "value": str(recommendation.safety_stock),
            "operands": dict(policy["safety_stock"]),
        },
        {
            "step": 6,
            "name": "reorder_point",
            "formula": "lead_time_demand + safety_stock",
            "value": str(recommendation.reorder_point),
            "operands": {
                "lead_time_demand": str(recommendation.lead_time_demand),
                "safety_stock": str(recommendation.safety_stock),
            },
        },
        {
            "step": 7,
            "name": "inventory_position",
            "formula": (
                "available_to_sell + confirmed open supply + transfer-ins "
                "- approved outflows - transfer-outs"
            ),
            "value": str(recommendation.inventory_position),
            "operands": {
                "available_to_sell": str(recommendation.available_to_sell),
                "open_supply": calc["open_supply"],
                "inbound_transfers": calc["inbound_transfers"],
                "approved_outflows": calc["approved_outflows"],
                "outbound_transfers": calc["outbound_transfers"],
            },
        },
        {
            "step": 8,
            "name": "target_stock",
            "formula": "lead_time_demand + review_period_demand + safety_stock, clamped",
            "value": str(recommendation.target_stock),
            "operands": {
                "lead_time_demand": str(recommendation.lead_time_demand),
                "review_period_demand": str(recommendation.review_period_demand),
                "safety_stock": str(recommendation.safety_stock),
                "target_stock_raw": calc["target_stock_raw"],
                "min_target_stock": policy["min_target_stock"],
                "max_target_stock": policy["max_target_stock"],
            },
        },
        {
            "step": 9,
            "name": "raw_order_need",
            "formula": "max(0, target_stock - inventory_position)",
            "value": str(recommendation.raw_order_need),
            "operands": {
                "target_stock": str(recommendation.target_stock),
                "inventory_position": str(recommendation.inventory_position),
            },
        },
        {
            "step": 10,
            "name": "suggested_order_quantity",
            "formula": (
                "ceil(clamp(raw_order_need, min_order_qty, max_order_qty) / pack_size) "
                "* pack_size"
            ),
            "value": str(recommendation.suggested_order_quantity),
            "operands": {
                "raw_order_need": str(recommendation.raw_order_need),
                "clamped_order_need": calc["clamped_order_need"],
                "pack_size": policy["pack_size"],
                "pack_count": calc["pack_count"],
                "min_order_qty": policy["min_order_qty"],
                "max_order_qty": policy["max_order_qty"],
                "pack_rounding": calc["pack_rounding"],
            },
        },
        {
            "step": 11,
            "name": "coverage",
            "formula": (
                "daily projection of closing stock from available_to_sell with "
                "receipts, transfers and outflows, then first day at or below zero"
            ),
            "value": coverage["risk_level"],
            "operands": {
                "first_stockout_day": coverage["first_stockout_day"],
                "first_stockout_date": coverage["first_stockout_date"],
                "days_of_cover": coverage["days_of_cover"],
                "projected_closing_stock_end": coverage["projected_closing_stock_end"],
                "breached_reorder_point": coverage["breached_reorder_point"],
            },
        },
    ]

    assumptions = [
        f"Projection horizon is {policy['horizon_days']} days.",
        f"Review period is {policy['review_period_days']} days.",
        f"Safety stock policy is '{policy['safety_stock']['method']}'.",
        f"Pack size is {policy['pack_size']} and minimum order quantity is "
        f"{policy['min_order_qty']}.",
        f"Only supply and approved outflows landing within "
        f"{policy['supply_window_days']} days count in the inventory position.",
        "All quantities are Decimal with 4 decimal places.",
    ]
    if forecast["quality_flags"]:
        assumptions.append(
            "Forecast quality flags in force: "
            + ", ".join(forecast["quality_flags"])
            + "."
        )

    return {
        "engine": evidence["engine"],
        "item": evidence["item"],
        "inputs": {
            "inventory": inventory,
            "forecast": forecast,
            "lead_time": lead_time,
            "policy": policy,
        },
        "trail": trail,
        "outcome": {
            "risk_level": recommendation.risk_level,
            "suggested_order_quantity": str(recommendation.suggested_order_quantity),
            "estimated_order_value": (
                None
                if recommendation.estimated_order_value is None
                else str(recommendation.estimated_order_value)
            ),
            "reason_codes": list(recommendation.reason_codes),
        },
        "projection": coverage["projection"],
        "assumptions": assumptions,
        "settings_conflict": recommendation.settings_conflict,
        "actions": {
            "review_state": ReviewState.PENDING,
            "automatic_actions": [],
            "note": (
                "Review-only: the engine recommends, it never creates purchase "
                "orders, stock movements or accounting entries."
            ),
        },
    }


def _checklist(recommendation: Recommendation) -> str:
    parts = [
        REVIEW_CHECKLIST.get(
            recommendation.risk_level, "Review the recommendation before acting."
        )
    ]
    if recommendation.settings_conflict is not None:
        parts.append(
            "Resolve the supplier settings conflict before any quantity is "
            "ordered; the engine deliberately suggests none."
        )
    if not recommendation.lead_time_is_measured:
        parts.append(
            "Confirm the static supplier lead time before trusting the timing."
        )
    if ReasonCode.ORDER_BLOCKED_BY_PACK_AND_CAP in recommendation.reason_codes:
        parts.append(
            "The maximum order quantity is below one pack, so nothing could be "
            "ordered; fix the item settings."
        )
    return " ".join(parts)


def explain(recommendation: Recommendation) -> Explanation:
    """Build a reviewer-facing explanation for one recommendation."""
    codes = tuple(recommendation.reason_codes)
    notes = tuple(
        ReasonCodeNote(code=code, text=REASON_CODE_TEXT.get(code, "No explanation registered."))
        for code in codes
    )
    return Explanation(
        headline=_headline(recommendation),
        summary=_summary(recommendation),
        steps=_steps(recommendation),
        reason_codes=codes,
        reason_code_notes=notes,
        checklist=_checklist(recommendation),
        review_state=recommendation.review_state,
        evidence=_audit_evidence(recommendation),
    )


def explain_all(recommendations: Sequence[Recommendation]) -> list[Explanation]:
    """Explain a batch, preserving order."""
    return [explain(recommendation) for recommendation in recommendations]
