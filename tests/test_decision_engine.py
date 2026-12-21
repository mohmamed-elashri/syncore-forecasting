"""Mandatory scenarios for the deterministic inventory decision engine.

Every assertion pins an exact 4-decimal value, so a change in the arithmetic
fails loudly instead of drifting.
"""

from datetime import date
from decimal import Decimal

import pytest

from src.forecasting.decision_engine import (
    ConfirmedReceipt,
    InventorySnapshot,
    LeadTimePolicy,
    LeadTimeSource,
    OtherOutflow,
    ReasonCode,
    RecommendationRequest,
    ReviewState,
    RiskLevel,
    SafetyStockPolicy,
    TransferIn,
    TransferOut,
    build_recommendation,
    project_daily_stock,
    q4,
)
from src.forecasting.explainer import explain

START = date(2026, 3, 1)
D = Decimal

# 20 units a day for 14 days: average 20, 280 over the horizon.
FLAT_DEMAND = [D("20")] * 14
# Empirical GRN lead time 5 days, static supplier fallback 9 days.
LEAD = LeadTimePolicy(static_days=D("9"), empirical_days=D("5"), supplier_id="SUP-1")
# Default policy: 3 safety days x 20 units = 60 units of safety stock.
# lead-time demand 100 + safety 60 = reorder point 160.
# target stock 100 + review demand 140 + 60 = 300.


def make_request(**overrides) -> RecommendationRequest:
    """A stable baseline request: one SKU, one warehouse, flat demand."""
    base = dict(
        item_id="SKU_001",
        warehouse_id="WH_CAIRO",
        start_date=START,
        snapshot=InventorySnapshot(on_hand=D("500")),
        daily_forecast=FLAT_DEMAND,
        lead_time=LEAD,
        horizon_days=14,
        review_period_days=D("7"),
        pack_size=D("1"),
    )
    base.update(overrides)
    return RecommendationRequest(**base)


# ---------------------------------------------------------------------------
# 1. Sufficient, stable stock: no order, LOW risk, no stockout date
# ---------------------------------------------------------------------------
def test_sufficient_stable_stock_needs_no_order():
    rec = build_recommendation(make_request())

    assert rec.available_to_sell == D("500.0000")
    assert rec.reorder_point == D("160.0000")
    assert rec.target_stock == D("300.0000")
    assert rec.inventory_position == D("500.0000")
    assert rec.raw_order_need == D("0.0000")
    assert rec.suggested_order_quantity == D("0.0000")
    assert rec.risk_level == RiskLevel.LOW
    assert rec.first_stockout_date is None
    assert rec.days_of_cover is None
    assert rec.evidence["coverage"]["projected_closing_stock_end"] == "220.0000"
    assert ReasonCode.NO_ORDER_REQUIRED in rec.reason_codes
    assert ReasonCode.BREACHED_ROP not in rec.reason_codes
    assert ReasonCode.LEAD_TIME_EMPIRICAL_GRN in rec.reason_codes


# ---------------------------------------------------------------------------
# 2. Reorder point breached: correct reorder point and net quantity
# ---------------------------------------------------------------------------
def test_reorder_point_breached_orders_net_quantity():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("140")),
            pack_size=D("10"),
        )
    )

    assert rec.lead_time_demand == D("100.0000")
    assert rec.safety_stock == D("60.0000")
    assert rec.reorder_point == D("160.0000")
    assert rec.inventory_position == D("140.0000")
    assert rec.target_stock == D("300.0000")
    assert rec.raw_order_need == D("160.0000")
    assert rec.suggested_order_quantity == D("160.0000")
    assert rec.risk_level == RiskLevel.HIGH
    assert ReasonCode.BREACHED_ROP in rec.reason_codes
    assert ReasonCode.ORDER_REQUIRED in rec.reason_codes
    assert str(rec.reorder_point) == "160.0000"


# ---------------------------------------------------------------------------
# 3. Reserved quantities: coverage starts from available_to_sell
# ---------------------------------------------------------------------------
def test_reserved_quantity_lowers_starting_stock_and_orders_earlier():
    without_reservation = build_recommendation(
        make_request(snapshot=InventorySnapshot(on_hand=D("140")), pack_size=D("10"))
    )
    with_reservation = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("140"), reserved=D("40")),
            pack_size=D("10"),
        )
    )

    # The engine starts from available_to_sell, never from on_hand.
    assert with_reservation.available_to_sell == D("100.0000")
    assert with_reservation.evidence["inventory"]["on_hand"] == "140.0000"
    assert (
        with_reservation.evidence["coverage"]["projection"][0]["opening_stock"]
        == "100.0000"
    )

    # The reservation lowers the starting stock, so the order is larger...
    assert with_reservation.raw_order_need == D("200.0000")
    assert with_reservation.suggested_order_quantity == D("200.0000")
    assert with_reservation.raw_order_need > without_reservation.raw_order_need

    # ...and the stockout arrives earlier.
    assert with_reservation.first_stockout_date == date(2026, 3, 6)
    assert with_reservation.days_of_cover == D("5.0000")
    assert with_reservation.first_stockout_date < without_reservation.first_stockout_date
    assert with_reservation.risk_level == RiskLevel.CRITICAL
    assert ReasonCode.STOCKOUT_WITHIN_LEAD_TIME in with_reservation.reason_codes
    assert ReasonCode.NON_SELLABLE_STOCK_EXCLUDED in with_reservation.reason_codes


# ---------------------------------------------------------------------------
# 4. Quarantined and expired stock is never coverage
# ---------------------------------------------------------------------------
def test_quarantined_and_expired_stock_excluded_from_coverage():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(
                on_hand=D("200"),
                reserved=D("10"),
                quarantined=D("30"),
                expired_non_sellable=D("20"),
            )
        )
    )

    assert rec.available_to_sell == D("140.0000")
    assert rec.evidence["inventory"]["non_sellable_total"] == "60.0000"
    # Day 1 opens at sellable stock only, not at on_hand and not at 200 - 10.
    assert rec.evidence["coverage"]["projection"][0]["opening_stock"] == "140.0000"
    assert rec.evidence["coverage"]["projection"][0]["closing_stock"] == "120.0000"
    assert rec.inventory_position == D("140.0000")
    assert ReasonCode.BREACHED_ROP in rec.reason_codes
    assert ReasonCode.NON_SELLABLE_STOCK_EXCLUDED in rec.reason_codes

    # Counting quarantined or expired units would have hidden the gap.
    naive_position = D("200.0000")
    assert naive_position >= rec.reorder_point
    assert rec.inventory_position < rec.reorder_point


# ---------------------------------------------------------------------------
# 5. Confirmed open purchase order prevents a duplicate order
# ---------------------------------------------------------------------------
def test_confirmed_open_purchase_order_prevents_duplicate_order():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("50")),
            confirmed_receipts=[
                ConfirmedReceipt(offset_days=3, quantity=D("250"), reference="PO-77")
            ],
        )
    )

    # Receipts count in the inventory position...
    assert rec.evidence["calculations"]["open_supply"] == "250.0000"
    assert rec.inventory_position == D("300.0000")
    assert rec.inventory_position >= rec.reorder_point
    # ...so no duplicate order is raised for the same gap.
    assert rec.raw_order_need == D("0.0000")
    assert rec.suggested_order_quantity == D("0.0000")
    assert ReasonCode.OPEN_SUPPLY_INCLUDED in rec.reason_codes
    assert ReasonCode.NO_ORDER_REQUIRED in rec.reason_codes
    assert rec.risk_level == RiskLevel.LOW

    # ...and the receipt appears in the daily projection on its own day.
    day3 = rec.evidence["coverage"]["projection"][2]
    assert day3["confirmed_receipts"] == "250.0000"
    assert day3["opening_stock"] == "10.0000"
    assert day3["closing_stock"] == "240.0000"


# ---------------------------------------------------------------------------
# 6. Transfers move stock without being mixed into demand
# ---------------------------------------------------------------------------
def test_transfer_out_lowers_sending_warehouse_projection():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("300")),
            transfer_outs=[TransferOut(offset_days=2, quantity=D("150"), reference="TR-9")],
        )
    )

    assert rec.inventory_position == D("150.0000")
    assert rec.raw_order_need == D("150.0000")
    assert ReasonCode.TRANSFERS_INCLUDED in rec.reason_codes
    assert ReasonCode.BREACHED_ROP in rec.reason_codes

    day2 = rec.evidence["coverage"]["projection"][1]
    assert day2["transfer_out"] == "150.0000"
    assert day2["demand"] == "20.0000"
    assert day2["closing_stock"] == "110.0000"

    # The transfer is stock leaving, not extra customer demand.
    assert rec.evidence["forecast"]["total_demand"] == "280.0000"
    assert rec.first_stockout_date == date(2026, 3, 9)
    assert rec.days_of_cover == D("7.5000")


def test_transfer_in_raises_receiving_warehouse_projection():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("50")),
            transfer_ins=[TransferIn(offset_days=2, quantity=D("150"), reference="TR-9")],
        )
    )

    assert rec.evidence["calculations"]["inbound_transfers"] == "150.0000"
    assert rec.inventory_position == D("200.0000")
    assert ReasonCode.TRANSFERS_INCLUDED in rec.reason_codes

    day2 = rec.evidence["coverage"]["projection"][1]
    assert day2["transfer_in"] == "150.0000"
    assert day2["demand"] == "20.0000"
    assert day2["closing_stock"] == "160.0000"

    # Demand is untouched by the transfer.
    assert rec.evidence["forecast"]["total_demand"] == "280.0000"
    assert rec.evidence["forecast"]["average_daily_demand"] == "20.0000"


# ---------------------------------------------------------------------------
# 7. Stockout expected before the supplier delivers: CRITICAL
# ---------------------------------------------------------------------------
def test_stockout_before_delivery_is_critical():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("40")),
            lead_time=LeadTimePolicy(static_days=D("7"), supplier_id="SUP-1"),
        )
    )

    assert rec.lead_time_days == D("7.0000")
    assert rec.lead_time_source == LeadTimeSource.STATIC_FALLBACK
    assert rec.lead_time_demand == D("140.0000")
    assert rec.safety_stock == D("60.0000")
    assert rec.reorder_point == D("200.0000")
    assert rec.target_stock == D("340.0000")
    assert rec.raw_order_need == D("300.0000")
    assert rec.suggested_order_quantity == D("300.0000")

    assert rec.risk_level == RiskLevel.CRITICAL
    assert rec.first_stockout_date == date(2026, 3, 3)
    assert rec.days_of_cover == D("2.0000")
    assert rec.evidence["coverage"]["first_stockout_day"] == 2
    assert ReasonCode.STOCKOUT_WITHIN_LEAD_TIME in rec.reason_codes
    assert ReasonCode.BREACHED_ROP in rec.reason_codes


# ---------------------------------------------------------------------------
# 8. Pack size and minimum order quantity
# ---------------------------------------------------------------------------
def test_pack_size_rounds_need_of_thirteen_up_to_eighteen():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("287")),
            pack_size=D("6"),
        )
    )

    # target 300 - position 287 = 13 -> ceil(13 / 6) = 3 packs -> 18 units
    assert rec.raw_order_need == D("13.0000")
    assert rec.evidence["calculations"]["clamped_order_need"] == "13.0000"
    assert rec.evidence["calculations"]["pack_count"] == "3"
    assert rec.suggested_order_quantity == D("18.0000")
    assert ReasonCode.PACK_ROUNDING_APPLIED in rec.reason_codes


def test_minimum_order_quantity_is_respected():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("287")),
            pack_size=D("6"),
            min_order_qty=D("24"),
        )
    )

    assert rec.raw_order_need == D("13.0000")
    assert rec.evidence["calculations"]["clamped_order_need"] == "24.0000"
    assert rec.suggested_order_quantity == D("24.0000")
    assert ReasonCode.MIN_ORDER_QTY_APPLIED in rec.reason_codes


def test_maximum_order_quantity_caps_before_pack_rounding():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("280")),
            pack_size=D("6"),
            max_order_qty=D("15"),
        )
    )

    # raw need 20 -> capped to 15 -> ceil(15 / 6) = 3 packs -> 18 units.
    # The documented behaviour is that pack rounding happens after the cap, so
    # the suggestion can exceed the cap by less than one pack.
    assert rec.raw_order_need == D("20.0000")
    assert rec.evidence["calculations"]["clamped_order_need"] == "15.0000"
    assert rec.suggested_order_quantity == D("18.0000")
    assert ReasonCode.MAX_ORDER_QTY_CAPPED in rec.reason_codes


# ---------------------------------------------------------------------------
# 9. Missing GRN history: static supplier lead-time fallback
# ---------------------------------------------------------------------------
def test_missing_grn_history_falls_back_to_static_lead_time():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("40")),
            lead_time=LeadTimePolicy(static_days=D("9"), supplier_id="SUP-NEW"),
        )
    )

    assert rec.lead_time_days == D("9.0000")
    assert rec.lead_time_source == LeadTimeSource.STATIC_FALLBACK
    assert rec.evidence["lead_time"]["source"] == "STATIC_FALLBACK"
    assert rec.evidence["lead_time"]["empirical_days"] is None
    assert rec.evidence["lead_time"]["static_days"] == "9.0000"
    assert rec.lead_time_demand == D("180.0000")
    assert rec.reorder_point == D("240.0000")
    assert ReasonCode.LEAD_TIME_STATIC_FALLBACK in rec.reason_codes
    assert ReasonCode.LEAD_TIME_EMPIRICAL_GRN not in rec.reason_codes
    # The engine still produces a full recommendation instead of stopping.
    assert rec.suggested_order_quantity > 0
    assert rec.review_state == ReviewState.PENDING


# ---------------------------------------------------------------------------
# 10. Cold-start item carries the forecast quality flags
# ---------------------------------------------------------------------------
def test_cold_start_item_carries_quality_flags():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("120")),
            forecast_quality_flags=("COLD_START", "LOW_HISTORY"),
        )
    )

    assert ReasonCode.COLD_START_ESTIMATE in rec.reason_codes
    assert rec.evidence["forecast"]["quality_flags"] == ["COLD_START", "LOW_HISTORY"]
    assert rec.review_state == ReviewState.PENDING
    # The human reviewer must be able to see the flag in the explanation too.
    explanation = explain(rec)
    assert ReasonCode.COLD_START_ESTIMATE in explanation.reason_codes
    assert "COLD_START" in " ".join(explanation.evidence["assumptions"])
    assert "cold-start" in explanation.as_text().lower()


# ---------------------------------------------------------------------------
# Supporting behaviour: the engine's own guarantees
# ---------------------------------------------------------------------------
def test_z_sigma_safety_stock_policy():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("200")),
            lead_time=LeadTimePolicy(static_days=D("4")),
            safety_stock=SafetyStockPolicy(method="z_sigma", z=D("1.65"), sigma=D("10")),
        )
    )

    # 1.65 * 10 * sqrt(4) = 33
    assert rec.safety_stock == D("33.0000")
    assert rec.lead_time_demand == D("80.0000")
    assert rec.reorder_point == D("113.0000")
    assert rec.evidence["policy"]["safety_stock"]["method"] == "z_sigma"


def test_sigma_defaults_to_population_std_of_the_forecast():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("200")),
            daily_forecast=[D("10"), D("20")] * 7,
            lead_time=LeadTimePolicy(static_days=D("4")),
            safety_stock=SafetyStockPolicy(method="z_sigma", z=D("2")),
        )
    )

    # population sigma of alternating 10/20 is 5.0000, so 2 * 5 * 2 = 20
    assert rec.evidence["policy"]["safety_stock"]["sigma"] == "5.0000"
    assert rec.evidence["policy"]["safety_stock"]["sigma_source"] == (
        "population_std_of_forecast"
    )
    assert rec.safety_stock == D("20.0000")


def test_order_gate_reorder_point_suppresses_an_order_above_the_rop():
    below_target_but_above_rop = dict(
        snapshot=InventorySnapshot(on_hand=D("200")),
    )

    order_up_to_target = build_recommendation(make_request(**below_target_but_above_rop))
    assert order_up_to_target.inventory_position == D("200.0000")
    assert order_up_to_target.inventory_position >= order_up_to_target.reorder_point
    assert order_up_to_target.raw_order_need == D("100.0000")
    assert order_up_to_target.suggested_order_quantity == D("100.0000")

    gated = build_recommendation(
        make_request(order_gate="reorder_point", **below_target_but_above_rop)
    )
    assert gated.suggested_order_quantity == D("0.0000")
    assert ReasonCode.ORDER_GATE_NOT_BREACHED in gated.reason_codes
    assert ReasonCode.NO_ORDER_REQUIRED in gated.reason_codes


def test_engine_is_deterministic():
    request = make_request(
        snapshot=InventorySnapshot(on_hand=D("140"), reserved=D("10")),
        pack_size=D("6"),
        confirmed_receipts=[ConfirmedReceipt(offset_days=4, quantity=D("60"))],
        other_outflows=[OtherOutflow(offset_days=6, quantity=D("12"), reference="WO-1")],
    )

    first = build_recommendation(request)
    second = build_recommendation(request)

    assert first == second
    assert first.as_dict() == second.as_dict()
    assert first.evidence == second.evidence


def test_recommendation_is_review_only():
    rec = build_recommendation(make_request(snapshot=InventorySnapshot(on_hand=D("140"))))

    assert rec.review_state == ReviewState.PENDING
    assert rec.evidence["review_state"] == "PENDING"
    assert rec.evidence["engine"]["review_only"] is True
    assert rec.as_dict()["review_state"] == "PENDING"
    # No action fields exist: the engine cannot order, move or post anything.
    assert "purchase_order_id" not in rec.as_dict()
    assert "action" not in rec.as_dict()


def test_all_quantities_carry_four_decimal_places():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("287.1234"), reserved=D("0.0001")),
            daily_forecast=[D("19.9876")] * 14,
            pack_size=D("6"),
        )
    )

    for value in (
        rec.available_to_sell,
        rec.inventory_position,
        rec.reorder_point,
        rec.target_stock,
        rec.raw_order_need,
        rec.suggested_order_quantity,
        rec.safety_stock,
        rec.lead_time_demand,
    ):
        assert isinstance(value, Decimal)
        assert value.as_tuple().exponent == -4
        assert value == q4(value)


def test_projection_uses_each_day_and_never_invents_stock():
    projection = project_daily_stock(
        start_date=START,
        opening_stock=D("100"),
        daily_demand=[D("20")] * 14,
        horizon_days=3,
        confirmed_receipts=[ConfirmedReceipt(offset_days=2, quantity=D("5"))],
        other_outflows=[OtherOutflow(offset_days=3, quantity=D("1"))],
    )

    assert len(projection) == 3
    assert [str(day.closing_stock) for day in projection] == [
        "80.0000",
        "65.0000",
        "44.0000",
    ]
    assert projection[0].on_date == date(2026, 3, 2)
    assert projection[2].on_date == date(2026, 3, 4)


def test_explainer_exposes_reason_codes_and_audit_trail():
    rec = build_recommendation(
        make_request(
            snapshot=InventorySnapshot(on_hand=D("140"), reserved=D("40")),
            pack_size=D("10"),
            unit_cost=D("12.5"),
        )
    )
    explanation = explain(rec)

    assert explanation.review_state == ReviewState.PENDING
    assert explanation.reason_codes == rec.reason_codes
    assert explanation.evidence["trail"][0]["name"] == "available_to_sell"
    assert explanation.evidence["trail"][0]["value"] == "100.0000"
    assert explanation.evidence["trail"][-1]["name"] == "coverage"
    assert explanation.evidence["outcome"]["suggested_order_quantity"] == "200.0000"
    assert explanation.evidence["actions"]["automatic_actions"] == []
    assert len(explanation.evidence["projection"]) == 14
    assert rec.estimated_order_value == D("2500.0000")
    assert "200.0000 units" in explanation.headline
    assert "2,500.0000" in explanation.as_text()


# ---------------------------------------------------------------------------
# Input validation: bad data fails loudly instead of producing fake coverage
# ---------------------------------------------------------------------------
def test_non_sellable_stock_above_on_hand_is_rejected():
    with pytest.raises(ValueError):
        InventorySnapshot(on_hand=D("10"), reserved=D("11"))


def test_forecast_shorter_than_the_horizon_is_rejected():
    with pytest.raises(ValueError):
        build_recommendation(make_request(daily_forecast=[D("20")] * 5))


def test_forecast_must_cover_the_lead_time():
    with pytest.raises(ValueError):
        build_recommendation(
            make_request(
                daily_forecast=[D("20")] * 14,
                horizon_days=14,
                lead_time=LeadTimePolicy(static_days=D("21")),
            )
        )


def test_event_on_day_zero_is_rejected():
    with pytest.raises(ValueError):
        ConfirmedReceipt(offset_days=0, quantity=D("10"))


def test_invalid_pack_size_is_rejected():
    with pytest.raises(ValueError):
        make_request(pack_size=D("0"))
