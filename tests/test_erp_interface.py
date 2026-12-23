"""Unit and integration tests for Part A's ERP inventory interface (`forecasting.erp`)."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.decision_engine import (
    ConfirmedReceipt,
    InventorySnapshot,
    LeadTimeSource,
    OtherOutflow,
    ReasonCode,
    Recommendation,
    ReviewState,
    RiskLevel,
    SafetyStockPolicy,
    TransferIn,
    TransferOut,
    build_recommendation,
)
from forecasting.erp import (
    DataFrameERPAdapter,
    ERPDataProvider,
    FileERPAdapter,
    ItemReplenishmentParams,
    OpenMovements,
    attach_inventory_snapshots,
    build_recommendation_request,
)
from forecasting.schemas import (
    DAILY_PANEL_COLUMNS,
    SchemaCapabilities,
    load_sales_parquet,
    save_sales_parquet,
)

AS_OF = date(2026, 3, 1)
D = Decimal


def _base_snapshots_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-03-01", "2026-03-02"],
            "product_id": ["SKU_001", "SKU_001"],
            "warehouse_id": ["WH_CAIRO", "WH_CAIRO"],
            "on_hand": [120.0, 80.0],
            "reserved": [15.5, 10.0],
            "quarantined": [4.5, 0.0],
            "expired_non_sellable": [10.0, 0.0],
        }
    )


def _base_policies_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product_id": ["SKU_001"],
            "warehouse_id": ["WH_CAIRO"],
            "static_lead_time_days": [9],
            "supplier_id": ["SUP-CAIRO-1"],
            "pack_size": [10],
            "min_order_qty": [20],
            "max_order_qty": [500],
            "review_period_days": [7],
            "unit_cost": [12.345],
            "currency": ["EGP"],
        }
    )


def _base_v03_panel() -> pd.DataFrame:
    """Contract v0.3 panel with unobserved inventory (e.g. M5 / Online Retail style)."""
    return pd.DataFrame(
        {
            "date": ["2026-03-01", "2026-03-02", "2026-03-03", "2026-03-04"],
            "product_id": ["SKU_001", "SKU_001", "SKU_001", "SKU_002"],
            "warehouse_id": ["WH_CAIRO", "WH_CAIRO", "WH_CAIRO", "WH_CAIRO"],
            "category_id": ["FOODS", "FOODS", "FOODS", "FOODS"],
            "gross_sales_qty": [15.0, 0.0, 8.0, 12.0],
            "returned_qty": [np.nan, np.nan, np.nan, np.nan],
            "net_sales_qty": [np.nan, np.nan, np.nan, np.nan],
            "unit_price": [25.0, 25.0, 25.0, 40.0],
            "stockout_flag": pd.array([pd.NA, pd.NA, pd.NA, pd.NA], dtype="boolean"),
            "availability": [np.nan, np.nan, np.nan, np.nan],
            "is_returns_observed": pd.array([False, False, False, False], dtype="boolean"),
            "is_inventory_observed": pd.array([False, False, False, False], dtype="boolean"),
        }
    )


# ---------------------------------------------------------------------------
# 1. Inventory snapshots & sellability math
# ---------------------------------------------------------------------------
class TestInventorySnapshots:
    def test_snapshot_loading_and_sellability_math(self):
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
        )
        assert isinstance(adapter, ERPDataProvider)

        snap = adapter.get_inventory_snapshot("SKU_001", "WH_CAIRO", AS_OF)
        assert isinstance(snap, InventorySnapshot)
        assert snap.on_hand == D("120.0000")
        assert snap.reserved == D("15.5000")
        assert snap.quarantined == D("4.5000")
        assert snap.expired_non_sellable == D("10.0000")
        assert snap.available_to_sell == D("90.0000")
        assert snap.non_sellable_total == D("30.0000")

    def test_missing_snapshot_returns_none_and_never_looks_forward(self):
        # Snapshot only exists on 2026-03-02 (future) and 2026-03-01.
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
        )
        # Day before first snapshot -> must NOT look forward to 2026-03-01
        assert adapter.get_inventory_snapshot("SKU_001", "WH_CAIRO", date(2026, 2, 28)) is None
        # Day after last snapshot -> exact date required
        assert adapter.get_inventory_snapshot("SKU_001", "WH_CAIRO", date(2026, 3, 3)) is None
        # Unknown SKU -> None
        assert adapter.get_inventory_snapshot("SKU_MISSING", "WH_CAIRO", AS_OF) is None

    def test_rejects_negative_stock_values(self):
        bad = _base_snapshots_df()
        bad.loc[0, "quarantined"] = -1.0
        with pytest.raises(ValueError, match="quarantined"):
            DataFrameERPAdapter(inventory_snapshots=bad, item_policies=_base_policies_df())

    def test_rejects_non_sellable_exceeding_on_hand(self):
        bad = pd.DataFrame(
            {
                "date": ["2026-03-01"],
                "product_id": ["SKU_001"],
                "warehouse_id": ["WH_CAIRO"],
                "on_hand": [50.0],
                "reserved": [20.0],
                "quarantined": [20.0],
                "expired_non_sellable": [15.0],
            }
        )
        with pytest.raises(ValueError, match="exceeds on_hand"):
            DataFrameERPAdapter(inventory_snapshots=bad, item_policies=_base_policies_df())

    def test_rejects_duplicate_snapshot_primary_keys(self):
        dup = pd.concat([_base_snapshots_df().iloc[[0]], _base_snapshots_df().iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match="duplicate"):
            DataFrameERPAdapter(inventory_snapshots=dup, item_policies=_base_policies_df())

    def test_float_precision_sellability_no_binary_noise(self):
        # 0.1 + 0.2 == 0.30000000000000004 in IEEE float64; Decimal q4 must stay exact.
        df = pd.DataFrame(
            {
                "date": ["2026-03-01"],
                "product_id": ["SKU_001"],
                "warehouse_id": ["WH_CAIRO"],
                "on_hand": [0.3],
                "reserved": [0.1],
                "quarantined": [0.2],
                "expired_non_sellable": [0.0],
            }
        )
        adapter = DataFrameERPAdapter(inventory_snapshots=df, item_policies=_base_policies_df())
        snap = adapter.get_inventory_snapshot("SKU_001", "WH_CAIRO", AS_OF)
        assert snap is not None
        assert snap.available_to_sell == D("0.0000")

    def test_rejects_non_pure_date_as_of_date(self):
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
        )
        with pytest.raises(TypeError, match="pure datetime.date"):
            adapter.get_inventory_snapshot("SKU_001", "WH_CAIRO", datetime(2026, 3, 1))
        with pytest.raises(TypeError, match="pure datetime.date"):
            adapter.get_inventory_snapshot("SKU_001", "WH_CAIRO", pd.Timestamp("2026-03-01"))


# ---------------------------------------------------------------------------
# 2. Stock movements
# ---------------------------------------------------------------------------
class TestStockMovements:
    def test_maps_all_four_event_types_and_filters_horizon(self):
        movements_df = pd.DataFrame(
            {
                "event_date": [
                    "2026-02-28",  # past -> excluded
                    "2026-03-01",  # today (offset 0) -> excluded (belongs in snapshot)
                    "2026-03-02",  # offset 1 -> confirmed_receipt
                    "2026-03-04",  # offset 3 -> transfer_in
                    "2026-03-06",  # offset 5 -> transfer_out
                    "2026-03-15",  # offset 14 (boundary) -> other_outflow
                    "2026-03-16",  # offset 15 (past horizon 14) -> excluded
                ],
                "product_id": ["SKU_001"] * 7,
                "warehouse_id": ["WH_CAIRO"] * 7,
                "event_type": [
                    "confirmed_receipt",
                    "confirmed_receipt",
                    "confirmed_receipt",
                    "transfer_in",
                    "transfer_out",
                    "other_outflow",
                    "confirmed_receipt",
                ],
                "quantity": [99, 88, 50.25, 20, 10, 5, 100],
                "reference": ["PO-PAST", "PO-TODAY", "PO-101", "TR-IN-1", "TR-OUT-1", "WO-1", "PO-LATE"],
            }
        )
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
            stock_movements=movements_df,
        )

        open_m = adapter.get_open_movements("SKU_001", "WH_CAIRO", AS_OF, horizon_days=14)
        assert isinstance(open_m, OpenMovements)
        assert open_m.confirmed_receipts == (
            ConfirmedReceipt(offset_days=1, quantity=D("50.2500"), reference="PO-101"),
        )
        assert open_m.transfer_ins == (
            TransferIn(offset_days=3, quantity=D("20.0000"), reference="TR-IN-1"),
        )
        assert open_m.transfer_outs == (
            TransferOut(offset_days=5, quantity=D("10.0000"), reference="TR-OUT-1"),
        )
        assert open_m.other_outflows == (
            OtherOutflow(offset_days=14, quantity=D("5.0000"), reference="WO-1"),
        )

    def test_rejects_invalid_event_type(self):
        bad_movements = pd.DataFrame(
            {
                "event_date": ["2026-03-03"],
                "product_id": ["SKU_001"],
                "warehouse_id": ["WH_CAIRO"],
                "event_type": ["customer_sale"],
                "quantity": [10],
                "reference": ["BAD-1"],
            }
        )
        with pytest.raises(ValueError, match="Unknown stock_movements event_type"):
            DataFrameERPAdapter(
                inventory_snapshots=_base_snapshots_df(),
                item_policies=_base_policies_df(),
                stock_movements=bad_movements,
            )


# ---------------------------------------------------------------------------
# 3. GRN lead-time policy & strict zero future leakage
# ---------------------------------------------------------------------------
class TestGRNLeadTimePolicy:
    def test_zero_grns_uses_static_fallback_low_confidence(self):
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
            grn_history=None,
        )
        lt = adapter.get_lead_time_policy("SKU_001", "WH_CAIRO", AS_OF)
        assert lt.source == LeadTimeSource.STATIC_FALLBACK
        assert lt.confidence == "LOW"
        assert lt.is_measured is False
        assert lt.empirical_days is None
        assert lt.grn_sample_size == 0
        assert lt.days == D("9.0000")
        assert lt.supplier_id == "SUP-CAIRO-1"

    def test_three_grns_empirical_medium_confidence(self):
        # Lead times: 4, 6, 10 -> median = 6
        grns = pd.DataFrame(
            {
                "po_date": ["2026-01-01", "2026-01-15", "2026-02-01"],
                "grn_date": ["2026-01-05", "2026-01-21", "2026-02-11"],
                "product_id": ["SKU_001"] * 3,
                "warehouse_id": ["WH_CAIRO"] * 3,
                "supplier_id": ["SUP-CAIRO-1"] * 3,
            }
        )
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
            grn_history=grns,
        )
        lt = adapter.get_lead_time_policy("SKU_001", "WH_CAIRO", AS_OF)
        assert lt.source == LeadTimeSource.EMPIRICAL_GRN
        assert lt.confidence == "MEDIUM"
        assert lt.is_measured is True
        assert lt.grn_sample_size == 3
        assert lt.empirical_days == D("6.0000")
        assert lt.days == D("6.0000")

    def test_six_grns_empirical_high_confidence_even_median(self):
        # Lead times: [3, 4, 5, 6, 8, 9] -> median = (5 + 6) / 2 = 5.5
        grns = pd.DataFrame(
            {
                "po_date": [
                    "2026-01-01",
                    "2026-01-10",
                    "2026-01-20",
                    "2026-02-01",
                    "2026-02-10",
                    "2026-02-20",
                ],
                "grn_date": [
                    "2026-01-04",  # 3d
                    "2026-01-14",  # 4d
                    "2026-01-25",  # 5d
                    "2026-02-07",  # 6d
                    "2026-02-18",  # 8d
                    "2026-03-01",  # 9d (exact as_of_date -> included!)
                ],
                "product_id": ["SKU_001"] * 6,
                "warehouse_id": ["WH_CAIRO"] * 6,
                "supplier_id": ["SUP-CAIRO-1"] * 6,
            }
        )
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
            grn_history=grns,
        )
        lt = adapter.get_lead_time_policy("SKU_001", "WH_CAIRO", AS_OF)
        assert lt.source == LeadTimeSource.EMPIRICAL_GRN
        assert lt.confidence == "HIGH"
        assert lt.grn_sample_size == 6
        assert lt.empirical_days == D("5.5000")

    def test_strict_anti_leakage_ignores_future_grns(self):
        past_grns = pd.DataFrame(
            {
                "po_date": ["2026-01-01", "2026-01-15", "2026-02-01"],
                "grn_date": ["2026-01-05", "2026-01-21", "2026-02-11"],
                "product_id": ["SKU_001"] * 3,
                "warehouse_id": ["WH_CAIRO"] * 3,
                "supplier_id": ["SUP-CAIRO-1"] * 3,
            }
        )
        future_grns = pd.DataFrame(
            {
                "po_date": ["2026-02-20", "2026-02-25", "2026-03-01"],
                "grn_date": ["2026-03-02", "2026-03-20", "2026-03-31"],  # all > AS_OF
                "product_id": ["SKU_001"] * 3,
                "warehouse_id": ["WH_CAIRO"] * 3,
                "supplier_id": ["SUP-CAIRO-1"] * 3,
            }
        )
        adapter_past = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
            grn_history=past_grns,
        )
        adapter_with_future = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
            grn_history=pd.concat([past_grns, future_grns], ignore_index=True),
        )

        lt_past = adapter_past.get_lead_time_policy("SKU_001", "WH_CAIRO", AS_OF)
        lt_with_future = adapter_with_future.get_lead_time_policy("SKU_001", "WH_CAIRO", AS_OF)
        assert lt_with_future == lt_past
        assert lt_with_future.grn_sample_size == 3
        assert lt_with_future.empirical_days == D("6.0000")

    def test_rejects_grn_date_before_po_date(self):
        bad_grns = pd.DataFrame(
            {
                "po_date": ["2026-02-10"],
                "grn_date": ["2026-02-05"],
                "product_id": ["SKU_001"],
                "warehouse_id": ["WH_CAIRO"],
                "supplier_id": ["SUP-CAIRO-1"],
            }
        )
        with pytest.raises(ValueError, match="precedes po_date"):
            DataFrameERPAdapter(
                inventory_snapshots=_base_snapshots_df(),
                item_policies=_base_policies_df(),
                grn_history=bad_grns,
            )

    def test_missing_item_policy_raises_key_error(self):
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
        )
        with pytest.raises(KeyError, match="SKU_UNKNOWN"):
            adapter.get_replenishment_params("SKU_UNKNOWN", "WH_CAIRO")
        with pytest.raises(KeyError, match="SKU_UNKNOWN"):
            adapter.get_lead_time_policy("SKU_UNKNOWN", "WH_CAIRO", AS_OF)

    def test_rejects_duplicate_item_policy_keys(self):
        dup = pd.concat([_base_policies_df(), _base_policies_df()], ignore_index=True)
        with pytest.raises(ValueError, match="duplicate"):
            DataFrameERPAdapter(
                inventory_snapshots=_base_snapshots_df(),
                item_policies=dup,
            )


# ---------------------------------------------------------------------------
# 4. attach_inventory_snapshots (Contract v0.3 mixed-panel enrichment)
# ---------------------------------------------------------------------------
class TestAttachInventorySnapshots:
    def test_mixed_panel_enrichment_and_parquet_round_trip(self, tmp_path: Path):
        panel = _base_v03_panel()
        panel_before = panel.copy(deep=True)

        # Observe 2 of the 4 panel rows:
        # - 2026-03-01 SKU_001: available_to_sell = 50 > 0 -> availability=1.0, stockout_flag=False
        # - 2026-03-02 SKU_001: available_to_sell = 0      -> availability=0.0, stockout_flag=True
        # - 2026-03-03 SKU_001 & 2026-03-04 SKU_002: unmatched -> untouched unobserved rows
        snapshots = pd.DataFrame(
            {
                "date": ["2026-03-01", "2026-03-02", "2026-03-10"],
                "product_id": ["SKU_001", "SKU_001", "SKU_EXTRA"],
                "warehouse_id": ["WH_CAIRO", "WH_CAIRO", "WH_CAIRO"],
                "on_hand": [60.0, 20.0, 10.0],
                "reserved": [10.0, 10.0, 0.0],
                "quarantined": [0.0, 5.0, 0.0],
                "expired_non_sellable": [0.0, 5.0, 0.0],
            }
        )
        snapshots_before = snapshots.copy(deep=True)

        enriched = attach_inventory_snapshots(panel, snapshots, strict_columns=True)

        # Inputs must not be mutated.
        pd.testing.assert_frame_equal(panel, panel_before)
        pd.testing.assert_frame_equal(snapshots, snapshots_before)

        assert list(enriched.columns) == list(DAILY_PANEL_COLUMNS.keys())

        # Row 0: matched, available_to_sell > 0
        assert enriched.loc[0, "is_inventory_observed"] == True  # noqa: E712
        assert enriched.loc[0, "availability"] == 1.0
        assert enriched.loc[0, "stockout_flag"] == False  # noqa: E712

        # Row 1: matched, available_to_sell == 0
        assert enriched.loc[1, "is_inventory_observed"] == True  # noqa: E712
        assert enriched.loc[1, "availability"] == 0.0
        assert enriched.loc[1, "stockout_flag"] == True  # noqa: E712

        # Rows 2 & 3: unmatched -> remain strictly unobserved
        for idx in (2, 3):
            assert enriched.loc[idx, "is_inventory_observed"] == False  # noqa: E712
            assert pd.isna(enriched.loc[idx, "availability"])
            assert pd.isna(enriched.loc[idx, "stockout_flag"])

        caps = SchemaCapabilities.from_dataframe(enriched, source_name="erp_enriched")
        assert caps.inventory_observed is True
        assert caps.returns_observed is False

        # Parquet round-trip with strict_columns=True
        out_path = tmp_path / "enriched_panel.parquet"
        save_sales_parquet(enriched, out_path, strict_columns=True)
        reloaded = load_sales_parquet(out_path, strict_columns=True)
        pd.testing.assert_frame_equal(reloaded, enriched)

    def test_explicit_availability_supported_and_contradictions_rejected(self):
        panel = _base_v03_panel()
        valid_snaps = pd.DataFrame(
            {
                "date": ["2026-03-01", "2026-03-02"],
                "product_id": ["SKU_001", "SKU_001"],
                "warehouse_id": ["WH_CAIRO", "WH_CAIRO"],
                "on_hand": [40.0, 10.0],
                "reserved": [0.0, 10.0],
                "quarantined": [0.0, 0.0],
                "expired_non_sellable": [0.0, 0.0],
                "availability": [0.75, 0.0],
            }
        )
        enriched = attach_inventory_snapshots(panel, valid_snaps)
        assert enriched.loc[0, "availability"] == 0.75
        assert enriched.loc[0, "stockout_flag"] == False  # noqa: E712
        assert enriched.loc[1, "availability"] == 0.0
        assert enriched.loc[1, "stockout_flag"] == True  # noqa: E712

        # Contradiction: available_to_sell == 0 with explicit availability > 0
        contradictory = valid_snaps.copy()
        contradictory.loc[1, "availability"] = 0.25
        with pytest.raises(ValueError, match="Contradictory snapshot"):
            attach_inventory_snapshots(panel, contradictory)

        # Out-of-range availability > 1.0
        out_of_range = valid_snaps.copy()
        out_of_range.loc[0, "availability"] = 1.2
        with pytest.raises(ValueError, match="0.0 <= availability <= 1.0"):
            attach_inventory_snapshots(panel, out_of_range)

    def test_rejects_duplicate_snapshot_keys(self):
        panel = _base_v03_panel()
        dup_snaps = pd.DataFrame(
            {
                "date": ["2026-03-01", "2026-03-01"],
                "product_id": ["SKU_001", "SKU_001"],
                "warehouse_id": ["WH_CAIRO", "WH_CAIRO"],
                "on_hand": [10.0, 20.0],
                "reserved": [0.0, 0.0],
                "quarantined": [0.0, 0.0],
                "expired_non_sellable": [0.0, 0.0],
            }
        )
        with pytest.raises(ValueError, match="duplicate"):
            attach_inventory_snapshots(panel, dup_snaps)

    def test_rejects_negative_and_overflow_non_sellable_and_handles_empty_snapshots(self):
        panel = _base_v03_panel()

        neg = pd.DataFrame(
            {
                "date": ["2026-03-01"],
                "product_id": ["SKU_001"],
                "warehouse_id": ["WH_CAIRO"],
                "on_hand": [10.0],
                "reserved": [-1.0],
                "quarantined": [0.0],
                "expired_non_sellable": [0.0],
            }
        )
        with pytest.raises(ValueError, match="reserved"):
            attach_inventory_snapshots(panel, neg)

        overflow = pd.DataFrame(
            {
                "date": ["2026-03-01"],
                "product_id": ["SKU_001"],
                "warehouse_id": ["WH_CAIRO"],
                "on_hand": [10.0],
                "reserved": [6.0],
                "quarantined": [5.0],
                "expired_non_sellable": [0.0],
            }
        )
        with pytest.raises(ValueError, match="exceeds on_hand"):
            attach_inventory_snapshots(panel, overflow)

        empty_snaps = pd.DataFrame(
            columns=[
                "date",
                "product_id",
                "warehouse_id",
                "on_hand",
                "reserved",
                "quarantined",
                "expired_non_sellable",
            ]
        )
        unchanged = attach_inventory_snapshots(panel, empty_snaps)
        assert (unchanged["is_inventory_observed"] == False).all()  # noqa: E712
        assert unchanged["availability"].isna().all()
        assert unchanged["stockout_flag"].isna().all()


# ---------------------------------------------------------------------------
# 5. FileERPAdapter (CSV & Parquet)
# ---------------------------------------------------------------------------
class TestFileERPAdapter:
    def test_from_dir_missing_required_table_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="inventory_snapshots"):
            FileERPAdapter.from_dir(tmp_path)

    def test_from_dir_csv_and_parquet(self, tmp_path: Path):
        snaps = pd.DataFrame(
            {
                "date": ["2026-03-01"],
                "product_id": ["00123"],
                "warehouse_id": ["WH_01"],
                "on_hand": [100.0],
                "reserved": [20.0],
                "quarantined": [5.0],
                "expired_non_sellable": [0.0],
            }
        )
        policies = pd.DataFrame(
            {
                "product_id": ["00123"],
                "warehouse_id": ["WH_01"],
                "static_lead_time_days": [7],
                "supplier_id": ["SUP-01"],
                "pack_size": [6],
                "unit_cost": [15.5],
            }
        )
        movements = pd.DataFrame(
            {
                "event_date": ["2026-03-04"],
                "product_id": ["00123"],
                "warehouse_id": ["WH_01"],
                "event_type": ["confirmed_receipt"],
                "quantity": [30.0],
                "reference": ["00999"],
            }
        )
        grns = pd.DataFrame(
            {
                "po_date": ["2026-01-01", "2026-01-10", "2026-01-20"],
                "grn_date": ["2026-01-06", "2026-01-15", "2026-01-25"],
                "product_id": ["00123"] * 3,
                "warehouse_id": ["WH_01"] * 3,
                "supplier_id": ["SUP-01"] * 3,
            }
        )

        # CSV directory test (verifies leading zeros in IDs/references survive)
        csv_dir = tmp_path / "erp_csv"
        csv_dir.mkdir()
        snaps.to_csv(csv_dir / "inventory_snapshots.csv", index=False)
        policies.to_csv(csv_dir / "item_policies.csv", index=False)
        movements.to_csv(csv_dir / "stock_movements.csv", index=False)
        grns.to_csv(csv_dir / "grn_history.csv", index=False)

        csv_adapter = FileERPAdapter.from_dir(csv_dir)
        csv_snap = csv_adapter.get_inventory_snapshot("00123", "WH_01", AS_OF)
        assert csv_snap is not None
        assert csv_snap.available_to_sell == D("75.0000")
        csv_mov = csv_adapter.get_open_movements("00123", "WH_01", AS_OF)
        assert csv_mov.confirmed_receipts == (
            ConfirmedReceipt(offset_days=3, quantity=D("30.0000"), reference="00999"),
        )
        csv_lt = csv_adapter.get_lead_time_policy("00123", "WH_01", AS_OF)
        assert csv_lt.empirical_days == D("5.0000")
        assert csv_lt.confidence == "MEDIUM"

        # Parquet directory test (omitting optional stock_movements & grn_history)
        pq_dir = tmp_path / "erp_parquet"
        pq_dir.mkdir()
        snaps.to_parquet(pq_dir / "inventory_snapshots.parquet", index=False)
        policies.to_parquet(pq_dir / "item_policies.parquet", index=False)

        pq_adapter = FileERPAdapter.from_dir(pq_dir)
        pq_snap = pq_adapter.get_inventory_snapshot("00123", "WH_01", AS_OF)
        assert pq_snap == csv_snap
        pq_mov = pq_adapter.get_open_movements("00123", "WH_01", AS_OF)
        assert pq_mov == OpenMovements()
        pq_lt = pq_adapter.get_lead_time_policy("00123", "WH_01", AS_OF)
        assert pq_lt.source == LeadTimeSource.STATIC_FALLBACK
        assert pq_lt.confidence == "LOW"
        pq_params = pq_adapter.get_replenishment_params("00123", "WH_01")
        assert pq_params == ItemReplenishmentParams(
            pack_size=D("6"),
            unit_cost=D("15.5"),
            supplier_id="SUP-01",
        )


# ---------------------------------------------------------------------------
# 6. End-to-end Part A -> Part B decision_engine bridge
# ---------------------------------------------------------------------------
class TestPartAToPartBBridge:
    def test_build_recommendation_request_rejects_missing_snapshot_and_timestamp(self):
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
        )
        # Missing snapshot -> ValueError (never fabricates zero snapshot)
        with pytest.raises(ValueError, match="Missing inventory snapshot"):
            build_recommendation_request(
                provider=adapter,
                item_id="SKU_001",
                warehouse_id="WH_CAIRO",
                start_date=date(2026, 2, 28),
                daily_forecast=[20.0] * 14,
            )

        # pd.Timestamp or datetime rejected -> pure datetime.date required
        with pytest.raises(TypeError, match="pure datetime.date"):
            build_recommendation_request(
                provider=adapter,
                item_id="SKU_001",
                warehouse_id="WH_CAIRO",
                start_date=pd.Timestamp("2026-03-01"),  # type: ignore[arg-type]
                daily_forecast=[20.0] * 14,
            )

    def test_end_to_end_part_a_to_decision_engine(self):
        # Snapshot: on_hand=120, reserved=15.5, quarantined=4.5, expired=10 -> available_to_sell=90.0000
        # Open movement: confirmed_receipt of 40 on day 3 (2026-03-04) -> inventory_position=130.0000
        # 6 historical GRNs on/before 2026-03-01 with lead times [4, 5, 5, 5, 6, 7] -> median = 5.0000 (HIGH)
        # Plus 1 future GRN on 2026-03-05 (30d) that MUST be ignored!
        movements = pd.DataFrame(
            {
                "event_date": ["2026-03-04"],
                "product_id": ["SKU_001"],
                "warehouse_id": ["WH_CAIRO"],
                "event_type": ["confirmed_receipt"],
                "quantity": [40],
                "reference": ["PO-500"],
            }
        )
        grns = pd.DataFrame(
            {
                "po_date": [
                    "2026-01-01",
                    "2026-01-10",
                    "2026-01-20",
                    "2026-02-01",
                    "2026-02-10",
                    "2026-02-20",
                    "2026-02-03",  # future GRN -> must be excluded
                ],
                "grn_date": [
                    "2026-01-05",  # 4d
                    "2026-01-15",  # 5d
                    "2026-01-25",  # 5d
                    "2026-02-06",  # 5d
                    "2026-02-16",  # 6d
                    "2026-02-27",  # 7d
                    "2026-03-05",  # 30d (AFTER AS_OF!)
                ],
                "product_id": ["SKU_001"] * 7,
                "warehouse_id": ["WH_CAIRO"] * 7,
                "supplier_id": ["SUP-CAIRO-1"] * 7,
            }
        )
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=_base_policies_df(),
            stock_movements=movements,
            grn_history=grns,
        )

        # Flat demand of 20 units/day for 14 days (passed as raw Python floats to test conversion).
        req = build_recommendation_request(
            provider=adapter,
            item_id="SKU_001",
            warehouse_id="WH_CAIRO",
            start_date=AS_OF,
            daily_forecast=[20.0] * 14,
            horizon_days=14,
            safety_stock=SafetyStockPolicy(method="safety_days", safety_days=D("3")),
        )
        assert type(req.start_date) is date

        rec = build_recommendation(req)
        assert isinstance(rec, Recommendation)
        assert rec.review_state == ReviewState.PENDING
        assert rec.lead_time_source == LeadTimeSource.EMPIRICAL_GRN
        assert rec.lead_time_confidence == "HIGH"
        assert rec.lead_time_is_measured is True
        assert rec.lead_time_days == D("5.0000")

        # available=90, open_supply=40 -> inventory_position=130
        # lead_time_demand=100, safety_stock=60 -> reorder_point=160
        # review_period_demand=140 -> target_stock=300
        # raw_order_need=300-130=170, pack_size=10 -> suggested=170
        assert rec.available_to_sell == D("90.0000")
        assert rec.inventory_position == D("130.0000")
        assert rec.reorder_point == D("160.0000")
        assert rec.target_stock == D("300.0000")
        assert rec.suggested_order_quantity == D("170.0000")
        assert rec.estimated_order_value == D("2098.6500")  # 170 * 12.345

        # Projected stock:
        # Day 1: 90 - 20 = 70
        # Day 2: 70 - 20 = 50
        # Day 3: 50 + 40 - 20 = 70
        # Day 4: 50, Day 5: 30, Day 6: 10, Day 7: -10 -> first stockout on day 7 (2026-03-08)
        assert rec.first_stockout_date == date(2026, 3, 8)
        assert rec.days_of_cover == D("6.5000")
        assert rec.risk_level == RiskLevel.HIGH
        assert ReasonCode.BREACHED_ROP in rec.reason_codes
        assert ReasonCode.OPEN_SUPPLY_INCLUDED in rec.reason_codes
        assert ReasonCode.NON_SELLABLE_STOCK_EXCLUDED in rec.reason_codes
        assert ReasonCode.LEAD_TIME_EMPIRICAL_GRN in rec.reason_codes

    def test_end_to_end_static_fallback_and_settings_conflict_passthrough(self):
        conflict_policies = pd.DataFrame(
            {
                "product_id": ["SKU_001"],
                "warehouse_id": ["WH_CAIRO"],
                "static_lead_time_days": [5],
                "min_order_qty": [100],
                "max_order_qty": [50],  # intentional conflict for human review
            }
        )
        adapter = DataFrameERPAdapter(
            inventory_snapshots=_base_snapshots_df(),
            item_policies=conflict_policies,
            grn_history=None,
        )
        req = build_recommendation_request(
            provider=adapter,
            item_id="SKU_001",
            warehouse_id="WH_CAIRO",
            start_date=AS_OF,
            daily_forecast=[20] * 14,
        )
        rec = build_recommendation(req)
        assert rec.review_state == ReviewState.PENDING_SETTINGS_CONFLICT
        assert rec.lead_time_source == LeadTimeSource.STATIC_FALLBACK
        assert rec.lead_time_confidence == "LOW"
        assert ReasonCode.LEAD_TIME_ASSUMED in rec.reason_codes
        assert ReasonCode.SETTINGS_CONFLICT in rec.reason_codes
        assert rec.suggested_order_quantity == D("0.0000")
