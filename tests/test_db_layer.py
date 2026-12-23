"""Comprehensive unit and end-to-end tests for Part A's SQLite persistence layer (`forecasting.db`)."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
import sqlite3

import numpy as np
import pandas as pd
import pytest

from forecasting.db import DB_SCHEMA_VERSION, SQLiteERPAdapter, SyncoreDB, init_db
from forecasting.decision_engine import (
    LeadTimeSource,
    ReviewState,
    RiskLevel,
    SafetyStockPolicy,
    build_recommendation,
)
from forecasting.erp import (
    DataFrameERPAdapter,
    ERPDataProvider,
    attach_inventory_snapshots,
    build_recommendation_request,
)
from forecasting.schemas import (
    CONTRACT_VERSION,
    DAILY_PANEL_COLUMNS,
    FORECAST_OUTPUT_SCHEMA,
)

D = Decimal
AS_OF = date(2026, 3, 1)


def _mixed_v03_panel() -> pd.DataFrame:
    """Mixed Contract v0.3 panel with observed/unobserved rows and leading-zero IDs."""
    return pd.DataFrame(
        {
            "date": ["2026-03-01", "2026-03-02", "2026-03-03", "2026-03-04"],
            "product_id": ["00123", "00123", "00999", "00999"],
            "warehouse_id": ["0007", "0007", "0008", "0008"],
            "category_id": ["042", "042", "099", "099"],
            "gross_sales_qty": [20.0, 5.0, 10.0, 0.0],
            # Row 0: returns observed (positive net); Row 1: returns observed (negative net);
            # Row 2 & 3: returns unobserved (NULL)
            "returned_qty": [2.0, 8.0, np.nan, np.nan],
            "net_sales_qty": [18.0, -3.0, np.nan, np.nan],
            "unit_price": [45.5, 45.5, 12.25, 12.25],
            # Row 0: inventory observed in stock; Row 1: unobserved (NULL);
            # Row 2: inventory observed stockout; Row 3: unobserved (NULL)
            "stockout_flag": pd.array([False, pd.NA, True, pd.NA], dtype="boolean"),
            "availability": [0.85, np.nan, 0.0, np.nan],
            "is_returns_observed": pd.array([True, True, False, False], dtype="boolean"),
            "is_inventory_observed": pd.array([True, False, True, False], dtype="boolean"),
        }
    )


def _erp_fixture_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build 4 ERP tables covering 0/3/6 GRNs, future leakage, leading-zero IDs, and float edge cases."""
    snapshots_df = pd.DataFrame(
        {
            "date": ["2026-03-01", "2026-03-02", "2026-03-01", "2026-03-01"],
            "product_id": ["00123", "00123", "00456", "00789"],
            "warehouse_id": ["0007", "0007", "0007", "0007"],
            "on_hand": [120.0, 80.0, 0.3, 500.0],
            "reserved": [15.5, 10.0, 0.1, 20.0],
            "quarantined": [4.5, 0.0, 0.2, 0.0],
            "expired_non_sellable": [10.0, 0.0, 0.0, 0.0],
            "availability": [0.9, np.nan, 0.0, 1.0],
        }
    )

    policies_df = pd.DataFrame(
        {
            "product_id": ["00123", "00456", "00789"],
            "warehouse_id": ["0007", "0007", "0007"],
            "static_lead_time_days": [9, 7, 10],
            "supplier_id": ["SUP-001", "", "SUP-003"],
            "pack_size": [10, 1, 6],
            "min_order_qty": [20, 0, 12],
            "max_order_qty": [500, np.nan, 300],
            "min_target_stock": [50, np.nan, np.nan],
            "max_target_stock": [400, np.nan, np.nan],
            "review_period_days": [7, 5, 7],
            "unit_cost": [12.345, np.nan, 25.0],
            "currency": ["EGP", "EGP", "USD"],
        }
    )

    movements_df = pd.DataFrame(
        {
            "event_date": [
                "2026-02-28",  # past -> excluded
                "2026-03-01",  # today (offset 0) -> excluded
                "2026-03-02",  # offset 1 -> confirmed_receipt
                "2026-03-04",  # offset 3 -> transfer_in
                "2026-03-06",  # offset 5 -> transfer_out
                "2026-03-15",  # offset 14 (boundary) -> other_outflow
                "2026-03-16",  # offset 15 (past horizon 14) -> excluded
                "2026-03-03",  # SKU 00456
            ],
            "product_id": [
                "00123",
                "00123",
                "00123",
                "00123",
                "00123",
                "00123",
                "00123",
                "00456",
            ],
            "warehouse_id": ["0007"] * 8,
            "event_type": [
                "confirmed_receipt",
                "confirmed_receipt",
                "confirmed_receipt",
                "transfer_in",
                "transfer_out",
                "other_outflow",
                "confirmed_receipt",
                "confirmed_receipt",
            ],
            "quantity": [99, 88, 50.25, 20, 10, 5, 100, 30.5],
            "reference": [
                "PO-PAST",
                "PO-TODAY",
                "PO-101",
                "TR-IN-1",
                "TR-OUT-1",
                "WO-1",
                "PO-LATE",
                "PO-456",
            ],
        }
    )

    # GRN history:
    # - 00789: 0 eligible GRNs on 2026-03-01 (only 1 future GRN -> anti-leakage!)
    # - 00456: 3 eligible GRNs (lead times: 3, 5, 10 -> median 5.0000, MEDIUM confidence, supplier fallback!)
    # - 00123: 6 eligible GRNs (lead times: 3, 4, 4, 5, 6, 8 -> median 4.5000, HIGH confidence) + 1 future GRN
    grn_df = pd.DataFrame(
        {
            "po_date": [
                # 00123 (6 eligible + 1 future)
                "2026-01-01",  # grn 01-04 -> 3d
                "2026-01-10",  # grn 01-14 -> 4d
                "2026-01-20",  # grn 01-24 -> 4d
                "2026-02-01",  # grn 02-06 -> 5d
                "2026-02-10",  # grn 02-16 -> 6d
                "2026-02-21",  # grn 03-01 -> 8d (boundary as_of_date included)
                "2026-02-20",  # grn 03-02 -> 10d (FUTURE -> must be excluded!)
                # 00456 (3 eligible, policy supplier_id is blank -> fallback from latest GRN)
                "2026-01-05",  # grn 01-08 -> 3d
                "2026-01-15",  # grn 01-25 -> 10d
                "2026-02-10",  # grn 02-15 -> 5d (latest eligible -> SUP-GRN-456)
                "2026-02-25",  # grn 03-05 -> 8d (FUTURE -> excluded!)
                # 00789 (0 eligible, 1 future)
                "2026-02-20",  # grn 03-04 -> 12d (FUTURE -> excluded!)
            ],
            "grn_date": [
                "2026-01-04",
                "2026-01-14",
                "2026-01-24",
                "2026-02-06",
                "2026-02-16",
                "2026-03-01",
                "2026-03-02",
                "2026-01-08",
                "2026-01-25",
                "2026-02-15",
                "2026-03-05",
                "2026-03-04",
            ],
            "product_id": [
                "00123",
                "00123",
                "00123",
                "00123",
                "00123",
                "00123",
                "00123",
                "00456",
                "00456",
                "00456",
                "00456",
                "00789",
            ],
            "warehouse_id": ["0007"] * 12,
            "supplier_id": [
                "SUP-001",
                "SUP-001",
                "SUP-001",
                "SUP-001",
                "SUP-001",
                "SUP-001",
                "SUP-FUTURE",
                "SUP-OLD",
                "SUP-MID",
                "SUP-GRN-456",
                "SUP-FUTURE-456",
                "SUP-003",
            ],
        }
    )
    return snapshots_df, policies_df, movements_df, grn_df


# ---------------------------------------------------------------------------
# 1. Schema Initialization & Idempotency
# ---------------------------------------------------------------------------
class TestSchemaInit:
    def test_init_db_is_idempotent_and_creates_all_tables_and_indexes(self, tmp_path):
        assert DB_SCHEMA_VERSION == "0.3.1"
        db_file = tmp_path / "nested" / "syncore.db"

        first_path = init_db(db_file)
        second_path = init_db(db_file)
        assert first_path == db_file
        assert second_path == db_file
        assert db_file.is_file()

        conn = sqlite3.connect(db_file)
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            expected_tables = {
                "panel_runs",
                "daily_sales_panel",
                "inventory_snapshots",
                "item_policies",
                "stock_movements",
                "grn_history",
                "forecasts",
                "recommendations",
            }
            assert expected_tables.issubset(tables)

            indexes = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index'"
                ).fetchall()
            }
            assert {
                "idx_daily_sales_panel_lookup",
                "idx_stock_movements_lookup",
                "idx_grn_history_lookup",
                "idx_forecasts_lookup",
                "idx_recommendations_lookup",
            }.issubset(indexes)

            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert journal_mode.lower() == "wal"
        finally:
            conn.close()

    def test_init_db_supports_memory_path(self):
        assert str(init_db(":memory:")) == ":memory:"


# ---------------------------------------------------------------------------
# 2. Sales Panel Round-Trip (Contract v0.3)
# ---------------------------------------------------------------------------
class TestSalesPanelPersistence:
    def test_mixed_panel_round_trip_dtypes_nullability_leading_zeros_and_filters(self, tmp_path):
        db = SyncoreDB(tmp_path / "sales.db")
        panel = _mixed_v03_panel()

        written = db.save_sales_panel(
            panel,
            dataset_id="mixed_v03",
            metadata={"source": "synthetic", "source_file": "mixed.parquet", "densified": True},
        )
        assert written == 4
        assert db.list_datasets() == ["mixed_v03"]

        meta = db.get_panel_metadata("mixed_v03")
        assert meta["dataset_id"] == "mixed_v03"
        assert meta["contract_version"] == CONTRACT_VERSION
        assert meta["source"] == "synthetic"
        assert meta["source_file"] == "mixed.parquet"
        assert meta["densified"] is True
        assert meta["row_count"] == 4
        assert isinstance(meta["updated_at"], str) and meta["updated_at"]

        loaded = db.load_sales_panel(dataset_id="mixed_v03")
        assert list(loaded.columns) == list(DAILY_PANEL_COLUMNS.keys())
        for col, expected_dtype in DAILY_PANEL_COLUMNS.items():
            assert str(loaded[col].dtype) == expected_dtype, f"dtype mismatch on {col}"

        # Leading-zero string IDs preserved verbatim
        assert loaded["product_id"].tolist() == ["00123", "00123", "00999", "00999"]
        assert loaded["warehouse_id"].tolist() == ["0007", "0007", "0008", "0008"]
        assert loaded["category_id"].tolist() == ["042", "042", "099", "099"]

        # Exact NULL preservation (NaN / pd.NA — never 0 or False)
        assert loaded.loc[0, "returned_qty"] == pytest.approx(2.0)
        assert loaded.loc[1, "net_sales_qty"] == pytest.approx(-3.0)
        assert pd.isna(loaded.loc[2, "returned_qty"])
        assert pd.isna(loaded.loc[2, "net_sales_qty"])
        assert pd.isna(loaded.loc[3, "returned_qty"])
        assert pd.isna(loaded.loc[3, "net_sales_qty"])

        assert loaded.loc[0, "stockout_flag"] is np.bool_(False) or loaded.loc[0, "stockout_flag"] is False
        assert loaded.loc[0, "availability"] == pytest.approx(0.85)
        assert pd.isna(loaded.loc[1, "stockout_flag"])
        assert pd.isna(loaded.loc[1, "availability"])
        assert loaded.loc[2, "stockout_flag"] is np.bool_(True) or loaded.loc[2, "stockout_flag"] is True
        assert loaded.loc[2, "availability"] == pytest.approx(0.0)
        assert pd.isna(loaded.loc[3, "stockout_flag"])
        assert pd.isna(loaded.loc[3, "availability"])

        # Filtered queries
        by_prod = db.load_sales_panel(dataset_id="mixed_v03", product_id="00123")
        assert len(by_prod) == 2
        assert by_prod["product_id"].unique().tolist() == ["00123"]

        by_wh_dates = db.load_sales_panel(
            dataset_id="mixed_v03",
            warehouse_id="0008",
            start_date=date(2026, 3, 3),
            end_date="2026-03-03",
        )
        assert len(by_wh_dates) == 1
        assert by_wh_dates.loc[0, "product_id"] == "00999"
        assert bool(by_wh_dates.loc[0, "stockout_flag"]) is True

        # Empty filter result returns exact 12 v0.3 columns and dtypes
        empty = db.load_sales_panel(dataset_id="mixed_v03", product_id="DOES_NOT_EXIST")
        assert empty.empty
        assert list(empty.columns) == list(DAILY_PANEL_COLUMNS.keys())
        for col, expected_dtype in DAILY_PANEL_COLUMNS.items():
            assert str(empty[col].dtype) == expected_dtype

    def test_incremental_upsert_does_not_cascade_delete_and_replace_dataset_replaces(self, tmp_path):
        db = SyncoreDB(tmp_path / "upsert.db")
        panel = _mixed_v03_panel()

        db.save_sales_panel(panel.iloc[:2], dataset_id="ds1", metadata={"source": "s1"})
        assert len(db.load_sales_panel(dataset_id="ds1")) == 2

        # Incremental save (replace_dataset=False) keeps prior rows intact
        db.save_sales_panel(panel.iloc[2:], dataset_id="ds1", metadata={"source": "s1"})
        assert len(db.load_sales_panel(dataset_id="ds1")) == 4
        assert db.get_panel_metadata("ds1")["row_count"] == 4

        # Replace dataset wipes old rows atomically
        db.save_sales_panel(
            panel.iloc[[0]], dataset_id="ds1", metadata={"source": "s1"}, replace_dataset=True
        )
        reloaded = db.load_sales_panel(dataset_id="ds1")
        assert len(reloaded) == 1
        assert db.get_panel_metadata("ds1")["row_count"] == 1

    def test_invalid_panel_raises_and_leaves_db_untouched(self, tmp_path):
        db = SyncoreDB(tmp_path / "rollback.db")
        valid = _mixed_v03_panel()
        db.save_sales_panel(valid, dataset_id="ds1", metadata={"source": "valid"})

        # Fabricated default: is_inventory_observed=False with availability=1.0
        bad = valid.copy()
        bad.loc[1, "availability"] = 1.0
        with pytest.raises(ValueError, match="availability must be null"):
            db.save_sales_panel(bad, dataset_id="ds1", replace_dataset=True)

        # Existing valid dataset is completely intact; no partial state
        after = db.load_sales_panel(dataset_id="ds1")
        assert len(after) == 4
        assert pd.isna(after.loc[1, "availability"])

        # Invalid save on a brand-new dataset writes nothing
        with pytest.raises(ValueError, match="availability must be null"):
            db.save_sales_panel(bad, dataset_id="ds_bad")
        assert db.list_datasets() == ["ds1"]


# ---------------------------------------------------------------------------
# 3. ERP Tables & SQLiteERPAdapter vs DataFrameERPAdapter Parity
# ---------------------------------------------------------------------------
class TestERPParityAndValidation:
    def test_sqlite_vs_dataframe_erp_adapter_full_parity(self, tmp_path):
        snapshots_df, policies_df, movements_df, grn_df = _erp_fixture_tables()

        df_adapter = DataFrameERPAdapter(
            inventory_snapshots=snapshots_df,
            item_policies=policies_df,
            stock_movements=movements_df,
            grn_history=grn_df,
        )

        db = SyncoreDB(tmp_path / "erp.db")
        assert db.save_inventory_snapshots(snapshots_df) == 4
        assert db.save_item_policies(policies_df) == 3
        assert db.save_stock_movements(movements_df) == 8
        assert db.save_grn_history(grn_df) == 12

        sql_adapter = db.as_erp_provider()
        assert isinstance(sql_adapter, SQLiteERPAdapter)
        assert isinstance(sql_adapter, ERPDataProvider)

        # 1. Inventory snapshots parity (exact date, anti-leakage, missing, float precision)
        for item_id in ("00123", "00456", "00789", "99999"):
            for query_date in (date(2026, 2, 28), AS_OF, date(2026, 3, 2), date(2026, 3, 3)):
                assert sql_adapter.get_inventory_snapshot(
                    item_id, "0007", query_date
                ) == df_adapter.get_inventory_snapshot(item_id, "0007", query_date)

        # Verify exact Decimal sellability with 0.3 - 0.1 - 0.2 == 0.0000
        snap_456 = sql_adapter.get_inventory_snapshot("00456", "0007", AS_OF)
        assert snap_456 is not None
        assert snap_456.available_to_sell == D("0.0000")

        # Non-pure date rejected
        with pytest.raises(TypeError, match="pure datetime.date"):
            sql_adapter.get_inventory_snapshot("00123", "0007", datetime(2026, 3, 1))
        with pytest.raises(TypeError, match="pure datetime.date"):
            sql_adapter.get_inventory_snapshot("00123", "0007", pd.Timestamp("2026-03-01"))

        # 2. Open movements parity (all 4 types, horizon bounds, exact Decimals)
        for item_id in ("00123", "00456", "00789"):
            for horizon in (3, 14, 20):
                assert sql_adapter.get_open_movements(
                    item_id, "0007", AS_OF, horizon_days=horizon
                ) == df_adapter.get_open_movements(item_id, "0007", AS_OF, horizon_days=horizon)

        # 3. Lead time policy parity: 0 GRNs, 3 GRNs, 6 GRNs + anti-leakage future GRNs
        lt_0 = sql_adapter.get_lead_time_policy("00789", "0007", AS_OF)
        assert lt_0 == df_adapter.get_lead_time_policy("00789", "0007", AS_OF)
        assert lt_0.source == LeadTimeSource.STATIC_FALLBACK
        assert lt_0.confidence == "LOW"
        assert lt_0.grn_sample_size == 0
        assert lt_0.empirical_days is None

        lt_3 = sql_adapter.get_lead_time_policy("00456", "0007", AS_OF)
        assert lt_3 == df_adapter.get_lead_time_policy("00456", "0007", AS_OF)
        assert lt_3.source == LeadTimeSource.EMPIRICAL_GRN
        assert lt_3.confidence == "MEDIUM"
        assert lt_3.grn_sample_size == 3
        assert lt_3.empirical_days == D("5.0000")
        assert lt_3.supplier_id == "SUP-GRN-456"

        lt_6 = sql_adapter.get_lead_time_policy("00123", "0007", AS_OF)
        assert lt_6 == df_adapter.get_lead_time_policy("00123", "0007", AS_OF)
        assert lt_6.source == LeadTimeSource.EMPIRICAL_GRN
        assert lt_6.confidence == "HIGH"
        assert lt_6.grn_sample_size == 6
        assert lt_6.empirical_days == D("4.5000")

        # Advance as_of_date past future GRNs -> now future GRN enters calculation (both match)
        later = date(2026, 3, 10)
        for item_id in ("00123", "00456", "00789"):
            assert sql_adapter.get_lead_time_policy(
                item_id, "0007", later
            ) == df_adapter.get_lead_time_policy(item_id, "0007", later)

        # 4. Replenishment params parity + KeyError on missing policy
        for item_id in ("00123", "00456", "00789"):
            assert sql_adapter.get_replenishment_params(
                item_id, "0007"
            ) == df_adapter.get_replenishment_params(item_id, "0007")

        with pytest.raises(KeyError):
            df_adapter.get_replenishment_params("MISSING", "0007")
        with pytest.raises(KeyError):
            sql_adapter.get_replenishment_params("MISSING", "0007")
        with pytest.raises(KeyError):
            sql_adapter.get_lead_time_policy("MISSING", "0007", AS_OF)

    def test_load_inventory_snapshots_and_attach_to_panel(self, tmp_path):
        snapshots_df, _, _, _ = _erp_fixture_tables()
        db = SyncoreDB(tmp_path / "snaps.db")
        db.save_inventory_snapshots(snapshots_df)

        loaded = db.load_inventory_snapshots(
            product_id="00123", warehouse_id="0007", start_date="2026-03-01", end_date=date(2026, 3, 2)
        )
        assert len(loaded) == 2
        assert str(loaded["date"].dtype) == "datetime64[us]"
        assert loaded["product_id"].tolist() == ["00123", "00123"]
        assert loaded["warehouse_id"].tolist() == ["0007", "0007"]
        assert loaded.loc[0, "on_hand"] == D("120.0000")
        assert loaded.loc[0, "availability"] == pytest.approx(0.9)
        assert pd.isna(loaded.loc[1, "availability"])

        # Directly usable with Part A's attach_inventory_snapshots
        panel = _mixed_v03_panel()
        enriched = attach_inventory_snapshots(panel, loaded)
        assert enriched.loc[0, "availability"] == pytest.approx(0.9)
        assert bool(enriched.loc[1, "is_inventory_observed"]) is True
        assert enriched.loc[1, "availability"] == pytest.approx(1.0)

    def test_erp_validation_failures_leave_tables_untouched(self, tmp_path):
        snapshots_df, policies_df, movements_df, grn_df = _erp_fixture_tables()
        db = SyncoreDB(tmp_path / "erp_fail.db")
        db.save_inventory_snapshots(snapshots_df)
        db.save_item_policies(policies_df)
        db.save_stock_movements(movements_df)
        db.save_grn_history(grn_df)

        # Invalid snapshot: non_sellable > on_hand
        bad_snap = snapshots_df.iloc[[0]].copy()
        bad_snap["reserved"] = 999.0
        with pytest.raises(ValueError, match="exceeds on_hand"):
            db.save_inventory_snapshots(bad_snap, replace=True)
        assert len(db.load_inventory_snapshots()) == 4

        # Invalid policy: pack_size <= 0
        bad_pol = policies_df.iloc[[0]].copy()
        bad_pol["pack_size"] = 0
        with pytest.raises(ValueError, match="pack_size"):
            db.save_item_policies(bad_pol, replace=True)
        assert db.as_erp_provider().get_replenishment_params("00123", "0007").pack_size == D("10.0000")

        # Invalid movement: bad event_type
        bad_mov = movements_df.iloc[[0]].copy()
        bad_mov["event_type"] = "customer_sale"
        with pytest.raises(ValueError, match="event_type"):
            db.save_stock_movements(bad_mov, replace=True)
        assert len(db.as_erp_provider().get_open_movements("00123", "0007", AS_OF).confirmed_receipts) == 1

        # Invalid GRN: grn_date < po_date
        bad_grn = grn_df.iloc[[0]].copy()
        bad_grn["po_date"] = "2026-02-01"
        bad_grn["grn_date"] = "2026-01-15"
        with pytest.raises(ValueError, match="precedes po_date"):
            db.save_grn_history(bad_grn, replace=True)
        assert db.as_erp_provider().get_lead_time_policy("00123", "0007", AS_OF).grn_sample_size == 6


# ---------------------------------------------------------------------------
# 4. Forecast Round-Trip
# ---------------------------------------------------------------------------
class TestForecastPersistence:
    def _sample_forecasts(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": ["2026-03-02", "2026-03-03", "2026-03-02"],
                "product_id": ["00123", "00123", "00456"],
                "warehouse_id": ["0007", "0007", "0008"],
                "predicted_demand": [25.0, 30.0, 10.0],
                "lower_bound": [20.0, 22.0, 5.0],
                "upper_bound": [35.0, 40.0, 15.0],
                "reorder_point": [120.0, 125.0, 45.0],
                "is_anomaly": [False, True, False],
            }
        )

    def test_forecasts_round_trip_filters_strict_columns_and_invalid_bounds(self, tmp_path):
        db = SyncoreDB(tmp_path / "forecasts.db")
        fdf = self._sample_forecasts()

        written = db.save_forecasts(
            fdf,
            run_id="run_2026_03_01",
            model_version="ridge-v1",
            generated_at="2026-03-01T12:00:00+00:00",
        )
        assert written == 3

        # strict_columns=True returns exact FORECAST_OUTPUT_SCHEMA
        strict = db.load_forecasts(run_id="run_2026_03_01", strict_columns=True)
        assert list(strict.columns) == list(FORECAST_OUTPUT_SCHEMA.keys())
        for col, expected_dtype in FORECAST_OUTPUT_SCHEMA.items():
            assert str(strict[col].dtype) == expected_dtype
        assert strict["product_id"].tolist() == ["00123", "00456", "00123"]

        # strict_columns=False includes model_version & generated_at
        extended = db.load_forecasts(
            run_id="run_2026_03_01",
            product_id="00123",
            warehouse_id="0007",
            start_date=date(2026, 3, 2),
            end_date="2026-03-03",
            strict_columns=False,
        )
        assert len(extended) == 2
        assert extended["model_version"].tolist() == ["ridge-v1", "ridge-v1"]
        assert extended["generated_at"].tolist() == [
            "2026-03-01T12:00:00+00:00",
            "2026-03-01T12:00:00+00:00",
        ]
        assert extended["is_anomaly"].tolist() == [False, True]

        # Empty result has exact FORECAST_OUTPUT_SCHEMA columns and dtypes
        empty = db.load_forecasts(run_id="missing_run", strict_columns=True)
        assert empty.empty
        assert list(empty.columns) == list(FORECAST_OUTPUT_SCHEMA.keys())
        for col, expected_dtype in FORECAST_OUTPUT_SCHEMA.items():
            assert str(empty[col].dtype) == expected_dtype

        # Invalid forecast (upper_bound < predicted_demand) is rejected with zero writes
        bad = fdf.copy()
        bad.loc[0, "upper_bound"] = 10.0  # < predicted_demand 25.0
        with pytest.raises(ValueError, match="upper_bound"):
            db.save_forecasts(bad, run_id="run_2026_03_01", replace_run=True)

        still_intact = db.load_forecasts(run_id="run_2026_03_01")
        assert len(still_intact) == 3


# ---------------------------------------------------------------------------
# 5. Full End-to-End Pipeline: SyncoreDB -> SQLiteERPAdapter -> Decision Engine -> SyncoreDB
# ---------------------------------------------------------------------------
class TestEndToEndPipeline:
    @pytest.mark.parametrize("use_memory", [False, True])
    def test_full_pipeline_from_db_through_decision_engine_and_back(self, tmp_path, use_memory):
        db_target = ":memory:" if use_memory else tmp_path / "e2e.db"
        snapshots_df, policies_df, movements_df, grn_df = _erp_fixture_tables()
        panel = _mixed_v03_panel()

        # 14-day forecasts for 3 SKUs so we get multiple distinct risk levels
        dates = [date(2026, 3, 2) + pd.Timedelta(days=i) for i in range(14)]
        forecast_rows = []
        # 00123: moderate demand (25/day), ATS=90 + open receipts -> HIGH / CRITICAL
        # 00456: ATS=0 -> CRITICAL
        # 00789: ATS=480, low demand (5/day) -> LOW
        for d in dates:
            forecast_rows.append(
                {
                    "date": d,
                    "product_id": "00123",
                    "warehouse_id": "0007",
                    "predicted_demand": 25.0,
                    "lower_bound": 20.0,
                    "upper_bound": 30.0,
                    "reorder_point": 150.0,
                    "is_anomaly": False,
                }
            )
            forecast_rows.append(
                {
                    "date": d,
                    "product_id": "00456",
                    "warehouse_id": "0007",
                    "predicted_demand": 10.0,
                    "lower_bound": 8.0,
                    "upper_bound": 12.0,
                    "reorder_point": 80.0,
                    "is_anomaly": False,
                }
            )
            forecast_rows.append(
                {
                    "date": d,
                    "product_id": "00789",
                    "warehouse_id": "0007",
                    "predicted_demand": 5.0,
                    "lower_bound": 3.0,
                    "upper_bound": 7.0,
                    "reorder_point": 65.0,
                    "is_anomaly": False,
                }
            )
        forecasts_df = pd.DataFrame(forecast_rows)

        with SyncoreDB(db_target) as db:
            db.save_sales_panel(panel, dataset_id="prod_panel", metadata={"source": "erp"})
            db.save_inventory_snapshots(snapshots_df)
            db.save_item_policies(policies_df)
            db.save_stock_movements(movements_df)
            db.save_grn_history(grn_df)
            db.save_forecasts(forecasts_df, run_id="e2e_run", model_version="ridge-v1")

            provider = db.as_erp_provider()
            recs = []
            for item_id in ("00789", "00123", "00456"):  # intentionally unsorted input order
                item_fc = db.load_forecasts(
                    run_id="e2e_run",
                    product_id=item_id,
                    warehouse_id="0007",
                    start_date="2026-03-02",
                    end_date="2026-03-15",
                )
                req = build_recommendation_request(
                    provider=provider,
                    item_id=item_id,
                    warehouse_id="0007",
                    start_date=AS_OF,
                    daily_forecast=item_fc["predicted_demand"].tolist(),
                    horizon_days=14,
                    safety_stock=SafetyStockPolicy(method="safety_days", safety_days=D("3")),
                )
                recs.append(build_recommendation(req))

            saved_count = db.save_recommendations(recs, run_id="e2e_run")
            assert saved_count == 3

            # Deterministic ordering: (start_date, warehouse_id, item_id) -> 00123, 00456, 00789
            loaded_all = db.load_recommendations(run_id="e2e_run")
            expected_by_id = {r.item_id: r.as_dict() for r in recs}
            assert [r["item_id"] for r in loaded_all] == ["00123", "00456", "00789"]
            for payload in loaded_all:
                assert payload == expected_by_id[payload["item_id"]]
                assert payload["review_state"] == ReviewState.PENDING

            # Risk, item, warehouse, and start_date filters
            low_only = db.load_recommendations(run_id="e2e_run", risk_level=RiskLevel.LOW)
            assert [r["item_id"] for r in low_only] == ["00789"]
            assert low_only[0]["days_of_cover"] is None
            assert low_only[0]["first_stockout_date"] is None

            crit_only = db.load_recommendations(
                run_id="e2e_run",
                risk_level=RiskLevel.CRITICAL,
                warehouse_id="0007",
                start_date=AS_OF,
            )
            assert "00456" in [r["item_id"] for r in crit_only]

            single_item = db.load_recommendations(
                run_id="e2e_run", item_id="00123", start_date="2026-03-01"
            )
            assert len(single_item) == 1
            assert single_item[0] == expected_by_id["00123"]
            assert single_item[0]["lead_time_source"] == LeadTimeSource.EMPIRICAL_GRN
            assert single_item[0]["lead_time_confidence"] == "HIGH"
            assert single_item[0]["estimated_order_value"] is not None
