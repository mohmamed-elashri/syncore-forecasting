"""Comprehensive unit and end-to-end tests for Part A's SQLite persistence layer (`forecasting.db`)."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest

from forecasting.db import (
    DB_SCHEMA_VERSION,
    DB_USER_VERSION,
    SchemaVersionError,
    SQLiteERPAdapter,
    SyncoreDB,
    connect_db,
    init_db,
)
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
        assert DB_SCHEMA_VERSION == "0.3.2"
        assert DB_USER_VERSION == 2
        db_file = tmp_path / "nested" / "syncore.db"

        first_path = init_db(db_file)
        second_path = init_db(db_file)
        assert first_path == db_file
        assert second_path == db_file
        assert db_file.is_file()

        conn = sqlite3.connect(db_file)
        try:
            assert conn.execute("PRAGMA user_version;").fetchone()[0] == DB_USER_VERSION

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
                "idx_inventory_snapshots_item",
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

            # Pagination on load_recommendations (deterministic order: 00123, 00456, 00789)
            rec_page = db.load_recommendations(run_id="e2e_run", limit=1, offset=1)
            assert [r["item_id"] for r in rec_page] == ["00456"]
            rec_tail = db.load_recommendations(run_id="e2e_run", offset=1)
            assert [r["item_id"] for r in rec_tail] == ["00456", "00789"]


# ---------------------------------------------------------------------------
# 6. PR #18 Hardening Tests (Defects #1 through #10)
# ---------------------------------------------------------------------------
class TestDBHardeningFixes:
    # Fix #1: Idempotent ERP imports for stock_movements & grn_history
    def test_fix01_idempotent_erp_reimports_do_not_duplicate_or_inflate_grn_count(self, tmp_path):
        snapshots_df, policies_df, movements_df, grn_df = _erp_fixture_tables()
        db = SyncoreDB(tmp_path / "idempotent_erp.db")
        db.save_inventory_snapshots(snapshots_df)
        db.save_item_policies(policies_df)

        assert db.save_stock_movements(movements_df) == 8
        assert db.save_grn_history(grn_df) == 12

        # Re-importing the exact same exports inserts 0 duplicate rows
        assert db.save_stock_movements(movements_df) == 0
        assert db.save_grn_history(grn_df) == 0

        provider = db.as_erp_provider()
        open_m = provider.get_open_movements("00123", "0007", AS_OF, horizon_days=14)
        assert len(open_m.confirmed_receipts) == 1
        assert len(open_m.transfer_ins) == 1
        assert len(open_m.transfer_outs) == 1
        assert len(open_m.other_outflows) == 1

        # 00456 has 3 eligible GRNs -> must NOT inflate to 6 (which would falsely become HIGH)
        lt_456 = provider.get_lead_time_policy("00456", "0007", AS_OF)
        assert lt_456.grn_sample_size == 3
        assert lt_456.confidence == "MEDIUM"

        # Full replace=True still reloads all unique rows cleanly
        assert db.save_grn_history(grn_df, replace=True) == 12
        assert provider.get_lead_time_policy("00456", "0007", AS_OF).grn_sample_size == 3

    # Fix #2: DB-level Contract v0.3 & Forecast CHECK constraints
    @pytest.mark.parametrize(
        "row_override",
        [
            {"gross_sales_qty": -1.0},
            {"unit_price": 0.0},
            {"unit_price": -5.0},
            # is_returns_observed = 0 with non-null returned_qty / net_sales_qty
            {"is_returns_observed": 0, "returned_qty": 0.0, "net_sales_qty": None},
            {"is_returns_observed": 0, "returned_qty": None, "net_sales_qty": 10.0},
            # is_returns_observed = 1 with NULL / negative returned / broken net formula
            {"is_returns_observed": 1, "returned_qty": None, "net_sales_qty": 10.0},
            {"is_returns_observed": 1, "returned_qty": -1.0, "net_sales_qty": 11.0},
            {"is_returns_observed": 1, "returned_qty": 2.0, "net_sales_qty": 99.0},
            # is_inventory_observed = 0 with non-null availability / stockout_flag
            {"is_inventory_observed": 0, "availability": 1.0, "stockout_flag": None},
            {"is_inventory_observed": 0, "availability": None, "stockout_flag": 0},
            # is_inventory_observed = 1 with NULL / out-of-range availability
            {"is_inventory_observed": 1, "availability": None, "stockout_flag": 0},
            {"is_inventory_observed": 1, "availability": 1.5, "stockout_flag": 0},
            {"is_inventory_observed": 1, "availability": -0.1, "stockout_flag": 1},
            # is_inventory_observed = 1 with contradictory stockout_flag vs availability
            {"is_inventory_observed": 1, "availability": 0.0, "stockout_flag": 0},
            {"is_inventory_observed": 1, "availability": 0.5, "stockout_flag": 1},
        ],
    )
    def test_fix02_raw_sqlite_inserts_violating_v03_checks_raise_integrity_error(
        self, tmp_path, row_override
    ):
        db_file = tmp_path / "checks.db"
        init_db(db_file)
        conn = connect_db(db_file)
        try:
            conn.execute(
                """
                INSERT INTO panel_runs (
                    dataset_id, contract_version, source, source_file,
                    row_count, updated_at, metadata_json
                ) VALUES ('ds', '0.3', 'raw', NULL, 0, '2026-03-01T00:00:00Z', '{}')
                """
            )
            row = {
                "dataset_id": "ds",
                "date": "2026-03-01",
                "product_id": "SKU_1",
                "warehouse_id": "WH_1",
                "category_id": "CAT_1",
                "gross_sales_qty": 10.0,
                "returned_qty": None,
                "net_sales_qty": None,
                "unit_price": 20.0,
                "stockout_flag": None,
                "availability": None,
                "is_returns_observed": 0,
                "is_inventory_observed": 0,
            }
            row.update(row_override)
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO daily_sales_panel (
                        dataset_id, date, product_id, warehouse_id, category_id,
                        gross_sales_qty, returned_qty, net_sales_qty, unit_price,
                        stockout_flag, availability, is_returns_observed, is_inventory_observed
                    ) VALUES (
                        :dataset_id, :date, :product_id, :warehouse_id, :category_id,
                        :gross_sales_qty, :returned_qty, :net_sales_qty, :unit_price,
                        :stockout_flag, :availability, :is_returns_observed, :is_inventory_observed
                    )
                    """,
                    row,
                )
        finally:
            conn.close()

    @pytest.mark.parametrize(
        "bad_forecast",
        [
            {"lower_bound": -1.0, "predicted_demand": 5.0, "upper_bound": 10.0, "reorder_point": 2.0},
            {"lower_bound": 10.0, "predicted_demand": 5.0, "upper_bound": 12.0, "reorder_point": 2.0},
            {"lower_bound": 2.0, "predicted_demand": 10.0, "upper_bound": 8.0, "reorder_point": 2.0},
            {"lower_bound": 2.0, "predicted_demand": 5.0, "upper_bound": 10.0, "reorder_point": -0.5},
        ],
    )
    def test_fix02_raw_sqlite_forecast_checks_raise_integrity_error(self, tmp_path, bad_forecast):
        db_file = tmp_path / "fc_checks.db"
        init_db(db_file)
        conn = connect_db(db_file)
        try:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO forecasts (
                        run_id, date, product_id, warehouse_id, predicted_demand,
                        lower_bound, upper_bound, reorder_point, is_anomaly
                    ) VALUES ('r1', '2026-03-02', 'SKU_1', 'WH_1',
                              :predicted_demand, :lower_bound, :upper_bound, :reorder_point, 0)
                    """,
                    bad_forecast,
                )
        finally:
            conn.close()

    # Fix #3: Chunked streaming writes
    def test_fix03_chunked_streaming_writes_with_small_batch_size(self, tmp_path):
        db = SyncoreDB(tmp_path / "batched.db")
        base = _mixed_v03_panel()
        extra = base.iloc[[0]].copy()
        extra["date"] = "2026-03-05"
        five_row_panel = pd.concat([base, extra], ignore_index=True)

        written = db.save_sales_panel(five_row_panel, dataset_id="batched", batch_size=2)
        assert written == 5
        reloaded = db.load_sales_panel(dataset_id="batched")
        assert len(reloaded) == 5
        assert db.get_panel_metadata("batched")["row_count"] == 5

        snapshots_df, policies_df, movements_df, grn_df = _erp_fixture_tables()
        assert db.save_inventory_snapshots(snapshots_df, batch_size=2) == 4
        assert db.save_item_policies(policies_df, batch_size=2) == 3
        assert db.save_stock_movements(movements_df, batch_size=3) == 8
        assert db.save_grn_history(grn_df, batch_size=5) == 12

        fc = pd.DataFrame(
            {
                "date": ["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06"],
                "product_id": ["00123"] * 5,
                "warehouse_id": ["0007"] * 5,
                "predicted_demand": [10.0] * 5,
                "lower_bound": [8.0] * 5,
                "upper_bound": [12.0] * 5,
                "reorder_point": [50.0] * 5,
                "is_anomaly": [False] * 5,
            }
        )
        assert db.save_forecasts(fc, run_id="r_batch", batch_size=2) == 5
        assert len(db.load_forecasts(run_id="r_batch")) == 5

        with pytest.raises(ValueError, match="batch_size"):
            db.save_sales_panel(five_row_panel, batch_size=0)
        with pytest.raises(TypeError, match="batch_size"):
            db.save_sales_panel(five_row_panel, batch_size=True)  # type: ignore[arg-type]

    # Fix #4: Connection PRAGMA busy_timeout
    def test_fix04_connect_db_sets_busy_timeout_5000(self, tmp_path):
        db_file = tmp_path / "timeout.db"
        init_db(db_file)
        conn = connect_db(db_file)
        try:
            assert conn.execute("PRAGMA busy_timeout;").fetchone()[0] == 5000
            assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
            assert conn.execute("PRAGMA journal_mode;").fetchone()[0].lower() == "wal"
        finally:
            conn.close()

    # Fix #5: Thread-safe :memory: DB handling
    def test_fix05_multithreaded_memory_db_and_erp_adapter_safe(self):
        snapshots_df, policies_df, movements_df, grn_df = _erp_fixture_tables()
        panel = _mixed_v03_panel()

        with SyncoreDB(":memory:") as db:
            db.save_sales_panel(panel, dataset_id="shared_ds")
            db.save_inventory_snapshots(snapshots_df)
            db.save_item_policies(policies_df)
            db.save_stock_movements(movements_df)
            db.save_grn_history(grn_df)
            provider = db.as_erp_provider()

            def _worker(idx: int) -> tuple[int, str]:
                loaded = db.load_sales_panel(dataset_id="shared_ds")
                snap = provider.get_inventory_snapshot("00123", "0007", AS_OF)
                lt = provider.get_lead_time_policy("00123", "0007", AS_OF)
                mov = provider.get_open_movements("00123", "0007", AS_OF)
                db.save_sales_panel(panel, dataset_id=f"thread_ds_{idx}")
                assert snap is not None and snap.available_to_sell == D("90.0000")
                assert lt.grn_sample_size == 6
                assert len(mov.confirmed_receipts) == 1
                return len(loaded), f"thread_ds_{idx}"

            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(_worker, range(12)))

            assert all(count == 4 for count, _ in results)
            assert len(db.list_datasets()) == 13

    # Fix #6: Schema version guard via PRAGMA user_version
    def test_fix06_schema_version_guard_rejects_mismatched_and_legacy_dbs(self, tmp_path):
        # 1. Mismatched future/old user_version (e.g. 99)
        mismatched = tmp_path / "v99.db"
        init_db(mismatched)
        conn = sqlite3.connect(mismatched)
        try:
            conn.execute("PRAGMA user_version = 99;")
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(SchemaVersionError, match="99"):
            init_db(mismatched)
        with pytest.raises(SchemaVersionError, match=str(DB_USER_VERSION)):
            SyncoreDB(mismatched)

        # 2. Legacy unversioned DB (user_version == 0 with existing tables)
        legacy = tmp_path / "legacy_v0.db"
        conn = sqlite3.connect(legacy)
        try:
            conn.execute("CREATE TABLE panel_runs (dataset_id TEXT PRIMARY KEY)")
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(SchemaVersionError, match="legacy unversioned"):
            init_db(legacy)
        with pytest.raises(SchemaVersionError, match="legacy unversioned"):
            SyncoreDB(legacy)

    # Fix #7: Authoritative contract_version in panel_runs
    def test_fix07_authoritative_contract_version_never_overwritten_by_caller(self, tmp_path):
        db_file = tmp_path / "auth_cv.db"
        db = SyncoreDB(db_file)
        panel = _mixed_v03_panel()

        db.save_sales_panel(
            panel,
            dataset_id="legacy_tagged",
            metadata={"contract_version": "0.2", "source": "m5"},
        )
        meta = db.get_panel_metadata("legacy_tagged")
        assert meta["contract_version"] == CONTRACT_VERSION
        assert meta["caller_contract_version"] == "0.2"
        assert meta["source"] == "m5"

        conn = connect_db(db_file)
        try:
            row = conn.execute(
                "SELECT contract_version, metadata_json FROM panel_runs WHERE dataset_id = ?",
                ("legacy_tagged",),
            ).fetchone()
            assert row["contract_version"] == CONTRACT_VERSION
            assert '"contract_version": "0.3"' in row["metadata_json"]
            assert '"caller_contract_version": "0.2"' in row["metadata_json"]
        finally:
            conn.close()

        # When caller passes matching version (or omits it), caller_contract_version is not added
        db.save_sales_panel(panel, dataset_id="current_tagged", metadata={"contract_version": "0.3"})
        assert "caller_contract_version" not in db.get_panel_metadata("current_tagged")

    # Fix #8: Item-first index on inventory_snapshots
    def test_fix08_explain_query_plan_uses_item_first_inventory_snapshots_index(self, tmp_path):
        db_file = tmp_path / "plan.db"
        db = SyncoreDB(db_file)
        snapshots_df, _, _, _ = _erp_fixture_tables()
        db.save_inventory_snapshots(snapshots_df)

        conn = connect_db(db_file)
        try:
            plan_rows = conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT * FROM inventory_snapshots
                WHERE product_id = ? AND warehouse_id = ?
                ORDER BY date
                """,
                ("00123", "0007"),
            ).fetchall()
            plan_text = " ".join(str(row["detail"]) for row in plan_rows)
            assert "idx_inventory_snapshots_item" in plan_text
        finally:
            conn.close()

    # Fix #9: API-ready read & SQL aggregation path
    def test_fix09_load_sales_panel_columns_pagination_and_sql_aggregates(self, tmp_path):
        db = SyncoreDB(tmp_path / "api_reads.db")
        # Construct multi-week, multi-month panel spanning Sun 2026-03-01 -> Mon 2026-03-09
        # 2026-03-01 is Sunday -> Monday week start = 2026-02-23
        # 2026-03-02 (Mon), 2026-03-04 (Wed), 2026-03-08 (Sun) -> Monday week start = 2026-03-02
        # 2026-03-09 (Mon) -> Monday week start = 2026-03-09
        panel = pd.DataFrame(
            {
                "date": [
                    "2026-03-01",
                    "2026-03-02",
                    "2026-03-04",
                    "2026-03-08",
                    "2026-03-09",
                    "2026-03-03",
                ],
                "product_id": ["00123", "00123", "00123", "00123", "00123", "00999"],
                "warehouse_id": ["0007", "0007", "0007", "0007", "0007", "0008"],
                "category_id": ["042"] * 5 + ["099"],
                "gross_sales_qty": [10.0, 20.0, 30.0, 40.0, 50.0, 15.0],
                # 00123 observes returns; 00999 does NOT observe returns
                "returned_qty": [1.0, 2.0, 3.0, 0.0, 5.0, np.nan],
                "net_sales_qty": [9.0, 18.0, 27.0, 40.0, 45.0, np.nan],
                "unit_price": [10.0, 20.0, 30.0, 40.0, 50.0, 12.0],
                # 00123 observes inventory on 03-01 (no stockout), 03-02 (stockout), 03-04 (no stockout);
                # 03-08 & 03-09 unobserved; 00999 unobserved
                "stockout_flag": pd.array([False, True, False, pd.NA, pd.NA, pd.NA], dtype="boolean"),
                "availability": [1.0, 0.0, 0.75, np.nan, np.nan, np.nan],
                "is_returns_observed": pd.array([True, True, True, True, True, False], dtype="boolean"),
                "is_inventory_observed": pd.array([True, True, True, False, False, False], dtype="boolean"),
            }
        )
        db.save_sales_panel(panel, dataset_id="agg_ds")

        # Subset columns + pagination + validate=False
        subset = db.load_sales_panel(
            dataset_id="agg_ds",
            columns=["date", "product_id", "gross_sales_qty", "stockout_flag"],
            limit=2,
            offset=1,
            validate=False,
        )
        assert list(subset.columns) == ["date", "product_id", "gross_sales_qty", "stockout_flag"]
        assert str(subset["date"].dtype) == "datetime64[us]"
        assert str(subset["product_id"].dtype) == "string"
        assert str(subset["gross_sales_qty"].dtype) == "float64"
        assert str(subset["stockout_flag"].dtype) == "boolean"
        assert len(subset) == 2
        # Ordered by (date, product_id, warehouse_id):
        # 0: 03-01 00123, 1: 03-02 00123, 2: 03-03 00999, 3: 03-04 00123, ...
        assert subset["product_id"].tolist() == ["00123", "00999"]
        assert bool(subset.loc[0, "stockout_flag"]) is True
        assert pd.isna(subset.loc[1, "stockout_flag"])

        # offset without limit uses LIMIT -1 OFFSET ?
        tail = db.load_sales_panel(
            dataset_id="agg_ds", columns=["date", "product_id"], offset=4
        )
        assert len(tail) == 2
        assert tail["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-03-08", "2026-03-09"]

        # Invalid column allowlist & bad pagination rejected
        with pytest.raises(ValueError, match="Unknown sales panel column"):
            db.load_sales_panel(dataset_id="agg_ds", columns=["date; DROP TABLE panel_runs"])
        with pytest.raises(ValueError, match="empty"):
            db.load_sales_panel(dataset_id="agg_ds", columns=[])
        with pytest.raises(ValueError, match="limit"):
            db.load_sales_panel(dataset_id="agg_ds", limit=-1)
        with pytest.raises(ValueError, match="offset"):
            db.load_sales_panel(dataset_id="agg_ds", offset=-1)

        # Weekly SQL aggregation (Monday-anchored)
        weekly = db.query_sales_aggregates(dataset_id="agg_ds", freq="W")
        assert list(weekly.columns) == [
            "period_start",
            "product_id",
            "warehouse_id",
            "n_days",
            "total_gross_sales_qty",
            "total_returned_qty",
            "total_net_sales_qty",
            "avg_unit_price",
            "stockout_days",
        ]
        assert str(weekly["period_start"].dtype) == "datetime64[us]"
        assert str(weekly["product_id"].dtype) == "string"
        assert str(weekly["n_days"].dtype) == "int64"
        assert str(weekly["stockout_days"].dtype) == "Int64"

        # Expected 4 weekly groups:
        # (2026-02-23, 00123): 03-01 -> n_days=1, gross=10, ret=1, net=9, stockout_days=0 (observed!)
        # (2026-03-02, 00123): 03-02,03-04,03-08 -> n_days=3, gross=90, ret=5, net=85, stockout_days=1
        # (2026-03-02, 00999): 03-03 -> n_days=1, gross=15, ret=NaN, net=NaN, stockout_days=pd.NA
        # (2026-03-09, 00123): 03-09 -> n_days=1, gross=50, ret=5, net=45, stockout_days=pd.NA
        assert weekly["period_start"].dt.strftime("%Y-%m-%d").tolist() == [
            "2026-02-23",
            "2026-03-02",
            "2026-03-02",
            "2026-03-09",
        ]
        assert weekly["product_id"].tolist() == ["00123", "00123", "00999", "00123"]
        assert weekly.loc[0, "stockout_days"] == 0
        assert weekly.loc[1, "n_days"] == 3
        assert weekly.loc[1, "total_gross_sales_qty"] == pytest.approx(90.0)
        assert weekly.loc[1, "total_returned_qty"] == pytest.approx(5.0)
        assert weekly.loc[1, "total_net_sales_qty"] == pytest.approx(85.0)
        assert weekly.loc[1, "avg_unit_price"] == pytest.approx(30.0)
        assert weekly.loc[1, "stockout_days"] == 1
        assert pd.isna(weekly.loc[2, "total_returned_qty"])
        assert pd.isna(weekly.loc[2, "total_net_sales_qty"])
        assert pd.isna(weekly.loc[2, "stockout_days"])
        assert pd.isna(weekly.loc[3, "stockout_days"])

        # Monthly SQL aggregation
        monthly = db.query_sales_aggregates(dataset_id="agg_ds", freq="M")
        assert monthly["period_start"].dt.strftime("%Y-%m-%d").tolist() == [
            "2026-03-01",
            "2026-03-01",
        ]
        assert monthly["product_id"].tolist() == ["00123", "00999"]
        assert monthly.loc[0, "n_days"] == 5
        assert monthly.loc[0, "total_gross_sales_qty"] == pytest.approx(150.0)
        assert monthly.loc[0, "stockout_days"] == 1
        assert pd.isna(monthly.loc[1, "total_returned_qty"])
        assert pd.isna(monthly.loc[1, "stockout_days"])

        with pytest.raises(ValueError, match="Unsupported freq"):
            db.query_sales_aggregates(dataset_id="agg_ds", freq="D")

        # Pagination on forecasts & recommendations
        fc = pd.DataFrame(
            {
                "date": ["2026-03-02", "2026-03-03", "2026-03-04"],
                "product_id": ["00123"] * 3,
                "warehouse_id": ["0007"] * 3,
                "predicted_demand": [10.0, 20.0, 30.0],
                "lower_bound": [5.0, 10.0, 15.0],
                "upper_bound": [15.0, 30.0, 45.0],
                "reorder_point": [50.0, 50.0, 50.0],
                "is_anomaly": [False, False, True],
            }
        )
        db.save_forecasts(fc, run_id="pg_run")
        fc_page = db.load_forecasts(run_id="pg_run", limit=1, offset=1)
        assert len(fc_page) == 1
        assert fc_page.loc[0, "predicted_demand"] == pytest.approx(20.0)

    # Fix #10: Zero cross-module imports of private `_`-prefixed symbols in src/forecasting/db/*.py
    def test_fix10_no_private_cross_module_imports_in_db_package(self):
        db_dir = Path(__file__).resolve().parents[1] / "src" / "forecasting" / "db"
        py_files = sorted(db_dir.glob("*.py"))
        assert py_files

        violations: list[str] = []
        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            imported_names: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name.startswith("_"):
                            violations.append(
                                f"{py_file.name}: imports private symbol {alias.name!r} "
                                f"from {node.module!r}"
                            )
                        imported_names.add(alias.asname or alias.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        imported_names.add(alias.asname or alias.name.split(".")[0])

            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr.startswith("_")
                    and not (node.attr.startswith("__") and node.attr.endswith("__"))
                    and isinstance(node.value, ast.Name)
                    and node.value.id in imported_names
                ):
                    violations.append(
                        f"{py_file.name}: accesses private attribute "
                        f"{node.value.id}.{node.attr}"
                    )

        assert violations == []
