"""Comprehensive unit and end-to-end tests for Part A's SQLite persistence layer (`forecasting.db`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from decimal import Decimal
import inspect
from pathlib import Path
import sqlite3
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from forecasting.db import (
    DB_DDL_SHA256,
    DB_SCHEMA_VERSION,
    DB_USER_VERSION,
    DEFAULT_QUERY_LIMIT,
    SchemaVersionError,
    SQLiteERPAdapter,
    SyncoreDB,
    connect_db,
    init_db,
    migrate_db,
)
from scripts.check_private_imports import (
    find_private_import_violations,
    main as check_private_imports_main,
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
    FileERPAdapter,
    attach_inventory_snapshots,
    build_recommendation_request,
)
from forecasting.schemas import (
    CONTRACT_VERSION,
    DAILY_PANEL_COLUMNS,
    FORECAST_OUTPUT_SCHEMA,
    save_sales_parquet,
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
            "grn_reference": [f"GRN-{i:03d}" for i in range(1, 13)],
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
        assert DB_SCHEMA_VERSION == "0.3.4"
        assert DB_USER_VERSION == 4
        assert isinstance(DB_DDL_SHA256, str) and len(DB_DDL_SHA256) == 64
        db_file = tmp_path / "nested" / "syncore.db"

        first_path = init_db(db_file)
        second_path = init_db(db_file)
        assert first_path == db_file
        assert second_path == db_file
        assert db_file.is_file()

        conn = sqlite3.connect(db_file)
        try:
            assert conn.execute("PRAGMA user_version;").fetchone()[0] == DB_USER_VERSION

            meta = dict(conn.execute("SELECT key, value FROM schema_meta").fetchall())
            assert meta["ddl_sha256"] == DB_DDL_SHA256
            assert meta["schema_version"] == DB_SCHEMA_VERSION
            assert meta["user_version"] == str(DB_USER_VERSION)

            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            expected_tables = {
                "schema_meta",
                "panel_runs",
                "runs",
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
                "idx_runs_created_at",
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

        # Directly usable with Part A's attach_inventory_snapshots:
        # Row 0 has explicit availability=0.9 -> observed; Row 1 has availability=NaN -> stays unobserved (A4)
        panel = _mixed_v03_panel()
        enriched = attach_inventory_snapshots(panel, loaded)
        assert enriched.loc[0, "availability"] == pytest.approx(0.9)
        assert bool(enriched.loc[0, "is_inventory_observed"]) is True
        assert bool(enriched.loc[1, "is_inventory_observed"]) is False
        assert pd.isna(enriched.loc[1, "availability"])
        assert pd.isna(enriched.loc[1, "stockout_flag"])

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
            {"unit_price": -0.01},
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

    def test_fix02_zero_unit_price_allowed_via_save_sales_panel_and_raw_sqlite(self, tmp_path):
        # Contract v0.3 allows unit_price == 0.0 (e.g. promotional/free items)
        db_file = tmp_path / "zero_price.db"
        db = SyncoreDB(db_file)
        panel = _mixed_v03_panel()
        panel.loc[0, "unit_price"] = 0.0

        assert db.save_sales_panel(panel, dataset_id="zero_p") == 4
        loaded = db.load_sales_panel(dataset_id="zero_p", validate=True)
        assert loaded.loc[0, "unit_price"] == pytest.approx(0.0)

        # Raw SQLite insert with unit_price == 0.0 also succeeds
        conn = connect_db(db_file)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO daily_sales_panel (
                        dataset_id, date, product_id, warehouse_id, category_id,
                        gross_sales_qty, returned_qty, net_sales_qty, unit_price,
                        stockout_flag, availability, is_returns_observed, is_inventory_observed
                    ) VALUES (
                        'zero_p', '2026-03-10', 'SKU_FREE', '0007', '042',
                        3.0, NULL, NULL, 0.0, NULL, NULL, 0, 0
                    )
                    """
                )
            row = conn.execute(
                "SELECT unit_price FROM daily_sales_panel WHERE product_id = 'SKU_FREE'"
            ).fetchone()
            assert row["unit_price"] == pytest.approx(0.0)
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
            conn.execute(
                "INSERT INTO runs (run_id, created_at) VALUES ('r1', '2026-03-01T00:00:00Z')"
            )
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

    # Fix #6: Schema version guard via PRAGMA user_version, DDL hash drift, and migrate_db
    def test_fix06_schema_version_guard_rejects_mismatched_and_legacy_dbs(self, tmp_path):
        # 1. Mismatched future user_version (e.g. 99)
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
        with pytest.raises(SchemaVersionError, match="99"):
            migrate_db(mismatched)

        # 2. Outdated v3 DB instructs calling migrate_db
        v3_db = tmp_path / "outdated_v3.db"
        init_db(v3_db)
        conn = sqlite3.connect(v3_db)
        try:
            conn.execute("PRAGMA user_version = 3;")
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(SchemaVersionError, match="migrate_db"):
            init_db(v3_db)
        with pytest.raises(SchemaVersionError, match="migrate_db"):
            SyncoreDB(v3_db)

        # 3. Legacy unversioned DB (user_version == 0 with existing tables)
        legacy = tmp_path / "legacy_v0.db"
        conn = sqlite3.connect(legacy)
        try:
            conn.execute("CREATE TABLE panel_runs (dataset_id TEXT PRIMARY KEY)")
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(SchemaVersionError, match="migrate_db"):
            init_db(legacy)
        with pytest.raises(SchemaVersionError, match="migrate_db"):
            SyncoreDB(legacy)

        # 4. DDL drift on matching user_version == 4
        drifted = tmp_path / "drifted_v4.db"
        init_db(drifted)
        conn = sqlite3.connect(drifted)
        try:
            conn.execute("UPDATE schema_meta SET value = 'deadbeef' WHERE key = 'ddl_sha256'")
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(SchemaVersionError, match="DDL drift"):
            init_db(drifted)
        with pytest.raises(SchemaVersionError, match="DDL drift"):
            SyncoreDB(drifted)
        with pytest.raises(SchemaVersionError, match="DDL drift"):
            migrate_db(drifted)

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

        # Subset columns + pagination + validate=False succeeds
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

        # Partial columns + validate=True MUST raise ValueError (never silently skip validation)
        with pytest.raises(ValueError, match="all 12.*validate=False"):
            db.load_sales_panel(
                dataset_id="agg_ds",
                columns=["date", "product_id", "gross_sales_qty"],
                validate=True,
            )
        # Even when filter matches zero rows, partial columns + validate=True still raises
        with pytest.raises(ValueError, match="all 12.*validate=False"):
            db.load_sales_panel(
                dataset_id="agg_ds",
                product_id="NON_EXISTENT",
                columns=["date", "product_id"],
                validate=True,
            )
        # Passing all 12 columns (even reordered) with validate=True succeeds
        full_reordered = db.load_sales_panel(
            dataset_id="agg_ds",
            columns=list(reversed(list(DAILY_PANEL_COLUMNS.keys()))),
            validate=True,
        )
        assert list(full_reordered.columns) == list(DAILY_PANEL_COLUMNS.keys())
        assert len(full_reordered) == 6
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

        # Weekly SQL aggregation (Monday-anchored) with observation coverage columns (A7)
        weekly = db.query_sales_aggregates(dataset_id="agg_ds", freq="W")
        assert list(weekly.columns) == [
            "period_start",
            "product_id",
            "warehouse_id",
            "n_days",
            "returns_observed_days",
            "inventory_observed_days",
            "total_gross_sales_qty",
            "total_returned_qty",
            "total_net_sales_qty",
            "avg_unit_price",
            "stockout_days",
        ]
        assert str(weekly["period_start"].dtype) == "datetime64[us]"
        assert str(weekly["product_id"].dtype) == "string"
        assert str(weekly["n_days"].dtype) == "int64"
        assert str(weekly["returns_observed_days"].dtype) == "int64"
        assert str(weekly["inventory_observed_days"].dtype) == "int64"
        assert str(weekly["stockout_days"].dtype) == "Int64"

        # Expected 4 weekly groups (totals require full bucket observation: observed_days == n_days):
        # (2026-02-23, 00123): 03-01 -> n_days=1, ret_obs=1, inv_obs=1, gross=10, ret=1, net=9, stockout_days=0
        # (2026-03-02, 00123): 03-02,03-04,03-08 -> n_days=3, ret_obs=3, inv_obs=2 (partial!), gross=90, ret=5, net=85, stockout_days=pd.NA
        # (2026-03-02, 00999): 03-03 -> n_days=1, ret_obs=0, inv_obs=0, gross=15, ret=NaN, net=NaN, stockout_days=pd.NA
        # (2026-03-09, 00123): 03-09 -> n_days=1, ret_obs=1, inv_obs=0, gross=50, ret=5, net=45, stockout_days=pd.NA
        assert weekly["period_start"].dt.strftime("%Y-%m-%d").tolist() == [
            "2026-02-23",
            "2026-03-02",
            "2026-03-02",
            "2026-03-09",
        ]
        assert weekly["product_id"].tolist() == ["00123", "00123", "00999", "00123"]
        assert weekly["returns_observed_days"].tolist() == [1, 3, 0, 1]
        assert weekly["inventory_observed_days"].tolist() == [1, 2, 0, 0]
        assert weekly.loc[0, "stockout_days"] == 0
        assert weekly.loc[1, "n_days"] == 3
        assert weekly.loc[1, "total_gross_sales_qty"] == pytest.approx(90.0)
        assert weekly.loc[1, "total_returned_qty"] == pytest.approx(5.0)
        assert weekly.loc[1, "total_net_sales_qty"] == pytest.approx(85.0)
        assert weekly.loc[1, "avg_unit_price"] == pytest.approx(30.0)
        assert pd.isna(weekly.loc[1, "stockout_days"])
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
        assert monthly.loc[0, "returns_observed_days"] == 5
        assert monthly.loc[0, "inventory_observed_days"] == 3
        assert monthly.loc[0, "total_gross_sales_qty"] == pytest.approx(150.0)
        assert monthly.loc[0, "total_returned_qty"] == pytest.approx(11.0)
        assert pd.isna(monthly.loc[0, "stockout_days"])
        assert monthly.loc[1, "returns_observed_days"] == 0
        assert monthly.loc[1, "inventory_observed_days"] == 0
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

    # Fix #10 (repo-wide AST guard): Delegates to standalone scripts/check_private_imports.py
    def test_fix10_no_private_cross_module_imports_in_db_package(self):
        assert find_private_import_violations() == []
        assert check_private_imports_main([]) == 0


# ---------------------------------------------------------------------------
# 7. DB Review v2 Tests (A2, A3, A4 migration, A5 streaming Parquet, A6 defaults)
# ---------------------------------------------------------------------------
class TestDBReviewV2Fixes:
    # A2: Targeted ON CONFLICT (...) DO NOTHING does not swallow CHECK/NOT NULL violations
    def test_a2_targeted_on_conflict_does_not_swallow_integrity_errors(self, tmp_path):
        db_file = tmp_path / "a2_on_conflict.db"
        init_db(db_file)
        conn = connect_db(db_file)
        try:
            # Invalid event_type violates CHECK -> must raise IntegrityError even with ON CONFLICT DO NOTHING
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO stock_movements (
                        event_date, product_id, warehouse_id, event_type, quantity, reference
                    ) VALUES ('2026-03-02', '00123', '0007', 'bad_type', '10.0000', 'PO-1')
                    ON CONFLICT (event_date, product_id, warehouse_id, event_type, reference)
                    DO NOTHING
                    """
                )

            # Blank reference violates CHECK -> must raise IntegrityError
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO stock_movements (
                        event_date, product_id, warehouse_id, event_type, quantity, reference
                    ) VALUES ('2026-03-02', '00123', '0007', 'confirmed_receipt', '10.0000', '   ')
                    ON CONFLICT (event_date, product_id, warehouse_id, event_type, reference)
                    DO NOTHING
                    """
                )

            # Blank grn_reference violates CHECK -> must raise IntegrityError
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO grn_history (
                        grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id, quantity
                    ) VALUES ('', '2026-02-01', '2026-02-05', '00123', '0007', 'SUP-1', NULL)
                    ON CONFLICT (grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id)
                    DO NOTHING
                    """
                )

            # Negative quantity in grn_history violates CHECK -> must raise IntegrityError
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO grn_history (
                        grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id, quantity
                    ) VALUES ('GRN-NEG', '2026-02-01', '2026-02-05', '00123', '0007', 'SUP-1', '-5.0000')
                    ON CONFLICT (grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id)
                    DO NOTHING
                    """
                )
        finally:
            conn.close()

    # A3: Hardened natural keys on stock_movements and grn_history
    def test_a3_natural_keys_preserve_distinct_same_day_records_and_reject_blank_refs(self, tmp_path):
        db = SyncoreDB(tmp_path / "a3_keys.db")
        _, policies_df, _, _ = _erp_fixture_tables()
        db.save_item_policies(policies_df)

        # Two distinct same-day movements with identical quantity but different references -> BOTH stored
        mov_df = pd.DataFrame(
            {
                "event_date": ["2026-03-02", "2026-03-02"],
                "product_id": ["00123", "00123"],
                "warehouse_id": ["0007", "0007"],
                "event_type": ["confirmed_receipt", "confirmed_receipt"],
                "quantity": [50.0, 50.0],
                "reference": ["PO-A", "PO-B"],
            }
        )
        assert db.save_stock_movements(mov_df) == 2
        assert db.save_stock_movements(mov_df) == 0  # exact re-import ignores duplicates cleanly

        open_m = db.as_erp_provider().get_open_movements("00123", "0007", AS_OF, horizon_days=14)
        assert len(open_m.confirmed_receipts) == 2
        assert [r.reference for r in open_m.confirmed_receipts] == ["PO-A", "PO-B"]

        # Blank or missing movement reference raises ValueError before DB write
        for bad_ref in ["", "   ", None]:
            bad_mov = mov_df.iloc[[0]].copy()
            bad_mov["reference"] = bad_ref
            with pytest.raises(ValueError, match="reference"):
                db.save_stock_movements(bad_mov, replace=True)
        assert len(db.as_erp_provider().get_open_movements("00123", "0007", AS_OF).confirmed_receipts) == 2

        # Two distinct same-day GRNs with identical (po_date, grn_date, product, warehouse, supplier)
        # but different grn_reference -> BOTH stored; optional quantity validated
        grn_df = pd.DataFrame(
            {
                "grn_reference": ["GRN-100A", "GRN-100B"],
                "po_date": ["2026-02-01", "2026-02-01"],
                "grn_date": ["2026-02-06", "2026-02-06"],
                "product_id": ["00123", "00123"],
                "warehouse_id": ["0007", "0007"],
                "supplier_id": ["SUP-001", "SUP-001"],
                "quantity": [100.5, np.nan],
            }
        )
        assert db.save_grn_history(grn_df) == 2
        assert db.save_grn_history(grn_df) == 0  # exact re-import ignores duplicates cleanly

        lt = db.as_erp_provider().get_lead_time_policy("00123", "0007", AS_OF)
        assert lt.grn_sample_size == 2

        conn = connect_db(db.db_path)
        try:
            rows = conn.execute(
                "SELECT grn_reference, quantity FROM grn_history ORDER BY grn_reference ASC"
            ).fetchall()
            assert [(r["grn_reference"], r["quantity"]) for r in rows] == [
                ("GRN-100A", "100.5000"),
                ("GRN-100B", None),
            ]
        finally:
            conn.close()

        # Blank / null / missing grn_reference and negative quantity raise ValueError
        for bad_ref in ["", "  ", None]:
            bad_grn = grn_df.iloc[[0]].copy()
            bad_grn["grn_reference"] = bad_ref
            with pytest.raises(ValueError, match="grn_reference"):
                db.save_grn_history(bad_grn, replace=True)

        no_ref_grn = grn_df.drop(columns=["grn_reference"])
        with pytest.raises(ValueError, match="grn_reference"):
            db.save_grn_history(no_ref_grn, replace=True)

        neg_qty_grn = grn_df.iloc[[0]].copy()
        neg_qty_grn["quantity"] = -1.0
        with pytest.raises(ValueError, match="quantity"):
            db.save_grn_history(neg_qty_grn, replace=True)

        # Existing 2 GRNs remain untouched after all rejected writes
        assert db.as_erp_provider().get_lead_time_policy("00123", "0007", AS_OF).grn_sample_size == 2

    # A4: Atomic schema migration from v2 and legacy v0 to v3
    @pytest.mark.parametrize("legacy_version", [2, 0])
    def test_a4_migrate_db_upgrades_v2_and_legacy_v0_preserving_all_data(
        self, tmp_path, legacy_version
    ):
        db_file = tmp_path / f"legacy_v{legacy_version}.db"
        conn = sqlite3.connect(db_file)
        try:
            conn.executescript(
                """
                CREATE TABLE panel_runs (
                    dataset_id TEXT PRIMARY KEY,
                    contract_version TEXT NOT NULL,
                    source TEXT,
                    source_file TEXT,
                    row_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE daily_sales_panel (
                    dataset_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    category_id TEXT NOT NULL,
                    gross_sales_qty REAL NOT NULL,
                    returned_qty REAL,
                    net_sales_qty REAL,
                    unit_price REAL NOT NULL,
                    stockout_flag INTEGER CHECK(stockout_flag IN (0, 1)),
                    availability REAL,
                    is_returns_observed INTEGER NOT NULL CHECK(is_returns_observed IN (0, 1)),
                    is_inventory_observed INTEGER NOT NULL CHECK(is_inventory_observed IN (0, 1)),
                    CHECK(gross_sales_qty >= 0 AND unit_price > 0),
                    PRIMARY KEY (dataset_id, date, product_id, warehouse_id),
                    FOREIGN KEY (dataset_id) REFERENCES panel_runs(dataset_id) ON DELETE CASCADE
                );
                CREATE TABLE inventory_snapshots (
                    date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    on_hand TEXT NOT NULL,
                    reserved TEXT NOT NULL,
                    quarantined TEXT NOT NULL,
                    expired_non_sellable TEXT NOT NULL,
                    availability REAL,
                    PRIMARY KEY (date, product_id, warehouse_id)
                );
                CREATE TABLE item_policies (
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    static_lead_time_days TEXT NOT NULL,
                    supplier_id TEXT NOT NULL DEFAULT '',
                    pack_size TEXT NOT NULL DEFAULT '1.0000',
                    min_order_qty TEXT NOT NULL DEFAULT '0.0000',
                    max_order_qty TEXT,
                    min_target_stock TEXT,
                    max_target_stock TEXT,
                    review_period_days TEXT NOT NULL DEFAULT '7.0000',
                    unit_cost TEXT,
                    currency TEXT NOT NULL DEFAULT 'EGP',
                    PRIMARY KEY (product_id, warehouse_id)
                );
                CREATE TABLE stock_movements (
                    movement_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    event_type TEXT NOT NULL CHECK(
                        event_type IN ('confirmed_receipt', 'transfer_in', 'transfer_out', 'other_outflow')
                    ),
                    quantity TEXT NOT NULL,
                    reference TEXT NOT NULL DEFAULT '',
                    UNIQUE (event_date, product_id, warehouse_id, event_type, quantity, reference)
                );
                CREATE TABLE grn_history (
                    grn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    po_date TEXT NOT NULL,
                    grn_date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    supplier_id TEXT NOT NULL DEFAULT '',
                    UNIQUE (po_date, grn_date, product_id, warehouse_id, supplier_id)
                );
                INSERT INTO panel_runs VALUES (
                    'legacy_ds', '0.3', 'm5', 'sales.csv', 1, '2026-03-01T00:00:00Z',
                    '{"contract_version": "0.3", "source": "m5"}'
                );
                INSERT INTO daily_sales_panel VALUES (
                    'legacy_ds', '2026-03-01', '00123', '0007', '042',
                    15.0, NULL, NULL, 9.99, NULL, NULL, 0, 0
                );
                INSERT INTO item_policies (product_id, warehouse_id, static_lead_time_days, supplier_id)
                VALUES ('00123', '0007', '7.0000', 'SUP-1');
                INSERT INTO stock_movements (event_date, product_id, warehouse_id, event_type, quantity, reference)
                VALUES
                    ('2026-03-02', '00123', '0007', 'confirmed_receipt', '25.0000', ''),
                    ('2026-03-03', '00123', '0007', 'transfer_in', '10.0000', '   '),
                    ('2026-03-04', '00123', '0007', 'confirmed_receipt', '40.0000', 'PO-KEEP');
                INSERT INTO grn_history (po_date, grn_date, product_id, warehouse_id, supplier_id)
                VALUES
                    ('2026-02-01', '2026-02-05', '00123', '0007', 'SUP-1'),
                    ('2026-02-10', '2026-02-16', '00123', '0007', 'SUP-1');
                """
            )
            conn.execute(f"PRAGMA user_version = {legacy_version};")
            conn.commit()
        finally:
            conn.close()

        # Before migration, SyncoreDB rejects outdated DB and points to migrate_db
        with pytest.raises(SchemaVersionError, match="migrate_db"):
            SyncoreDB(db_file)

        # Perform migration
        summary = migrate_db(db_file)
        assert summary["migrated"] is True
        assert summary["from_version"] == legacy_version
        assert summary["to_version"] == DB_USER_VERSION
        assert summary["schema_version"] == DB_SCHEMA_VERSION
        assert summary["ddl_sha256"] == DB_DDL_SHA256
        assert set(summary["rebuilt_tables"]) == {
            "daily_sales_panel",
            "stock_movements",
            "grn_history",
        }

        # Idempotent second call
        second = migrate_db(db_file)
        assert second["migrated"] is False
        assert second["rebuilt_tables"] == []

        # Verify all data preserved and new constraints active
        db = SyncoreDB(db_file)
        panel = db.load_sales_panel(dataset_id="legacy_ds", validate=True)
        assert len(panel) == 1
        assert panel.loc[0, "product_id"] == "00123"

        # Zero unit_price now accepted on migrated daily_sales_panel
        zero_row = _mixed_v03_panel().iloc[[0]].copy()
        zero_row["date"] = "2026-03-05"
        zero_row["unit_price"] = 0.0
        assert db.save_sales_panel(zero_row, dataset_id="legacy_ds") == 1

        conn = connect_db(db_file)
        try:
            assert conn.execute("PRAGMA user_version;").fetchone()[0] == DB_USER_VERSION
            assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1

            movs = conn.execute(
                "SELECT movement_id, reference FROM stock_movements ORDER BY movement_id ASC"
            ).fetchall()
            assert [(r["movement_id"], r["reference"]) for r in movs] == [
                (1, "LEGACY_MOV_1"),
                (2, "LEGACY_MOV_2"),
                (3, "PO-KEEP"),
            ]

            grns = conn.execute(
                "SELECT grn_id, grn_reference, quantity FROM grn_history ORDER BY grn_id ASC"
            ).fetchall()
            assert [(r["grn_id"], r["grn_reference"], r["quantity"]) for r in grns] == [
                (1, "LEGACY_GRN_1", None),
                (2, "LEGACY_GRN_2", None),
            ]
        finally:
            conn.close()

        # migrate_db rejects :memory:
        with pytest.raises(ValueError, match="memory"):
            migrate_db(":memory:")

    # A5: True streaming Parquet-to-SQLite ingestion
    def test_a5_import_sales_parquet_streaming_metadata_empty_and_atomic_rollback(self, tmp_path):
        db = SyncoreDB(tmp_path / "stream.db")
        base = _mixed_v03_panel()
        extra = base.copy()
        extra["date"] = ["2026-03-05", "2026-03-06", "2026-03-07", "2026-03-08"]
        panel = pd.concat([base, extra], ignore_index=True)

        pq_path = tmp_path / "panel.parquet"
        save_sales_parquet(
            panel,
            pq_path,
            strict_columns=True,
            metadata={"source": "m5", "source_file": "sales_train.csv", "densified": False},
        )

        # Stream in tiny batches (batch_size=3 -> 3 batches)
        written = db.import_sales_parquet(
            pq_path,
            dataset_id="stream_ds",
            metadata={"contract_version": "0.2", "custom_tag": "bench"},
            batch_size=3,
        )
        assert written == 8
        meta = db.get_panel_metadata("stream_ds")
        assert meta["source"] == "m5"
        assert meta["source_file"] == "sales_train.csv"
        assert meta["densified"] is False
        assert meta["custom_tag"] == "bench"
        assert meta["contract_version"] == CONTRACT_VERSION
        assert meta["caller_contract_version"] == "0.2"
        assert meta["row_count"] == 8

        loaded = db.load_sales_panel(dataset_id="stream_ds", validate=True)
        assert len(loaded) == 8
        assert pd.isna(loaded.loc[2, "returned_qty"])
        assert pd.isna(loaded.loc[1, "stockout_flag"])

        # Empty Parquet file (0 rows) raises ValueError without modifying DB state
        empty_pq = tmp_path / "empty.parquet"
        empty_table = pa.Table.from_pandas(panel.iloc[0:0], preserve_index=False)
        pq.write_table(empty_table, empty_pq)
        with pytest.raises(ValueError, match="empty"):
            db.import_sales_parquet(empty_pq, dataset_id="empty_ds")
        assert "empty_ds" not in db.list_datasets()

        # Validation failure on batch 2 rolls back batch 1 completely
        bad_panel = panel.copy()
        bad_panel.loc[5, "availability"] = 1.0  # is_inventory_observed=False on row 5
        bad_pq = tmp_path / "bad_batch2.parquet"
        pq.write_table(pa.Table.from_pandas(bad_panel, preserve_index=False), bad_pq)
        with pytest.raises(ValueError, match="availability must be null"):
            db.import_sales_parquet(bad_pq, dataset_id="stream_ds", replace_dataset=True, batch_size=3)
        assert len(db.load_sales_panel(dataset_id="stream_ds")) == 8

        with pytest.raises(ValueError, match="availability must be null"):
            db.import_sales_parquet(bad_pq, dataset_id="never_created", batch_size=3)
        assert "never_created" not in db.list_datasets()

        # Duplicate PK across batches triggers IntegrityError and rolls back completely
        dup_panel = pd.concat([base, base.iloc[[0]]], ignore_index=True)
        dup_pq = tmp_path / "dup_cross_batch.parquet"
        pq.write_table(pa.Table.from_pandas(dup_panel, preserve_index=False), dup_pq)
        with pytest.raises(sqlite3.IntegrityError):
            db.import_sales_parquet(dup_pq, dataset_id="dup_ds", batch_size=3)
        assert "dup_ds" not in db.list_datasets()

        # replace_dataset=True replaces existing rows cleanly
        small_pq = tmp_path / "small.parquet"
        save_sales_parquet(base.iloc[:2], small_pq, strict_columns=True)
        assert db.import_sales_parquet(
            small_pq, dataset_id="stream_ds", replace_dataset=True, batch_size=1
        ) == 2
        assert len(db.load_sales_panel(dataset_id="stream_ds")) == 2
        assert db.get_panel_metadata("stream_ds")["row_count"] == 2

        with pytest.raises(ValueError, match="batch_size"):
            db.import_sales_parquet(small_pq, batch_size=0)

    # A6: No silent truncation (default limit=None); explicit pagination warns on truncation
    def test_a6_default_query_limit_and_validate_false_defaults(self, tmp_path):
        assert DEFAULT_QUERY_LIMIT == 10_000

        # Verify default parameter signatures across all 4 query methods: limit=None (no silent cap)
        assert inspect.signature(SyncoreDB.load_sales_panel).parameters["limit"].default is None
        assert inspect.signature(SyncoreDB.load_sales_panel).parameters["validate"].default is False
        assert inspect.signature(SyncoreDB.load_forecasts).parameters["limit"].default is None
        assert inspect.signature(SyncoreDB.load_recommendations).parameters["limit"].default is None
        assert inspect.signature(SyncoreDB.query_sales_aggregates).parameters["limit"].default is None

        db = SyncoreDB(tmp_path / "defaults.db")
        n_rows = DEFAULT_QUERY_LIMIT + 5
        dates = pd.date_range("2020-01-01", periods=n_rows, freq="D")
        big_panel = pd.DataFrame(
            {
                "date": dates,
                "product_id": ["00123"] * n_rows,
                "warehouse_id": ["0007"] * n_rows,
                "category_id": ["042"] * n_rows,
                "gross_sales_qty": np.ones(n_rows, dtype="float64"),
                "returned_qty": np.full(n_rows, np.nan, dtype="float64"),
                "net_sales_qty": np.full(n_rows, np.nan, dtype="float64"),
                "unit_price": np.full(n_rows, 10.0, dtype="float64"),
                "stockout_flag": pd.array([pd.NA] * n_rows, dtype="boolean"),
                "availability": np.full(n_rows, np.nan, dtype="float64"),
                "is_returns_observed": pd.array([False] * n_rows, dtype="boolean"),
                "is_inventory_observed": pd.array([False] * n_rows, dtype="boolean"),
            }
        )
        assert db.save_sales_panel(big_panel, dataset_id="big") == n_rows

        # Default load_sales_panel returns ALL matching rows with truncated=False & zero warnings
        with warnings.catch_warnings(record=True) as rec_default:
            warnings.simplefilter("always")
            all_rows = db.load_sales_panel(dataset_id="big")
        assert len(rec_default) == 0
        assert len(all_rows) == n_rows
        assert all_rows.attrs["truncated"] is False
        assert all_rows.attrs["limit"] is None
        for col, expected_dtype in DAILY_PANEL_COLUMNS.items():
            assert str(all_rows[col].dtype) == expected_dtype
        assert all_rows["returned_qty"].isna().all()
        assert all_rows["stockout_flag"].isna().all()

        # Explicit limit paginates cleanly with truncated=True + UserWarning
        with pytest.warns(UserWarning, match="load_sales_panel.*limit=10000"):
            capped = db.load_sales_panel(dataset_id="big", limit=DEFAULT_QUERY_LIMIT)
        assert len(capped) == DEFAULT_QUERY_LIMIT
        assert capped.attrs["truncated"] is True
        assert capped.attrs["limit"] == DEFAULT_QUERY_LIMIT

        # Second page via offset returns remaining 5 rows without warning
        with warnings.catch_warnings(record=True) as rec_tail:
            warnings.simplefilter("always")
            tail_page = db.load_sales_panel(
                dataset_id="big", limit=DEFAULT_QUERY_LIMIT, offset=DEFAULT_QUERY_LIMIT
            )
        assert len(rec_tail) == 0
        assert len(tail_page) == 5
        assert tail_page.attrs["truncated"] is False

        # Same behavior on load_forecasts: default returns all rows; explicit limit warns
        big_fc = pd.DataFrame(
            {
                "date": dates,
                "product_id": ["00123"] * n_rows,
                "warehouse_id": ["0007"] * n_rows,
                "predicted_demand": np.full(n_rows, 5.0),
                "lower_bound": np.full(n_rows, 3.0),
                "upper_bound": np.full(n_rows, 7.0),
                "reorder_point": np.full(n_rows, 20.0),
                "is_anomaly": np.zeros(n_rows, dtype=bool),
            }
        )
        assert db.save_forecasts(big_fc, run_id="big_fc") == n_rows
        with warnings.catch_warnings(record=True) as rec_fc:
            warnings.simplefilter("always")
            all_fc = db.load_forecasts(run_id="big_fc")
        assert len(rec_fc) == 0
        assert len(all_fc) == n_rows
        assert all_fc.attrs["truncated"] is False
        with pytest.warns(UserWarning, match="load_forecasts.*limit=10000"):
            capped_fc = db.load_forecasts(run_id="big_fc", limit=DEFAULT_QUERY_LIMIT)
        assert len(capped_fc) == DEFAULT_QUERY_LIMIT
        assert capped_fc.attrs["truncated"] is True


# ---------------------------------------------------------------------------
# 8. Core Integrity Tests (A1 live sqlite_master drift, A6 parity, A7 coverage,
#    truncation flags/warnings, and ERP on_conflict modes)
# ---------------------------------------------------------------------------
class TestCoreIntegrityHardening:
    # A1: Live sqlite_master schema mutation detected WITHOUT touching schema_meta
    def test_a1_live_sqlite_master_column_addition_raises_schema_version_error(self, tmp_path):
        db_file = tmp_path / "mutated_col.db"
        init_db(db_file)

        # Mutate live table via ALTER TABLE without modifying schema_meta or user_version
        conn = sqlite3.connect(db_file)
        try:
            conn.execute("ALTER TABLE item_policies ADD COLUMN rogue_col TEXT;")
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(SchemaVersionError, match="sqlite_master"):
            init_db(db_file)
        with pytest.raises(SchemaVersionError, match="sqlite_master"):
            SyncoreDB(db_file)
        with pytest.raises(SchemaVersionError, match="sqlite_master"):
            migrate_db(db_file)

    def test_a1_live_sqlite_master_changed_check_constraint_raises_schema_version_error(
        self, tmp_path
    ):
        db_file = tmp_path / "mutated_check.db"
        init_db(db_file)

        # Rebuild forecasts table with a weakened CHECK constraint while leaving schema_meta intact
        conn = sqlite3.connect(db_file)
        try:
            conn.executescript(
                """
                DROP INDEX idx_forecasts_lookup;
                DROP TABLE forecasts;
                CREATE TABLE forecasts (
                    run_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    predicted_demand REAL NOT NULL,
                    lower_bound REAL NOT NULL,
                    upper_bound REAL NOT NULL,
                    reorder_point REAL NOT NULL,
                    is_anomaly INTEGER NOT NULL CHECK(is_anomaly IN (0, 1)),
                    model_version TEXT,
                    generated_at TEXT,
                    CHECK(lower_bound >= -999),
                    PRIMARY KEY (run_id, date, product_id, warehouse_id)
                );
                CREATE INDEX idx_forecasts_lookup
                ON forecasts (run_id, product_id, warehouse_id, date);
                """
            )
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(SchemaVersionError, match="sqlite_master"):
            init_db(db_file)
        with pytest.raises(SchemaVersionError, match="sqlite_master"):
            SyncoreDB(db_file)

    # A6 parity: Same blank/missing reference row rejected across DataFrame, File, and SyncoreDB
    @pytest.mark.parametrize("bad_ref", ["", "   ", None])
    def test_a6_blank_reference_rejected_consistently_across_all_erp_backends(
        self, tmp_path, bad_ref
    ):
        snapshots_df, policies_df, movements_df, _ = _erp_fixture_tables()
        bad_mov = movements_df.iloc[[0]].copy()
        bad_mov["reference"] = bad_ref

        # 1. DataFrameERPAdapter
        with pytest.raises(ValueError, match="reference"):
            DataFrameERPAdapter(
                inventory_snapshots=snapshots_df,
                item_policies=policies_df,
                stock_movements=bad_mov,
            )

        # 2. FileERPAdapter
        erp_dir = tmp_path / f"erp_bad_ref_{repr(bad_ref).strip(chr(39)).replace(' ', '_')}"
        erp_dir.mkdir(parents=True, exist_ok=True)
        snapshots_df.to_parquet(erp_dir / "inventory_snapshots.parquet", index=False)
        policies_df.to_parquet(erp_dir / "item_policies.parquet", index=False)
        bad_mov.to_parquet(erp_dir / "stock_movements.parquet", index=False)
        with pytest.raises(ValueError, match="reference"):
            FileERPAdapter.from_dir(erp_dir)

        # 3. SyncoreDB
        db = SyncoreDB(tmp_path / f"db_bad_ref_{id(bad_ref)}.db")
        with pytest.raises(ValueError, match="reference"):
            db.save_stock_movements(bad_mov)

    # A7: Strict partial-observation handling: full vs partial vs zero observation buckets
    def test_a7_query_sales_aggregates_mixed_period_coverage(self, tmp_path):
        db = SyncoreDB(tmp_path / "mixed_cov.db")
        # 3 weekly buckets for SKU 00123:
        # Week 1 (2026-03-02..03-04): FULL observation (3/3 returns, 3/3 inventory) -> totals populated
        # Week 2 (2026-03-09..03-12): PARTIAL observation (2/4 returns, 1/4 inventory) -> totals NULL
        # Week 3 (2026-03-16..03-17): ZERO observation (0/2 returns, 0/2 inventory) -> totals NULL
        panel = pd.DataFrame(
            {
                "date": [
                    "2026-03-02", "2026-03-03", "2026-03-04",
                    "2026-03-09", "2026-03-10", "2026-03-11", "2026-03-12",
                    "2026-03-16", "2026-03-17",
                ],
                "product_id": ["00123"] * 9,
                "warehouse_id": ["0007"] * 9,
                "category_id": ["042"] * 9,
                "gross_sales_qty": [10.0, 20.0, 30.0, 10.0, 20.0, 30.0, 40.0, 5.0, 15.0],
                "returned_qty": [1.0, 2.0, 0.0, 1.0, np.nan, 3.0, np.nan, np.nan, np.nan],
                "net_sales_qty": [9.0, 18.0, 30.0, 9.0, np.nan, 27.0, np.nan, np.nan, np.nan],
                "unit_price": [5.0] * 9,
                "stockout_flag": pd.array(
                    [True, False, True, True, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA],
                    dtype="boolean",
                ),
                "availability": [0.0, 0.8, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, np.nan],
                "is_returns_observed": pd.array(
                    [True, True, True, True, False, True, False, False, False],
                    dtype="boolean",
                ),
                "is_inventory_observed": pd.array(
                    [True, True, True, True, False, False, False, False, False],
                    dtype="boolean",
                ),
            }
        )
        db.save_sales_panel(panel, dataset_id="mixed_cov")

        weekly = db.query_sales_aggregates(dataset_id="mixed_cov", freq="W")
        assert len(weekly) == 3

        # Bucket 0: FULL observation -> totals populated
        assert weekly.loc[0, "n_days"] == 3
        assert weekly.loc[0, "returns_observed_days"] == 3
        assert weekly.loc[0, "inventory_observed_days"] == 3
        assert weekly.loc[0, "total_gross_sales_qty"] == pytest.approx(60.0)
        assert weekly.loc[0, "total_returned_qty"] == pytest.approx(3.0)
        assert weekly.loc[0, "total_net_sales_qty"] == pytest.approx(57.0)
        assert weekly.loc[0, "stockout_days"] == 2

        # Bucket 1: PARTIAL observation -> observed counts intact, totals strictly NULL
        assert weekly.loc[1, "n_days"] == 4
        assert weekly.loc[1, "returns_observed_days"] == 2
        assert weekly.loc[1, "inventory_observed_days"] == 1
        assert weekly.loc[1, "total_gross_sales_qty"] == pytest.approx(100.0)
        assert pd.isna(weekly.loc[1, "total_returned_qty"])
        assert pd.isna(weekly.loc[1, "total_net_sales_qty"])
        assert pd.isna(weekly.loc[1, "stockout_days"])

        # Bucket 2: ZERO observation -> observed counts 0, totals NULL
        assert weekly.loc[2, "n_days"] == 2
        assert weekly.loc[2, "returns_observed_days"] == 0
        assert weekly.loc[2, "inventory_observed_days"] == 0
        assert weekly.loc[2, "total_gross_sales_qty"] == pytest.approx(20.0)
        assert pd.isna(weekly.loc[2, "total_returned_qty"])
        assert pd.isna(weekly.loc[2, "total_net_sales_qty"])
        assert pd.isna(weekly.loc[2, "stockout_days"])

    # No silent truncation across all 4 query methods
    def test_query_truncation_attrs_and_warnings(self, tmp_path):
        db = SyncoreDB(tmp_path / "trunc.db")
        panel = _mixed_v03_panel()  # 4 rows across 2026-03-01..04
        db.save_sales_panel(panel, dataset_id="t_ds")

        # 1. load_sales_panel: truncated (limit=2 < 4 rows) -> warning + attrs
        with pytest.warns(UserWarning, match="load_sales_panel.*limit=2.*limit=None"):
            trunc_panel = db.load_sales_panel(dataset_id="t_ds", limit=2, validate=True)
        assert len(trunc_panel) == 2
        assert trunc_panel.attrs["truncated"] is True
        assert trunc_panel.attrs["limit"] == 2

        # Exact boundary (limit=4 == 4 rows) -> NOT truncated, no warning
        with warnings.catch_warnings(record=True) as rec_exact:
            warnings.simplefilter("always")
            exact_panel = db.load_sales_panel(dataset_id="t_ds", limit=4)
        assert len(rec_exact) == 0
        assert exact_panel.attrs["truncated"] is False
        assert exact_panel.attrs["limit"] == 4

        # Unbounded (limit=None) -> NOT truncated, no warning
        with warnings.catch_warnings(record=True) as rec_unb:
            warnings.simplefilter("always")
            unb_panel = db.load_sales_panel(dataset_id="t_ds", limit=None)
        assert len(rec_unb) == 0
        assert unb_panel.attrs["truncated"] is False
        assert unb_panel.attrs["limit"] is None

        # 2. query_sales_aggregates: 3 weekly groups (02-23 00123, 03-02 00123, 03-02 00999)
        with pytest.warns(UserWarning, match="query_sales_aggregates.*limit=1"):
            trunc_agg = db.query_sales_aggregates(dataset_id="t_ds", freq="W", limit=1)
        assert len(trunc_agg) == 1
        assert trunc_agg.attrs["truncated"] is True
        assert trunc_agg.attrs["limit"] == 1

        full_agg = db.query_sales_aggregates(dataset_id="t_ds", freq="W", limit=10)
        assert full_agg.attrs["truncated"] is False
        assert full_agg.attrs["limit"] == 10

        # 3. load_forecasts
        fc = pd.DataFrame(
            {
                "date": ["2026-03-02", "2026-03-03", "2026-03-04"],
                "product_id": ["00123"] * 3,
                "warehouse_id": ["0007"] * 3,
                "predicted_demand": [10.0, 20.0, 30.0],
                "lower_bound": [5.0, 10.0, 15.0],
                "upper_bound": [15.0, 30.0, 45.0],
                "reorder_point": [50.0, 50.0, 50.0],
                "is_anomaly": [False, True, False],
            }
        )
        db.save_forecasts(fc, run_id="t_fc")
        with pytest.warns(UserWarning, match="load_forecasts.*limit=2"):
            trunc_fc = db.load_forecasts(run_id="t_fc", limit=2)
        assert len(trunc_fc) == 2
        assert trunc_fc.attrs["truncated"] is True
        assert trunc_fc.attrs["limit"] == 2

        full_fc = db.load_forecasts(run_id="t_fc", limit=3)
        assert full_fc.attrs["truncated"] is False
        assert full_fc.attrs["limit"] == 3

        # 4. load_recommendations
        snapshots_df, policies_df, movements_df, grn_df = _erp_fixture_tables()
        db.save_inventory_snapshots(snapshots_df)
        db.save_item_policies(policies_df)
        db.save_stock_movements(movements_df)
        db.save_grn_history(grn_df)
        provider = db.as_erp_provider()
        recs = [
            build_recommendation(
                build_recommendation_request(
                    provider=provider,
                    item_id=sku,
                    warehouse_id="0007",
                    start_date=AS_OF,
                    daily_forecast=[10.0] * 14,
                )
            )
            for sku in ("00123", "00456", "00789")
        ]
        db.save_recommendations(recs, run_id="t_rec")
        with pytest.warns(UserWarning, match="load_recommendations.*limit=2"):
            trunc_recs = db.load_recommendations(run_id="t_rec", limit=2)
        assert len(trunc_recs) == 2

    # Explicit conflict handling on ERP re-imports (ignore / update / error)
    def test_erp_on_conflict_modes_for_stock_movements_and_grn_history(self, tmp_path):
        db = SyncoreDB(tmp_path / "conflict_modes.db")
        _, policies_df, _, _ = _erp_fixture_tables()
        db.save_item_policies(policies_df)

        mov_df = pd.DataFrame(
            {
                "event_date": ["2026-03-02", "2026-03-04"],
                "product_id": ["00123", "00123"],
                "warehouse_id": ["0007", "0007"],
                "event_type": ["confirmed_receipt", "transfer_in"],
                "quantity": [50.0, 20.0],
                "reference": ["PO-101", "TR-101"],
            }
        )
        assert db.save_stock_movements(mov_df) == 2

        # 1. Invalid on_conflict mode raises ValueError
        with pytest.raises(ValueError, match="on_conflict"):
            db.save_stock_movements(mov_df, on_conflict="overwrite")  # type: ignore[arg-type]

        # 2. on_conflict="ignore" emits UserWarning with exact skipped count and keeps old qty
        corrected_mov = mov_df.copy()
        corrected_mov.loc[0, "quantity"] = 75.5
        with pytest.warns(UserWarning, match="skipped 2 duplicate.*on_conflict='update'"):
            assert db.save_stock_movements(corrected_mov, on_conflict="ignore") == 0
        open_m = db.as_erp_provider().get_open_movements("00123", "0007", AS_OF)
        assert open_m.confirmed_receipts[0].quantity == D("50.0000")

        # 3. on_conflict="update" updates existing row quantity cleanly
        assert db.save_stock_movements(corrected_mov, on_conflict="update") == 2
        open_m_updated = db.as_erp_provider().get_open_movements("00123", "0007", AS_OF)
        assert open_m_updated.confirmed_receipts[0].quantity == D("75.5000")

        # 4. on_conflict="error" raises sqlite3.IntegrityError and rolls back atomically
        new_plus_dup = pd.concat(
            [
                pd.DataFrame(
                    {
                        "event_date": ["2026-03-05"],
                        "product_id": ["00123"],
                        "warehouse_id": ["0007"],
                        "event_type": ["confirmed_receipt"],
                        "quantity": [99.0],
                        "reference": ["PO-NEW"],
                    }
                ),
                mov_df.iloc[[0]],  # duplicate key triggers error
            ],
            ignore_index=True,
        )
        with pytest.raises(sqlite3.IntegrityError):
            db.save_stock_movements(new_plus_dup, on_conflict="error")
        # PO-NEW must have been rolled back
        refs_after = [
            r.reference
            for r in db.as_erp_provider().get_open_movements("00123", "0007", AS_OF).confirmed_receipts
        ]
        assert refs_after == ["PO-101"]

        # Same 3 modes + invalid check for save_grn_history
        grn_df = pd.DataFrame(
            {
                "grn_reference": ["GRN-100", "GRN-200"],
                "po_date": ["2026-02-01", "2026-02-05"],
                "grn_date": ["2026-02-06", "2026-02-10"],
                "product_id": ["00123", "00123"],
                "warehouse_id": ["0007", "0007"],
                "supplier_id": ["SUP-001", "SUP-001"],
                "quantity": [100.0, 200.0],
            }
        )
        assert db.save_grn_history(grn_df) == 2

        with pytest.raises(ValueError, match="on_conflict"):
            db.save_grn_history(grn_df, on_conflict="bad")  # type: ignore[arg-type]

        corrected_grn = grn_df.copy()
        corrected_grn.loc[0, "quantity"] = 125.75
        with pytest.warns(UserWarning, match="skipped 2 duplicate.*on_conflict='update'"):
            assert db.save_grn_history(corrected_grn, on_conflict="ignore") == 0

        assert db.save_grn_history(corrected_grn, on_conflict="update") == 2
        conn = connect_db(db.db_path)
        try:
            qty_row = conn.execute(
                "SELECT quantity FROM grn_history WHERE grn_reference = 'GRN-100'"
            ).fetchone()
            assert qty_row["quantity"] == "125.7500"
        finally:
            conn.close()

        with pytest.raises(sqlite3.IntegrityError):
            db.save_grn_history(grn_df.iloc[[0]], on_conflict="error")

    def test_load_recommendations_start_date_uses_gte_filter(self, tmp_path):
        """load_recommendations(start_date=...) uses >= like load_sales_panel and load_forecasts."""
        snapshots_df, policies_df, movements_df, grn_df = _erp_fixture_tables()
        # Add snapshots for 00123 on 2026-03-01, 2026-03-02, and 2026-03-05
        extra_snap = pd.DataFrame(
            {
                "date": ["2026-03-05"],
                "product_id": ["00123"],
                "warehouse_id": ["0007"],
                "on_hand": [70.0],
                "reserved": [5.0],
                "quarantined": [0.0],
                "expired_non_sellable": [0.0],
                "availability": [1.0],
            }
        )
        all_snaps = pd.concat([snapshots_df, extra_snap], ignore_index=True)

        db = SyncoreDB(tmp_path / "rec_dates.db")
        db.save_inventory_snapshots(all_snaps)
        db.save_item_policies(policies_df)
        db.save_stock_movements(movements_df)
        db.save_grn_history(grn_df)
        provider = db.as_erp_provider()

        rec_dates = [date(2026, 3, 1), date(2026, 3, 2), date(2026, 3, 5)]
        recs = [
            build_recommendation(
                build_recommendation_request(
                    provider=provider,
                    item_id="00123",
                    warehouse_id="0007",
                    start_date=d,
                    daily_forecast=[10.0] * 14,
                )
            )
            for d in rec_dates
        ]
        assert db.save_recommendations(recs, run_id="multi_date") == 3

        from_mar2 = db.load_recommendations(run_id="multi_date", start_date="2026-03-02")
        assert [r["start_date"] for r in from_mar2] == ["2026-03-02", "2026-03-05"]

        from_mar3 = db.load_recommendations(run_id="multi_date", start_date=date(2026, 3, 3))
        assert [r["start_date"] for r in from_mar3] == ["2026-03-05"]

        from_mar5 = db.load_recommendations(run_id="multi_date", start_date=date(2026, 3, 5))
        assert [r["start_date"] for r in from_mar5] == ["2026-03-05"]

        after_all = db.load_recommendations(run_id="multi_date", start_date=date(2026, 3, 6))
        assert after_all == []


# ---------------------------------------------------------------------------
# 9. Schema v4: `runs` Metadata Table, Foreign Keys & Full v3 -> v4 Migration
# ---------------------------------------------------------------------------
class TestSchemaV4RunsAndMigration:
    def test_runs_crud_fk_enforcement_and_backward_compatible_auto_registration(self, tmp_path):
        db_file = tmp_path / "runs_v4.db"
        db = SyncoreDB(db_file)

        # 1. Explicit create_run / get_run / list_runs
        run_a = db.create_run(
            "run_a",
            model_version="ridge-v1",
            params={"alpha": 1.0, "horizon": 7},
            dataset_id="m5_ca1",
            notes="baseline ridge",
            created_at="2026-03-01T10:00:00+00:00",
        )
        assert run_a["run_id"] == "run_a"
        assert run_a["model_version"] == "ridge-v1"
        assert run_a["params"] == {"alpha": 1.0, "horizon": 7}
        assert run_a["dataset_id"] == "m5_ca1"
        assert run_a["notes"] == "baseline ridge"
        assert db.get_run("run_a") == run_a

        run_b = db.create_run(
            "run_b",
            model_version="lgbm-v1",
            params_json='{"num_leaves": 31}',
            dataset_id="m5_ca1",
            created_at="2026-03-02T10:00:00+00:00",
        )
        assert run_b["params"] == {"num_leaves": 31}

        # Duplicate run_id rejected; missing run_id raises KeyError
        with pytest.raises(sqlite3.IntegrityError):
            db.create_run("run_a")
        with pytest.raises(KeyError, match="missing_run"):
            db.get_run("missing_run")
        with pytest.raises(ValueError, match="not both"):
            db.create_run("run_x", params={"a": 1}, params_json='{"a": 1}')

        # list_runs returns newest-first with filters & pagination
        all_runs = db.list_runs()
        assert [r["run_id"] for r in all_runs] == ["run_b", "run_a"]
        assert [r["run_id"] for r in db.list_runs(model_version="ridge-v1")] == ["run_a"]
        assert [r["run_id"] for r in db.list_runs(dataset_id="m5_ca1", limit=1, offset=1)] == ["run_a"]

        # 2. Pre-registered run metadata is preserved when saving forecasts
        fc = pd.DataFrame(
            {
                "date": ["2026-03-02"],
                "product_id": ["00123"],
                "warehouse_id": ["0007"],
                "predicted_demand": [12.0],
                "lower_bound": [8.0],
                "upper_bound": [16.0],
                "reorder_point": [50.0],
                "is_anomaly": [False],
            }
        )
        assert db.save_forecasts(fc, run_id="run_a", model_version="other-v9") == 1
        assert db.get_run("run_a")["model_version"] == "ridge-v1"
        assert db.get_run("run_a")["notes"] == "baseline ridge"

        # 3. Backward compatibility: save_forecasts & save_recommendations auto-register placeholder
        assert db.save_forecasts(fc, run_id="auto_fc_run", model_version="ridge-auto") == 1
        auto_fc = db.get_run("auto_fc_run")
        assert auto_fc["run_id"] == "auto_fc_run"
        assert auto_fc["model_version"] == "ridge-auto"

        snapshots_df, policies_df, movements_df, grn_df = _erp_fixture_tables()
        db.save_inventory_snapshots(snapshots_df)
        db.save_item_policies(policies_df)
        db.save_stock_movements(movements_df)
        db.save_grn_history(grn_df)
        rec = build_recommendation(
            build_recommendation_request(
                provider=db.as_erp_provider(),
                item_id="00123",
                warehouse_id="0007",
                start_date=AS_OF,
                daily_forecast=[10.0] * 14,
            )
        )
        assert db.save_recommendations([rec], run_id="auto_rec_run") == 1
        assert db.get_run("auto_rec_run")["run_id"] == "auto_rec_run"

        # 4. Raw SQLite FK enforcement rejects orphan run_id in forecasts & recommendations
        conn = connect_db(db_file)
        try:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO forecasts (
                        run_id, date, product_id, warehouse_id, predicted_demand,
                        lower_bound, upper_bound, reorder_point, is_anomaly
                    ) VALUES ('orphan_run', '2026-03-02', '00123', '0007', 10.0, 5.0, 15.0, 20.0, 0)
                    """
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO recommendations (
                        run_id, item_id, warehouse_id, start_date, review_state,
                        risk_level, suggested_order_quantity, available_to_sell,
                        inventory_position, reorder_point, target_stock,
                        lead_time_days, lead_time_source, lead_time_confidence,
                        reason_codes_json, payload_json, created_at
                    ) VALUES (
                        'orphan_run', '00123', '0007', '2026-03-01', 'PENDING',
                        'LOW', '0.0000', '90.0000', '90.0000', '50.0000', '100.0000',
                        '5.0000', 'STATIC_FALLBACK', 'LOW', '[]', '{}', '2026-03-01T00:00:00Z'
                    )
                    """
                )
        finally:
            conn.close()

    def test_migrate_db_v3_to_v4_full_data_preservation_and_multi_table_rebuild(self, tmp_path):
        """Real v3 DB with rows in ALL tables (plus legacy column drift on item_policies) upgrades cleanly to v4."""
        db_file = tmp_path / "real_v3.db"
        conn = sqlite3.connect(db_file)
        try:
            conn.executescript(
                """
                CREATE TABLE schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE panel_runs (
                    dataset_id TEXT PRIMARY KEY,
                    contract_version TEXT NOT NULL,
                    source TEXT,
                    source_file TEXT,
                    row_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE daily_sales_panel (
                    dataset_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    category_id TEXT NOT NULL,
                    gross_sales_qty REAL NOT NULL,
                    returned_qty REAL,
                    net_sales_qty REAL,
                    unit_price REAL NOT NULL,
                    stockout_flag INTEGER CHECK(stockout_flag IN (0, 1)),
                    availability REAL,
                    is_returns_observed INTEGER NOT NULL CHECK(is_returns_observed IN (0, 1)),
                    is_inventory_observed INTEGER NOT NULL CHECK(is_inventory_observed IN (0, 1)),
                    CHECK(gross_sales_qty >= 0 AND unit_price >= 0),
                    CHECK(is_returns_observed != 0 OR (returned_qty IS NULL AND net_sales_qty IS NULL)),
                    CHECK(
                        is_returns_observed != 1
                        OR (
                            returned_qty IS NOT NULL
                            AND net_sales_qty IS NOT NULL
                            AND returned_qty >= 0
                            AND ABS(net_sales_qty - (gross_sales_qty - returned_qty)) <= 1e-6
                        )
                    ),
                    CHECK(is_inventory_observed != 0 OR (availability IS NULL AND stockout_flag IS NULL)),
                    CHECK(
                        is_inventory_observed != 1
                        OR (
                            availability IS NOT NULL
                            AND stockout_flag IS NOT NULL
                            AND availability >= 0.0
                            AND availability <= 1.0
                        )
                    ),
                    CHECK(
                        is_inventory_observed = 0
                        OR ((availability = 0.0 AND stockout_flag = 1) OR (availability > 0.0 AND stockout_flag = 0))
                    ),
                    PRIMARY KEY (dataset_id, date, product_id, warehouse_id),
                    FOREIGN KEY (dataset_id) REFERENCES panel_runs(dataset_id) ON DELETE CASCADE
                );
                CREATE INDEX idx_daily_sales_panel_lookup
                ON daily_sales_panel (dataset_id, product_id, warehouse_id, date);
                CREATE TABLE inventory_snapshots (
                    date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    on_hand TEXT NOT NULL,
                    reserved TEXT NOT NULL,
                    quarantined TEXT NOT NULL,
                    expired_non_sellable TEXT NOT NULL,
                    PRIMARY KEY (date, product_id, warehouse_id)
                );
                CREATE TABLE item_policies (
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    static_lead_time_days TEXT NOT NULL,
                    supplier_id TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (product_id, warehouse_id)
                );
                CREATE TABLE stock_movements (
                    movement_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    event_type TEXT NOT NULL CHECK(
                        event_type IN ('confirmed_receipt', 'transfer_in', 'transfer_out', 'other_outflow')
                    ),
                    quantity TEXT NOT NULL,
                    reference TEXT NOT NULL CHECK(length(trim(reference)) > 0),
                    UNIQUE (event_date, product_id, warehouse_id, event_type, reference)
                );
                CREATE INDEX idx_stock_movements_lookup
                ON stock_movements (product_id, warehouse_id, event_date);
                CREATE TABLE grn_history (
                    grn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    grn_reference TEXT NOT NULL CHECK(length(trim(grn_reference)) > 0),
                    po_date TEXT NOT NULL,
                    grn_date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    supplier_id TEXT NOT NULL DEFAULT '',
                    quantity TEXT CHECK(
                        quantity IS NULL OR (length(trim(quantity)) > 0 AND CAST(quantity AS REAL) >= 0)
                    ),
                    UNIQUE (grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id)
                );
                CREATE INDEX idx_grn_history_lookup
                ON grn_history (product_id, warehouse_id, grn_date);
                CREATE TABLE forecasts (
                    run_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    predicted_demand REAL NOT NULL,
                    lower_bound REAL NOT NULL,
                    upper_bound REAL NOT NULL,
                    reorder_point REAL NOT NULL,
                    is_anomaly INTEGER NOT NULL CHECK(is_anomaly IN (0, 1)),
                    model_version TEXT,
                    generated_at TEXT,
                    CHECK(
                        lower_bound >= 0
                        AND predicted_demand >= lower_bound
                        AND upper_bound >= predicted_demand
                        AND reorder_point >= 0
                    ),
                    PRIMARY KEY (run_id, date, product_id, warehouse_id)
                );
                CREATE INDEX idx_forecasts_lookup
                ON forecasts (run_id, product_id, warehouse_id, date);
                CREATE TABLE recommendations (
                    run_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    review_state TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    suggested_order_quantity TEXT NOT NULL,
                    available_to_sell TEXT NOT NULL,
                    inventory_position TEXT NOT NULL,
                    reorder_point TEXT NOT NULL,
                    target_stock TEXT NOT NULL,
                    days_of_cover TEXT,
                    first_stockout_date TEXT,
                    lead_time_days TEXT NOT NULL,
                    lead_time_source TEXT NOT NULL,
                    lead_time_confidence TEXT NOT NULL,
                    estimated_order_value TEXT,
                    reason_codes_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, item_id, warehouse_id, start_date)
                );
                CREATE INDEX idx_recommendations_lookup
                ON recommendations (run_id, risk_level, start_date);

                INSERT INTO schema_meta VALUES ('schema_version', '0.3.3'), ('user_version', '3'), ('ddl_sha256', 'v3');
                INSERT INTO panel_runs VALUES (
                    'v3_ds', '0.3', 'm5', 'm5.parquet', 1, '2026-03-01T00:00:00Z', '{"contract_version": "0.3"}'
                );
                INSERT INTO daily_sales_panel VALUES (
                    'v3_ds', '2026-03-01', '00123', '0007', '042',
                    12.0, NULL, NULL, 9.5, NULL, NULL, 0, 0
                );
                INSERT INTO inventory_snapshots VALUES (
                    '2026-03-01', '00123', '0007', '100.0000', '10.0000', '0.0000', '0.0000'
                );
                INSERT INTO item_policies VALUES ('00123', '0007', '7.0000', 'SUP-01');
                INSERT INTO stock_movements (event_date, product_id, warehouse_id, event_type, quantity, reference)
                VALUES ('2026-03-03', '00123', '0007', 'confirmed_receipt', '30.0000', 'PO-V3');
                INSERT INTO grn_history (grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id, quantity)
                VALUES ('GRN-V3', '2026-02-01', '2026-02-06', '00123', '0007', 'SUP-01', '50.0000');
                INSERT INTO forecasts VALUES (
                    'fc_only_run', '2026-03-02', '00123', '0007',
                    20.0, 15.0, 25.0, 80.0, 0, 'ridge-v1', '2026-03-01T08:00:00+00:00'
                );
                INSERT INTO forecasts VALUES (
                    'shared_run', '2026-03-02', '00123', '0007',
                    22.0, 18.0, 26.0, 85.0, 1, 'ridge-v2', '2026-03-01T09:00:00+00:00'
                );
                INSERT INTO recommendations VALUES (
                    'shared_run', '00123', '0007', '2026-03-01', 'PENDING', 'HIGH',
                    '40.0000', '90.0000', '120.0000', '100.0000', '160.0000',
                    '4.5000', '2026-03-06', '5.0000', 'EMPIRICAL_GRN', 'LOW',
                    NULL, '["BREACHED_ROP"]', '{"item_id": "00123", "run": "shared"}',
                    '2026-03-01T09:05:00+00:00'
                );
                INSERT INTO recommendations VALUES (
                    'rec_only_run', '00123', '0007', '2026-03-01', 'PENDING', 'LOW',
                    '0.0000', '90.0000', '120.0000', '40.0000', '80.0000',
                    NULL, NULL, '5.0000', 'EMPIRICAL_GRN', 'LOW',
                    NULL, '[]', '{"item_id": "00123", "run": "rec_only"}',
                    '2026-03-01T09:10:00+00:00'
                );
                """
            )
            conn.execute("PRAGMA user_version = 3;")
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(SchemaVersionError, match="migrate_db"):
            SyncoreDB(db_file)

        result = migrate_db(db_file)
        assert result["migrated"] is True
        assert result["from_version"] == 3
        assert result["to_version"] == 4
        # Forecasts, recommendations, plus drifted inventory_snapshots & item_policies all rebuilt!
        assert {
            "inventory_snapshots",
            "item_policies",
            "forecasts",
            "recommendations",
        }.issubset(set(result["rebuilt_tables"]))

        # Live DDL fingerprint verification passes cleanly on SyncoreDB and init_db
        init_db(db_file)
        db = SyncoreDB(db_file)

        # Backfilled runs present with preserved metadata
        runs_by_id = {r["run_id"]: r for r in db.list_runs()}
        assert set(runs_by_id.keys()) == {"fc_only_run", "shared_run", "rec_only_run"}
        assert runs_by_id["fc_only_run"]["model_version"] == "ridge-v1"
        assert runs_by_id["shared_run"]["model_version"] == "ridge-v2"

        # All data preserved across EVERY table
        assert len(db.load_sales_panel(dataset_id="v3_ds", validate=True)) == 1
        snaps = db.load_inventory_snapshots()
        assert len(snaps) == 1
        assert pd.isna(snaps.loc[0, "availability"])
        params = db.as_erp_provider().get_replenishment_params("00123", "0007")
        assert params.currency == "EGP"
        assert params.supplier_id == "SUP-01"
        assert len(db.as_erp_provider().get_open_movements("00123", "0007", AS_OF).confirmed_receipts) == 1
        assert db.as_erp_provider().get_lead_time_policy("00123", "0007", AS_OF).grn_sample_size == 1
        assert len(db.load_forecasts(run_id="fc_only_run")) == 1
        assert len(db.load_forecasts(run_id="shared_run")) == 1
        assert db.load_recommendations(run_id="shared_run") == [{"item_id": "00123", "run": "shared"}]
        assert db.load_recommendations(run_id="rec_only_run") == [{"item_id": "00123", "run": "rec_only"}]

        # Idempotent re-run
        second = migrate_db(db_file)
        assert second["migrated"] is False
        assert second["rebuilt_tables"] == []


# ---------------------------------------------------------------------------
# 10. Final-Hardening DB Fixes (B2 save_forecasts, generator recommendations,
#     panel_runs provenance preservation, pre-COMMIT migrate_db rollback)
# ---------------------------------------------------------------------------
class TestFinalHardeningDBFixes:
    def test_b2_save_forecasts_run_id_validation_blank_generated_at_and_auto_model_version(
        self, tmp_path
    ):
        db = SyncoreDB(tmp_path / "b2_forecasts.db")
        base_fc = pd.DataFrame(
            {
                "date": ["2026-03-02", "2026-03-03"],
                "product_id": ["00123", "00123"],
                "warehouse_id": ["0007", "0007"],
                "predicted_demand": [12.0, 14.0],
                "lower_bound": [8.0, 10.0],
                "upper_bound": [16.0, 18.0],
                "reorder_point": [50.0, 50.0],
                "is_anomaly": [False, True],
            }
        )

        # 1. df with mismatched / null / blank run_id column is rejected before writing
        with pytest.raises(ValueError, match="run_id"):
            db.save_forecasts(base_fc.assign(run_id=["run_a", "run_b"]), run_id="run_a")
        with pytest.raises(ValueError, match="run_id"):
            db.save_forecasts(base_fc.assign(run_id=["run_a", None]), run_id="run_a")
        with pytest.raises(ValueError, match="run_id"):
            db.save_forecasts(base_fc.assign(run_id=["run_a", "   "]), run_id="run_a")
        assert db.list_runs() == []

        # Matching run_id column succeeds cleanly
        assert db.save_forecasts(base_fc.assign(run_id=["run_ok", "run_ok"]), run_id="run_ok") == 2
        assert len(db.load_forecasts(run_id="run_ok")) == 2

        # 2. Whitespace-only generated_at rejected (both parameter and DataFrame column)
        for bad_ts in ("", "   ", "\t\n"):
            with pytest.raises(ValueError, match="generated_at"):
                db.save_forecasts(base_fc, run_id="bad_ga_arg", generated_at=bad_ts)
            with pytest.raises(ValueError, match="generated_at"):
                db.save_forecasts(
                    base_fc.assign(generated_at=["2026-03-01T12:00:00+00:00", bad_ts]),
                    run_id="bad_ga_col",
                )
        assert "bad_ga_arg" not in {r["run_id"] for r in db.list_runs()}
        assert "bad_ga_col" not in {r["run_id"] for r in db.list_runs()}

        # 3. Auto-registered runs.model_version populated when df has single distinct non-empty value
        single_mv_df = base_fc.assign(model_version=["ridge-v3", "ridge-v3"])
        assert db.save_forecasts(single_mv_df, run_id="auto_single_mv") == 2
        assert db.get_run("auto_single_mv")["model_version"] == "ridge-v3"

        # Single non-empty value alongside null still resolves cleanly
        single_with_null_df = base_fc.assign(model_version=[" ridge-v4 ", None])
        assert db.save_forecasts(single_with_null_df, run_id="auto_single_null_mv") == 2
        assert db.get_run("auto_single_null_mv")["model_version"] == "ridge-v4"

        # Multiple distinct model_version values leave runs.model_version as None
        multi_mv_df = base_fc.assign(model_version=["ridge-v3", "lgbm-v1"])
        assert db.save_forecasts(multi_mv_df, run_id="auto_multi_mv") == 2
        assert db.get_run("auto_multi_mv")["model_version"] is None
        loaded_multi = db.load_forecasts(run_id="auto_multi_mv", strict_columns=False)
        assert loaded_multi["model_version"].tolist() == ["ridge-v3", "lgbm-v1"]

    def test_save_recommendations_materializes_generator_before_replace_run_delete(self, tmp_path):
        snapshots_df, policies_df, movements_df, grn_df = _erp_fixture_tables()
        db = SyncoreDB(tmp_path / "gen_recs.db")
        db.save_inventory_snapshots(snapshots_df)
        db.save_item_policies(policies_df)
        db.save_stock_movements(movements_df)
        db.save_grn_history(grn_df)
        provider = db.as_erp_provider()

        def _make_rec(sku: str):
            return build_recommendation(
                build_recommendation_request(
                    provider=provider,
                    item_id=sku,
                    warehouse_id="0007",
                    start_date=AS_OF,
                    daily_forecast=[10.0] * 14,
                )
            )

        initial_rec = _make_rec("00123")
        assert db.save_recommendations([initial_rec], run_id="gen_run") == 1
        assert [r["item_id"] for r in db.load_recommendations(run_id="gen_run")] == ["00123"]

        # Generator input with replace_run=True must materialize before DELETE and save all items
        new_gen = (_make_rec(sku) for sku in ("00456", "00789"))
        assert db.save_recommendations(new_gen, run_id="gen_run", replace_run=True) == 2
        loaded = db.load_recommendations(run_id="gen_run")
        assert [r["item_id"] for r in loaded] == ["00456", "00789"]

        # Failing generator with replace_run=True must raise BEFORE opening transaction/DELETE
        def _failing_gen():
            yield _make_rec("00123")
            raise RuntimeError("boom mid-stream")

        with pytest.raises(RuntimeError, match="boom mid-stream"):
            db.save_recommendations(_failing_gen(), run_id="gen_run", replace_run=True)
        # Existing rows for gen_run remain completely intact
        assert [r["item_id"] for r in db.load_recommendations(run_id="gen_run")] == [
            "00456",
            "00789",
        ]

    def test_panel_runs_provenance_preserved_on_metadata_free_append(self, tmp_path):
        db = SyncoreDB(tmp_path / "provenance.db")
        panel = _mixed_v03_panel()
        part1 = panel.iloc[:2].copy()
        part2 = panel.iloc[2:3].copy()
        part3 = panel.iloc[3:].copy()

        cleaning_report = {
            "rows_input": 100,
            "rows_dropped_missing_price_pre_launch": 12,
            "rows_dropped_missing_price_mid_life": 0,
        }
        assert (
            db.save_sales_panel(
                part1,
                dataset_id="prov_ds",
                metadata={
                    "source": "m5",
                    "source_file": "m5_sample_panel.parquet",
                    "currency": "USD",
                    "cleaning_report": cleaning_report,
                },
            )
            == 2
        )

        # Metadata-free append via save_sales_panel preserves all existing provenance
        assert db.save_sales_panel(part2, dataset_id="prov_ds", replace_dataset=False) == 1
        meta_after_append = db.get_panel_metadata("prov_ds")
        assert meta_after_append["source"] == "m5"
        assert meta_after_append["source_file"] == "m5_sample_panel.parquet"
        assert meta_after_append["currency"] == "USD"
        assert meta_after_append["cleaning_report"] == cleaning_report
        assert meta_after_append["contract_version"] == CONTRACT_VERSION
        assert meta_after_append["row_count"] == 3

        # Metadata-free append via import_sales_parquet also preserves provenance
        part3_pq = tmp_path / "part3_no_meta.parquet"
        save_sales_parquet(part3, part3_pq, strict_columns=True)
        assert (
            db.import_sales_parquet(part3_pq, dataset_id="prov_ds", replace_dataset=False) == 1
        )
        meta_after_pq = db.get_panel_metadata("prov_ds")
        assert meta_after_pq["source"] == "m5"
        assert meta_after_pq["source_file"] == "m5_sample_panel.parquet"
        assert meta_after_pq["currency"] == "USD"
        assert meta_after_pq["cleaning_report"] == cleaning_report
        assert meta_after_pq["row_count"] == 4

        # Overlay metadata updates only specified keys while retaining earlier provenance
        assert (
            db.save_sales_panel(
                part2,
                dataset_id="prov_ds",
                metadata={"append_tag": "patch-1"},
                replace_dataset=False,
            )
            == 1
        )
        meta_after_overlay = db.get_panel_metadata("prov_ds")
        assert meta_after_overlay["currency"] == "USD"
        assert meta_after_overlay["cleaning_report"] == cleaning_report
        assert meta_after_overlay["append_tag"] == "patch-1"

        # replace_dataset=True with metadata=None resets provenance cleanly
        assert db.save_sales_panel(part1, dataset_id="prov_ds", replace_dataset=True) == 2
        meta_replaced = db.get_panel_metadata("prov_ds")
        assert "currency" not in meta_replaced
        assert "cleaning_report" not in meta_replaced
        assert meta_replaced["row_count"] == 2

    def test_migrate_db_rolls_back_on_unexpected_custom_object_before_commit(self, tmp_path):
        db_file = tmp_path / "v3_with_custom_obj.db"
        conn = sqlite3.connect(db_file)
        try:
            conn.executescript(
                """
                CREATE TABLE schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE panel_runs (
                    dataset_id TEXT PRIMARY KEY,
                    contract_version TEXT NOT NULL,
                    source TEXT,
                    source_file TEXT,
                    row_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE forecasts (
                    run_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    predicted_demand REAL NOT NULL,
                    lower_bound REAL NOT NULL,
                    upper_bound REAL NOT NULL,
                    reorder_point REAL NOT NULL,
                    is_anomaly INTEGER NOT NULL CHECK(is_anomaly IN (0, 1)),
                    model_version TEXT,
                    generated_at TEXT,
                    PRIMARY KEY (run_id, date, product_id, warehouse_id)
                );
                CREATE TABLE custom_user_notes (
                    id INTEGER PRIMARY KEY,
                    note TEXT NOT NULL
                );
                INSERT INTO schema_meta VALUES
                    ('schema_version', '0.3.3'),
                    ('user_version', '3'),
                    ('ddl_sha256', 'v3_legacy');
                INSERT INTO forecasts VALUES (
                    'legacy_run', '2026-03-02', '00123', '0007',
                    20.0, 15.0, 25.0, 80.0, 0, 'ridge-v1', '2026-03-01T08:00:00+00:00'
                );
                INSERT INTO custom_user_notes VALUES (1, 'keep me intact');
                """
            )
            conn.execute("PRAGMA user_version = 3;")
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(SchemaVersionError, match="rolled back.*sqlite_master"):
            migrate_db(db_file)

        # Verify the migration transaction rolled back completely (still v3, no runs table)
        conn = sqlite3.connect(db_file)
        try:
            assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 3
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            assert "runs" not in tables
            assert "custom_user_notes" in tables
            assert conn.execute("SELECT note FROM custom_user_notes WHERE id = 1").fetchone()[0] == (
                "keep me intact"
            )
            meta = dict(conn.execute("SELECT key, value FROM schema_meta").fetchall())
            assert meta["schema_version"] == "0.3.3"
            assert meta["user_version"] == "3"
            assert conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0] == 1
        finally:
            conn.close()
