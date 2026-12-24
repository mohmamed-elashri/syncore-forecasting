"""Part B <-> Part A integration tests.

Covers:
1. Canonical ``forecasting.*`` import path and ``RecommendationRequest`` identity.
2. ERP bridge -> Decision Engine handoff, including reproduction tests for the
   Option A horizon / ``review_period_days`` validation defect in
   ``src/forecasting/erp/interface.py`` (marked ``xfail(strict=True)`` until
   Part A approval).
3. Explicit country/weekend calendar configuration (``US``, ``UK``, ``EG``).
4. SQLite v4 persistence (``create_run`` with explicit ``dataset_id`` / ``run_id``,
   single-run ``save_forecasts``, and ``SQLiteERPAdapter`` round-trip) using
   ephemeral ``tmp_path`` databases only.
5. Published ``data-v0.3-samples`` real-panel verification (skipped cleanly
   when the gitignored Parquet artifacts are absent; never substituted with
   synthetic data).
"""
from __future__ import annotations

import sys
from datetime import date
from decimal import Decimal as D
from pathlib import Path

import pandas as pd
import pytest

import forecasting.decision_engine as de_mod
import forecasting.erp.interface as erp_if_mod
from forecasting.baselines import run_all_baselines
from forecasting.calendar_features import (
    attach_calendar_features,
    build_calendar_features,
)
from forecasting.db import DB_USER_VERSION, SyncoreDB
from forecasting.decision_engine import (
    InventorySnapshot,
    LeadTimePolicy,
    RecommendationRequest,
    SafetyStockPolicy,
    build_recommendation,
)
from forecasting.erp import DataFrameERPAdapter, build_recommendation_request
from forecasting.explainer import explain
from forecasting.features import DEFAULT_VALUE_COL
from forecasting.schemas import load_sales_parquet

REPO_ROOT = Path(__file__).resolve().parents[1]
M5_SAMPLE_PARQUET = REPO_ROOT / "data" / "processed" / "m5_sample_panel.parquet"
ONLINE_RETAIL_SAMPLE_PARQUET = (
    REPO_ROOT / "data" / "processed" / "online_retail_sample_panel.parquet"
)

AS_OF = date(2026, 3, 1)


def _make_erp_adapter(
    *,
    review_period_days: float = 7.0,
    static_lead_time_days: float = 4.0,
) -> DataFrameERPAdapter:
    snapshots = pd.DataFrame(
        {
            "date": [AS_OF],
            "product_id": ["SKU_001"],
            "warehouse_id": ["WH_CAIRO"],
            "on_hand": [120.0],
            "reserved": [20.0],
            "quarantined": [0.0],
            "expired_non_sellable": [0.0],
        }
    )
    policies = pd.DataFrame(
        {
            "product_id": ["SKU_001"],
            "warehouse_id": ["WH_CAIRO"],
            "pack_size": [10.0],
            "min_order_qty": [10.0],
            "max_order_qty": [500.0],
            "review_period_days": [review_period_days],
            "static_lead_time_days": [static_lead_time_days],
        }
    )
    return DataFrameERPAdapter(
        inventory_snapshots=snapshots,
        item_policies=policies,
    )


# ---------------------------------------------------------------------------
# 1. Canonical imports & module / class identity
# ---------------------------------------------------------------------------
def test_canonical_forecasting_imports_share_module_and_class_identity() -> None:
    """Part A and Part B must resolve to identical module objects and classes."""
    legacy_modules = [
        name
        for name in sys.modules
        if name == "src.forecasting" or name.startswith("src.forecasting.")
    ]
    assert legacy_modules == [], (
        f"Duplicate legacy module(s) loaded alongside forecasting.*: {legacy_modules}"
    )

    assert erp_if_mod.RecommendationRequest is de_mod.RecommendationRequest
    assert erp_if_mod.RecommendationRequest is RecommendationRequest

    adapter = _make_erp_adapter(review_period_days=7.0, static_lead_time_days=4.0)
    req = build_recommendation_request(
        provider=adapter,
        item_id="SKU_001",
        warehouse_id="WH_CAIRO",
        start_date=AS_OF,
        daily_forecast=[15.0] * 7,
        horizon_days=7,
    )
    assert isinstance(req, RecommendationRequest)
    assert isinstance(req, de_mod.RecommendationRequest)
    assert type(req) is RecommendationRequest


# ---------------------------------------------------------------------------
# 2. ERP bridge <-> Decision Engine horizon & review_period_days validation
# ---------------------------------------------------------------------------
def test_erp_bridge_explicit_7_day_horizon_runs_decision_engine_and_explainer() -> None:
    adapter = _make_erp_adapter(review_period_days=7.0, static_lead_time_days=4.0)
    req = build_recommendation_request(
        provider=adapter,
        item_id="SKU_001",
        warehouse_id="WH_CAIRO",
        start_date=AS_OF,
        daily_forecast=[20.0] * 7,
        horizon_days=7,
        safety_stock=SafetyStockPolicy(method="safety_days", safety_days=D("2")),
    )
    rec = build_recommendation(req)
    explanation = explain(rec)

    assert rec.item_id == "SKU_001"
    assert rec.warehouse_id == "WH_CAIRO"
    assert rec.evidence["policy"]["horizon_days"] == 7
    assert explanation.headline


def test_decision_engine_rejects_review_period_and_horizon_exceeding_forecast() -> None:
    snapshot = InventorySnapshot(on_hand=D("100"))
    lead_time = LeadTimePolicy(static_days=D("4"))

    # horizon_days > len(daily_forecast)
    with pytest.raises(ValueError, match="daily_forecast needs at least"):
        build_recommendation(
            RecommendationRequest(
                item_id="SKU_001",
                warehouse_id="WH_CAIRO",
                start_date=AS_OF,
                snapshot=snapshot,
                daily_forecast=[D("10")] * 7,
                lead_time=lead_time,
                horizon_days=14,
                review_period_days=D("7"),
            )
        )

    # Integer review_period_days > len(daily_forecast)
    with pytest.raises(ValueError, match="daily_forecast needs at least 10 days"):
        build_recommendation(
            RecommendationRequest(
                item_id="SKU_001",
                warehouse_id="WH_CAIRO",
                start_date=AS_OF,
                snapshot=snapshot,
                daily_forecast=[D("10")] * 7,
                lead_time=lead_time,
                horizon_days=7,
                review_period_days=D("10"),
            )
        )

    # Fractional review_period_days requiring ceil(7.5) == 8 days on a 7-day forecast
    with pytest.raises(ValueError, match="daily_forecast needs at least 8 days"):
        build_recommendation(
            RecommendationRequest(
                item_id="SKU_001",
                warehouse_id="WH_CAIRO",
                start_date=AS_OF,
                snapshot=snapshot,
                daily_forecast=[D("10")] * 7,
                lead_time=lead_time,
                horizon_days=7,
                review_period_days=D("7.5"),
            )
        )


def test_erp_bridge_default_horizon_synchronizes_with_7_day_forecast() -> None:
    adapter = _make_erp_adapter(review_period_days=7.0, static_lead_time_days=4.0)
    req = build_recommendation_request(
        provider=adapter,
        item_id="SKU_001",
        warehouse_id="WH_CAIRO",
        start_date=AS_OF,
        daily_forecast=[15.0] * 7,
    )
    assert req.horizon_days == 7
    rec = build_recommendation(req)
    assert rec.evidence["policy"]["horizon_days"] == 7


@pytest.mark.parametrize("review_days", [10.0, 7.5])
def test_erp_bridge_rejects_review_period_exceeding_forecast_before_decision_engine(
    review_days: float,
) -> None:
    adapter = _make_erp_adapter(
        review_period_days=review_days,
        static_lead_time_days=4.0,
    )
    with pytest.raises(ValueError, match="review_period_days"):
        build_recommendation_request(
            provider=adapter,
            item_id="SKU_001",
            warehouse_id="WH_CAIRO",
            start_date=AS_OF,
            daily_forecast=[15.0] * 7,
            horizon_days=7,
        )


# ---------------------------------------------------------------------------
# 3. Calendar integration — explicit country / weekend configuration
# ---------------------------------------------------------------------------
def test_calendar_features_explicit_country_weekends() -> None:
    # Mon 2026-03-02 .. Sun 2026-03-08 (dayofweek: 0..6)
    cal_df = pd.DataFrame(
        {"date": pd.date_range("2026-03-02", periods=7, freq="D")}
    )

    us_cal = build_calendar_features(cal_df, country="US")
    uk_cal = build_calendar_features(cal_df, country="UK")
    eg_cal = build_calendar_features(cal_df, country="EG")

    # US & UK: Saturday (5) and Sunday (6)
    expected_sat_sun = [False, False, False, False, False, True, True]
    # EG: Friday (4) and Saturday (5)
    expected_fri_sat = [False, False, False, False, True, True, False]

    assert us_cal["is_weekend"].tolist() == expected_sat_sun
    assert uk_cal["is_weekend"].tolist() == expected_sat_sun
    assert eg_cal["is_weekend"].tolist() == expected_fri_sat


def test_calendar_features_rejects_implicit_weekend_default() -> None:
    cal_df = pd.DataFrame(
        {"date": pd.date_range("2026-03-02", periods=7, freq="D")}
    )
    with pytest.raises(ValueError, match="country"):
        build_calendar_features(cal_df)


# ---------------------------------------------------------------------------
# 4. SQLite v4 persistence (ephemeral tmp_path databases only)
# ---------------------------------------------------------------------------
def _make_7_day_forecast_df(
    *,
    product_id: str = "SKU_001",
    warehouse_id: str = "WH_CAIRO",
    start_date: str = "2026-03-02",
) -> pd.DataFrame:
    dates = pd.date_range(start_date, periods=7, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "product_id": [product_id] * 7,
            "warehouse_id": [warehouse_id] * 7,
            "predicted_demand": [20.0] * 7,
            "lower_bound": [15.0] * 7,
            "upper_bound": [25.0] * 7,
            "reorder_point": [100.0] * 7,
            "is_anomaly": [False] * 7,
        }
    )


def test_sqlite_v4_explicit_dataset_id_and_single_run_save_forecasts(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "part_b_v4_runs.db"
    assert DB_USER_VERSION == 4

    fc_m5 = _make_7_day_forecast_df(product_id="FOODS_1_001", warehouse_id="CA_1")
    fc_uk = _make_7_day_forecast_df(product_id="85123A", warehouse_id="ONLINE")

    with SyncoreDB(db_path) as db:
        run_m5 = db.create_run(
            "run_m5_ma14_v1",
            model_version="ma14-v1",
            dataset_id="m5_sample",
            params={"horizon": 7, "target_col": "gross_sales_qty"},
        )
        run_uk = db.create_run(
            "run_uk_ma14_v1",
            model_version="ma14-v1",
            dataset_id="online_retail_sample",
            params={"horizon": 7, "target_col": "gross_sales_qty"},
        )
        assert run_m5["dataset_id"] == "m5_sample"
        assert run_uk["dataset_id"] == "online_retail_sample"

        assert (
            db.save_forecasts(
                fc_m5, run_id="run_m5_ma14_v1", model_version="ma14-v1"
            )
            == 7
        )
        assert (
            db.save_forecasts(
                fc_uk, run_id="run_uk_ma14_v1", model_version="ma14-v1"
            )
            == 7
        )

        # Single-run guard: a DataFrame carrying mixed run_ids must be rejected.
        mixed = fc_m5.copy()
        mixed["run_id"] = ["run_m5_ma14_v1"] * 6 + ["run_uk_ma14_v1"]
        with pytest.raises(ValueError, match="run_id"):
            db.save_forecasts(
                mixed, run_id="run_m5_ma14_v1", model_version="ma14-v1"
            )

        m5_runs = db.list_runs(dataset_id="m5_sample")
        uk_runs = db.list_runs(dataset_id="online_retail_sample")
        assert [r["run_id"] for r in m5_runs] == ["run_m5_ma14_v1"]
        assert [r["run_id"] for r in uk_runs] == ["run_uk_ma14_v1"]
        assert db.get_run("run_m5_ma14_v1")["model_version"] == "ma14-v1"


def test_sqlite_v4_erp_adapter_to_decision_engine_and_save_recommendations(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "part_b_v4_e2e.db"
    forecasts_df = _make_7_day_forecast_df(
        product_id="SKU_001", warehouse_id="WH_CAIRO", start_date="2026-03-02"
    )
    snapshots_df = pd.DataFrame(
        {
            "date": [AS_OF],
            "product_id": ["SKU_001"],
            "warehouse_id": ["WH_CAIRO"],
            "on_hand": [80.0],
            "reserved": [10.0],
            "quarantined": [0.0],
            "expired_non_sellable": [0.0],
        }
    )
    policies_df = pd.DataFrame(
        {
            "product_id": ["SKU_001"],
            "warehouse_id": ["WH_CAIRO"],
            "pack_size": [10.0],
            "min_order_qty": [10.0],
            "max_order_qty": [500.0],
            "review_period_days": [7.0],
            "static_lead_time_days": [4.0],
        }
    )

    with SyncoreDB(db_path) as db:
        db.create_run(
            "part_b_e2e_run",
            model_version="ma14-v1",
            dataset_id="m5_sample",
            params={"horizon": 7},
        )
        db.save_inventory_snapshots(snapshots_df)
        db.save_item_policies(policies_df)
        db.save_forecasts(
            forecasts_df, run_id="part_b_e2e_run", model_version="ma14-v1"
        )

        provider = db.as_erp_provider()
        item_fc = db.load_forecasts(
            run_id="part_b_e2e_run",
            product_id="SKU_001",
            warehouse_id="WH_CAIRO",
            start_date="2026-03-02",
            end_date="2026-03-08",
        )
        assert len(item_fc) == 7

        req = build_recommendation_request(
            provider=provider,
            item_id="SKU_001",
            warehouse_id="WH_CAIRO",
            start_date=AS_OF,
            daily_forecast=item_fc["predicted_demand"].tolist(),
            horizon_days=7,
            safety_stock=SafetyStockPolicy(method="safety_days", safety_days=D("2")),
        )
        assert isinstance(req, RecommendationRequest)
        rec = build_recommendation(req)

        assert db.save_recommendations([rec], run_id="part_b_e2e_run") == 1
        loaded = db.load_recommendations(run_id="part_b_e2e_run")
        assert len(loaded) == 1
        assert loaded[0] == rec.as_dict()


# ---------------------------------------------------------------------------
# 5. Published data-v0.3-samples real-panel verification (no synthetic fallback)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not M5_SAMPLE_PARQUET.is_file(),
    reason="data/processed/m5_sample_panel.parquet not present (data-v0.3-samples)",
)
def test_real_m5_sample_panel_baselines_and_observation_semantics() -> None:
    df = load_sales_parquet(M5_SAMPLE_PARQUET, strict_columns=True)

    # M5 has unobserved returns and unobserved inventory.
    assert (~df["is_returns_observed"]).all()
    assert df["net_sales_qty"].isna().all()
    assert (~df["is_inventory_observed"]).all()
    assert df["stockout_flag"].isna().all()

    # Slice a small deterministic subset of SKUs so baseline execution is fast.
    sample_skus = sorted(df["product_id"].dropna().unique())[:5]
    sub = df[df["product_id"].isin(sample_skus)].copy()
    origin = pd.Timestamp(sub["date"].max()) - pd.Timedelta(days=7)

    # Baselines must retain stockout_flag=pd.NA rows (not drop them or coerce to False).
    assert DEFAULT_VALUE_COL == "gross_sales_qty"
    preds = run_all_baselines(
        sub, origin_date=origin, horizon=7, target_col=DEFAULT_VALUE_COL
    )
    assert not preds.empty
    assert sub["stockout_flag"].isna().all()

    cal = build_calendar_features(
        pd.DataFrame({"date": sub["date"].drop_duplicates().sort_values()}),
        country="US",
    )
    enriched = attach_calendar_features(sub, cal, country="US")
    assert len(enriched) == len(sub)
    assert "is_weekend" in enriched.columns


@pytest.mark.skipif(
    not ONLINE_RETAIL_SAMPLE_PARQUET.is_file(),
    reason="data/processed/online_retail_sample_panel.parquet not present (data-v0.3-samples)",
)
def test_real_online_retail_sample_panel_baselines_and_price_semantics() -> None:
    df = load_sales_parquet(ONLINE_RETAIL_SAMPLE_PARQUET, strict_columns=True)

    assert df["is_returns_observed"].all()
    assert (~df["is_inventory_observed"]).all()
    assert df["stockout_flag"].isna().all()

    # Zero-sales densified rows stay in the panel for demand forecasting and
    # carry forward-filled unit_price per Part A contract (never bfilled),
    # so price statistics MUST explicitly exclude gross_sales_qty == 0.0 rows.
    zero_sales = df[df["gross_sales_qty"] == 0.0]
    assert len(zero_sales) > 0
    assert zero_sales["unit_price"].notna().all()
    price_rows = df[df["gross_sales_qty"] > 0.0]
    assert len(price_rows) > 0
    assert price_rows["unit_price"].notna().all()
    assert price_rows["unit_price"].mean() != df["unit_price"].mean()

    sample_skus = sorted(df["product_id"].dropna().unique())[:5]
    sub = df[df["product_id"].isin(sample_skus)].copy()
    origin = pd.Timestamp(sub["date"].max()) - pd.Timedelta(days=7)

    # Default target (gross_sales_qty) and explicit valid target (net_sales_qty).
    assert DEFAULT_VALUE_COL == "gross_sales_qty"
    preds_gross = run_all_baselines(
        sub, origin_date=origin, horizon=7, target_col=DEFAULT_VALUE_COL
    )
    preds_net = run_all_baselines(
        sub, origin_date=origin, horizon=7, target_col="net_sales_qty"
    )
    assert not preds_gross.empty
    assert not preds_net.empty

    cal = build_calendar_features(
        pd.DataFrame({"date": sub["date"].drop_duplicates().sort_values()}),
        country="UK",
    )
    enriched = attach_calendar_features(sub, cal, country="UK")
    assert len(enriched) == len(sub)
    assert "is_weekend" in enriched.columns
