"""Tests for Pooled Global Ridge training, SHA-256 inference/fallback, CLI, and E2E pipeline."""
from __future__ import annotations

import json
from datetime import date
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.backtesting import calculate_metrics
from forecasting.cli import evaluate_forecasts, health_check, main, run_forecast
from forecasting.db import SyncoreDB
from forecasting.decision_engine import SafetyStockPolicy
from forecasting.features import DEFAULT_VALUE_COL
from forecasting.inference import (
    MODEL_FILENAME,
    ArtifactIntegrityError,
    load_model_artifact,
    predict_with_fallback,
    save_model_artifact,
)
from forecasting.training import (
    classify_series_history,
    evaluate_ridge_vs_baselines,
    predict_pooled_ridge,
    train_pooled_ridge,
)


def _make_multi_sku_panel(
    *,
    n_days: int = 90,
    start: str = "2026-01-01",
    inventory_observed: bool = False,
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_days, freq="D")
    rows: list[dict] = []
    specs = [
        ("SKU_FAST", "WH_CAIRO", 25.0, 5.0),
        ("SKU_MED", "WH_CAIRO", 10.0, 2.0),
        ("SKU_SLOW", "WH_ALEX", 3.0, 1.0),
    ]
    for sku, wh, base, amp in specs:
        for i, d in enumerate(dates):
            # Weekly seasonality pattern so Ridge and Seasonal Naive have real signal.
            qty = max(0.0, base + amp * np.sin(2.0 * np.pi * (i % 7) / 7.0))
            rows.append(
                {
                    "date": d,
                    "product_id": sku,
                    "warehouse_id": wh,
                    "category_id": "CAT_A",
                    "gross_sales_qty": float(round(qty, 2)),
                    "returned_qty": np.nan,
                    "net_sales_qty": np.nan,
                    "unit_price": 15.0,
                    "stockout_flag": False if inventory_observed else pd.NA,
                    "availability": 1.0 if inventory_observed else np.nan,
                    "is_returns_observed": False,
                    "is_inventory_observed": inventory_observed,
                }
            )
    df = pd.DataFrame(rows)
    df["stockout_flag"] = df["stockout_flag"].astype("boolean")
    df["is_returns_observed"] = df["is_returns_observed"].astype("boolean")
    df["is_inventory_observed"] = df["is_inventory_observed"].astype("boolean")
    return df


# ---------------------------------------------------------------------------
# 1. Pooled Global Ridge training & anti-leakage
# ---------------------------------------------------------------------------
def test_pooled_ridge_trains_and_predicts_non_negative_with_zero_future_leakage() -> None:
    panel = _make_multi_sku_panel(n_days=80, inventory_observed=False)
    origin = pd.Timestamp("2026-03-10")
    train_origins = pd.date_range("2026-02-10", "2026-03-01", freq="3D")

    model_before = train_pooled_ridge(
        panel,
        train_origins,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        max_target_date=origin,
    )
    preds_before = predict_pooled_ridge(
        model_before, panel, origin, horizon=7, target_col=DEFAULT_VALUE_COL
    )

    assert len(preds_before) == 3 * 7
    assert (preds_before["predicted_demand"] >= 0.0).all()
    assert preds_before["predicted_demand"].notna().all()

    # Anti-leakage check: perturb every row strictly after origin to 999999.0.
    perturbed = panel.copy()
    perturbed.loc[perturbed["date"] > origin, DEFAULT_VALUE_COL] = 999999.0

    model_after = train_pooled_ridge(
        perturbed,
        train_origins,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        max_target_date=origin,
    )
    preds_after = predict_pooled_ridge(
        model_after, perturbed, origin, horizon=7, target_col=DEFAULT_VALUE_COL
    )

    np.testing.assert_allclose(
        preds_before["predicted_demand"].to_numpy(),
        preds_after["predicted_demand"].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )


def test_classify_series_history_tiers() -> None:
    origin = pd.Timestamp("2026-03-31")
    rows = []
    # SKU_COLD: 10 days -> cold_start
    for d in pd.date_range("2026-03-22", periods=10, freq="D"):
        rows.append(("SKU_COLD", "WH_1", d, 5.0, False, True))
    # SKU_LOW: 30 days -> low_history
    for d in pd.date_range("2026-03-02", periods=30, freq="D"):
        rows.append(("SKU_LOW", "WH_1", d, 5.0, False, True))
    # SKU_STD: 70 days -> standard_eligible
    for d in pd.date_range("2026-01-21", periods=70, freq="D"):
        rows.append(("SKU_STD", "WH_1", d, 5.0, pd.NA, False))

    df = pd.DataFrame(
        rows,
        columns=[
            "product_id",
            "warehouse_id",
            "date",
            DEFAULT_VALUE_COL,
            "stockout_flag",
            "is_inventory_observed",
        ],
    )
    df["stockout_flag"] = df["stockout_flag"].astype("boolean")
    df["is_inventory_observed"] = df["is_inventory_observed"].astype("boolean")

    tiers = classify_series_history(df, origin, target_col=DEFAULT_VALUE_COL).set_index(
        "product_id"
    )
    assert tiers.loc["SKU_COLD", "history_tier"] == "cold_start"
    assert bool(tiers.loc["SKU_COLD", "is_cold_start"]) is True
    assert tiers.loc["SKU_LOW", "history_tier"] == "low_history"
    assert bool(tiers.loc["SKU_LOW", "low_history"]) is True
    assert tiers.loc["SKU_STD", "history_tier"] == "standard_eligible"
    assert bool(tiers.loc["SKU_STD", "is_cold_start"]) is False
    assert bool(tiers.loc["SKU_STD", "low_history"]) is False


def test_evaluate_ridge_vs_baselines_returns_daily_and_cumulative_comparison() -> None:
    panel = _make_multi_sku_panel(n_days=90, inventory_observed=False)
    origins = ["2026-02-20", "2026-02-27", "2026-03-06", "2026-03-13"]

    comparison, ridge_eval = evaluate_ridge_vs_baselines(
        panel,
        origins,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        alpha=1.0,
        train_lookback_origins=10,
    )
    assert not ridge_eval.empty
    assert set(comparison["evaluation_level"]) == {"daily_overall", "7_day_cumulative"}
    assert "pooled_ridge" in set(comparison["model"])
    assert "seasonal_naive" in set(comparison["model"])
    assert "ma14" in set(comparison["model"])


# ---------------------------------------------------------------------------
# 2. SHA-256 artifact persistence & automatic baseline fallback
# ---------------------------------------------------------------------------
def test_sha256_artifact_roundtrip_and_tamper_triggers_ma14_fallback(
    tmp_path: Path,
) -> None:
    panel = _make_multi_sku_panel(n_days=80, inventory_observed=False)
    origin = pd.Timestamp("2026-03-10")
    train_origins = pd.date_range("2026-02-10", "2026-03-01", freq="3D")

    model = train_pooled_ridge(
        panel,
        train_origins,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        max_target_date=origin,
    )
    artifact_dir = tmp_path / "ridge_artifact"
    meta = save_model_artifact(model, artifact_dir)
    assert len(meta["sha256"]) == 64

    loaded_model, loaded_meta = load_model_artifact(artifact_dir)
    assert loaded_meta["sha256"] == meta["sha256"]
    assert loaded_model.model_version == "pooled-ridge-v1"

    fc_ok, info_ok = predict_with_fallback(
        panel,
        origin,
        artifact_dir=artifact_dir,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
    )
    assert info_ok["fallback_used"] is False
    assert info_ok["model_version"] == "pooled-ridge-v1"
    assert len(fc_ok) == 3 * 7
    assert (fc_ok["predicted_demand"] >= 0.0).all()

    # Corrupt 1 byte in model.joblib -> load raises ArtifactIntegrityError,
    # and predict_with_fallback falls back cleanly to MA14.
    model_file = artifact_dir / MODEL_FILENAME
    raw_bytes = bytearray(model_file.read_bytes())
    raw_bytes[0] ^= 0xFF
    model_file.write_bytes(bytes(raw_bytes))

    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        load_model_artifact(artifact_dir)

    fc_fb, info_fb = predict_with_fallback(
        panel,
        origin,
        artifact_dir=artifact_dir,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
    )
    assert info_fb["fallback_used"] is True
    assert info_fb["model_version"] == "fallback-ma14"
    assert "SHA-256 mismatch" in str(info_fb["fallback_reason"])
    assert len(fc_fb) == 3 * 7
    for flag_str in fc_fb["quality_flags"]:
        assert "fallback_to_baseline" in json.loads(flag_str)


# ---------------------------------------------------------------------------
# 3. Operational CLI commands & Full E2E pipeline (SQLite v4 -> Decision Engine)
# ---------------------------------------------------------------------------
def test_full_e2e_cli_run_forecast_idempotency_and_health_check(
    tmp_path: Path,
) -> None:
    panel = _make_multi_sku_panel(n_days=80, inventory_observed=False)
    origin = pd.Timestamp("2026-03-10")
    as_of = date(2026, 3, 10)
    train_origins = pd.date_range("2026-02-10", "2026-03-01", freq="3D")

    model = train_pooled_ridge(
        panel,
        train_origins,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        max_target_date=origin,
    )
    artifact_dir = tmp_path / "artifacts" / "ridge_v1"
    save_model_artifact(model, artifact_dir)

    db_path = tmp_path / "syncore_e2e_v4.db"
    snapshots_df = pd.DataFrame(
        {
            "date": [as_of, as_of],
            "product_id": ["SKU_FAST", "SKU_MED"],
            "warehouse_id": ["WH_CAIRO", "WH_CAIRO"],
            "on_hand": [80.0, 200.0],
            "reserved": [10.0, 0.0],
            "quarantined": [0.0, 0.0],
            "expired_non_sellable": [0.0, 0.0],
        }
    )
    policies_df = pd.DataFrame(
        {
            "product_id": ["SKU_FAST", "SKU_MED"],
            "warehouse_id": ["WH_CAIRO", "WH_CAIRO"],
            "pack_size": [10.0, 10.0],
            "min_order_qty": [10.0, 10.0],
            "max_order_qty": [500.0, 500.0],
            "review_period_days": [7.0, 7.0],
            "static_lead_time_days": [4.0, 4.0],
        }
    )
    with SyncoreDB(db_path) as db:
        db.save_inventory_snapshots(snapshots_df)
        db.save_item_policies(policies_df)

    # First run: generates forecasts + recommendations end-to-end.
    res1 = run_forecast(
        panel,
        origin,
        db_path=db_path,
        dataset_id="m5_sample",
        run_id="e2e_ridge_20260310",
        artifact_dir=artifact_dir,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        generate_recommendations=True,
        safety_stock=SafetyStockPolicy(method="safety_days", safety_days=D("2")),
    )
    assert res1["status"] == "completed_with_skips"
    assert res1["fallback_used"] is False
    assert res1["n_forecasts"] == 3 * 7
    assert res1["n_recommendations"] == 2
    assert res1["n_skipped_no_snapshot"] == 1

    # Second run with same run_id (replace_run=False): idempotent no-op returning persisted counts.
    res2 = run_forecast(
        panel,
        origin,
        db_path=db_path,
        dataset_id="m5_sample",
        run_id="e2e_ridge_20260310",
        artifact_dir=artifact_dir,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        generate_recommendations=True,
    )
    assert res2["status"] == "already_exists"
    assert res2["skipped"] is True
    assert res2["n_forecasts"] == 3 * 7
    assert res2["n_recommendations"] == 2

    # Verify persisted recommendations & JSON contract.
    with SyncoreDB(db_path) as db:
        recs = db.load_recommendations(run_id="e2e_ridge_20260310")
        assert len(recs) == 2
        assert {r["item_id"] for r in recs} == {"SKU_FAST", "SKU_MED"}
        assert all(r["review_state"] == "PENDING" for r in recs)

    # evaluate_forecasts returns JSON-serializable benchmark report.
    eval_report = evaluate_forecasts(
        panel,
        ["2026-02-27", "2026-03-06"],
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
    )
    assert json.dumps(eval_report)
    assert eval_report["n_origins"] == 2

    # health_check on healthy DB + artifact, then after tampering artifact.
    hc_ok = health_check(db_path=db_path, artifact_dir=artifact_dir)
    assert hc_ok["status"] == "ok"
    assert hc_ok["db_schema_version"] == 4
    assert hc_ok["artifact_status"] == "ok"
    assert main(["health-check", "--db-path", str(db_path), "--artifact-dir", str(artifact_dir)]) == 0

    (artifact_dir / MODEL_FILENAME).write_bytes(b"corrupted")
    hc_deg = health_check(db_path=db_path, artifact_dir=artifact_dir)
    assert hc_deg["status"] == "degraded_fallback_ready"
    assert hc_deg["fallback_ready"] is True


def test_cli_run_forecast_rejects_cross_dataset_run_id_before_writing(
    tmp_path: Path,
) -> None:
    panel = _make_multi_sku_panel(n_days=60, inventory_observed=False)
    origin = pd.Timestamp("2026-02-20")
    db_path = tmp_path / "cross_dataset_guard.db"

    res_first = run_forecast(
        panel,
        origin,
        db_path=db_path,
        dataset_id="m5_sample",
        run_id="shared_run_001",
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
    )
    assert res_first["status"] == "completed"
    assert res_first["n_forecasts"] == 3 * 7

    # Same run_id + same dataset_id + replace_run=False -> idempotent no-op.
    res_dup = run_forecast(
        panel,
        origin,
        db_path=db_path,
        dataset_id="m5_sample",
        run_id="shared_run_001",
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        replace_run=False,
    )
    assert res_dup["status"] == "already_exists"
    assert res_dup["skipped"] is True

    # Same run_id + different dataset_id -> must raise ValueError before any write,
    # both with replace_run=False and replace_run=True.
    for replace_flag in (False, True):
        with pytest.raises(ValueError, match="already exists for dataset_id"):
            run_forecast(
                panel,
                origin,
                db_path=db_path,
                dataset_id="online_retail_sample",
                run_id="shared_run_001",
                horizon=7,
                target_col=DEFAULT_VALUE_COL,
                replace_run=replace_flag,
            )

    # Original run and persisted forecasts remain completely intact.
    with SyncoreDB(db_path) as db:
        run_meta = db.get_run("shared_run_001")
        assert run_meta["dataset_id"] == "m5_sample"
        loaded = db.load_forecasts(run_id="shared_run_001")
        assert len(loaded) == 3 * 7


def test_evaluate_ridge_vs_baselines_uses_per_origin_aggregation_with_unequal_origin_counts() -> None:
    # Build a panel where origin 1 (2026-02-20) has 2 SKUs censored by stockouts
    # (7 scorable rows) while origin 2 (2026-03-06) has all 3 SKUs scorable
    # (21 scorable rows), creating unequal observation counts across origins.
    panel = _make_multi_sku_panel(n_days=90, inventory_observed=True)
    origin_1 = pd.Timestamp("2026-02-20")
    origin_2 = pd.Timestamp("2026-03-06")

    censor_mask = (
        panel["product_id"].isin(["SKU_MED", "SKU_SLOW"])
        & (panel["date"] > origin_1)
        & (panel["date"] <= origin_1 + pd.Timedelta(days=7))
    )
    panel.loc[censor_mask, "stockout_flag"] = True

    comparison, ridge_eval = evaluate_ridge_vs_baselines(
        panel,
        [origin_1, origin_2],
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        alpha=1.0,
        train_lookback_origins=10,
    )

    counts_by_origin = ridge_eval.groupby("origin_date").size().to_dict()
    assert counts_by_origin[origin_1] == 7
    assert counts_by_origin[origin_2] == 21
    assert counts_by_origin[origin_1] != counts_by_origin[origin_2]

    # Compute expected per-origin mean (matching backtesting.py aggregation).
    per_origin_daily = [
        calculate_metrics(grp["y_true"], grp["predicted_demand"])
        for _, grp in ridge_eval.groupby("origin_date", sort=True)
    ]
    expected_daily_mae = float(np.mean([m["MAE"] for m in per_origin_daily]))
    expected_daily_wape = float(np.mean([m["WAPE"] for m in per_origin_daily]))
    expected_daily_bias = float(np.mean([m["Forecast_Bias"] for m in per_origin_daily]))

    # Pooled-across-origins MAE would weight origin_2 3x heavier than origin_1.
    pooled_daily_mae = calculate_metrics(
        ridge_eval["y_true"], ridge_eval["predicted_demand"]
    )["MAE"]
    assert not np.isclose(expected_daily_mae, pooled_daily_mae, rtol=1e-4, atol=1e-6)

    ridge_daily = comparison[
        (comparison["evaluation_level"] == "daily_overall")
        & (comparison["model"] == "pooled_ridge")
    ].iloc[0]
    assert np.isclose(ridge_daily["MAE"], expected_daily_mae, rtol=1e-12, atol=1e-12)
    assert np.isclose(ridge_daily["WAPE"], expected_daily_wape, rtol=1e-12, atol=1e-12)
    assert np.isclose(
        ridge_daily["Forecast_Bias"], expected_daily_bias, rtol=1e-12, atol=1e-12
    )
    assert int(ridge_daily["n_observations"]) == 7 + 21

    # Also verify 7-day cumulative per-origin mean parity.
    per_origin_cum = []
    for _, grp in ridge_eval.groupby("origin_date", sort=True):
        cum = (
            grp.groupby(["product_id", "warehouse_id"], sort=False)
            .agg(
                y_true=("y_true", "sum"),
                predicted_demand=("predicted_demand", "sum"),
                n_days=("horizon_day", "nunique"),
            )
            .reset_index()
        )
        full = cum[cum["n_days"] == 7]
        per_origin_cum.append(calculate_metrics(full["y_true"], full["predicted_demand"]))
    expected_cum_mae = float(np.mean([m["MAE"] for m in per_origin_cum]))

    ridge_cum = comparison[
        (comparison["evaluation_level"] == "7_day_cumulative")
        & (comparison["model"] == "pooled_ridge")
    ].iloc[0]
    assert np.isclose(ridge_cum["MAE"], expected_cum_mae, rtol=1e-12, atol=1e-12)
    assert int(ridge_cum["n_observations"]) == 1 + 3


# ---------------------------------------------------------------------------
# 6. Regression tests for B2, S4, B3, and S1 hardening fixes
# ---------------------------------------------------------------------------
def test_run_forecast_isolates_invalid_lead_time_and_reports_skipped_items(
    tmp_path: Path,
) -> None:
    """B2 + S4: One SKU with lead_time > horizon or missing snapshot must not abort the batch."""
    panel = _make_multi_sku_panel(n_days=80, inventory_observed=False)
    origin = pd.Timestamp("2026-03-10")
    as_of = date(2026, 3, 10)
    db_path = tmp_path / "syncore_b2_s4.db"

    # SKU_FAST has lead_time=10 (> 7-day horizon -> invalid request).
    # SKU_MED has lead_time=4 (valid -> must receive recommendation).
    # SKU_SLOW has no inventory snapshot -> skipped_no_snapshot.
    snapshots_df = pd.DataFrame(
        {
            "date": [as_of, as_of],
            "product_id": ["SKU_FAST", "SKU_MED"],
            "warehouse_id": ["WH_CAIRO", "WH_CAIRO"],
            "on_hand": [80.0, 200.0],
            "reserved": [10.0, 0.0],
            "quarantined": [0.0, 0.0],
            "expired_non_sellable": [0.0, 0.0],
        }
    )
    policies_df = pd.DataFrame(
        {
            "product_id": ["SKU_FAST", "SKU_MED"],
            "warehouse_id": ["WH_CAIRO", "WH_CAIRO"],
            "pack_size": [10.0, 10.0],
            "min_order_qty": [10.0, 10.0],
            "max_order_qty": [500.0, 500.0],
            "review_period_days": [7.0, 7.0],
            "static_lead_time_days": [10.0, 4.0],
        }
    )
    with SyncoreDB(db_path) as db:
        db.save_inventory_snapshots(snapshots_df)
        db.save_item_policies(policies_df)

    res = run_forecast(
        panel,
        origin,
        db_path=db_path,
        dataset_id="m5_sample",
        run_id="run_b2_s4_20260310",
        artifact_dir=None,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        generate_recommendations=True,
        safety_stock=SafetyStockPolicy(method="safety_days", safety_days=D("2")),
    )

    assert res["status"] == "completed_with_skips"
    assert res["n_forecasts"] == 3 * 7
    assert res["n_recommendations"] == 1
    assert res["n_skipped_invalid_request"] == 1
    assert res["n_skipped_no_snapshot"] == 1
    assert res["skipped_invalid_requests"][0]["product_id"] == "SKU_FAST"
    assert "lead_time" in res["skipped_invalid_requests"][0]["reason"]
    assert res["skipped_no_snapshot_items"] == [
        {"product_id": "SKU_SLOW", "warehouse_id": "WH_ALEX"}
    ]

    with SyncoreDB(db_path) as db:
        recs = db.load_recommendations(run_id="run_b2_s4_20260310")
        assert len(recs) == 1
        assert recs[0]["item_id"] == "SKU_MED"


def test_predict_with_fallback_does_not_downgrade_whole_run_when_one_series_lacks_origin_row(
    tmp_path: Path,
) -> None:
    """B3: One active series missing its origin-day row must not force global MA14 fallback."""
    panel = _make_multi_sku_panel(n_days=80, inventory_observed=False)
    origin = pd.Timestamp("2026-03-10")
    train_origins = pd.date_range("2026-02-10", "2026-03-01", freq="3D")

    model = train_pooled_ridge(
        panel,
        train_origins,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        max_target_date=origin,
    )
    artifact_dir = tmp_path / "artifacts" / "ridge_b3"
    save_model_artifact(model, artifact_dir)

    # Drop only SKU_SLOW's record on origin_date while keeping its prior history.
    panel_missing_one = panel[
        ~((panel["product_id"] == "SKU_SLOW") & (panel["date"] == origin))
    ].copy()

    forecasts_df, info = predict_with_fallback(
        panel_missing_one,
        origin,
        artifact_dir=artifact_dir,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
    )

    assert info["fallback_used"] is False
    assert info["model_version"] == model.model_version
    assert {"SKU_FAST", "SKU_MED"}.issubset(set(forecasts_df["product_id"].unique()))


def test_predict_pooled_ridge_rejects_non_finite_predictions_and_triggers_explicit_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S1: Non-finite predictions must raise (never emit silent 0.0) and trigger MA14 fallback."""
    panel = _make_multi_sku_panel(n_days=80, inventory_observed=False)
    origin = pd.Timestamp("2026-03-10")
    train_origins = pd.date_range("2026-02-10", "2026-03-01", freq="3D")

    model = train_pooled_ridge(
        panel,
        train_origins,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        max_target_date=origin,
    )
    artifact_dir = tmp_path / "artifacts" / "ridge_s1"
    save_model_artifact(model, artifact_dir)

    # Direct predict_pooled_ridge must raise ValueError on NaN output.
    monkeypatch.setattr(
        model.pipeline,
        "predict",
        lambda X: np.full(len(X), np.nan, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="non-finite"):
        predict_pooled_ridge(
            model, panel, origin, horizon=7, target_col=DEFAULT_VALUE_COL
        )

    # Through predict_with_fallback, a NaN-producing model triggers explicit MA14 fallback.
    monkeypatch.setattr(
        "forecasting.inference.load_model_artifact",
        lambda _dir: (model, {"model_version": model.model_version}),
    )
    forecasts_df, info = predict_with_fallback(
        panel,
        origin,
        artifact_dir=artifact_dir,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
    )
    assert info["fallback_used"] is True
    assert "non-finite" in str(info["fallback_reason"])
    assert (forecasts_df["predicted_demand"] > 0.0).all()
    assert all(
        "fallback_to_baseline" in json.loads(f) for f in forecasts_df["quality_flags"]
    )


def test_run_forecast_reports_completed_no_recommendations_when_all_items_skipped(
    tmp_path: Path,
) -> None:
    """#3 + #2: All-skipped recommendations must report completed_no_recommendations and accurate rerun counts."""
    panel = _make_multi_sku_panel(n_days=80, inventory_observed=False)
    origin = pd.Timestamp("2026-03-10")
    as_of = date(2026, 3, 10)
    db_path = tmp_path / "syncore_all_skipped.db"

    # SKU_FAST has lead_time=14 (> 7d horizon); SKU_MED and SKU_SLOW have no snapshots.
    snapshots_df = pd.DataFrame(
        {
            "date": [as_of],
            "product_id": ["SKU_FAST"],
            "warehouse_id": ["WH_CAIRO"],
            "on_hand": [80.0],
            "reserved": [10.0],
            "quarantined": [0.0],
            "expired_non_sellable": [0.0],
        }
    )
    policies_df = pd.DataFrame(
        {
            "product_id": ["SKU_FAST"],
            "warehouse_id": ["WH_CAIRO"],
            "pack_size": [10.0],
            "min_order_qty": [10.0],
            "max_order_qty": [500.0],
            "review_period_days": [7.0],
            "static_lead_time_days": [14.0],
        }
    )
    with SyncoreDB(db_path) as db:
        db.save_inventory_snapshots(snapshots_df)
        db.save_item_policies(policies_df)

    res1 = run_forecast(
        panel,
        origin,
        db_path=db_path,
        dataset_id="m5_sample",
        run_id="run_all_skipped_20260310",
        artifact_dir=None,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        generate_recommendations=True,
    )
    assert res1["status"] == "completed_no_recommendations"
    assert res1["n_forecasts"] == 3 * 7
    assert res1["n_recommendations"] == 0
    assert res1["n_skipped_invalid_request"] == 1
    assert res1["n_skipped_no_snapshot"] == 2

    # Rerun with same run_id truthfully reports persisted n_forecasts=21 and n_recommendations=0.
    res2 = run_forecast(
        panel,
        origin,
        db_path=db_path,
        dataset_id="m5_sample",
        run_id="run_all_skipped_20260310",
        artifact_dir=None,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        generate_recommendations=True,
    )
    assert res2["status"] == "already_exists"
    assert res2["skipped"] is True
    assert res2["n_forecasts"] == 3 * 7
    assert res2["n_recommendations"] == 0


def test_load_model_artifact_rejects_unsupported_feature_version_and_target_transform(
    tmp_path: Path,
) -> None:
    """#6: Incompatible V2 artifacts (log1p or direct-v2) must raise ArtifactIntegrityError."""
    panel = _make_multi_sku_panel(n_days=80, inventory_observed=False)
    origin = pd.Timestamp("2026-03-10")
    train_origins = pd.date_range("2026-02-10", "2026-03-01", freq="3D")

    model = train_pooled_ridge(
        panel,
        train_origins,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        max_target_date=origin,
    )

    # Case 1: metadata claims target_transform="log1p" -> rejected.
    dir_log = tmp_path / "artifacts" / "v2_log1p"
    save_model_artifact(model, dir_log)
    meta_path = dir_log / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["target_transform"] = "log1p"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="target_transform"):
        load_model_artifact(dir_log)

    # Through predict_with_fallback, incompatible artifact falls back explicitly to MA14.
    forecasts_df, info = predict_with_fallback(
        panel,
        origin,
        artifact_dir=dir_log,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
    )
    assert info["fallback_used"] is True
    assert "target_transform" in str(info["fallback_reason"])
    assert len(forecasts_df) == 3 * 7

    # Case 2: unsupported feature_version="direct-v2" -> rejected.
    dir_v2 = tmp_path / "artifacts" / "v2_features"
    model_v2 = train_pooled_ridge(
        panel,
        train_origins,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        feature_version="direct-v2",
        max_target_date=origin,
    )
    save_model_artifact(model_v2, dir_v2)
    with pytest.raises(ArtifactIntegrityError, match="feature_version"):
        load_model_artifact(dir_v2)


def test_run_forecast_isolates_missing_item_policy_keyerror(tmp_path: Path) -> None:
    """Missing item_policies row (KeyError from SQLiteERPAdapter) must skip per SKU, not crash batch."""
    panel = _make_multi_sku_panel(n_days=80, inventory_observed=False)
    origin = pd.Timestamp("2026-03-10")
    as_of = date(2026, 3, 10)
    db_path = tmp_path / "syncore_keyerror.db"

    # Both SKU_FAST and SKU_MED have snapshots, but only SKU_MED has an item_policies row.
    snapshots_df = pd.DataFrame(
        {
            "date": [as_of, as_of],
            "product_id": ["SKU_FAST", "SKU_MED"],
            "warehouse_id": ["WH_CAIRO", "WH_CAIRO"],
            "on_hand": [80.0, 200.0],
            "reserved": [10.0, 0.0],
            "quarantined": [0.0, 0.0],
            "expired_non_sellable": [0.0, 0.0],
        }
    )
    policies_df = pd.DataFrame(
        {
            "product_id": ["SKU_MED"],
            "warehouse_id": ["WH_CAIRO"],
            "pack_size": [10.0],
            "min_order_qty": [10.0],
            "max_order_qty": [500.0],
            "review_period_days": [7.0],
            "static_lead_time_days": [4.0],
        }
    )
    with SyncoreDB(db_path) as db:
        db.save_inventory_snapshots(snapshots_df)
        db.save_item_policies(policies_df)

    res = run_forecast(
        panel,
        origin,
        db_path=db_path,
        dataset_id="m5_sample",
        run_id="run_keyerror_20260310",
        artifact_dir=None,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        generate_recommendations=True,
    )
    assert res["status"] == "completed_with_skips"
    assert res["n_recommendations"] == 1
    assert res["n_skipped_invalid_request"] == 1
    assert res["skipped_invalid_requests"][0]["product_id"] == "SKU_FAST"
    assert "No item policy found" in res["skipped_invalid_requests"][0]["reason"]


def test_predict_with_fallback_and_run_forecast_support_ma28_baseline_model(
    tmp_path: Path,
) -> None:
    """Explicit baseline_model='ma28' works in predict_with_fallback and run_forecast for Shadow Mode."""
    from forecasting.baselines import run_all_baselines

    panel = _make_multi_sku_panel(n_days=80, inventory_observed=False)
    origin = pd.Timestamp("2026-03-10")

    forecasts_df, info = predict_with_fallback(
        panel,
        origin,
        artifact_dir=None,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        baseline_model="ma28",
    )
    assert info["fallback_used"] is True
    assert info["model_version"] == "fallback-ma28"

    expected_ma28 = run_all_baselines(
        panel, origin_date=origin, horizon=7, target_col=DEFAULT_VALUE_COL
    )
    expected_ma28 = expected_ma28[expected_ma28["model"] == "ma28"].sort_values(
        ["product_id", "warehouse_id", "target_date"]
    )
    got_sorted = forecasts_df.sort_values(["product_id", "warehouse_id", "date"])
    np.testing.assert_allclose(
        got_sorted["predicted_demand"].to_numpy(),
        expected_ma28["predicted_demand"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="Unsupported baseline_model"):
        predict_with_fallback(
            panel,
            origin,
            artifact_dir=None,
            horizon=7,
            target_col=DEFAULT_VALUE_COL,
            baseline_model="invalid_model",
        )

    db_path = tmp_path / "syncore_ma28.db"
    res = run_forecast(
        panel,
        origin,
        db_path=db_path,
        dataset_id="m5_sample",
        run_id="run_shadow_ma28_20260310",
        artifact_dir=None,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        baseline_model="ma28",
    )
    assert res["status"] == "completed"
    assert res["model_version"] == "fallback-ma28"
    assert res["n_forecasts"] == 3 * 7
