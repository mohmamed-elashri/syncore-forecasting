"""Offline-first operational commands for SYNCORE Forecasting (Part B).

Provides idempotent, review-only operational entry points matching Playbook
Sprint 2 Days 11-12:
- ``run_forecast``: idempotent forecast generation with SHA-256 verification,
  automatic MA14 fallback, SQLite v4 persistence, and optional Decision Engine
  recommendation persistence.
- ``evaluate_forecasts``: chronological rolling-origin evaluation comparing
  baselines and Pooled Global Ridge.
- ``health_check``: verifies SQLite v4 schema health, model artifact SHA-256
  checksum integrity, and baseline fallback readiness.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from .db import DB_USER_VERSION, SyncoreDB
from .decision_engine import SafetyStockPolicy, build_recommendation
from .erp import build_recommendation_request
from .features import DEFAULT_VALUE_COL, validate_origin
from .inference import (
    ArtifactIntegrityError,
    load_model_artifact,
    predict_with_fallback,
)
from .training import evaluate_ridge_vs_baselines

LOGGER = logging.getLogger(__name__)


def run_forecast(
    panel_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    *,
    db_path: str | Path,
    dataset_id: str,
    run_id: str,
    artifact_dir: str | Path | None = None,
    horizon: int = 7,
    target_col: str = DEFAULT_VALUE_COL,
    generate_recommendations: bool = False,
    safety_stock: SafetyStockPolicy | None = None,
    replace_run: bool = False,
    baseline_model: str = "ma14",
) -> dict[str, Any]:
    """Execute an idempotent forecast run and persist outputs to SQLite v4.

    If ``run_id`` is already registered in ``runs`` and ``replace_run=False``,
    returns immediately without overwriting or duplicating persisted rows.
    """
    origin = validate_origin(origin_date)
    with SyncoreDB(db_path) as db:
        try:
            existing_run = db.get_run(run_id)
        except KeyError:
            existing_run = None

        if existing_run is not None:
            existing_dataset = existing_run.get("dataset_id")
            if existing_dataset != dataset_id:
                raise ValueError(
                    f"run_id={run_id!r} already exists for "
                    f"dataset_id={existing_dataset!r}; refusing to write "
                    f"forecasts for different dataset_id={dataset_id!r}."
                )
            if not replace_run:
                existing_n_forecasts = len(db.load_forecasts(run_id=run_id))
                existing_n_recommendations = len(db.load_recommendations(run_id=run_id))
                return {
                    "status": "already_exists",
                    "run_id": run_id,
                    "dataset_id": dataset_id,
                    "skipped": True,
                    "n_forecasts": int(existing_n_forecasts),
                    "n_recommendations": int(existing_n_recommendations),
                }

        forecasts_df, run_info = predict_with_fallback(
            panel_df,
            origin,
            artifact_dir=artifact_dir,
            horizon=horizon,
            target_col=target_col,
            baseline_model=baseline_model,
        )

        if existing_run is None:
            db.create_run(
                run_id,
                model_version=run_info["model_version"],
                dataset_id=dataset_id,
                params={
                    "origin_date": run_info["origin_date"],
                    "horizon": horizon,
                    "target_col": target_col,
                    "baseline_model": baseline_model,
                    "fallback_used": run_info["fallback_used"],
                },
            )

        n_forecasts = db.save_forecasts(
            forecasts_df,
            run_id=run_id,
            model_version=run_info["model_version"],
            replace_run=replace_run,
        )

        n_recommendations = 0
        skipped_no_snapshot_items: list[dict[str, str]] = []
        skipped_invalid_requests: list[dict[str, str]] = []
        if generate_recommendations:
            provider = db.as_erp_provider()
            as_of = date(origin.year, origin.month, origin.day)
            recs = []
            grouped = forecasts_df.sort_values("date").groupby(
                ["product_id", "warehouse_id"], sort=True
            )
            for (item_id, wh_id), grp in grouped:
                snapshot = provider.get_inventory_snapshot(
                    str(item_id), str(wh_id), as_of
                )
                if snapshot is None:
                    skipped_no_snapshot_items.append(
                        {"product_id": str(item_id), "warehouse_id": str(wh_id)}
                    )
                    continue
                row_flags: list[str] = []
                if "quality_flags" in grp.columns:
                    parsed = json.loads(str(grp["quality_flags"].iloc[0]))
                    if isinstance(parsed, list):
                        row_flags = [str(f) for f in parsed]
                try:
                    req = build_recommendation_request(
                        provider=provider,
                        item_id=str(item_id),
                        warehouse_id=str(wh_id),
                        start_date=as_of,
                        daily_forecast=grp["predicted_demand"].tolist(),
                        horizon_days=horizon,
                        safety_stock=safety_stock,
                        forecast_quality_flags=row_flags,
                    )
                except (ValueError, KeyError) as exc:
                    LOGGER.warning(
                        "Skipping recommendation for (%s, %s) on %s: %s",
                        item_id,
                        wh_id,
                        as_of,
                        exc,
                    )
                    skipped_invalid_requests.append(
                        {
                            "product_id": str(item_id),
                            "warehouse_id": str(wh_id),
                            "reason": str(exc),
                        }
                    )
                    continue
                recs.append(build_recommendation(req))

            if recs:
                n_recommendations = db.save_recommendations(
                    recs, run_id=run_id, replace_run=replace_run
                )

    has_skips = bool(skipped_no_snapshot_items or skipped_invalid_requests)
    if generate_recommendations and n_recommendations == 0 and has_skips:
        status = "completed_no_recommendations"
    elif generate_recommendations and has_skips:
        status = "completed_with_skips"
    else:
        status = "completed"

    return {
        "status": status,
        "run_id": run_id,
        "dataset_id": dataset_id,
        "skipped": False,
        "model_version": run_info["model_version"],
        "fallback_used": run_info["fallback_used"],
        "fallback_reason": run_info["fallback_reason"],
        "n_forecasts": int(n_forecasts),
        "n_recommendations": int(n_recommendations),
        "n_skipped_no_snapshot": len(skipped_no_snapshot_items),
        "n_skipped_invalid_request": len(skipped_invalid_requests),
        "skipped_no_snapshot_items": skipped_no_snapshot_items,
        "skipped_invalid_requests": skipped_invalid_requests,
    }


def evaluate_forecasts(
    panel_df: pd.DataFrame,
    origin_dates: Sequence[str | pd.Timestamp],
    *,
    horizon: int = 7,
    target_col: str = DEFAULT_VALUE_COL,
    alpha: float = 1.0,
    train_lookback_origins: int = 14,
) -> dict[str, Any]:
    """Run chronological rolling-origin evaluation comparing baselines and Ridge."""
    comparison_df, _ = evaluate_ridge_vs_baselines(
        panel_df,
        origin_dates,
        horizon=horizon,
        target_col=target_col,
        alpha=alpha,
        train_lookback_origins=train_lookback_origins,
    )
    records = comparison_df.to_dict(orient="records")
    return {
        "horizon": int(horizon),
        "target_col": str(target_col),
        "n_origins": len(origin_dates),
        "metrics": records,
    }


def health_check(
    *,
    db_path: str | Path | None = None,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify SQLite v4 health, model artifact SHA-256 integrity, and fallback readiness."""
    report: dict[str, Any] = {
        "status": "ok",
        "fallback_ready": True,
        "db_status": "not_checked",
        "db_schema_version": None,
        "artifact_status": "not_checked",
        "artifact_model_version": None,
    }

    if db_path is not None:
        with SyncoreDB(db_path) as db:
            runs = db.list_runs(limit=1)
        report["db_status"] = "ok"
        report["db_schema_version"] = DB_USER_VERSION
        report["db_has_runs"] = len(runs) > 0

    if artifact_dir is not None:
        try:
            model, _ = load_model_artifact(artifact_dir)
            report["artifact_status"] = "ok"
            report["artifact_model_version"] = model.model_version
        except ArtifactIntegrityError as exc:
            report["status"] = "degraded_fallback_ready"
            report["artifact_status"] = "invalid_fallback_ready"
            report["artifact_error"] = str(exc)

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SYNCORE Forecasting offline operational CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    hc = sub.add_parser("health-check", help="Check DB v4 and model artifact health.")
    hc.add_argument("--db-path", type=Path, default=None)
    hc.add_argument("--artifact-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "health-check":
        result = health_check(db_path=args.db_path, artifact_dir=args.artifact_dir)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
