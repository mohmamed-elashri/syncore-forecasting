"""Reproducible real-data model benchmark harness for SYNCORE V2.

Evaluates Seasonal Naive, MA7, MA14, MA28, and Pooled Global Ridge on identical
chronological rolling-origin cutoffs, reporting both overall and velocity-tier
segment metrics (Daily and 7-Day Cumulative MAE, WAPE, Forecast Bias).

Guardrails:
- Velocity tiers (fast / medium / intermittent) are computed strictly from
  observations ``<= origin_date`` (zero future leakage).
- Confirmed stockouts are excluded from scoring; ``stockout_flag=pd.NA`` rows
  are retained without coercion.
- Stratified SKU sampling ensures fast, medium, and intermittent movers are all
  represented so model selection never overfits only top-volume SKUs.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from forecasting.backtesting import calculate_metrics  # noqa: E402
from forecasting.baselines import run_all_baselines  # noqa: E402
from forecasting.features import (  # noqa: E402
    DEFAULT_VALUE_COL,
    validate_origin,
    validate_series_frame,
)
from forecasting.schemas import load_sales_parquet  # noqa: E402
from forecasting.training import (  # noqa: E402
    predict_pooled_ridge,
    train_pooled_ridge,
)

SERIES = ["product_id", "warehouse_id"]
FAST_MIN_MEAN = 5.0
MEDIUM_MIN_MEAN = 1.0
SEGMENT_ORDER = ("fast", "medium", "intermittent")


def _classify_velocity_tier(trailing_mean: pd.Series) -> np.ndarray:
    """Partition trailing mean demand into mutually exclusive velocity tiers.

    Exact non-overlapping boundaries:
    - ``fast``: ``>= 5.0``
    - ``medium``: ``>= 1.0 and < 5.0``
    - ``intermittent``: ``< 1.0``
    """
    values = trailing_mean.to_numpy(dtype="float64")
    return np.where(
        values >= FAST_MIN_MEAN,
        "fast",
        np.where(values >= MEDIUM_MIN_MEAN, "medium", "intermittent"),
    )


def assign_velocity_segments(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    *,
    target_col: str = DEFAULT_VALUE_COL,
    lookback_days: int = 28,
) -> pd.DataFrame:
    """Assign deterministic demand-velocity tiers using strictly ``<= origin_date``.

    Mutually exclusive tiers based on trailing mean daily demand over
    ``(origin - lookback_days, origin]`` excluding confirmed stockouts:
    - ``fast``: ``>= 5.0``
    - ``medium``: ``>= 1.0 and < 5.0``
    - ``intermittent``: ``< 1.0`` (or no non-null history)
    """
    origin = validate_origin(origin_date)
    data = validate_series_frame(df, value_col=target_col)
    start = origin - pd.Timedelta(days=lookback_days - 1)
    hist = data[(data["date"] >= start) & (data["date"] <= origin)]

    all_series = (
        data[SERIES].drop_duplicates().sort_values(SERIES).reset_index(drop=True)
    )
    if all_series.empty:
        return pd.DataFrame(columns=[*SERIES, "trailing_mean", "velocity_segment"])

    non_stockout = ~hist["stockout_flag"].fillna(False).astype(bool)
    valid = hist[non_stockout & hist[target_col].notna()]
    means = (
        valid.groupby(SERIES, sort=False)[target_col]
        .mean()
        .rename("trailing_mean")
        .reset_index()
    )
    out = all_series.merge(means, on=SERIES, how="left")
    out["trailing_mean"] = out["trailing_mean"].fillna(0.0).astype("float64")
    out["velocity_segment"] = _classify_velocity_tier(out["trailing_mean"])
    return out


def select_stratified_skus(
    df: pd.DataFrame,
    reference_origin: str | pd.Timestamp,
    *,
    per_segment: int = 20,
    target_col: str = DEFAULT_VALUE_COL,
) -> list[str]:
    """Deterministically select up to ``per_segment`` SKUs from each velocity tier."""
    if per_segment < 1:
        raise ValueError("per_segment must be >= 1.")
    segs = assign_velocity_segments(df, reference_origin, target_col=target_col)
    sku_stats = (
        segs.groupby("product_id", sort=False)
        .agg(
            trailing_mean=("trailing_mean", "mean"),
        )
        .reset_index()
    )
    sku_stats["velocity_segment"] = _classify_velocity_tier(
        sku_stats["trailing_mean"]
    )

    selected: list[str] = []
    for tier in SEGMENT_ORDER:
        tier_df = sku_stats[sku_stats["velocity_segment"] == tier].sort_values(
            ["trailing_mean", "product_id"], ascending=[False, True]
        )
        selected.extend(tier_df["product_id"].head(per_segment).tolist())
    return selected


def _score_frame(
    scorable: pd.DataFrame,
    *,
    eval_origin: pd.Timestamp,
    model_name: str,
    horizon: int,
    segment_label: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if scorable.empty:
        return rows

    daily_m = calculate_metrics(scorable["y_true"], scorable["predicted_demand"])
    rows.append(
        {
            "origin_date": eval_origin,
            "segment": segment_label,
            "evaluation_level": "daily_overall",
            "model": model_name,
            "MAE": daily_m["MAE"],
            "WAPE": daily_m["WAPE"],
            "Forecast_Bias": daily_m["Forecast_Bias"],
            "n_observations": len(scorable),
        }
    )

    cum = (
        scorable.groupby(SERIES, sort=False)
        .agg(
            y_true=("y_true", "sum"),
            predicted_demand=("predicted_demand", "sum"),
            n_days=("horizon_day", "nunique"),
        )
        .reset_index()
    )
    full_cum = cum[cum["n_days"] == horizon]
    if not full_cum.empty:
        cum_m = calculate_metrics(full_cum["y_true"], full_cum["predicted_demand"])
        rows.append(
            {
                "origin_date": eval_origin,
                "segment": segment_label,
                "evaluation_level": "7_day_cumulative",
                "model": model_name,
                "MAE": cum_m["MAE"],
                "WAPE": cum_m["WAPE"],
                "Forecast_Bias": cum_m["Forecast_Bias"],
                "n_observations": len(full_cum),
            }
        )
    return rows


def run_segmented_benchmark(
    df: pd.DataFrame,
    origin_dates: Sequence[str | pd.Timestamp],
    *,
    horizon: int = 7,
    target_col: str = DEFAULT_VALUE_COL,
    alpha: float = 1.0,
    train_lookback_origins: int = 28,
) -> pd.DataFrame:
    """Evaluate baselines and Pooled Global Ridge overall and by velocity segment.

    Aggregates metrics per origin first (mean of MAE/WAPE/Forecast_Bias across
    origins, sum of n_observations), matching ``backtesting.py`` parity.
    """
    validated_origins = sorted({validate_origin(o) for o in origin_dates})
    data = validate_series_frame(df, value_col=target_col)
    available_dates = sorted(pd.to_datetime(data["date"]).dt.normalize().unique())

    actuals = data[[*SERIES, "date", target_col, "stockout_flag"]].rename(
        columns={
            "date": "target_date",
            target_col: "y_true",
            "stockout_flag": "target_stockout_flag",
        }
    )

    per_origin_rows: list[dict[str, Any]] = []

    for eval_origin in validated_origins:
        seg_map = assign_velocity_segments(data, eval_origin, target_col=target_col)[
            [*SERIES, "velocity_segment"]
        ]

        # 1. Baselines on this origin
        base_preds = run_all_baselines(
            data, origin_date=eval_origin, horizon=horizon, target_col=target_col
        )
        # 2. Pooled Global Ridge trained strictly on target_date <= eval_origin
        prior_dates = [
            pd.Timestamp(d) for d in available_dates if pd.Timestamp(d) < eval_origin
        ]
        if prior_dates:
            train_origins = prior_dates[-train_lookback_origins:]
            # Online Retail II densifies each SKU only within its own active
            # span, so restrict Ridge's fold input to series that have a record
            # on every origin in [train_origins..., eval_origin].
            required_origins = [*train_origins, eval_origin]
            origin_counts = (
                data[data["date"].isin(required_origins)]
                .groupby(SERIES, sort=False)["date"]
                .nunique()
            )
            eligible_keys = origin_counts[
                origin_counts == len(required_origins)
            ].index
            if len(eligible_keys) > 0:
                fold_data = data.set_index(SERIES).loc[eligible_keys].reset_index()
                ridge_model = train_pooled_ridge(
                    fold_data,
                    train_origins,
                    horizon=horizon,
                    target_col=target_col,
                    alpha=alpha,
                    max_target_date=eval_origin,
                )
                ridge_preds = predict_pooled_ridge(
                    ridge_model,
                    fold_data,
                    eval_origin,
                    horizon=horizon,
                    target_col=target_col,
                )
                ridge_preds["model"] = "pooled_ridge"
                all_preds = pd.concat([base_preds, ridge_preds], ignore_index=True)
            else:
                all_preds = base_preds
        else:
            all_preds = base_preds

        merged = all_preds.merge(actuals, on=[*SERIES, "target_date"], how="left")
        merged = merged.merge(seg_map, on=SERIES, how="left")
        merged["velocity_segment"] = merged["velocity_segment"].fillna("intermittent")

        not_stockout = ~merged["target_stockout_flag"].fillna(False).astype(bool)
        valid_mask = (
            merged["y_true"].notna()
            & merged["predicted_demand"].notna()
            & not_stockout
        )
        scorable_all = merged[valid_mask].copy()

        for model_name, m_grp in scorable_all.groupby("model", sort=True):
            per_origin_rows.extend(
                _score_frame(
                    m_grp,
                    eval_origin=eval_origin,
                    model_name=str(model_name),
                    horizon=horizon,
                    segment_label="all",
                )
            )
            for seg_name, s_grp in m_grp.groupby("velocity_segment", sort=True):
                per_origin_rows.extend(
                    _score_frame(
                        s_grp,
                        eval_origin=eval_origin,
                        model_name=str(model_name),
                        horizon=horizon,
                        segment_label=str(seg_name),
                    )
                )

    if not per_origin_rows:
        return pd.DataFrame(
            columns=[
                "segment",
                "evaluation_level",
                "model",
                "MAE",
                "WAPE",
                "Forecast_Bias",
                "n_observations",
            ]
        )

    per_origin_df = pd.DataFrame(per_origin_rows)
    return (
        per_origin_df.groupby(
            ["segment", "evaluation_level", "model"], as_index=False
        )
        .agg(
            MAE=("MAE", "mean"),
            WAPE=("WAPE", "mean"),
            Forecast_Bias=("Forecast_Bias", "mean"),
            n_observations=("n_observations", "sum"),
        )
        .sort_values(["segment", "evaluation_level", "WAPE"])
        .reset_index(drop=True)
    )


def default_four_origins(df: pd.DataFrame) -> list[str]:
    """Return 4 spaced rolling origins ending 14 days before the panel max date."""
    max_date = pd.Timestamp(df["date"].max())
    return [
        (max_date - pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
        for offset in (56, 42, 28, 14)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run stratified real-data model benchmark (V2 Step 2A)."
    )
    parser.add_argument(
        "--panel",
        type=Path,
        required=True,
        help="Path to Contract v0.3 daily sales Parquet panel.",
    )
    parser.add_argument(
        "--per-segment",
        type=int,
        default=20,
        help="Max SKUs sampled per velocity segment (fast/medium/intermittent).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=7,
        help="Forecast horizon in days (1..7).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Ridge L2 regularization strength.",
    )
    parser.add_argument(
        "--train-lookback",
        type=int,
        default=28,
        help="Number of prior origins used to train Ridge per fold.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark report.",
    )
    args = parser.parse_args(argv)

    df = load_sales_parquet(args.panel, strict_columns=True)
    origins = default_four_origins(df)
    skus = select_stratified_skus(
        df, origins[0], per_segment=args.per_segment, target_col=DEFAULT_VALUE_COL
    )
    sub = df[df["product_id"].isin(skus)].copy()
    summary = run_segmented_benchmark(
        sub,
        origins,
        horizon=args.horizon,
        target_col=DEFAULT_VALUE_COL,
        alpha=args.alpha,
        train_lookback_origins=args.train_lookback,
    )

    print(f"Panel: {args.panel.name} | SKUs sampled: {len(skus)} | Origins: {origins}")
    print(summary.to_string(index=False))

    if args.json_out is not None:
        payload = {
            "panel": str(args.panel),
            "n_skus_sampled": len(skus),
            "origins": origins,
            "horizon": args.horizon,
            "alpha": args.alpha,
            "train_lookback_origins": args.train_lookback,
            "metrics": summary.to_dict(orient="records"),
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
