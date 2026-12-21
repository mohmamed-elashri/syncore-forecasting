
from __future__ import annotations

import pandas as pd

from .baselines import run_all_baselines


def calculate_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict:
    """Calculate MAE, WAPE and Forecast Bias."""

    actual = pd.Series(actual, dtype="float64")
    predicted = pd.Series(predicted, dtype="float64")

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted must have equal lengths.")

    if actual.empty:
        raise ValueError("Cannot calculate metrics on empty data.")

    if actual.isna().any() or predicted.isna().any():
        raise ValueError("Metrics cannot contain null values.")

    errors = predicted - actual
    denominator = actual.abs().sum()

    mae = errors.abs().mean()

    if denominator == 0:
        wape = float("nan")
        bias = float("nan")
    else:
        wape = errors.abs().sum() / denominator
        bias = errors.sum() / denominator

    return {
        "MAE": float(mae),
        "WAPE": float(wape),
        "Forecast_Bias": float(bias),
    }


def rolling_origin_backtest(
    df: pd.DataFrame,
    origin_dates: list[str],
    horizon: int = 7,
) -> pd.DataFrame:
    """
    Evaluate baseline models on four chronological rolling origins.

    Daily metrics:
        Overall pooled metrics and metrics for each horizon day.

    Cumulative metrics:
        Aggregate 7-day demand per product and warehouse.
        Only complete, valid 7-day series are included.
    """

    if len(origin_dates) != 4:
        raise ValueError("Exactly 4 rolling-origin dates are required.")

    if horizon != 7:
        raise ValueError("V1 backtesting requires a 7-day horizon.")

    origins = sorted(pd.to_datetime(origin_dates))

    if len(set(origins)) != 4:
        raise ValueError("Origin dates must be unique.")

    required = [
        "date",
        "product_id",
        "warehouse_id",
        "net_sales_qty",
        "stockout_flag",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])

    if data.duplicated(
        ["date", "product_id", "warehouse_id"]
    ).any():
        raise ValueError("Duplicate date/product/warehouse rows found.")

    all_results = []

    for origin in origins:

        forecasts = run_all_baselines(
            data,
            origin_date=origin,
            horizon=horizon,
        )

        actuals = data[
            (data["date"] > origin)
            & (data["date"] <= origin + pd.Timedelta(days=horizon))
            & (data["stockout_flag"] == False)
        ][
            [
                "date",
                "product_id",
                "warehouse_id",
                "net_sales_qty",
            ]
        ].rename(
            columns={
                "date": "target_date",
                "net_sales_qty": "actual_demand",
            }
        )

        evaluated = forecasts.merge(
            actuals,
            on=["target_date", "product_id", "warehouse_id"],
            how="inner",
            validate="many_to_one",
        )

        evaluated = evaluated.dropna(
            subset=["predicted_demand", "actual_demand"]
        )

        if evaluated.empty:
            continue

        # Daily pooled metrics across the seven forecast days.
        for model, group in evaluated.groupby("model"):

            metrics = calculate_metrics(
                group["actual_demand"],
                group["predicted_demand"],
            )

            all_results.append({
                "origin_date": origin,
                "model": model,
                "evaluation_level": "daily_overall",
                "horizon_day": None,
                "n_observations": len(group),
                **metrics,
            })

            # Separate metrics for each forecast horizon.
            for day, day_group in group.groupby("horizon_day"):

                day_metrics = calculate_metrics(
                    day_group["actual_demand"],
                    day_group["predicted_demand"],
                )

                all_results.append({
                    "origin_date": origin,
                    "model": model,
                    "evaluation_level": "daily_by_horizon",
                    "horizon_day": int(day),
                    "n_observations": len(day_group),
                    **day_metrics,
                })

        # 7-day cumulative metrics.
        # A product/warehouse must have all seven valid actual days.
        complete = evaluated.groupby(
            ["model", "product_id", "warehouse_id"]
        ).filter(
            lambda group: (
                group["horizon_day"].nunique() == 7
                and len(group) == 7
            )
        )

        cumulative = (
            complete.groupby(
                ["model", "product_id", "warehouse_id"],
                as_index=False,
            )
            .agg(
                actual_demand=("actual_demand", "sum"),
                predicted_demand=("predicted_demand", "sum"),
            )
        )

        for model, group in cumulative.groupby("model"):

            metrics = calculate_metrics(
                group["actual_demand"],
                group["predicted_demand"],
            )

            all_results.append({
                "origin_date": origin,
                "model": model,
                "evaluation_level": "7_day_cumulative",
                "horizon_day": None,
                "n_observations": len(group),
                **metrics,
            })

    return pd.DataFrame(all_results)

