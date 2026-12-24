"""Pooled Global Ridge regression training and chronological evaluation (Part B).

Implements the V1 ML model rung on the SYNCORE Model Ladder:
    Seasonal Naive -> MA7/14/28 -> Pooled Global Ridge

Strict guardrails enforced here:
- Direct Multi-Step forecasting (h = 1..7) using features built strictly from
  observations ``<= origin_date`` via ``features_vec``.
- Chronological training splits only: for an evaluation origin ``t``, training
  rows are restricted to ``target_date <= t`` so zero future target information
  can ever leak into the fitted weights.
- Confirmed stockout target rows (``target_stockout_flag == True``) and null
  targets are excluded from training; ``False`` and ``pd.NA`` rows are retained
  without coercing unknown inventory to non-stockout.
- Non-negative demand predictions (clipped at ``0.0``).
- Deterministic cold-start / velocity history classification (<14, 14..59, >=60
  valid historical days).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .backtesting import (
    calculate_metrics,
    rolling_origin_backtest,
)
from .features import (
    DATE_DTYPE,
    DEFAULT_VALUE_COL,
    validate_origin,
    validate_series_frame,
)
from .features_vec import (
    build_direct_features_vectorized,
    expand_to_direct_multi_step,
)

SERIES = ["product_id", "warehouse_id"]

NUMERIC_FEATURES: tuple[str, ...] = (
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_mean_14",
    "numeric_observations_7",
    "numeric_observations_14",
    "horizon_day",
    "target_dayofweek",
    "target_month",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "product_id",
    "warehouse_id",
    "demand_observation",
)

COLD_START_MIN_DAYS = 14
STANDARD_ELIGIBLE_MIN_DAYS = 60


@dataclass
class TrainedRidgeModel:
    """Fitted Pooled Global Ridge pipeline plus provenance metadata."""

    pipeline: Pipeline
    model_version: str
    feature_version: str
    target_col: str
    horizon: int
    alpha: float
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    training_origins: tuple[str, ...]
    n_training_rows: int
    trained_at: str


def _add_known_target_calendar_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add calendar attributes of ``target_date`` (100% known at origin ``t``)."""
    out = frame.copy()
    target_dt = pd.to_datetime(out["target_date"])
    out["target_dayofweek"] = target_dt.dt.day_of_week.astype("float64")
    out["target_month"] = target_dt.dt.month.astype("float64")
    return out


def _prepare_feature_matrix(
    frame: pd.DataFrame,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> pd.DataFrame:
    """Select and normalize model input columns without mutating caller data."""
    enriched = _add_known_target_calendar_columns(frame)
    cols = list(numeric_features) + list(categorical_features)
    X = enriched[cols].copy()
    for col in numeric_features:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    for col in categorical_features:
        X[col] = X[col].astype("object").where(X[col].notna(), "MISSING").astype(str)
    return X


def _build_ridge_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    alpha: float,
) -> Pipeline:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(numeric_features)),
            ("cat", cat_pipe, list(categorical_features)),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("ridge", Ridge(alpha=float(alpha))),
        ]
    )


def classify_series_history(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    *,
    target_col: str = DEFAULT_VALUE_COL,
) -> pd.DataFrame:
    """Classify each ``(product_id, warehouse_id)`` into deterministic history tiers.

    Counts non-null, non-stockout historical observations on ``date <= origin_date``:
    - ``< 14`` days: ``cold_start`` (``is_cold_start=True``, ``low_history=False``)
    - ``14..59`` days: ``low_history`` (``is_cold_start=False``, ``low_history=True``)
    - ``>= 60`` days: ``standard_eligible`` (both flags ``False``)
    """
    origin = validate_origin(origin_date)
    data = validate_series_frame(df, value_col=target_col)
    hist = data[data["date"] <= origin]

    all_series = data[SERIES].drop_duplicates().sort_values(SERIES).reset_index(drop=True)
    if all_series.empty:
        return pd.DataFrame(
            columns=[*SERIES, "valid_history_days", "history_tier", "is_cold_start", "low_history"]
        )

    non_stockout = ~hist["stockout_flag"].fillna(False).astype(bool)
    valid_hist = hist[non_stockout & hist[target_col].notna()]
    counts = (
        valid_hist.groupby(SERIES, sort=False)["date"]
        .nunique()
        .rename("valid_history_days")
        .reset_index()
    )
    result = all_series.merge(counts, on=SERIES, how="left")
    result["valid_history_days"] = result["valid_history_days"].fillna(0).astype("int64")
    result["is_cold_start"] = result["valid_history_days"] < COLD_START_MIN_DAYS
    result["low_history"] = (
        (result["valid_history_days"] >= COLD_START_MIN_DAYS)
        & (result["valid_history_days"] < STANDARD_ELIGIBLE_MIN_DAYS)
    )
    result["history_tier"] = np.where(
        result["is_cold_start"],
        "cold_start",
        np.where(result["low_history"], "low_history", "standard_eligible"),
    )
    return result


def train_pooled_ridge(
    df: pd.DataFrame,
    train_origins: Sequence[str | pd.Timestamp],
    *,
    horizon: int = 7,
    target_col: str = DEFAULT_VALUE_COL,
    alpha: float = 1.0,
    model_version: str = "pooled-ridge-v1",
    feature_version: str = "direct-v1",
    max_target_date: str | pd.Timestamp | None = None,
) -> TrainedRidgeModel:
    """Fit a Pooled Global Ridge regressor on direct multi-step features.

    When ``max_target_date`` is provided, only rows with
    ``target_date <= max_target_date`` are used for training so evaluation
    cutoffs remain strictly leak-free.
    """
    if not 1 <= horizon <= 7:
        raise ValueError("horizon must be between 1 and 7.")
    if alpha <= 0:
        raise ValueError("alpha must be > 0.")
    if len(train_origins) == 0:
        raise ValueError("train_origins must be a non-empty sequence.")

    validated_origins = sorted({validate_origin(o) for o in train_origins})
    cutoff = None if max_target_date is None else validate_origin(max_target_date)

    # Slice history to <= cutoff when a hard ceiling is specified so no future
    # data can touch feature or target construction.
    panel = df.copy()
    if cutoff is not None:
        panel_dates = pd.to_datetime(panel["date"], errors="coerce").dt.normalize()
        panel = panel[panel_dates <= cutoff].copy()

    features = build_direct_features_vectorized(
        panel,
        validated_origins,
        value_col=target_col,
        require_origin_record=False,
    )
    expanded = expand_to_direct_multi_step(
        features,
        horizon=horizon,
        targets=panel,
        target_col=target_col,
    )
    if expanded.empty:
        raise ValueError("No training rows could be constructed from train_origins.")

    if cutoff is not None:
        expanded = expanded[expanded["target_date"] <= cutoff].copy()

    # Keep rows with a non-null target and exclude confirmed stockouts only.
    not_stockout = ~expanded["target_stockout_flag"].fillna(False).astype(bool)
    trainable = expanded[
        expanded["target_available"] & expanded["target_value"].notna() & not_stockout
    ].copy()
    if trainable.empty:
        raise ValueError(
            "No trainable rows available after excluding missing targets and confirmed stockouts."
        )

    X_train = _prepare_feature_matrix(
        trainable, NUMERIC_FEATURES, CATEGORICAL_FEATURES
    )
    y_train = trainable["target_value"].to_numpy(dtype=np.float64)

    pipeline = _build_ridge_pipeline(
        NUMERIC_FEATURES, CATEGORICAL_FEATURES, alpha=alpha
    )
    pipeline.fit(X_train, y_train)

    return TrainedRidgeModel(
        pipeline=pipeline,
        model_version=str(model_version),
        feature_version=str(feature_version),
        target_col=str(target_col),
        horizon=int(horizon),
        alpha=float(alpha),
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        training_origins=tuple(o.strftime("%Y-%m-%d") for o in validated_origins),
        n_training_rows=len(trainable),
        trained_at=datetime.now(UTC).isoformat(),
    )


def predict_pooled_ridge(
    model: TrainedRidgeModel,
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    *,
    horizon: int | None = None,
    target_col: str | None = None,
) -> pd.DataFrame:
    """Generate non-negative direct multi-step predictions for ``origin_date``."""
    origin = validate_origin(origin_date)
    effective_horizon = model.horizon if horizon is None else int(horizon)
    effective_target_col = model.target_col if target_col is None else str(target_col)
    if not 1 <= effective_horizon <= 7:
        raise ValueError("horizon must be between 1 and 7.")

    # Strict anti-leakage guard: drop any rows strictly after origin_date
    # before computing features.
    panel = df.copy()
    panel_dates = pd.to_datetime(panel["date"], errors="coerce").dt.normalize()
    panel = panel[panel_dates <= origin].copy()

    features = build_direct_features_vectorized(
        panel,
        [origin],
        value_col=effective_target_col,
        require_origin_record=False,
    )
    expanded = expand_to_direct_multi_step(
        features, horizon=effective_horizon, target_col=effective_target_col
    )
    if expanded.empty:
        return pd.DataFrame(
            {
                "product_id": pd.Series(dtype="string"),
                "warehouse_id": pd.Series(dtype="string"),
                "origin_date": pd.Series(dtype=DATE_DTYPE),
                "target_date": pd.Series(dtype=DATE_DTYPE),
                "horizon_day": pd.Series(dtype="int64"),
                "predicted_demand": pd.Series(dtype="float64"),
            }
        )

    X_infer = _prepare_feature_matrix(
        expanded, model.numeric_features, model.categorical_features
    )
    raw_preds = np.asarray(model.pipeline.predict(X_infer), dtype=np.float64)
    if not np.isfinite(raw_preds).all():
        n_bad = int((~np.isfinite(raw_preds)).sum())
        raise ValueError(
            f"Pooled Ridge produced {n_bad} non-finite prediction(s); "
            "refusing to emit silent zero demand."
        )
    clipped = np.clip(raw_preds, 0.0, None)

    out = expanded[
        ["product_id", "warehouse_id", "origin_date", "target_date", "horizon_day"]
    ].copy()
    out["predicted_demand"] = clipped
    return out.reset_index(drop=True)


def evaluate_ridge_vs_baselines(
    df: pd.DataFrame,
    origin_dates: Sequence[str | pd.Timestamp],
    *,
    horizon: int = 7,
    target_col: str = DEFAULT_VALUE_COL,
    alpha: float = 1.0,
    train_lookback_origins: int = 14,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Benchmark Pooled Global Ridge against baselines on identical rolling origins.

    For each evaluation origin ``t``, Ridge is trained strictly on prior origins
    whose target dates are ``<= t`` (chronological expanding/rolling window,
    never random split).
    """
    if train_lookback_origins < 1:
        raise ValueError("train_lookback_origins must be >= 1.")

    baseline_metrics = rolling_origin_backtest(
        df,
        origin_dates,
        horizon=horizon,
        target_col=target_col,
    )

    validated_origins = sorted({validate_origin(o) for o in origin_dates})
    data = validate_series_frame(df, value_col=target_col)
    available_dates = sorted(pd.to_datetime(data["date"]).dt.normalize().unique())

    fold_frames: list[pd.DataFrame] = []
    ridge_per_origin_rows: list[dict[str, object]] = []
    for eval_origin in validated_origins:
        # Candidate training origins must have target_date <= eval_origin for at
        # least horizon=1 (strictly < eval_origin).
        prior_dates = [
            pd.Timestamp(d) for d in available_dates if pd.Timestamp(d) < eval_origin
        ]
        if not prior_dates:
            continue
        selected_train_origins = prior_dates[-train_lookback_origins:]
        model = train_pooled_ridge(
            df,
            selected_train_origins,
            horizon=horizon,
            target_col=target_col,
            alpha=alpha,
            max_target_date=eval_origin,
        )
        preds = predict_pooled_ridge(
            model, df, eval_origin, horizon=horizon, target_col=target_col
        )
        # Attach actuals strictly for scoring (never used during prediction).
        actuals = data[[*SERIES, "date", target_col, "stockout_flag"]].rename(
            columns={
                "date": "target_date",
                target_col: "y_true",
                "stockout_flag": "target_stockout_flag",
            }
        )
        merged = preds.merge(actuals, on=[*SERIES, "target_date"], how="left")
        not_stockout = ~merged["target_stockout_flag"].fillna(False).astype(bool)
        scorable = merged[merged["y_true"].notna() & not_stockout].copy()
        if not scorable.empty:
            fold_frames.append(scorable)
            daily_m = calculate_metrics(
                scorable["y_true"], scorable["predicted_demand"]
            )
            ridge_per_origin_rows.append(
                {
                    "origin_date": eval_origin,
                    "evaluation_level": "daily_overall",
                    "model": "pooled_ridge",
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
                cum_m = calculate_metrics(
                    full_cum["y_true"], full_cum["predicted_demand"]
                )
                ridge_per_origin_rows.append(
                    {
                        "origin_date": eval_origin,
                        "evaluation_level": "7_day_cumulative",
                        "model": "pooled_ridge",
                        "MAE": cum_m["MAE"],
                        "WAPE": cum_m["WAPE"],
                        "Forecast_Bias": cum_m["Forecast_Bias"],
                        "n_observations": len(full_cum),
                    }
                )

    def _aggregate_per_origin_metrics(per_origin: pd.DataFrame) -> pd.DataFrame:
        if per_origin.empty:
            return pd.DataFrame(
                columns=[
                    "evaluation_level",
                    "model",
                    "MAE",
                    "WAPE",
                    "Forecast_Bias",
                    "n_observations",
                ]
            )
        return (
            per_origin[
                per_origin["evaluation_level"].isin(
                    ["daily_overall", "7_day_cumulative"]
                )
            ]
            .groupby(["evaluation_level", "model"], as_index=False)
            .agg(
                MAE=("MAE", "mean"),
                WAPE=("WAPE", "mean"),
                Forecast_Bias=("Forecast_Bias", "mean"),
                n_observations=("n_observations", "sum"),
            )
        )

    if fold_frames:
        ridge_eval = pd.concat(fold_frames, ignore_index=True)
        ridge_summary = _aggregate_per_origin_metrics(
            pd.DataFrame(ridge_per_origin_rows)
        )
    else:
        ridge_eval = pd.DataFrame(
            columns=[*SERIES, "origin_date", "target_date", "horizon_day", "predicted_demand", "y_true"]
        )
        ridge_summary = _aggregate_per_origin_metrics(pd.DataFrame())

    baseline_overall = _aggregate_per_origin_metrics(baseline_metrics)

    comparison = pd.concat([baseline_overall, ridge_summary], ignore_index=True)
    return comparison, ridge_eval
