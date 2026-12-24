"""Pooled Global Ridge regression training and chronological evaluation (Part B).

Implements the ML model rung on the SYNCORE Model Ladder:
    Seasonal Naive -> MA7/14/28 -> Pooled Global Ridge (V2 log1p + enriched features)

Strict guardrails enforced here:
- Direct Multi-Step forecasting (h = 1..7) using features built strictly from
  observations ``<= origin_date``.
- Chronological training splits only: for an evaluation origin ``t``, training
  rows are restricted to ``target_date <= t`` so zero future target information
  can ever leak into the fitted weights.
- Confirmed stockout target rows (``target_stockout_flag == True``) and null
  targets are excluded from training; ``False`` and ``pd.NA`` rows are retained
  without coercing unknown inventory to non-stockout.
- Optional ``target_transform="log1p"`` (default in V2) applies ``log1p`` to
  demand targets and demand-scale features with ``expm1`` inverse at inference,
  preventing high-volume fast movers from dominating L2 loss over medium and
  intermittent SKUs.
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

DEMAND_SCALE_FEATURES: tuple[str, ...] = (
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_14",
    "same_dow_mean_28",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    *DEMAND_SCALE_FEATURES,
    "nonzero_ratio_28",
    "numeric_observations_7",
    "numeric_observations_14",
    "price_ratio_vs_28d",
    "target_month",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "product_id",
    "warehouse_id",
    "demand_observation",
    "horizon_day",
    "target_dayofweek",
)

VALID_TARGET_TRANSFORMS = ("log1p", "none")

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
    target_transform: str = "log1p"


def _attach_v2_origin_and_seasonal_features(
    expanded: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    target_col: str,
) -> pd.DataFrame:
    """Attach strictly leak-free (``<= origin_date``) V2 demand & price features.

    Adds:
    - Origin-level features: ``lag_14``, ``lag_28``, ``rolling_mean_28``,
      ``rolling_std_14``, ``nonzero_ratio_28``, ``price_ratio_vs_28d``.
    - Target-aligned past seasonal feature: ``same_dow_mean_28`` (mean of
      ``target_date - {7, 14, 21, 28}d``, all strictly ``<= origin_date`` for
      ``h in 1..7``).
    - Known target calendar features: ``target_dayofweek``, ``target_month``.
    """
    out = expanded.copy()
    target_dt = pd.to_datetime(out["target_date"])
    out["target_dayofweek"] = target_dt.dt.day_of_week.astype(int).astype(str)
    out["target_month"] = target_dt.dt.month.astype("float64")

    data = validate_series_frame(panel, value_col=target_col)
    data = data.sort_values([*SERIES, "date"]).reset_index(drop=True)
    stockout = data["stockout_flag"].fillna(False).astype(bool)
    usable = data[target_col].astype("float64").mask(stockout)

    # Build a dense per-series calendar lookup on panel dates <= max(origin_date)
    # so calendar lags (14d, 28d) and rolling windows match exact calendar days.
    max_origin = pd.Timestamp(out["origin_date"].max())
    min_date = pd.Timestamp(data["date"].min())
    cal_dates = pd.date_range(min_date, max_origin, freq="D")

    data_hist = data[data["date"] <= max_origin].copy()
    data_hist["__usable"] = usable.loc[data_hist.index]
    has_price = "unit_price" in data_hist.columns
    if has_price:
        # Exclude zero-sales densified rows from 28-day price baseline stats.
        raw_price = pd.to_numeric(
            data_hist["unit_price"], errors="coerce"
        ).astype("float64")
        pos_sales = data_hist[target_col].fillna(0.0) > 0.0
        data_hist["__price_at_t"] = raw_price
        data_hist["__pos_price"] = raw_price.where(pos_sales)

    origin_frames: list[pd.DataFrame] = []
    dow_lookup_frames: list[pd.DataFrame] = []
    needed_origins = pd.DatetimeIndex(out["origin_date"].drop_duplicates().sort_values())

    for (pid, wid), grp in data_hist.groupby(SERIES, sort=False):
        s_idx = grp.set_index("date")
        s_usable = s_idx["__usable"].reindex(cal_dates)

        lag_14 = s_usable.shift(14)
        lag_28 = s_usable.shift(28)
        rm_28 = s_usable.rolling(28, min_periods=1).mean()
        rstd_14 = s_usable.rolling(14, min_periods=2).std().fillna(0.0)
        nz_28 = (s_usable > 0.0).where(s_usable.notna()).rolling(28, min_periods=1).mean()

        if has_price:
            p_at_t = s_idx["__price_at_t"].reindex(cal_dates).ffill()
            p_pos = s_idx["__pos_price"].reindex(cal_dates)
            p_base = p_pos.rolling(28, min_periods=1).mean().ffill()
            price_ratio = (p_at_t / p_base.replace(0.0, np.nan)).fillna(1.0)
        else:
            price_ratio = pd.Series(1.0, index=cal_dates, dtype="float64")

        orig_df = pd.DataFrame(
            {
                "product_id": pid,
                "warehouse_id": wid,
                "origin_date": needed_origins,
                "lag_14": lag_14.reindex(needed_origins).to_numpy(dtype="float64"),
                "lag_28": lag_28.reindex(needed_origins).to_numpy(dtype="float64"),
                "rolling_mean_28": rm_28.reindex(needed_origins).to_numpy(dtype="float64"),
                "rolling_std_14": rstd_14.reindex(needed_origins).to_numpy(dtype="float64"),
                "nonzero_ratio_28": nz_28.reindex(needed_origins).to_numpy(dtype="float64"),
                "price_ratio_vs_28d": price_ratio.reindex(needed_origins).to_numpy(
                    dtype="float64"
                ),
            }
        )
        origin_frames.append(orig_df)

        # Past 4 occurrences of the same weekday: for any target_date = origin + h
        # (h in 1..7), d_ref = target_date - 7d <= origin_date ALWAYS.
        dow_stack = pd.concat(
            [s_usable.shift(0), s_usable.shift(7), s_usable.shift(14), s_usable.shift(21)],
            axis=1,
        )
        same_dow_28 = dow_stack.mean(axis=1)
        dow_df = pd.DataFrame(
            {
                "product_id": pid,
                "warehouse_id": wid,
                "__dow_ref_date": cal_dates,
                "same_dow_mean_28": same_dow_28.to_numpy(dtype="float64"),
            }
        )
        dow_lookup_frames.append(dow_df)

    if origin_frames:
        orig_all = pd.concat(origin_frames, ignore_index=True)
        orig_all["product_id"] = orig_all["product_id"].astype("string")
        orig_all["warehouse_id"] = orig_all["warehouse_id"].astype("string")
        orig_all["origin_date"] = orig_all["origin_date"].astype(DATE_DTYPE)
        out = out.merge(orig_all, on=[*SERIES, "origin_date"], how="left")
    else:
        for col in (
            "lag_14",
            "lag_28",
            "rolling_mean_28",
            "rolling_std_14",
            "nonzero_ratio_28",
            "price_ratio_vs_28d",
        ):
            out[col] = np.nan

    out["__dow_ref_date"] = (
        pd.to_datetime(out["target_date"]) - pd.Timedelta(days=7)
    ).astype(DATE_DTYPE)
    if dow_lookup_frames:
        dow_all = pd.concat(dow_lookup_frames, ignore_index=True)
        dow_all["product_id"] = dow_all["product_id"].astype("string")
        dow_all["warehouse_id"] = dow_all["warehouse_id"].astype("string")
        dow_all["__dow_ref_date"] = dow_all["__dow_ref_date"].astype(DATE_DTYPE)
        out = out.merge(dow_all, on=[*SERIES, "__dow_ref_date"], how="left")
    else:
        out["same_dow_mean_28"] = np.nan

    out = out.drop(columns=["__dow_ref_date"])
    return out


def _prepare_feature_matrix(
    frame: pd.DataFrame,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    target_transform: str = "log1p",
) -> pd.DataFrame:
    """Select and normalize model input columns without mutating caller data."""
    cols = [*list(numeric_features), *list(categorical_features)]
    X = frame[cols].copy()
    log_cols = set(DEMAND_SCALE_FEATURES) if target_transform == "log1p" else set()
    for col in numeric_features:
        vals = pd.to_numeric(X[col], errors="coerce").astype("float64")
        if col in log_cols:
            vals = np.log1p(np.clip(vals, 0.0, None))
        X[col] = vals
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
    alpha: float = 10.0,
    target_transform: str = "log1p",
    model_version: str = "pooled-ridge-v2",
    feature_version: str = "direct-v2",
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
    if target_transform not in VALID_TARGET_TRANSFORMS:
        raise ValueError(
            f"target_transform must be one of {VALID_TARGET_TRANSFORMS}, got {target_transform!r}."
        )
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
        panel, validated_origins, value_col=target_col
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

    trainable = _attach_v2_origin_and_seasonal_features(
        trainable, panel, target_col=target_col
    )
    X_train = _prepare_feature_matrix(
        trainable,
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        target_transform=target_transform,
    )
    y_raw = trainable["target_value"].to_numpy(dtype=np.float64)
    y_train = (
        np.log1p(np.clip(y_raw, 0.0, None))
        if target_transform == "log1p"
        else y_raw
    )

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
        target_transform=target_transform,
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
        panel, [origin], value_col=effective_target_col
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

    enriched = _attach_v2_origin_and_seasonal_features(
        expanded, panel, target_col=effective_target_col
    )
    X_infer = _prepare_feature_matrix(
        enriched,
        model.numeric_features,
        model.categorical_features,
        target_transform=model.target_transform,
    )
    raw_preds = np.asarray(model.pipeline.predict(X_infer), dtype=np.float64)
    if model.target_transform == "log1p":
        # Guard against extreme numerical overflow before expm1.
        safe_log = np.clip(np.where(np.isfinite(raw_preds), raw_preds, 0.0), 0.0, 20.0)
        preds = np.expm1(safe_log)
    else:
        preds = np.where(np.isfinite(raw_preds), raw_preds, 0.0)
    clipped = np.clip(preds, 0.0, None)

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
    alpha: float = 10.0,
    target_transform: str = "log1p",
    train_lookback_origins: int = 28,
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
            target_transform=target_transform,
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
