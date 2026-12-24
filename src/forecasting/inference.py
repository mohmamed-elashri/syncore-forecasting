"""Model artifact persistence (SHA-256) and fail-safe inference with baseline fallback.

Implements Playbook Section 9.2 reliability guardrails:
- Model weights are persisted alongside ``metadata.json`` containing the
  exact SHA-256 hex digest of the serialized model file.
- Every load recomputes SHA-256 and verifies integrity before deserialization.
- Any missing artifact, corrupted weight file, checksum mismatch, or runtime
  inference error logs a warning and falls back automatically to ``ma14``
  (with ``seasonal_naive`` / ``0.0`` secondary fallback), tagging every row
  with ``fallback_to_baseline`` in ``quality_flags``.
- Outputs are validated against ``FORECAST_OUTPUT_SCHEMA``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .baselines import run_all_baselines
from .features import DEFAULT_VALUE_COL, validate_origin
from .schemas import validate_forecast_df
from .training import (
    TrainedRidgeModel,
    classify_series_history,
    predict_pooled_ridge,
)

LOGGER = logging.getLogger(__name__)

MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"
SUPPORTED_FEATURE_VERSIONS: tuple[str, ...] = ("direct-v1",)
SUPPORTED_TARGET_TRANSFORMS: tuple[str, ...] = ("none",)
VALID_BASELINE_FALLBACK_MODELS: tuple[str, ...] = (
    "ma14",
    "ma28",
    "ma7",
    "seasonal_naive",
)


class ArtifactIntegrityError(ValueError):
    """Raised when a model artifact is missing, unreadable, or fails SHA-256 check."""


def compute_file_sha256(path: str | Path) -> str:
    """Return lowercase hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model_artifact(
    model: TrainedRidgeModel,
    artifact_dir: str | Path,
) -> dict[str, Any]:
    """Persist ``model`` and a SHA-256-verified ``metadata.json`` into ``artifact_dir``."""
    target_dir = Path(artifact_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / MODEL_FILENAME
    meta_path = target_dir / METADATA_FILENAME

    tmp_model = target_dir / f".{MODEL_FILENAME}.tmp"
    joblib.dump(model, tmp_model)
    tmp_model.replace(model_path)

    sha256_hex = compute_file_sha256(model_path)
    metadata: dict[str, Any] = {
        "model_version": model.model_version,
        "feature_version": model.feature_version,
        "target_col": model.target_col,
        "horizon": model.horizon,
        "alpha": model.alpha,
        "numeric_features": list(model.numeric_features),
        "categorical_features": list(model.categorical_features),
        "training_origins": list(model.training_origins),
        "n_training_rows": model.n_training_rows,
        "trained_at": model.trained_at,
        "model_filename": MODEL_FILENAME,
        "sha256": sha256_hex,
    }

    tmp_meta = target_dir / f".{METADATA_FILENAME}.tmp"
    tmp_meta.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    tmp_meta.replace(meta_path)
    return metadata


def load_model_artifact(
    artifact_dir: str | Path,
) -> tuple[TrainedRidgeModel, dict[str, Any]]:
    """Verify SHA-256 checksum and load ``TrainedRidgeModel`` from ``artifact_dir``."""
    target_dir = Path(artifact_dir)
    meta_path = target_dir / METADATA_FILENAME
    if not meta_path.is_file():
        raise ArtifactIntegrityError(f"Missing artifact metadata: {meta_path}")

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactIntegrityError(
            f"Corrupted artifact metadata at {meta_path}: {exc}"
        ) from exc

    expected_sha = metadata.get("sha256")
    model_filename = metadata.get("model_filename", MODEL_FILENAME)
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ArtifactIntegrityError(
            f"Invalid or missing sha256 field in {meta_path}."
        )

    model_path = target_dir / model_filename
    if not model_path.is_file():
        raise ArtifactIntegrityError(f"Missing model weight file: {model_path}")

    actual_sha = compute_file_sha256(model_path)
    if not hmac.compare_digest(actual_sha, expected_sha.lower()):
        raise ArtifactIntegrityError(
            f"SHA-256 mismatch for {model_path}: expected {expected_sha}, got {actual_sha}."
        )

    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise ArtifactIntegrityError(
            f"Failed to deserialize model at {model_path}: {exc}"
        ) from exc

    if not isinstance(model, TrainedRidgeModel):
        raise ArtifactIntegrityError(
            f"Unexpected artifact type {type(model).__name__}; expected TrainedRidgeModel."
        )

    meta_feature_version = metadata.get("feature_version")
    if meta_feature_version != model.feature_version:
        raise ArtifactIntegrityError(
            f"Artifact feature_version mismatch: metadata={meta_feature_version!r}, "
            f"model={model.feature_version!r}."
        )
    if model.feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise ArtifactIntegrityError(
            f"Unsupported artifact feature_version={model.feature_version!r}; "
            f"supported={SUPPORTED_FEATURE_VERSIONS}."
        )

    meta_transform = metadata.get("target_transform", "none")
    model_transform = getattr(model, "target_transform", "none")
    if meta_transform is None:
        meta_transform = "none"
    if model_transform is None:
        model_transform = "none"
    if meta_transform != model_transform:
        raise ArtifactIntegrityError(
            f"Artifact target_transform mismatch: metadata={meta_transform!r}, "
            f"model={model_transform!r}."
        )
    if meta_transform not in SUPPORTED_TARGET_TRANSFORMS:
        raise ArtifactIntegrityError(
            f"Unsupported artifact target_transform={meta_transform!r}; "
            f"supported={SUPPORTED_TARGET_TRANSFORMS}."
        )

    return model, metadata


def _baseline_fallback_predictions(
    df: pd.DataFrame,
    origin_date: pd.Timestamp,
    *,
    horizon: int,
    target_col: str,
    baseline_model: str = "ma14",
) -> pd.DataFrame:
    """Generate baseline forecasts (default MA14, falling back to Seasonal Naive then 0.0)."""
    if baseline_model not in VALID_BASELINE_FALLBACK_MODELS:
        raise ValueError(
            f"Unsupported baseline_model={baseline_model!r}; "
            f"expected one of {VALID_BASELINE_FALLBACK_MODELS}."
        )
    raw = run_all_baselines(
        df,
        origin_date=origin_date,
        horizon=horizon,
        target_col=target_col,
    )
    if raw.empty:
        return pd.DataFrame(
            columns=["product_id", "warehouse_id", "target_date", "predicted_demand"]
        )

    primary = raw[raw["model"] == baseline_model][
        ["product_id", "warehouse_id", "target_date", "predicted_demand"]
    ].rename(columns={"predicted_demand": "pred_primary"})
    snaive = raw[raw["model"] == "seasonal_naive"][
        ["product_id", "warehouse_id", "target_date", "predicted_demand"]
    ].rename(columns={"predicted_demand": "pred_snaive"})

    merged = primary.merge(
        snaive, on=["product_id", "warehouse_id", "target_date"], how="outer"
    )
    chosen = merged["pred_primary"].combine_first(merged["pred_snaive"]).fillna(0.0)
    merged["predicted_demand"] = np.clip(chosen.to_numpy(dtype=np.float64), 0.0, None)
    return merged[
        ["product_id", "warehouse_id", "target_date", "predicted_demand"]
    ].reset_index(drop=True)


def predict_with_fallback(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    *,
    artifact_dir: str | Path | None = None,
    horizon: int = 7,
    target_col: str = DEFAULT_VALUE_COL,
    default_reorder_point: float = 0.0,
    baseline_model: str = "ma14",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run verified Ridge inference or fall back automatically to ``baseline_model``.

    Returns ``(validated_forecast_df, run_info)`` where ``validated_forecast_df``
    conforms to ``FORECAST_OUTPUT_SCHEMA`` and carries ``model_version``,
    ``generated_at``, and JSON-encoded ``quality_flags`` metadata columns.
    """
    origin = validate_origin(origin_date)
    if not 1 <= horizon <= 7:
        raise ValueError("horizon must be between 1 and 7.")
    if baseline_model not in VALID_BASELINE_FALLBACK_MODELS:
        raise ValueError(
            f"Unsupported baseline_model={baseline_model!r}; "
            f"expected one of {VALID_BASELINE_FALLBACK_MODELS}."
        )

    fallback_used = False
    fallback_reason: str | None = None
    model_version = f"fallback-{baseline_model}"

    if artifact_dir is None:
        fallback_used = True
        fallback_reason = "no_artifact_dir_provided"
        preds = _baseline_fallback_predictions(
            df,
            origin,
            horizon=horizon,
            target_col=target_col,
            baseline_model=baseline_model,
        )
    else:
        try:
            model, _ = load_model_artifact(artifact_dir)
            preds = predict_pooled_ridge(
                model,
                df,
                origin,
                horizon=horizon,
                target_col=target_col,
            )
            model_version = model.model_version
        except Exception as exc:
            LOGGER.warning(
                "Falling back to baseline %s due to artifact/inference failure: %s",
                baseline_model.upper(),
                exc,
            )
            fallback_used = True
            fallback_reason = str(exc)
            preds = _baseline_fallback_predictions(
                df,
                origin,
                horizon=horizon,
                target_col=target_col,
                baseline_model=baseline_model,
            )

    if preds.empty:
        raise ValueError(
            f"No forecast rows generated for origin_date={origin.date().isoformat()}."
        )

    tiers = classify_series_history(df, origin, target_col=target_col)
    merged = preds.merge(
        tiers[["product_id", "warehouse_id", "is_cold_start", "low_history"]],
        on=["product_id", "warehouse_id"],
        how="left",
    )
    merged["is_cold_start"] = merged["is_cold_start"].fillna(True).astype(bool)
    merged["low_history"] = merged["low_history"].fillna(False).astype(bool)

    flags_col: list[str] = []
    for is_cold, is_low in zip(
        merged["is_cold_start"], merged["low_history"], strict=True
    ):
        row_flags: list[str] = []
        if is_cold:
            row_flags.append("is_cold_start")
        if is_low:
            row_flags.append("low_history")
        if fallback_used:
            row_flags.append("fallback_to_baseline")
        flags_col.append(json.dumps(row_flags))

    generated_at = datetime.now(UTC).isoformat()
    pred_vals = np.clip(
        merged["predicted_demand"].to_numpy(dtype=np.float64), 0.0, None
    )

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(merged["target_date"]),
            "product_id": merged["product_id"].astype("string"),
            "warehouse_id": merged["warehouse_id"].astype("string"),
            "predicted_demand": pred_vals,
            "lower_bound": pred_vals,
            "upper_bound": pred_vals,
            "reorder_point": np.full(len(pred_vals), float(default_reorder_point)),
            "is_anomaly": np.zeros(len(pred_vals), dtype=bool),
            "model_version": [model_version] * len(pred_vals),
            "generated_at": [generated_at] * len(pred_vals),
            "quality_flags": flags_col,
        }
    )

    validated = validate_forecast_df(out, strict_columns=False)
    info = {
        "origin_date": origin.strftime("%Y-%m-%d"),
        "horizon": int(horizon),
        "target_col": str(target_col),
        "model_version": model_version,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "n_rows": len(validated),
        "generated_at": generated_at,
    }
    return validated, info
