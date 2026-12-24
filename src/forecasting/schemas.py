"""SYNCORE data contract v0.3 (shared by Part A and Part B).

Any change to column names, dtypes, or validation semantics in this module must be
made in the same PR as ``docs/DATA_CONTRACT.md`` and approved by both tracks.

v0.3 supersedes the v0.2 static defaults (``returned_qty=0.0``, ``availability=1.0``,
``stockout_flag=False`` for sources that do not observe returns/inventory). Unobserved
fields are now NULL, and the per-row ``is_returns_observed`` / ``is_inventory_observed``
flags (summarised by :class:`SchemaCapabilities`) declare what each source can support.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CONTRACT_VERSION = "0.3"
PARQUET_METADATA_KEY = b"syncore_metadata"
_ISO_CURRENCY_RE = re.compile(r"^[A-Z]{3}\Z")
_FORECAST_NUMERIC_COLUMNS: tuple[str, ...] = (
    "predicted_demand",
    "lower_bound",
    "upper_bound",
    "reorder_point",
)

# =====================================================================
# 1. Input Contract (Part A -> Part B): Daily Sales Panel (v0.3)
# =====================================================================
STRING_DTYPE = "string"

DAILY_PANEL_COLUMNS: dict[str, str] = {
    "date": "datetime64[us]",
    "product_id": STRING_DTYPE,
    "warehouse_id": STRING_DTYPE,
    "category_id": STRING_DTYPE,
    "gross_sales_qty": "float64",
    "returned_qty": "float64",
    "net_sales_qty": "float64",
    "unit_price": "float64",
    "stockout_flag": "boolean",  # pandas nullable boolean: True / False / pd.NA
    "availability": "float64",
    "is_returns_observed": "boolean",  # pandas nullable boolean (never null on valid rows)
    "is_inventory_observed": "boolean",  # pandas nullable boolean (never null on valid rows)
}

# v0.3: the standard sales schema IS the daily panel (12 mandatory columns).
STANDARD_SALES_SCHEMA: dict[str, str] = DAILY_PANEL_COLUMNS

REQUIRED_SALES_COLUMNS: list[str] = list(STANDARD_SALES_SCHEMA.keys())
PRIMARY_KEY_COLUMNS: list[str] = ["date", "product_id", "warehouse_id"]

#: Forecast target (demand signal). ``net_sales_qty`` is NULL whenever returns are unobserved.
TARGET_COLUMN = "gross_sales_qty"

#: Observation flag -> conditionally nullable columns governed by that flag.
OBSERVATION_FLAG_COLUMNS: dict[str, tuple[str, ...]] = {
    "is_inventory_observed": ("availability", "stockout_flag"),
    "is_returns_observed": ("returned_qty", "net_sales_qty"),
}
_CONDITIONALLY_NULLABLE_COLUMNS: set[str] = {
    col for cols in OBSERVATION_FLAG_COLUMNS.values() for col in cols
}

#: Columns that must be non-null on every row, regardless of observation flags.
ALWAYS_REQUIRED_SALES_COLUMNS: list[str] = [
    col for col in REQUIRED_SALES_COLUMNS if col not in _CONDITIONALLY_NULLABLE_COLUMNS
]
ALWAYS_NON_NULL_COLUMNS: list[str] = ALWAYS_REQUIRED_SALES_COLUMNS

#: Null iff ``is_inventory_observed == False``.
INVENTORY_COLUMNS: list[str] = list(OBSERVATION_FLAG_COLUMNS["is_inventory_observed"])
#: Null iff ``is_returns_observed == False``.
RETURNS_COLUMNS: list[str] = list(OBSERVATION_FLAG_COLUMNS["is_returns_observed"])

FLOAT_COLUMNS: list[str] = [c for c, t in DAILY_PANEL_COLUMNS.items() if t == "float64"]
NULLABLE_BOOL_COLUMNS: list[str] = [c for c, t in DAILY_PANEL_COLUMNS.items() if t == "boolean"]
OBSERVATION_FLAGS: list[str] = list(OBSERVATION_FLAG_COLUMNS.keys())
STRING_COLUMNS: list[str] = [c for c, t in DAILY_PANEL_COLUMNS.items() if t == STRING_DTYPE]


def contract_columns(df: pd.DataFrame) -> list[str]:
    """Return the canonical ordered list of contract columns for a daily sales panel."""
    return list(REQUIRED_SALES_COLUMNS)


def _observed_rows(df: pd.DataFrame, flag: str) -> pd.Series:
    """Return a strict numpy-bool mask of rows where observation ``flag`` is True."""
    return df[flag].fillna(False).astype(bool)

# =====================================================================
# 2. Output Contract (Part B -> API/ERP): Forecasts & Inventory Signals
# =====================================================================
FORECAST_OUTPUT_SCHEMA: dict[str, str] = {
    "date": "datetime64[us]",
    "product_id": STRING_DTYPE,
    "warehouse_id": STRING_DTYPE,
    "predicted_demand": "float64",
    "lower_bound": "float64",
    "upper_bound": "float64",
    "reorder_point": "float64",
    "is_anomaly": "bool",
}

REQUIRED_FORECAST_COLUMNS: list[str] = list(FORECAST_OUTPUT_SCHEMA.keys())
FORECAST_PRIMARY_KEY_COLUMNS: list[str] = ["date", "product_id", "warehouse_id"]


# =====================================================================
# 3. Contract dataclasses
# =====================================================================
@dataclass(frozen=True)
class SchemaCapabilities:
    """Declares which optional signal families a source/panel actually observes."""

    returns_observed: bool
    inventory_observed: bool
    source_name: str = ""

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, source_name: str = "") -> "SchemaCapabilities":
        """Derive capabilities from the per-row observation flags of a panel.

        Works for uniform and mixed panels: a capability is reported as present when
        at least one row observes it (``.any()``). Per-row flags remain authoritative.
        """
        flag_cols = ["is_returns_observed", "is_inventory_observed"]
        missing = [c for c in flag_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Cannot derive SchemaCapabilities: missing observation flag columns {missing}."
            )
        for col in flag_cols:
            if df[col].isna().any():
                raise ValueError(f"Cannot derive SchemaCapabilities: {col} contains nulls.")
        return cls(
            returns_observed=bool(df["is_returns_observed"].astype(bool).any()),
            inventory_observed=bool(df["is_inventory_observed"].astype(bool).any()),
            source_name=source_name,
        )


@dataclass(frozen=True)
class ForecastOutputRow:
    """One typed row of FORECAST_OUTPUT_SCHEMA (plus optional provenance metadata)."""

    date: pd.Timestamp
    product_id: str
    warehouse_id: str
    predicted_demand: float
    lower_bound: float
    upper_bound: float
    reorder_point: float
    is_anomaly: bool = False
    model_version: str | None = None
    generated_at: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "date", pd.Timestamp(self.date))
        if self.generated_at is not None:
            object.__setattr__(self, "generated_at", pd.Timestamp(self.generated_at))
        for name in ("predicted_demand", "lower_bound", "upper_bound", "reorder_point"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}.")
            object.__setattr__(self, name, value)
        if not (0.0 <= self.lower_bound <= self.predicted_demand <= self.upper_bound):
            raise ValueError("Require 0 <= lower_bound <= predicted_demand <= upper_bound.")
        if self.reorder_point < 0:
            raise ValueError("reorder_point must be >= 0.")

    def to_dict(self) -> dict:
        return asdict(self)


# =====================================================================
# 4. Helpers
# =====================================================================
def _raise_on_nulls(df: pd.DataFrame, columns: list[str]) -> None:
    null_counts = df[columns].isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in required columns: {cols_with_nulls}")


def _validate_midnight_dates(dates: pd.Series) -> None:
    """Reject any date value carrying a non-zero time-of-day component."""
    non_midnight = dates != dates.dt.normalize()
    if non_midnight.any():
        n_bad = int(non_midnight.sum())
        sample = dates.loc[non_midnight].iloc[0].isoformat(sep=" ")
        raise ValueError(
            "date must represent closed business days at midnight (00:00:00): "
            f"found {n_bad} row(s) with non-zero time components (e.g. {sample!r})."
        )


def _raise_on_non_finite(df: pd.DataFrame, columns: list[str]) -> None:
    """Reject +inf / -inf on all non-null values in ``columns``."""
    for col in columns:
        non_null = df[col].dropna()
        if not non_null.empty and not np.isfinite(non_null.to_numpy(dtype="float64")).all():
            raise ValueError(f"{col} contains non-finite values (+inf or -inf).")


def _to_float64(series: pd.Series) -> pd.Series:
    """Cast to float64, tolerating all-null ``object``/``null`` columns from Parquet."""
    if series.dtype == "float64":
        return series
    return pd.to_numeric(series, errors="raise").astype("float64")


def _to_strict_nullable_bool(series: pd.Series, col: str) -> pd.Series:
    """Cast a non-null column to pandas ``boolean`` without truthiness coercion of junk values."""
    if series.dtype == "boolean":
        return series
    if series.dtype == "bool":
        return series.astype("boolean")
    if not series.isin([True, False]).all():
        raise ValueError(f"{col} must contain only boolean values.")
    return series.astype("boolean")


def _to_strict_bool(series: pd.Series, col: str) -> pd.Series:
    """Validate a non-null boolean column and cast to numpy ``bool`` without truthiness coercion."""
    if series.dtype == "bool":
        return series
    if series.dtype == "boolean":
        if series.isna().any():
            raise ValueError(f"{col} must not contain null values.")
        return series.astype("bool")
    if series.dtype == "object":
        values = series.tolist()
        if all(isinstance(v, (bool, np.bool_)) for v in values):
            return pd.Series([bool(v) for v in values], index=series.index, dtype="bool")
    raise ValueError(
        f"{col} must contain only boolean values (got dtype {series.dtype!r})."
    )


def _write_parquet_atomic(table: pa.Table, path: Path) -> None:
    """Write an Arrow table atomically via a same-directory temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(tmp_file.name)
    try:
        # Close the file handle before pq.write_table (required on Windows).
        tmp_file.close()
        pq.write_table(table, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_file.close()
        except OSError:
            pass
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _coerce_panel_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce exact v0.3 dtypes in place on a copy (round-trip safeguard included)."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise").astype("datetime64[us]")
    for col in STRING_COLUMNS:
        out[col] = out[col].astype(STRING_DTYPE)
    for col in FLOAT_COLUMNS:
        out[col] = _to_float64(out[col])
    for col in OBSERVATION_FLAGS:
        out[col] = _to_strict_nullable_bool(out[col], col)
    out["stockout_flag"] = out["stockout_flag"].astype("boolean")
    return out


def _count(mask: pd.Series) -> int:
    return int(mask.fillna(False).astype(bool).sum())


def missing_vs_zero_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing-vs-zero profile for numeric, boolean, and flag columns.

    Distinguishes NULL (unobserved / not applicable) from 0 (confirmed zero). For
    boolean flags, ``n_zero`` counts ``False``. Percentages are in ``[0, 100]``.
    """
    columns = [
        c
        for c in df.columns
        if (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))
        and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    ordered = [c for c in DAILY_PANEL_COLUMNS if c in columns]
    ordered += [c for c in columns if c not in ordered]

    n_rows = len(df)
    records = []
    for col in ordered:
        s = df[col]
        n_missing = int(s.isna().sum())
        n_zero = _count(s == 0)
        records.append(
            {
                "column": col,
                "n_rows": n_rows,
                "n_missing": n_missing,
                "pct_missing": 100.0 * n_missing / n_rows if n_rows else float("nan"),
                "n_zero": n_zero,
                "pct_zero": 100.0 * n_zero / n_rows if n_rows else float("nan"),
            }
        )
    report = pd.DataFrame(
        records, columns=["column", "n_rows", "n_missing", "pct_missing", "n_zero", "pct_zero"]
    )
    return report.set_index("column")


# =====================================================================
# 5. Sales panel validation & I/O
# =====================================================================
def validate_sales_df(df: pd.DataFrame, strict_columns: bool = False) -> pd.DataFrame:
    """Validate and standardize a daily sales panel against contract v0.3.

    Conditional nullability (supersedes v0.2 static defaults):
    - ``is_inventory_observed == False`` -> ``availability`` and ``stockout_flag`` are NULL.
    - ``is_inventory_observed == True``  -> both non-null, ``0 <= availability <= 1`` and
      ``stockout_flag == (availability == 0.0)``.
    - ``is_returns_observed == False``   -> ``returned_qty`` and ``net_sales_qty`` are NULL.
    - ``is_returns_observed == True``    -> both non-null, ``returned_qty >= 0`` and
      ``net_sales_qty == gross_sales_qty - returned_qty`` (negative net allowed).
    """
    if df.empty:
        raise ValueError("DataFrame is empty. Cannot validate an empty dataset.")

    # 1. Required columns
    missing = [col for col in REQUIRED_SALES_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    validated = df.copy()
    if strict_columns:
        validated = validated[REQUIRED_SALES_COLUMNS]

    # 2. Always-required columns, checked BEFORE casting (no silent NaN -> True / "nan").
    _raise_on_nulls(validated, ALWAYS_REQUIRED_SALES_COLUMNS)

    # 3. Exact dtypes (also repairs all-null Parquet columns read back as object/null).
    validated = _coerce_panel_dtypes(validated)

    # 3b. Whole-day midnight dates & finite numeric values
    _validate_midnight_dates(validated["date"])
    _raise_on_non_finite(validated, FLOAT_COLUMNS)

    # 4. Unconditional sanity checks
    if (validated["gross_sales_qty"] < 0).any():
        raise ValueError("gross_sales_qty contains negative values.")
    if (validated["unit_price"] < 0).any():
        raise ValueError("unit_price contains negative values.")

    # 5. Conditional nullability (both inventory and returns)
    for flag, guarded_cols in OBSERVATION_FLAG_COLUMNS.items():
        obs = _observed_rows(validated, flag)
        for col in guarded_cols:
            fabricated = ~obs & validated[col].notna()
            if fabricated.any():
                raise ValueError(
                    f"{col} must be null where {flag} == False: found "
                    f"{int(fabricated.sum())} non-null rows (no fabricated defaults)."
                )
            missing_obs = obs & validated[col].isna()
            if missing_obs.any():
                raise ValueError(
                    f"{int(missing_obs.sum())} rows have {flag} == True but null {col}."
                )

    # 6. Value rules on observed inventory rows
    inv_obs = _observed_rows(validated, "is_inventory_observed")
    obs_avail = validated.loc[inv_obs, "availability"]
    if not obs_avail.between(0.0, 1.0).all():
        raise ValueError("availability must satisfy 0.0 <= availability <= 1.0.")
    expected_stockout = obs_avail == 0.0
    if (validated.loc[inv_obs, "stockout_flag"].astype(bool) != expected_stockout).any():
        raise ValueError("stockout_flag must equal (availability == 0.0) when inventory is observed.")

    # 7. Value rules on observed returns rows
    ret_obs = _observed_rows(validated, "is_returns_observed")
    obs_returned = validated.loc[ret_obs, "returned_qty"]
    obs_net = validated.loc[ret_obs, "net_sales_qty"]
    if (obs_returned < 0).any():
        raise ValueError("returned_qty contains negative values.")
    expected_net = validated.loc[ret_obs, "gross_sales_qty"] - obs_returned
    if not np.isclose(obs_net.to_numpy(), expected_net.to_numpy(), atol=1e-6).all():
        raise ValueError("net_sales_qty must equal (gross_sales_qty - returned_qty).")

    # 8. Primary key uniqueness
    duplicates = int(validated.duplicated(subset=PRIMARY_KEY_COLUMNS).sum())
    if duplicates > 0:
        raise ValueError(f"Found {duplicates} duplicate rows for key {PRIMARY_KEY_COLUMNS}.")

    # Contract columns first, extra columns (if any) after.
    cols = contract_columns(validated)
    extra_cols = [c for c in validated.columns if c not in cols]
    return validated[cols + extra_cols]


def save_sales_parquet(
    df: pd.DataFrame,
    output_path: str | Path,
    strict_columns: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Validate and save a daily sales panel as Parquet (nothing is written on failure).

    When ``metadata`` is provided, it is JSON-encoded under ``b"syncore_metadata"`` and
    merged into the Arrow table's schema metadata without overwriting ``b"pandas"``.
    ``contract_version`` and ``generated_at`` (UTC ISO-8601) are populated by default.
    """
    validated_df = validate_sales_df(df, strict_columns=strict_columns)
    path = Path(output_path)

    table = pa.Table.from_pandas(validated_df, preserve_index=False)
    if metadata is not None:
        payload: dict[str, Any] = dict(metadata)
        if "currency" in payload:
            currency = payload["currency"]
            if not isinstance(currency, str) or _ISO_CURRENCY_RE.fullmatch(currency) is None:
                raise ValueError(
                    f"Invalid metadata 'currency' {currency!r}: must be a 3-letter uppercase "
                    "ASCII ISO-4217 code (e.g. 'EGP', 'USD', 'GBP')."
                )
        if not payload.get("contract_version"):
            payload["contract_version"] = CONTRACT_VERSION
        if not payload.get("generated_at"):
            payload["generated_at"] = datetime.now(timezone.utc).isoformat()
        existing_meta = dict(table.schema.metadata or {})
        existing_meta[PARQUET_METADATA_KEY] = json.dumps(
            payload, sort_keys=True, default=str
        ).encode("utf-8")
        table = table.replace_schema_metadata(existing_meta)

    _write_parquet_atomic(table, path)
    return path


def read_sales_parquet_metadata(input_path: Path | str) -> dict[str, Any]:
    """Read SYNCORE provenance metadata from a sales Parquet file (``{}`` if absent)."""
    schema = pq.read_schema(Path(input_path))
    raw_meta = schema.metadata or {}
    encoded = raw_meta.get(PARQUET_METADATA_KEY)
    if encoded is None:
        return {}
    decoded = json.loads(encoded.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError(
            f"Expected JSON object in Parquet metadata key {PARQUET_METADATA_KEY!r}, "
            f"got {type(decoded).__name__}."
        )
    return decoded


def load_sales_parquet(input_path: str | Path, strict_columns: bool = False) -> pd.DataFrame:
    """Load a sales Parquet file, restore exact v0.3 dtypes, and re-validate it.

    All-null columns (e.g. M5 ``stockout_flag`` / ``availability``) may come back from
    PyArrow as ``object``/``null``; they are cast back to ``boolean`` / ``float64`` here.
    """
    df = pd.read_parquet(input_path, engine="pyarrow")
    for col in NULLABLE_BOOL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("boolean")
    for col in FLOAT_COLUMNS:
        if col in df.columns:
            df[col] = _to_float64(df[col])
    return validate_sales_df(df, strict_columns=strict_columns)


# =====================================================================
# 6. Forecast output validation & I/O
# =====================================================================
def validate_forecast_df(df: pd.DataFrame, strict_columns: bool = False) -> pd.DataFrame:
    """Validate and standardize a forecast DataFrame against FORECAST_OUTPUT_SCHEMA."""
    if df.empty:
        raise ValueError("DataFrame is empty. Cannot validate an empty dataset.")

    missing = [c for c in REQUIRED_FORECAST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    validated = df.copy()
    if strict_columns:
        validated = validated[REQUIRED_FORECAST_COLUMNS]

    _raise_on_nulls(validated, REQUIRED_FORECAST_COLUMNS)

    validated["date"] = pd.to_datetime(validated["date"], errors="raise").astype("datetime64[us]")
    _validate_midnight_dates(validated["date"])
    for col, dtype in FORECAST_OUTPUT_SCHEMA.items():
        if col == "date":
            continue
        if col == "is_anomaly":
            validated[col] = _to_strict_bool(validated[col], col)
        elif dtype == "float64":
            validated[col] = _to_float64(validated[col])
        else:
            validated[col] = validated[col].astype(dtype)

    _raise_on_non_finite(validated, list(_FORECAST_NUMERIC_COLUMNS))

    if (validated["lower_bound"] < 0).any():
        raise ValueError("lower_bound contains negative values.")
    if (validated["predicted_demand"] < validated["lower_bound"]).any():
        raise ValueError("predicted_demand must be >= lower_bound.")
    if (validated["upper_bound"] < validated["predicted_demand"]).any():
        raise ValueError("upper_bound must be >= predicted_demand.")
    if (validated["reorder_point"] < 0).any():
        raise ValueError("reorder_point contains negative values.")

    duplicates = validated.duplicated(subset=FORECAST_PRIMARY_KEY_COLUMNS).sum()
    if duplicates > 0:
        raise ValueError(
            f"Found {duplicates} duplicate rows for key {FORECAST_PRIMARY_KEY_COLUMNS}."
        )

    extra_cols = [c for c in validated.columns if c not in REQUIRED_FORECAST_COLUMNS]
    return validated[REQUIRED_FORECAST_COLUMNS + extra_cols]


def save_forecast_parquet(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Validate and save forecast output atomically as a Parquet file."""
    validated_df = validate_forecast_df(df)
    path = Path(output_path)
    table = pa.Table.from_pandas(validated_df, preserve_index=False)
    _write_parquet_atomic(table, path)
    return path


def load_forecast_parquet(input_path: str | Path) -> pd.DataFrame:
    """Load a forecast Parquet file and verify it still conforms to the contract."""
    df = pd.read_parquet(input_path, engine="pyarrow")
    return validate_forecast_df(df)


if __name__ == "__main__":
    sample = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02"],
            "product_id": ["SKU_001", "SKU_001"],
            "warehouse_id": ["WH_CAIRO", "WH_CAIRO"],
            "category_id": ["FOODS", "FOODS"],
            "gross_sales_qty": [20.0, 15.0],
            "returned_qty": [2.0, None],
            "net_sales_qty": [18.0, None],
            "unit_price": [45.5, 45.5],
            "stockout_flag": [False, None],
            "availability": [0.85, None],
            "is_returns_observed": [True, False],
            "is_inventory_observed": [True, False],
        }
    )
    clean_df = validate_sales_df(sample)
    print(f"Contract v{CONTRACT_VERSION} validation passed.")
    print(clean_df.dtypes)
    print(SchemaCapabilities.from_dataframe(clean_df, source_name="sample"))
    print(missing_vs_zero_report(clean_df))
