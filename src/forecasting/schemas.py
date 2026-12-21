from __future__ import annotations

from pathlib import Path
import pandas as pd

# =====================================================================
# 1. Input Contract (Part A -> Part B): Standardized Sales & Inventory
# =====================================================================
STANDARD_SALES_SCHEMA: dict[str, str] = {
    "date": "datetime64[us]",
    "product_id": "string",
    "warehouse_id": "string",
    "category_id": "string",
    "gross_sales_qty": "float64",
    "returned_qty": "float64",
    "net_sales_qty": "float64",
    "unit_price": "float64",
    "stockout_flag": "bool",
    "availability": "float64",
}

REQUIRED_SALES_COLUMNS: list[str] = list(STANDARD_SALES_SCHEMA.keys())
PRIMARY_KEY_COLUMNS: list[str] = ["date", "product_id", "warehouse_id"]

# ---------------------------------------------------------------------
# PART B ADDITION - NEEDS JOINT AGREEMENT (DATA_CONTRACT Open Decision 4)
# ---------------------------------------------------------------------
# M5 and Rossmann carry no returns or inventory data, so a dataset needs a way
# to say "this zero is a confirmed observation" instead of leaving the reader
# to guess. These columns are never required. When they are present they are
# contract columns, and strict_columns keeps them, because dropping them would
# change the feature set depending on which load path produced the frame.
# Names and dtypes here are Part B's proposal; they are not agreed yet.
OPTIONAL_SALES_SCHEMA: dict[str, str] = {
    "is_returns_observed": "boolean",
    "is_inventory_observed": "boolean",
}
OPTIONAL_SALES_COLUMNS: list[str] = list(OPTIONAL_SALES_SCHEMA.keys())


def contract_columns(df: pd.DataFrame) -> list[str]:
    """Required contract columns, plus the optional extension columns present."""
    return REQUIRED_SALES_COLUMNS + [c for c in OPTIONAL_SALES_COLUMNS if c in df.columns]

# =====================================================================
# 2. Output Contract (Part B -> API/ERP): Forecasts & Inventory Signals
# =====================================================================
FORECAST_OUTPUT_SCHEMA: dict[str, str] = {
    "date": "datetime64[us]",
    "product_id": "string",
    "warehouse_id": "string",
    "predicted_demand": "float64",
    "lower_bound": "float64",
    "upper_bound": "float64",
    "reorder_point": "float64",
    "is_anomaly": "bool",
}

REQUIRED_FORECAST_COLUMNS: list[str] = list(FORECAST_OUTPUT_SCHEMA.keys())
FORECAST_PRIMARY_KEY_COLUMNS: list[str] = ["date", "product_id", "warehouse_id"]


def _raise_on_nulls(df: pd.DataFrame, columns: list[str]) -> None:
    null_counts = df[columns].isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in required columns: {cols_with_nulls}")


def validate_sales_df(df: pd.DataFrame, strict_columns: bool = False) -> pd.DataFrame:
    """Validate and standardize a sales DataFrame against the SYNCORE contract."""
    if df.empty:
        raise ValueError("DataFrame is empty. Cannot validate an empty dataset.")

    # 1. Check required columns
    missing = [col for col in REQUIRED_SALES_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    validated = df.copy()

    if strict_columns:
        # Part B: keep the optional extension columns when they are present.
        validated = validated[contract_columns(validated)]

    # 2. Strict Non-Null constraint (before casting, so NaN is never coerced to True/"nan")
    _raise_on_nulls(validated, REQUIRED_SALES_COLUMNS)

    # 3. Enforce data types
    validated["date"] = pd.to_datetime(validated["date"], errors="raise").astype("datetime64[us]")
    for col, dtype in STANDARD_SALES_SCHEMA.items():
        if col == "date":
            continue
        validated[col] = validated[col].astype(dtype)
    # Part B: optional extension columns are nullable on purpose.
    for col, dtype in OPTIONAL_SALES_SCHEMA.items():
        if col in validated.columns:
            validated[col] = validated[col].astype(dtype)

    # 4. Business logic & sanity checks
    if (validated["gross_sales_qty"] < 0).any():
        raise ValueError("gross_sales_qty contains negative values.")
    if (validated["returned_qty"] < 0).any():
        raise ValueError("returned_qty contains negative values.")
    if (validated["unit_price"] < 0).any():
        raise ValueError("unit_price contains negative values.")
    if not validated["availability"].between(0.0, 1.0).all():
        raise ValueError("availability must satisfy 0.0 <= availability <= 1.0.")
    if (validated["stockout_flag"] != (validated["availability"] == 0.0)).any():
        raise ValueError("stockout_flag must equal (availability == 0.0).")

    expected_net = validated["gross_sales_qty"] - validated["returned_qty"]
    if ((validated["net_sales_qty"] - expected_net).abs() > 1e-6).any():
        raise ValueError("net_sales_qty must equal (gross_sales_qty - returned_qty).")

    # 5. Prevent duplicate grain rows (same date + product + warehouse)
    duplicates = validated.duplicated(subset=PRIMARY_KEY_COLUMNS).sum()
    if duplicates > 0:
        raise ValueError(
            f"Found {duplicates} duplicate rows for key {PRIMARY_KEY_COLUMNS}."
        )

    # Order contract columns first, keep any extra feature columns after
    ordered = contract_columns(validated)
    extra_cols = [c for c in validated.columns if c not in ordered]
    return validated[ordered + extra_cols]


def save_sales_parquet(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Validate and save standardized sales data as a Parquet file."""
    validated_df = validate_sales_df(df)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validated_df.to_parquet(path, index=False, engine="pyarrow")
    return path


def load_sales_parquet(input_path: str | Path) -> pd.DataFrame:
    """Load a Parquet file and verify it still conforms to the contract."""
    df = pd.read_parquet(input_path, engine="pyarrow")
    return validate_sales_df(df)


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
    for col, dtype in FORECAST_OUTPUT_SCHEMA.items():
        if col == "date":
            continue
        validated[col] = validated[col].astype(dtype)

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
    """Validate and save forecast output as a Parquet file."""
    validated_df = validate_forecast_df(df)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validated_df.to_parquet(path, index=False, engine="pyarrow")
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
            "returned_qty": [2.0, 0.0],
            "net_sales_qty": [18.0, 15.0],
            "unit_price": [45.5, 45.5],
            "stockout_flag": [False, False],
            "availability": [1.0, 0.85],
        }
    )
    clean_df = validate_sales_df(sample)
    print("Schema validation passed successfully!")
    print(clean_df.dtypes)
