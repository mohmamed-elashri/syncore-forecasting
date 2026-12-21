from __future__ import annotations

from pathlib import Path
import pandas as pd

# =====================================================================
# 1. Input Contract (Part A -> Part B): Standardized Sales & Inventory
# =====================================================================
STANDARD_SALES_SCHEMA: dict[str, str] = {
    "date": "datetime64[ns]",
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

# =====================================================================
# 2. Output Contract (Part B -> API/ERP): Forecasts & Inventory Signals
# =====================================================================
FORECAST_OUTPUT_SCHEMA: dict[str, str] = {
    "date": "datetime64[ns]",
    "product_id": "string",
    "warehouse_id": "string",
    "predicted_demand": "float64",
    "lower_bound": "float64",
    "upper_bound": "float64",
    "reorder_point": "float64",
    "is_anomaly": "bool",
}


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
        validated = validated[REQUIRED_SALES_COLUMNS]

    # 2. Enforce data types
    validated["date"] = pd.to_datetime(validated["date"], errors="raise")
    for col, dtype in STANDARD_SALES_SCHEMA.items():
        if col == "date":
            continue
        validated[col] = validated[col].astype(dtype)

    # 3. Strict Non-Null constraint on all contract columns
    null_counts = validated[REQUIRED_SALES_COLUMNS].isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in required columns: {cols_with_nulls}")

    # 4. Business logic & sanity checks
    if (validated["gross_sales_qty"] < 0).any():
        raise ValueError("gross_sales_qty contains negative values.")
    if (validated["returned_qty"] < 0).any():
        raise ValueError("returned_qty contains negative values.")
    if (validated["unit_price"] < 0).any():
        raise ValueError("unit_price contains negative values.")
    if (validated["availability"] < 0).any():
        raise ValueError("availability contains negative values.")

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
    extra_cols = [c for c in validated.columns if c not in REQUIRED_SALES_COLUMNS]
    return validated[REQUIRED_SALES_COLUMNS + extra_cols]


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
