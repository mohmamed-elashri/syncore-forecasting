"""Compare the loop feature builder with the vectorized one.

    python scripts/parity_check.py --parquet data/processed/m5_sales.parquet

Both builders must produce the same rows, the same NaN placement and the same
values on every feature column. Run this on a real panel after touching either
builder; the test suite covers the small synthetic cases.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.forecasting.features import (  # noqa: E402
    DEFAULT_VALUE_COL,
    FEATURE_COLUMNS,
    OPTIONAL_FLAGS,
    build_direct_features,
)
from src.forecasting.features_vec import (  # noqa: E402
    build_direct_features_vectorized,
)

KEY = ["product_id", "warehouse_id", "origin_date"]

# The feature schema comes from the package, so a new column cannot be
# silently left out of the comparison.
COMPARED_COLUMNS = FEATURE_COLUMNS + sorted(OPTIONAL_FLAGS)


def _as_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.map(lambda value: np.nan if pd.isna(value) else value),
        errors="coerce",
    )


def compare(frame: pd.DataFrame, origins: list[str], series: int, value_col: str) -> int:
    keys = frame[["product_id", "warehouse_id"]].drop_duplicates().head(series)
    subset = frame.merge(keys, on=["product_id", "warehouse_id"])

    slow = pd.concat(
        [
            build_direct_features(subset, origin, 7, value_col=value_col)
            for origin in origins
        ],
        ignore_index=True,
    )
    slow = slow.drop_duplicates(subset=KEY)
    fast = build_direct_features_vectorized(
        subset, origins, value_col=value_col
    )

    merged = slow.merge(fast, on=KEY, suffixes=("_loop", "_vec"), how="outer", indicator=True)

    print(f"loop rows        : {len(slow)}")
    print(f"vectorized rows  : {len(fast)}")
    print(f"merge            : {merged['_merge'].value_counts().to_dict()}")

    mismatched = []
    compared = []
    for column in COMPARED_COLUMNS:
        left = column + "_loop"
        right = column + "_vec"
        if left not in merged.columns or right not in merged.columns:
            continue
        compared.append(column)
        left_values = merged[left]
        if left_values.dtype == object or str(left_values.dtype).startswith("string"):
            same = (
                left_values.astype(str).tolist()
                == merged[right].astype(str).tolist()
            )
        else:
            a, b = _as_float(left_values), _as_float(merged[right])
            same = bool((a.isna() == b.isna()).all()) and bool(
                np.allclose(a, b, rtol=1e-9, equal_nan=True)
            )
        if not same:
            mismatched.append(column)

    print(f"columns compared : {len(compared)}")
    print(f"mismatched       : {mismatched if mismatched else 'none'}")
    return 1 if mismatched or not merged["_merge"].eq("both").all() else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True, help="Path to a standardized sales panel.")
    parser.add_argument("--series", type=int, default=60, help="How many series to compare.")
    parser.add_argument(
        "--origins",
        default="2013-06-15,2015-01-10,2016-03-01,2016-05-22",
        help="Comma-separated origin dates.",
    )
    parser.add_argument(
        "--value-col",
        default=DEFAULT_VALUE_COL,
        help="Column to build features from. Provisional: gross vs net is open.",
    )
    args = parser.parse_args()

    frame = pd.read_parquet(args.parquet)
    origins = [origin.strip() for origin in args.origins.split(",") if origin.strip()]
    return compare(frame, origins, args.series, args.value_col)


if __name__ == "__main__":
    raise SystemExit(main())
