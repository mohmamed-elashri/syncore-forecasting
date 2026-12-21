"""M5 Walmart ingestion adapter (Part A, Stage 1).

Converts the wide M5 sales file into the long STANDARD_SALES_SCHEMA format.

Usage (from repo root):
    $env:PYTHONPATH = "src"
    python -m forecasting.ingestion.m5 --raw-dir data/raw/m5 \
        --output-path data/processed/m5_ca1_foods.parquet --stores CA_1 --categories FOODS
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from forecasting.schemas import REQUIRED_SALES_COLUMNS, save_sales_parquet

SALES_FILE_CANDIDATES: tuple[str, ...] = (
    "sales_train_evaluation.csv",
    "sales_train_validation.csv",
)
ID_VARS: list[str] = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
PROVENANCE_COLUMNS: list[str] = ["is_returns_observed", "is_inventory_observed"]

DEFAULT_RAW_DIR = Path("data/raw/m5")
DEFAULT_OUTPUT_PATH = Path("data/processed/m5_ca1_foods.parquet")
DEFAULT_STORES: tuple[str, ...] = ("CA_1",)
DEFAULT_CATEGORIES: tuple[str, ...] = ("FOODS",)
_CHUNK_SIZE = 2_000


def find_sales_file(raw_dir: str | Path) -> Path:
    """Return sales_train_evaluation.csv if present, else sales_train_validation.csv."""
    raw_dir = Path(raw_dir)
    for name in SALES_FILE_CANDIDATES:
        candidate = raw_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No M5 sales file found in {raw_dir}. Expected one of: {list(SALES_FILE_CANDIDATES)}"
    )


def _read_filtered_sales(
    sales_path: Path, stores: Sequence[str], categories: Sequence[str]
) -> pd.DataFrame:
    """Read the wide sales file in chunks, keeping only requested stores/categories."""
    kept: list[pd.DataFrame] = []
    for chunk in pd.read_csv(sales_path, chunksize=_CHUNK_SIZE):
        mask = chunk["store_id"].isin(stores) & chunk["cat_id"].isin(categories)
        if mask.any():
            kept.append(chunk.loc[mask])
    if not kept:
        raise ValueError(
            f"No rows in {sales_path.name} for stores={list(stores)} categories={list(categories)}."
        )
    return pd.concat(kept, ignore_index=True)


def _read_filtered_prices(
    prices_path: Path, stores: Sequence[str], item_ids: pd.Series
) -> pd.DataFrame:
    """Read sell_prices.csv in chunks, keeping only requested stores and items."""
    items = set(item_ids.unique())
    kept: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        prices_path,
        usecols=["store_id", "item_id", "wm_yr_wk", "sell_price"],
        chunksize=500_000,
    ):
        mask = chunk["store_id"].isin(stores) & chunk["item_id"].isin(items)
        kept.append(chunk.loc[mask])
    return pd.concat(kept, ignore_index=True)


def build_m5_sales(
    raw_dir: str | Path,
    stores: Sequence[str] = DEFAULT_STORES,
    categories: Sequence[str] = DEFAULT_CATEGORIES,
) -> pd.DataFrame:
    """Build a STANDARD_SALES_SCHEMA-shaped DataFrame from raw M5 files (not yet validated)."""
    raw_dir = Path(raw_dir)
    stores, categories = list(stores), list(categories)

    # 1. Filter BEFORE melt to keep memory low.
    wide = _read_filtered_sales(find_sales_file(raw_dir), stores, categories)

    # 2. Wide -> long.
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    long_df = wide.melt(
        id_vars=ID_VARS, value_vars=day_cols, var_name="d", value_name="gross_sales_qty"
    )
    del wide

    # 3. Calendar merge (many rows -> one calendar day).
    calendar = pd.read_csv(raw_dir / "calendar.csv", usecols=["date", "wm_yr_wk", "d"])
    n_before = len(long_df)
    long_df = long_df.merge(calendar, on="d", how="left", validate="m:1")
    if len(long_df) != n_before:
        raise ValueError("Row count changed after calendar merge.")
    if long_df["date"].isna().any():
        missing_days = long_df.loc[long_df["date"].isna(), "d"].unique()[:5].tolist()
        raise ValueError(f"Sales days missing from calendar.csv: {missing_days}")

    # 4. Price merge (many rows -> one weekly price).
    prices = _read_filtered_prices(raw_dir / "sell_prices.csv", stores, long_df["item_id"])
    n_before = len(long_df)
    long_df = long_df.merge(
        prices, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="m:1"
    )
    if len(long_df) != n_before:
        raise ValueError("Row count changed after sell_prices merge.")

    # 5. Drop pre-launch rows (no price => item not on shelf yet). Never impute price.
    long_df = long_df.dropna(subset=["sell_price"])

    # 6. Map to the contract.
    gross = long_df["gross_sales_qty"].astype("float64")
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(long_df["date"]),
            "product_id": long_df["item_id"],
            "warehouse_id": long_df["store_id"],
            "category_id": long_df["cat_id"],
            "gross_sales_qty": gross,
            "returned_qty": 0.0,
            "net_sales_qty": gross,
            "unit_price": long_df["sell_price"].astype("float64"),
            # M5 zeros mean "no purchase", not "empty shelf" -> no stockout inference.
            "stockout_flag": False,
            "availability": 1.0,
            # 7. Provenance flags.
            "is_returns_observed": False,
            "is_inventory_observed": False,
        }
    )
    out = out[REQUIRED_SALES_COLUMNS + PROVENANCE_COLUMNS]
    return out.sort_values(["warehouse_id", "product_id", "date"]).reset_index(drop=True)


def ingest_m5(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    stores: Sequence[str] = DEFAULT_STORES,
    categories: Sequence[str] = DEFAULT_CATEGORIES,
) -> dict:
    """Build, validate, and save the M5 slice. Returns a summary dict."""
    df = build_m5_sales(raw_dir, stores, categories)
    path = save_sales_parquet(df, output_path)
    return {
        "output_path": str(path),
        "rows": len(df),
        "date_min": df["date"].min().date().isoformat(),
        "date_max": df["date"].max().date().isoformat(),
        "unique_products": int(df["product_id"].nunique()),
        "unit_price_min": float(df["unit_price"].min()),
        "unit_price_max": float(df["unit_price"].max()),
        "file_size_mb": path.stat().st_size / (1024 * 1024),
    }


def format_summary(summary: dict) -> str:
    return "\n".join(
        [
            "M5 ingestion complete",
            f"  Output:          {summary['output_path']}",
            f"  Rows:            {summary['rows']:,}",
            f"  Date range:      {summary['date_min']} -> {summary['date_max']}",
            f"  Unique products: {summary['unique_products']:,}",
            f"  Unit price:      min={summary['unit_price_min']:.2f} max={summary['unit_price_max']:.2f}",
            f"  File size:       {summary['file_size_mb']:.2f} MB",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert raw M5 Walmart data to the SYNCORE contract.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--stores", nargs="+", default=list(DEFAULT_STORES))
    parser.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    args = parser.parse_args(argv)

    summary = ingest_m5(args.raw_dir, args.output_path, args.stores, args.categories)
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
