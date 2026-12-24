"""M5 Walmart ingestion adapter (Part A, contract v0.3).

Converts the wide M5 sales file into the long 12-column daily panel
(``DAILY_PANEL_COLUMNS``). M5 observes neither returns nor inventory, so
``returned_qty`` / ``net_sales_qty`` / ``availability`` / ``stockout_flag`` are NULL
and declared via :data:`M5_CAPABILITIES`.

Memory rule: store/category filtering AND the ``lookback_days`` window are applied
to the wide table BEFORE ``pd.melt``.

Usage (from repo root, Windows PowerShell):
    $env:PYTHONPATH = "src"
    .\\.venv\\Scripts\\python.exe -m forecasting.ingestion.m5 --raw-dir data/raw/m5 `
        --output data/processed/m5_sample_panel.parquet --stores CA_1 TX_1 --lookback-days 730
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload

import numpy as np
import pandas as pd

from forecasting.schemas import (
    DAILY_PANEL_COLUMNS,
    SchemaCapabilities,
    save_sales_parquet,
)

M5_CAPABILITIES = SchemaCapabilities(
    returns_observed=False, inventory_observed=False, source_name="m5"
)

SALES_FILE_CANDIDATES: tuple[str, ...] = (
    "sales_train_evaluation.csv",
    "sales_train_validation.csv",
)
ID_VARS: list[str] = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]

DEFAULT_RAW_DIR = Path("data/raw/m5")
DEFAULT_OUTPUT_PATH = Path("data/processed/m5_sample_panel.parquet")
DEFAULT_STORES: tuple[str, ...] = ("CA_1", "TX_1")
DEFAULT_CATEGORIES: tuple[str, ...] = ("FOODS",)
DEFAULT_LOOKBACK_DAYS: int | None = 730
_SALES_CHUNK_SIZE = 2_000
_PRICES_CHUNK_SIZE = 500_000


@dataclass(frozen=True)
class M5CleaningReport:
    """Structured row-level missing-price audit for M5 ingestion."""

    rows_input: int
    rows_dropped_missing_price_total: int
    rows_dropped_missing_price_pre_launch: int
    rows_dropped_missing_price_mid_life: int
    rows_output_panel: int

    def __post_init__(self) -> None:
        fields = (
            "rows_input",
            "rows_dropped_missing_price_total",
            "rows_dropped_missing_price_pre_launch",
            "rows_dropped_missing_price_mid_life",
            "rows_output_panel",
        )
        for field_name in fields:
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{field_name} must be a non-negative int, got {val!r}.")
        if (
            self.rows_dropped_missing_price_pre_launch
            + self.rows_dropped_missing_price_mid_life
            != self.rows_dropped_missing_price_total
        ):
            raise ValueError(
                "M5 cleaning report reconciliation mismatch: "
                f"rows_dropped_missing_price_pre_launch ({self.rows_dropped_missing_price_pre_launch}) + "
                f"rows_dropped_missing_price_mid_life ({self.rows_dropped_missing_price_mid_life}) != "
                f"rows_dropped_missing_price_total ({self.rows_dropped_missing_price_total})."
            )
        if self.rows_input - self.rows_dropped_missing_price_total != self.rows_output_panel:
            raise ValueError(
                "M5 cleaning report reconciliation mismatch: "
                f"rows_input ({self.rows_input}) - "
                f"rows_dropped_missing_price_total ({self.rows_dropped_missing_price_total}) != "
                f"rows_output_panel ({self.rows_output_panel})."
            )

    def as_dict(self) -> dict[str, int]:
        return {
            "rows_input": self.rows_input,
            "rows_dropped_missing_price_total": self.rows_dropped_missing_price_total,
            "rows_dropped_missing_price_pre_launch": self.rows_dropped_missing_price_pre_launch,
            "rows_dropped_missing_price_mid_life": self.rows_dropped_missing_price_mid_life,
            "rows_output_panel": self.rows_output_panel,
        }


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


def _check_lookback(lookback_days: int | None) -> None:
    if lookback_days is None:
        return
    if isinstance(lookback_days, bool) or not isinstance(lookback_days, (int, np.integer)):
        raise TypeError(f"lookback_days must be an int or None, got {lookback_days!r}.")
    if lookback_days < 1:
        raise ValueError(f"lookback_days must be >= 1 (or None for full history), got {lookback_days}.")


def select_day_columns(
    day_columns: Sequence[str], calendar: pd.DataFrame, lookback_days: int | None
) -> list[str]:
    """Return the ``d_*`` columns inside the last ``lookback_days`` inclusive calendar days.

    The window is anchored on the latest date among the ``d_*`` columns actually present
    in the sales file: ``cutoff = max_date - (lookback_days - 1) days``.
    """
    _check_lookback(lookback_days)
    if calendar["d"].duplicated().any():
        dupes = calendar.loc[calendar["d"].duplicated(), "d"].unique()[:5].tolist()
        raise pd.errors.MergeError(f"calendar.csv has duplicate 'd' keys (not m:1): {dupes}")
    day_to_date = calendar.set_index("d")["date"]
    unknown = [d for d in day_columns if d not in day_to_date.index]
    if unknown:
        raise ValueError(f"Sales day columns missing from calendar.csv: {unknown[:5]}")
    if lookback_days is None:
        return list(day_columns)

    dates = pd.to_datetime(day_to_date.loc[list(day_columns)])
    cutoff = dates.max() - pd.Timedelta(days=lookback_days - 1)
    return [d for d, dt in zip(day_columns, dates, strict=True) if dt >= cutoff]


def _read_filtered_sales(
    sales_path: Path,
    stores: Sequence[str],
    categories: Sequence[str],
    day_columns: Sequence[str],
) -> pd.DataFrame:
    """Read only ID + selected day columns, keeping requested stores/categories (pre-melt)."""
    kept: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        sales_path, usecols=ID_VARS + list(day_columns), chunksize=_SALES_CHUNK_SIZE
    ):
        mask = chunk["store_id"].isin(stores) & chunk["cat_id"].isin(categories)
        if mask.any():
            kept.append(chunk.loc[mask])
    if not kept:
        raise ValueError(
            f"No rows in {sales_path.name} for stores={list(stores)} categories={list(categories)}."
        )
    return pd.concat(kept, ignore_index=True)


def _read_filtered_prices(
    prices_path: Path, stores: Sequence[str], item_ids: set[str], weeks: set[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read sell_prices.csv in chunks, returning window prices and first observed price week."""
    kept: list[pd.DataFrame] = []
    min_week_parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        prices_path,
        usecols=["store_id", "item_id", "wm_yr_wk", "sell_price"],
        chunksize=_PRICES_CHUNK_SIZE,
    ):
        entity_mask = chunk["store_id"].isin(stores) & chunk["item_id"].isin(item_ids)
        if not entity_mask.any():
            continue
        entity_chunk = chunk.loc[entity_mask]
        priced = entity_chunk.loc[entity_chunk["sell_price"].notna()]
        if not priced.empty:
            min_week_parts.append(
                priced.groupby(["store_id", "item_id"], as_index=False)["wm_yr_wk"].min()
            )
        week_mask = entity_chunk["wm_yr_wk"].isin(weeks)
        if week_mask.any():
            kept.append(entity_chunk.loc[week_mask])

    if kept:
        prices_df = pd.concat(kept, ignore_index=True)
    else:
        prices_df = pd.DataFrame(columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])

    if min_week_parts:
        first_price_week = (
            pd.concat(min_week_parts, ignore_index=True)
            .groupby(["store_id", "item_id"], as_index=False)["wm_yr_wk"]
            .min()
            .rename(columns={"wm_yr_wk": "_first_priced_wk"})
        )
    else:
        first_price_week = pd.DataFrame(columns=["store_id", "item_id", "_first_priced_wk"])

    return prices_df, first_price_week


@overload
def build_m5_sales(
    raw_dir: str | Path,
    stores: Sequence[str] = DEFAULT_STORES,
    categories: Sequence[str] = DEFAULT_CATEGORIES,
    lookback_days: int | None = DEFAULT_LOOKBACK_DAYS,
    *,
    return_report: Literal[False] = False,
) -> pd.DataFrame: ...


@overload
def build_m5_sales(
    raw_dir: str | Path,
    stores: Sequence[str] = DEFAULT_STORES,
    categories: Sequence[str] = DEFAULT_CATEGORIES,
    lookback_days: int | None = DEFAULT_LOOKBACK_DAYS,
    *,
    return_report: Literal[True],
) -> tuple[pd.DataFrame, M5CleaningReport]: ...


def build_m5_sales(
    raw_dir: str | Path,
    stores: Sequence[str] = DEFAULT_STORES,
    categories: Sequence[str] = DEFAULT_CATEGORIES,
    lookback_days: int | None = DEFAULT_LOOKBACK_DAYS,
    *,
    return_report: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, M5CleaningReport]:
    """Build the v0.3 daily panel from raw M5 files (returned unvalidated).

    When ``return_report=True``, returns ``(panel, M5CleaningReport)``;
    otherwise returns ``panel`` only (default).
    """
    if not isinstance(return_report, bool):
        raise TypeError(f"return_report must be a bool, got {return_report!r}.")
    raw_dir = Path(raw_dir)
    stores, categories = list(stores), list(categories)
    _check_lookback(lookback_days)

    sales_path = find_sales_file(raw_dir)
    calendar = pd.read_csv(raw_dir / "calendar.csv", usecols=["date", "wm_yr_wk", "d"])

    # 1. Pre-melt slicing: date window on columns, store/category on rows.
    header = pd.read_csv(sales_path, nrows=0).columns
    all_days = [c for c in header if c.startswith("d_")]
    day_cols = select_day_columns(all_days, calendar, lookback_days)
    wide = _read_filtered_sales(sales_path, stores, categories, day_cols)

    # 2. Wide -> long.
    long_df = wide.melt(
        id_vars=ID_VARS, value_vars=day_cols, var_name="d", value_name="gross_sales_qty"
    )
    del wide

    # 3. Calendar merge (many rows -> one calendar day).
    n_before = len(long_df)
    long_df = long_df.merge(calendar, on="d", how="left", validate="m:1")
    if len(long_df) != n_before:
        raise ValueError("Row count changed after calendar merge.")

    # 4. Price merge (many rows -> one weekly price).
    prices, first_price_week = _read_filtered_prices(
        raw_dir / "sell_prices.csv",
        stores,
        set(long_df["item_id"].unique()),
        set(long_df["wm_yr_wk"].unique()),
    )
    n_before = len(long_df)
    long_df = long_df.merge(
        prices, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="m:1"
    )
    if len(long_df) != n_before:
        raise ValueError("Row count changed after sell_prices merge.")

    # 5. Drop rows without sell_price (Contract v0.3 never emits unit_price=NULL) and
    #    classify drops into pre-launch (before first observed price, or never priced) vs mid-life.
    rows_input = len(long_df)
    missing_price_mask = long_df["sell_price"].isna()
    rows_dropped_total = int(missing_price_mask.sum())
    if rows_dropped_total > 0:
        missing_rows = long_df.loc[
            missing_price_mask, ["store_id", "item_id", "wm_yr_wk"]
        ].merge(first_price_week, on=["store_id", "item_id"], how="left", validate="m:1")
        has_first_priced_wk = missing_rows["_first_priced_wk"].notna()
        is_pre_launch = ~has_first_priced_wk
        if has_first_priced_wk.any():
            is_pre_launch = is_pre_launch.copy()
            is_pre_launch.loc[has_first_priced_wk] = (
                missing_rows.loc[has_first_priced_wk, "wm_yr_wk"]
                < missing_rows.loc[has_first_priced_wk, "_first_priced_wk"]
            )
        rows_dropped_pre_launch = int(is_pre_launch.sum())
        rows_dropped_mid_life = rows_dropped_total - rows_dropped_pre_launch
    else:
        rows_dropped_pre_launch = 0
        rows_dropped_mid_life = 0

    long_df = long_df.loc[~missing_price_mask]

    # 6. Map to contract v0.3. Unobserved signals are NULL, never fabricated defaults.
    n = len(long_df)
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(long_df["date"].to_numpy()),
            "product_id": long_df["item_id"].to_numpy(),
            "warehouse_id": long_df["store_id"].to_numpy(),
            "category_id": long_df["cat_id"].to_numpy(),
            "gross_sales_qty": long_df["gross_sales_qty"].to_numpy(dtype="float64"),
            "returned_qty": np.full(n, np.nan),
            "net_sales_qty": np.full(n, np.nan),
            "unit_price": long_df["sell_price"].to_numpy(dtype="float64"),
            # M5 zeros mean "no purchase", not "empty shelf": stockout is unknown (NA).
            "stockout_flag": pd.array([pd.NA] * n, dtype="boolean"),
            "availability": np.full(n, np.nan),
            "is_returns_observed": pd.array(
                [M5_CAPABILITIES.returns_observed] * n, dtype="boolean"
            ),
            "is_inventory_observed": pd.array(
                [M5_CAPABILITIES.inventory_observed] * n, dtype="boolean"
            ),
        }
    )
    out = out[list(DAILY_PANEL_COLUMNS)]
    result = out.sort_values(["warehouse_id", "product_id", "date"]).reset_index(drop=True)
    if return_report:
        report = M5CleaningReport(
            rows_input=rows_input,
            rows_dropped_missing_price_total=rows_dropped_total,
            rows_dropped_missing_price_pre_launch=rows_dropped_pre_launch,
            rows_dropped_missing_price_mid_life=rows_dropped_mid_life,
            rows_output_panel=len(result),
        )
        return result, report
    return result


def summarize_panel(df: pd.DataFrame) -> dict:
    """Summary statistics for a validated panel."""
    return {
        "rows": len(df),
        "date_min": df["date"].min().date().isoformat(),
        "date_max": df["date"].max().date().isoformat(),
        "n_days": int(df["date"].nunique()),
        "unique_products": int(df["product_id"].nunique()),
        "warehouses": sorted(df["warehouse_id"].astype(str).unique().tolist()),
        "unit_price_min": float(df["unit_price"].min()),
        "unit_price_max": float(df["unit_price"].max()),
    }


def ingest_m5(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    stores: Sequence[str] = DEFAULT_STORES,
    categories: Sequence[str] = DEFAULT_CATEGORIES,
    lookback_days: int | None = DEFAULT_LOOKBACK_DAYS,
) -> dict:
    """Build, validate (strict 12 columns), and save the M5 slice. Returns a summary dict."""
    df = build_m5_sales(raw_dir, stores, categories, lookback_days)
    path = save_sales_parquet(df, output_path, strict_columns=True)
    return {
        "output_path": str(path),
        **summarize_panel(df),
        "file_size_mb": path.stat().st_size / (1024 * 1024),
        "capabilities": M5_CAPABILITIES,
    }


def format_summary(summary: dict) -> str:
    return "\n".join(
        [
            "M5 ingestion complete (contract v0.3)",
            f"  Output:          {summary['output_path']}",
            f"  Rows:            {summary['rows']:,}",
            f"  Date range:      {summary['date_min']} -> {summary['date_max']} ({summary['n_days']} days)",
            f"  Warehouses:      {', '.join(summary['warehouses'])}",
            f"  Unique products: {summary['unique_products']:,}",
            f"  Unit price:      min={summary['unit_price_min']:.2f} max={summary['unit_price_max']:.2f}",
            f"  File size:       {summary['file_size_mb']:.2f} MB",
            f"  Capabilities:    {summary['capabilities']}",
        ]
    )


def parse_lookback(value: str) -> int | None:
    """argparse type: positive int, or 'none'/'all' for full history."""
    if value.strip().lower() in {"none", "all"}:
        return None
    try:
        days = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid lookback {value!r}") from exc
    if days < 1:
        raise argparse.ArgumentTypeError("lookback must be >= 1 (or 'none' for full history)")
    return days


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert raw M5 Walmart data to the SYNCORE v0.3 daily panel."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", "--output-path", dest="output_path", type=Path,
                        default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--stores", nargs="+", default=list(DEFAULT_STORES))
    parser.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--lookback-days", type=parse_lookback, default=DEFAULT_LOOKBACK_DAYS,
                        help="Last N inclusive calendar days (default 730); 'none' = full history.")
    args = parser.parse_args(argv)

    summary = ingest_m5(
        args.raw_dir, args.output_path, args.stores, args.categories, args.lookback_days
    )
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
