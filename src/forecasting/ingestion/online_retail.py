"""Online Retail II ingestion adapter (Part A, contract v0.3).

Converts UCI Online Retail II transaction data (multi-sheet ``.xlsx`` or ``.csv``)
into the 12-column daily panel (``DAILY_PANEL_COLUMNS``). Online Retail II observes
returns/cancellations but NOT inventory, so:

- ``is_returns_observed = True``, ``is_inventory_observed = False`` (pandas ``boolean``)
- ``returned_qty >= 0`` and ``net_sales_qty = gross_sales_qty - returned_qty`` (negative allowed)
- ``availability = NaN`` and ``stockout_flag = pd.NA`` (no fabricated v0.2 defaults)

Usage (from repo root, Windows PowerShell):
    $env:PYTHONPATH = "src"
    .\\.venv\\Scripts\\python.exe -m forecasting.ingestion.online_retail `
        --raw-dir data/raw/online_retail `
        --output data/processed/online_retail_sample_panel.parquet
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
    validate_sales_df,
)

DEFAULT_RAW_DIR = Path("data/raw/online_retail")
DEFAULT_OUTPUT_PATH = Path("data/processed/online_retail_sample_panel.parquet")
DEFAULT_WAREHOUSE_ID = "UK_MAIN"
DEFAULT_CATEGORY_ID = "GENERAL"
DEFAULT_COUNTRIES: tuple[str, ...] = ("United Kingdom",)
DEFAULT_LOOKBACK_DAYS: int | None = 730

ONLINE_RETAIL_CAPABILITIES = SchemaCapabilities(
    returns_observed=True,
    inventory_observed=False,
    source_name="online_retail",
)

NON_PRODUCT_STOCK_CODES: frozenset[str] = frozenset(
    {
        "POST",
        "DOT",
        "M",
        "C2",
        "D",
        "S",
        "BANK CHARGES",
        "AMAZONFEE",
        "CRUK",
        "B",
        "PADS",
    }
)
NON_PRODUCT_STOCK_PREFIXES: tuple[str, ...] = ("ADJUST", "TEST", "GIFT_")

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "Invoice",
    "StockCode",
    "Quantity",
    "InvoiceDate",
    "Price",
)
_COLUMN_ALIASES: dict[str, str] = {
    "InvoiceNo": "Invoice",
    "UnitPrice": "Price",
    "CustomerID": "Customer ID",
}
_RAW_STRING_DTYPES: dict[str, str] = {
    "Invoice": "string",
    "InvoiceNo": "string",
    "StockCode": "string",
}


@dataclass(frozen=True)
class OnlineRetailCleaningReport:
    """Structured row-level cleaning audit for Online Retail II ingestion."""

    rows_input: int
    dropped_missing_keys_or_dates: int
    dropped_country_filter: int
    dropped_adjustment_invoices: int
    dropped_non_product_stock_codes: int
    dropped_invalid_quantity: int
    dropped_zero_quantity: int
    dropped_invalid_or_non_positive_price: int
    dropped_anomalous_cancellations: int
    dropped_outside_lookback: int
    rows_after_cleaning: int
    rows_output_panel: int

    def __post_init__(self) -> None:
        fields = (
            "rows_input",
            "dropped_missing_keys_or_dates",
            "dropped_country_filter",
            "dropped_adjustment_invoices",
            "dropped_non_product_stock_codes",
            "dropped_invalid_quantity",
            "dropped_zero_quantity",
            "dropped_invalid_or_non_positive_price",
            "dropped_anomalous_cancellations",
            "dropped_outside_lookback",
            "rows_after_cleaning",
            "rows_output_panel",
        )
        for field_name in fields:
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{field_name} must be a non-negative int, got {val!r}.")
        if self.rows_input - self.total_dropped != self.rows_after_cleaning:
            raise ValueError(
                "Cleaning report reconciliation mismatch: "
                f"rows_input ({self.rows_input}) - total_dropped ({self.total_dropped}) "
                f"!= rows_after_cleaning ({self.rows_after_cleaning})."
            )

    @property
    def total_dropped(self) -> int:
        return (
            self.dropped_missing_keys_or_dates
            + self.dropped_country_filter
            + self.dropped_adjustment_invoices
            + self.dropped_non_product_stock_codes
            + self.dropped_invalid_quantity
            + self.dropped_zero_quantity
            + self.dropped_invalid_or_non_positive_price
            + self.dropped_anomalous_cancellations
            + self.dropped_outside_lookback
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "rows_input": self.rows_input,
            "dropped_missing_keys_or_dates": self.dropped_missing_keys_or_dates,
            "dropped_country_filter": self.dropped_country_filter,
            "dropped_adjustment_invoices": self.dropped_adjustment_invoices,
            "dropped_non_product_stock_codes": self.dropped_non_product_stock_codes,
            "dropped_invalid_quantity": self.dropped_invalid_quantity,
            "dropped_zero_quantity": self.dropped_zero_quantity,
            "dropped_invalid_or_non_positive_price": self.dropped_invalid_or_non_positive_price,
            "dropped_anomalous_cancellations": self.dropped_anomalous_cancellations,
            "dropped_outside_lookback": self.dropped_outside_lookback,
            "total_dropped": self.total_dropped,
            "rows_after_cleaning": self.rows_after_cleaning,
            "rows_output_panel": self.rows_output_panel,
        }


def _check_lookback(lookback_days: int | None) -> None:
    if lookback_days is None:
        return
    if isinstance(lookback_days, bool) or not isinstance(lookback_days, (int, np.integer)):
        raise TypeError(f"lookback_days must be an int or None, got {lookback_days!r}.")
    if lookback_days < 1:
        raise ValueError(
            f"lookback_days must be >= 1 (or None for full history), got {lookback_days}."
        )


def normalize_countries(
    countries: Sequence[str] | str | None,
) -> tuple[str, ...] | None:
    """Normalize country filter.

    Returns ``None`` when filtering is disabled (``countries=None``, ``"all"``, or
    ``["all"]``), otherwise a non-empty tuple of stripped country names.
    """
    if countries is None:
        return None
    if isinstance(countries, str):
        stripped = countries.strip()
        if not stripped:
            raise ValueError("countries filter must contain at least one non-empty country name.")
        if stripped.casefold() == "all":
            return None
        return (stripped,)
    items = [str(c).strip() for c in countries if str(c).strip()]
    if not items:
        raise ValueError("countries filter must contain at least one non-empty country name.")
    if any(item.casefold() == "all" for item in items):
        if len(items) == 1:
            return None
        raise ValueError("countries filter cannot combine 'all' with specific country names.")
    return tuple(items)


def discover_raw_file(raw_path: Path | str) -> Path:
    """Resolve a direct .xlsx/.csv file or auto-discover inside a directory."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Online Retail path does not exist: {raw_path}")
    if raw_path.is_file():
        suffix = raw_path.suffix.lower()
        if suffix not in {".xlsx", ".csv"}:
            raise ValueError(
                f"Unsupported Online Retail file format '{suffix}' for {raw_path}. "
                "Expected '.xlsx' or '.csv'."
            )
        return raw_path

    # Directory discovery order: online_retail_II.xlsx -> any .xlsx -> online_retail_II.csv -> any .csv
    preferred_xlsx = raw_path / "online_retail_II.xlsx"
    if preferred_xlsx.is_file():
        return preferred_xlsx
    xlsx_files = sorted(p for p in raw_path.glob("*.xlsx") if p.is_file())
    if xlsx_files:
        return xlsx_files[0]

    preferred_csv = raw_path / "online_retail_II.csv"
    if preferred_csv.is_file():
        return preferred_csv
    csv_files = sorted(p for p in raw_path.glob("*.csv") if p.is_file())
    if csv_files:
        return csv_files[0]

    raise FileNotFoundError(
        f"No Online Retail II .xlsx or .csv file found in {raw_path}."
    )


def _normalize_raw_columns(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    """Strip header whitespace, normalize aliases, and verify required columns."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    rename_map = {
        alias: canonical
        for alias, canonical in _COLUMN_ALIASES.items()
        if alias in out.columns and canonical not in out.columns
    }
    if rename_map:
        out = out.rename(columns=rename_map)

    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(
            f"Missing required Online Retail columns in {source_label}: {missing}"
        )
    out["Invoice"] = out["Invoice"].astype("string")
    out["StockCode"] = out["StockCode"].astype("string")
    return out


def load_online_retail_raw(raw_path: Path | str) -> pd.DataFrame:
    """Load raw Online Retail II data from a directory or ``.xlsx``/``.csv`` file.

    For multi-sheet ``.xlsx`` workbooks, non-empty sheets are sorted chronologically by
    their minimum parsed ``InvoiceDate``. For each earlier sheet, only rows with
    ``InvoiceDate.dt.floor("D") < next_sheet_min_date`` are kept so overlapping dates
    (e.g. ``2010-12-01`` through ``2010-12-09`` in UCI Online Retail II) are never
    double-counted and the later sheet is authoritative.
    """
    file_path = discover_raw_file(raw_path)
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        try:
            df = pd.read_csv(file_path, dtype=_RAW_STRING_DTYPES)
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"Online Retail CSV file is empty: {file_path}") from exc
        df = _normalize_raw_columns(df, file_path.name)
        if df.empty:
            raise ValueError(f"Online Retail CSV file has no rows: {file_path}")
        return df.reset_index(drop=True)

    # .xlsx workbook (potentially multi-sheet)
    sheets = pd.read_excel(
        file_path,
        sheet_name=None,
        engine="openpyxl",
        dtype=_RAW_STRING_DTYPES,
    )
    non_empty: list[tuple[str, pd.DataFrame]] = []
    for sheet_name, sheet_df in sheets.items():
        if sheet_df.empty:
            continue
        non_empty.append((sheet_name, _normalize_raw_columns(sheet_df, f"{file_path.name}:{sheet_name}")))

    if not non_empty:
        raise ValueError(f"Online Retail Excel workbook has no non-empty sheets: {file_path}")

    dated_sheets: list[tuple[pd.Timestamp, int, pd.DataFrame, pd.Series]] = []
    undated_sheets: list[pd.DataFrame] = []
    for idx, (_, sheet_df) in enumerate(non_empty):
        parsed = pd.to_datetime(sheet_df["InvoiceDate"], errors="coerce")
        if parsed.notna().any():
            dated_sheets.append((parsed.min(), idx, sheet_df, parsed))
        else:
            undated_sheets.append(sheet_df)

    if not dated_sheets:
        return pd.concat(undated_sheets, ignore_index=True)

    dated_sheets.sort(key=lambda item: (item[0], item[1]))

    parts: list[pd.DataFrame] = []
    for i, (_, _, sheet_df, parsed) in enumerate(dated_sheets):
        if i < len(dated_sheets) - 1:
            next_parsed = dated_sheets[i + 1][3]
            next_sheet_min_date = next_parsed.dt.floor("D").min()
            keep_mask = (parsed.dt.floor("D") < next_sheet_min_date).fillna(False).to_numpy(dtype=bool)
            parts.append(sheet_df.loc[keep_mask])
        else:
            parts.append(sheet_df)

    combined = pd.concat(parts, ignore_index=True)
    combined["Invoice"] = combined["Invoice"].astype("string")
    combined["StockCode"] = combined["StockCode"].astype("string")
    return combined


def _densify_active_span_open_days(agg: pd.DataFrame) -> pd.DataFrame:
    """Expand sparse daily aggregates across store-open dates within each SKU's active span.

    - ``store_open_dates`` is the sorted set of dates with at least one storewide
      transaction (closed days such as Saturdays / UK holidays are never fabricated).
    - Each ``product_id`` is expanded strictly within ``[min_date, max_date]``.
    - Inserted zero-activity rows receive ``gross_sales_qty = 0.0``,
      ``returned_qty = 0.0``, and per-product forward-filled ``unit_price`` (never ``bfill``).
    """
    store_open_dates = np.unique(agg["date"].to_numpy())

    spans = agg.groupby("product_id", sort=True)["date"].agg(["min", "max"]).reset_index()
    start_idx = np.searchsorted(store_open_dates, spans["min"].to_numpy())
    end_idx = np.searchsorted(store_open_dates, spans["max"].to_numpy())
    counts = (end_idx - start_idx + 1).astype(np.int64)

    total_rows = int(counts.sum())
    group_offsets = np.cumsum(counts) - counts
    within_group = np.arange(total_rows, dtype=np.int64) - np.repeat(group_offsets, counts)
    date_idx = np.repeat(start_idx, counts) + within_group

    grid = pd.DataFrame(
        {
            "product_id": spans["product_id"].repeat(counts).reset_index(drop=True).astype("string"),
            "date": pd.Series(store_open_dates[date_idx], dtype="datetime64[us]"),
        }
    )

    merged = grid.merge(
        agg,
        on=["product_id", "date"],
        how="left",
        validate="1:1",
        sort=False,
    )
    merged["gross_sales_qty"] = merged["gross_sales_qty"].fillna(0.0).astype("float64")
    merged["returned_qty"] = merged["returned_qty"].fillna(0.0).astype("float64")
    # Forward-fill per product only (never bfill -> zero future price leakage).
    merged["unit_price"] = (
        merged.groupby("product_id", sort=False)["unit_price"].ffill().astype("float64")
    )
    return merged


@overload
def build_online_retail_sales(
    raw_path: Path | str,
    *,
    warehouse_id: str = DEFAULT_WAREHOUSE_ID,
    category_id: str = DEFAULT_CATEGORY_ID,
    countries: Sequence[str] | str | None = DEFAULT_COUNTRIES,
    lookback_days: int | None = DEFAULT_LOOKBACK_DAYS,
    densify: bool = True,
    return_report: Literal[False] = False,
) -> pd.DataFrame: ...


@overload
def build_online_retail_sales(
    raw_path: Path | str,
    *,
    warehouse_id: str = DEFAULT_WAREHOUSE_ID,
    category_id: str = DEFAULT_CATEGORY_ID,
    countries: Sequence[str] | str | None = DEFAULT_COUNTRIES,
    lookback_days: int | None = DEFAULT_LOOKBACK_DAYS,
    densify: bool = True,
    return_report: Literal[True],
) -> tuple[pd.DataFrame, OnlineRetailCleaningReport]: ...


def build_online_retail_sales(
    raw_path: Path | str,
    *,
    warehouse_id: str = DEFAULT_WAREHOUSE_ID,
    category_id: str = DEFAULT_CATEGORY_ID,
    countries: Sequence[str] | str | None = DEFAULT_COUNTRIES,
    lookback_days: int | None = DEFAULT_LOOKBACK_DAYS,
    densify: bool = True,
    return_report: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, OnlineRetailCleaningReport]:
    """Build and validate a Contract v0.3 daily panel from raw Online Retail II data.

    Defaults to ``countries=("United Kingdom",)`` to match ``DEFAULT_WAREHOUSE_ID="UK_MAIN"``.
    Pass ``countries=None`` or ``countries="all"`` to disable country filtering explicitly.
    When ``return_report=True``, returns ``(panel, OnlineRetailCleaningReport)``;
    otherwise returns ``panel`` only (default).
    """
    _check_lookback(lookback_days)
    resolved_countries = normalize_countries(countries)
    if not isinstance(densify, bool):
        raise TypeError(f"densify must be a bool, got {densify!r}.")
    if not isinstance(return_report, bool):
        raise TypeError(f"return_report must be a bool, got {return_report!r}.")
    warehouse_id = str(warehouse_id).strip()
    category_id = str(category_id).strip()
    if not warehouse_id:
        raise ValueError("warehouse_id must be a non-empty string.")
    if not category_id:
        raise ValueError("category_id must be a non-empty string.")

    df = load_online_retail_raw(raw_path)
    rows_input = len(df)

    # 1. Parse timestamps and normalize Invoice / StockCode strings.
    invoice_date = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    invoice = df["Invoice"].astype("string").str.strip().str.upper()
    stock_code = df["StockCode"].astype("string").str.strip().str.upper()

    valid_keys = (
        invoice_date.notna()
        & invoice.notna()
        & (invoice != "")
        & stock_code.notna()
        & (stock_code != "")
    ).fillna(False).to_numpy(dtype=bool)
    dropped_missing_keys_or_dates = int((~valid_keys).sum())

    df = df.loc[valid_keys].copy()
    df["InvoiceDate"] = invoice_date.loc[valid_keys]
    df["Invoice"] = invoice.loc[valid_keys]
    df["StockCode"] = stock_code.loc[valid_keys]

    # 2. Optional country filter (default: United Kingdom; None/'all' disables filtering).
    if resolved_countries is not None:
        if "Country" not in df.columns:
            raise ValueError("Country column is required when 'countries' filter is specified.")
        allowed_countries = {c.casefold() for c in resolved_countries}
        country_norm = df["Country"].astype("string").str.strip().str.casefold()
        country_mask = country_norm.isin(allowed_countries).fillna(False).to_numpy(dtype=bool)
        dropped_country_filter = int((~country_mask).sum())
        df = df.loc[country_mask]
    else:
        dropped_country_filter = 0

    # 3. Drop adjustment invoices (A*) and non-product stock codes / prefixes.
    is_adjustment = df["Invoice"].str.startswith("A").fillna(False).to_numpy(dtype=bool)
    dropped_adjustment_invoices = int(is_adjustment.sum())
    is_non_product = (
        df["StockCode"].isin(NON_PRODUCT_STOCK_CODES)
        | df["StockCode"].str.startswith(NON_PRODUCT_STOCK_PREFIXES)
    ).fillna(False).to_numpy(dtype=bool)
    non_product_only = (~is_adjustment) & is_non_product
    dropped_non_product_stock_codes = int(non_product_only.sum())
    df = df.loc[~is_adjustment & ~non_product_only]

    # 4. Numeric coercion & quantity/price sanity + anomalous cancellation filter.
    qty = pd.to_numeric(df["Quantity"], errors="coerce")
    price = pd.to_numeric(df["Price"], errors="coerce")
    is_cancel_inv = df["Invoice"].str.startswith("C").fillna(False)

    invalid_qty_mask = (~qty.notna() | ~np.isfinite(qty.fillna(0.0))).to_numpy(dtype=bool)
    zero_qty_mask = (~invalid_qty_mask) & (qty == 0).fillna(False).to_numpy(dtype=bool)
    bad_price_mask = (
        (~invalid_qty_mask & ~zero_qty_mask)
        & (~price.notna() | ~np.isfinite(price.fillna(0.0)) | (price <= 0)).to_numpy(dtype=bool)
    )
    anomalous_cancel_mask = (
        (~invalid_qty_mask & ~zero_qty_mask & ~bad_price_mask)
        & (is_cancel_inv & (qty > 0)).fillna(False).to_numpy(dtype=bool)
    )

    dropped_invalid_quantity = int(invalid_qty_mask.sum())
    dropped_zero_quantity = int(zero_qty_mask.sum())
    dropped_invalid_or_non_positive_price = int(bad_price_mask.sum())
    dropped_anomalous_cancellations = int(anomalous_cancel_mask.sum())

    valid_nums = ~(invalid_qty_mask | zero_qty_mask | bad_price_mask | anomalous_cancel_mask)

    df = df.loc[valid_nums].copy()
    qty = qty.loc[valid_nums].to_numpy(dtype="float64")
    price = price.loc[valid_nums].to_numpy(dtype="float64")
    is_cancel_inv = is_cancel_inv.loc[valid_nums].to_numpy(dtype=bool)

    if df.empty:
        raise ValueError("No valid Online Retail rows remain after cleaning and filtering.")

    # 5. Separate sales vs returns BEFORE daily aggregation.
    is_return = is_cancel_inv | (qty < 0)
    df["date"] = df["InvoiceDate"].dt.floor("D").astype("datetime64[us]")
    df["product_id"] = df["StockCode"].astype("string")
    df["gross_sales_qty"] = np.where(~is_return, qty, 0.0).astype("float64")
    df["returned_qty"] = np.where(is_return, np.abs(qty), 0.0).astype("float64")
    df["Price"] = price

    # 6. Apply inclusive lookback window anchored on max(date).
    if lookback_days is not None:
        cutoff = df["date"].max() - pd.Timedelta(days=lookback_days - 1)
        in_lookback = (df["date"] >= cutoff).to_numpy(dtype=bool)
        dropped_outside_lookback = int((~in_lookback).sum())
        df = df.loc[in_lookback]
    else:
        dropped_outside_lookback = 0

    rows_after_cleaning = len(df)

    # 7. Daily aggregation (unit_price uses median, NEVER sum).
    agg = (
        df.groupby(["date", "product_id"], as_index=False, sort=True)
        .agg(
            gross_sales_qty=("gross_sales_qty", "sum"),
            returned_qty=("returned_qty", "sum"),
            unit_price=("Price", "median"),
        )
    )

    # 8. Active-Span Open-Days Densification (default) or sparse observed-only rows.
    if densify:
        agg = _densify_active_span_open_days(agg)

    n = len(agg)
    panel = pd.DataFrame(
        {
            "date": agg["date"].astype("datetime64[us]"),
            "product_id": agg["product_id"].astype("string"),
            "warehouse_id": pd.array([warehouse_id] * n, dtype="string"),
            "category_id": pd.array([category_id] * n, dtype="string"),
            "gross_sales_qty": agg["gross_sales_qty"].astype("float64"),
            "returned_qty": agg["returned_qty"].astype("float64"),
            # Negative net_sales_qty is explicitly allowed and preserved (no clipping).
            "net_sales_qty": (agg["gross_sales_qty"] - agg["returned_qty"]).astype("float64"),
            "unit_price": agg["unit_price"].astype("float64"),
            # Inventory is NOT observed in Online Retail II -> NULL, never fabricated defaults.
            "stockout_flag": pd.array([pd.NA] * n, dtype="boolean"),
            "availability": np.full(n, np.nan, dtype="float64"),
            "is_returns_observed": pd.array(
                [ONLINE_RETAIL_CAPABILITIES.returns_observed] * n, dtype="boolean"
            ),
            "is_inventory_observed": pd.array(
                [ONLINE_RETAIL_CAPABILITIES.inventory_observed] * n, dtype="boolean"
            ),
        }
    )
    panel = (
        panel[list(DAILY_PANEL_COLUMNS)]
        .sort_values(["date", "product_id", "warehouse_id"])
        .reset_index(drop=True)
    )
    validated = validate_sales_df(panel, strict_columns=True)
    if return_report:
        report = OnlineRetailCleaningReport(
            rows_input=rows_input,
            dropped_missing_keys_or_dates=dropped_missing_keys_or_dates,
            dropped_country_filter=dropped_country_filter,
            dropped_adjustment_invoices=dropped_adjustment_invoices,
            dropped_non_product_stock_codes=dropped_non_product_stock_codes,
            dropped_invalid_quantity=dropped_invalid_quantity,
            dropped_zero_quantity=dropped_zero_quantity,
            dropped_invalid_or_non_positive_price=dropped_invalid_or_non_positive_price,
            dropped_anomalous_cancellations=dropped_anomalous_cancellations,
            dropped_outside_lookback=dropped_outside_lookback,
            rows_after_cleaning=rows_after_cleaning,
            rows_output_panel=len(validated),
        )
        return validated, report
    return validated


def ingest_online_retail(
    raw_path: Path | str,
    output_path: Path | str | None = None,
    *,
    warehouse_id: str = DEFAULT_WAREHOUSE_ID,
    category_id: str = DEFAULT_CATEGORY_ID,
    countries: Sequence[str] | str | None = DEFAULT_COUNTRIES,
    lookback_days: int | None = DEFAULT_LOOKBACK_DAYS,
    densify: bool = True,
) -> pd.DataFrame:
    """Build, validate (strict 12 columns), optionally save, and return the Online Retail II panel."""
    panel = build_online_retail_sales(
        raw_path,
        warehouse_id=warehouse_id,
        category_id=category_id,
        countries=countries,
        lookback_days=lookback_days,
        densify=densify,
    )
    if output_path is not None:
        save_sales_parquet(panel, output_path, strict_columns=True)
    return panel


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
        description="Convert raw Online Retail II data to the SYNCORE v0.3 daily panel."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument(
        "--output", "--output-path", dest="output_path", type=Path, default=None
    )
    parser.add_argument("--warehouse-id", default=DEFAULT_WAREHOUSE_ID)
    parser.add_argument("--category-id", default=DEFAULT_CATEGORY_ID)
    parser.add_argument(
        "--countries",
        nargs="+",
        default=list(DEFAULT_COUNTRIES),
        help="Country filter (default: ['United Kingdom']); pass 'all' to disable filtering.",
    )
    parser.add_argument(
        "--lookback-days",
        type=parse_lookback,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Last N inclusive calendar days (default 730); 'none' = full history.",
    )
    parser.add_argument(
        "--no-densify",
        action="store_false",
        dest="densify",
        default=True,
        help="Disable active-span open-days densification (keep sparse observed rows only).",
    )
    args = parser.parse_args(argv)

    panel = ingest_online_retail(
        args.raw_dir,
        output_path=args.output_path,
        warehouse_id=args.warehouse_id,
        category_id=args.category_id,
        countries=args.countries,
        lookback_days=args.lookback_days,
        densify=args.densify,
    )
    print("Online Retail II ingestion complete (contract v0.3)")
    print(f"  Shape:           {panel.shape}")
    print(f"  Date range:      {panel['date'].min().date()} -> {panel['date'].max().date()}")
    print(f"  Warehouse:       {args.warehouse_id}")
    print(f"  Unique products: {panel['product_id'].nunique():,}")
    print(f"  Negative net:    {int((panel['net_sales_qty'] < 0).sum()):,} rows")
    print(f"  Capabilities:    {ONLINE_RETAIL_CAPABILITIES}")
    if args.output_path is not None:
        size_mb = Path(args.output_path).stat().st_size / (1024 * 1024)
        print(f"  Output:          {args.output_path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
