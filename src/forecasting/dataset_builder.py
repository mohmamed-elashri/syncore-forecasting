"""Daily panel builder (Part A, contract v0.3).

Single entry point that turns a raw source into a validated 12-column daily panel
plus its :class:`SchemaCapabilities`. Sources are never merged into one table.

Usage (from repo root, Windows PowerShell):
    $env:PYTHONPATH = "src"
    .\\.venv\\Scripts\\python.exe -m forecasting.dataset_builder --source m5 `
        --raw-dir data/raw/m5 --output data/processed/m5_sample_panel.parquet
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

import pandas as pd

from forecasting.ingestion import m5, online_retail
from forecasting.schemas import (
    CONTRACT_VERSION,
    PRIMARY_KEY_COLUMNS,
    SchemaCapabilities,
    missing_vs_zero_report,
    save_sales_parquet,
    validate_sales_df,
)

SUPPORTED_SOURCES: tuple[str, ...] = ("m5", "online_retail")
UPCOMING_SOURCES: dict[str, str] = {}
SOURCE_CURRENCIES: dict[str, str] = {
    "m5": "USD",
    "online_retail": "GBP",
}


def _resolve_source_file(source: str, raw_dir: Path | str) -> str:
    """Return the actual raw filename discovered for ``source``."""
    if source == "m5":
        return m5.find_sales_file(raw_dir).name
    return online_retail.discover_raw_file(raw_dir).name


class _UnsetType(Enum):
    UNSET = "UNSET"


_UNSET = _UnsetType.UNSET


def _build_daily_panel_with_report(
    source: str,
    raw_dir: Path | str,
    *,
    stores: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    countries: Sequence[str] | str | _UnsetType | None = _UNSET,
    lookback_days: int | None = 730,
    output_path: Path | str | None = None,
    strict_columns: bool = True,
    densify: bool = True,
) -> tuple[pd.DataFrame, SchemaCapabilities, pd.DataFrame]:
    if not isinstance(densify, bool):
        raise TypeError(f"densify must be a bool, got {densify!r}.")
    source = source.strip().lower()
    if source in UPCOMING_SOURCES:
        raise NotImplementedError(
            f"Source '{source}' is not implemented yet (upcoming in {UPCOMING_SOURCES[source]}). "
            f"Supported sources: {list(SUPPORTED_SOURCES)}."
        )
    if source not in SUPPORTED_SOURCES:
        raise ValueError(
            f"Unknown source '{source}'. Supported: {list(SUPPORTED_SOURCES)}; "
            f"upcoming: {list(UPCOMING_SOURCES)}."
        )

    m5_cleaning_report: m5.M5CleaningReport | None = None
    cleaning_report: online_retail.OnlineRetailCleaningReport | None = None
    resolved_countries: tuple[str, ...] | None = None
    if source == "m5":
        if not densify:
            raise ValueError(
                "densify=False (--no-densify) is only supported for source='online_retail', not 'm5'."
            )
        if countries is not _UNSET:
            raise ValueError(
                "countries (--countries) is only supported for source='online_retail', not 'm5'."
            )
        resolved_stores = list(stores) if stores is not None else list(m5.DEFAULT_STORES)
        resolved_categories = (
            list(categories) if categories is not None else list(m5.DEFAULT_CATEGORIES)
        )
        raw, m5_cleaning_report = m5.build_m5_sales(
            raw_dir,
            stores=resolved_stores,
            categories=resolved_categories,
            lookback_days=lookback_days,
            return_report=True,
        )
        declared = m5.M5_CAPABILITIES
    else:  # source == "online_retail"
        if stores is not None:
            stores_list = list(stores)
            if len(stores_list) != 1:
                raise ValueError(
                    "Online Retail II is a single-warehouse source (do not fabricate multiple "
                    f"warehouses); expected exactly 1 store/warehouse_id, got {stores_list}."
                )
            warehouse_id = stores_list[0]
        else:
            warehouse_id = online_retail.DEFAULT_WAREHOUSE_ID

        if categories is not None:
            cats_list = list(categories)
            if len(cats_list) != 1:
                raise ValueError(
                    "Online Retail II is a single-category source; expected exactly 1 "
                    f"category_id, got {cats_list}."
                )
            category_id = cats_list[0]
        else:
            category_id = online_retail.DEFAULT_CATEGORY_ID

        resolved_stores = [warehouse_id]
        resolved_categories = [category_id]
        effective_countries: Sequence[str] | str | None = (
            online_retail.DEFAULT_COUNTRIES if countries is _UNSET else countries
        )
        resolved_countries = online_retail.normalize_countries(effective_countries)
        raw, cleaning_report = online_retail.build_online_retail_sales(
            raw_dir,
            warehouse_id=warehouse_id,
            category_id=category_id,
            countries=resolved_countries,
            lookback_days=lookback_days,
            densify=densify,
            return_report=True,
        )
        declared = online_retail.ONLINE_RETAIL_CAPABILITIES

    panel = validate_sales_df(raw, strict_columns=strict_columns)

    duplicates = int(panel.duplicated(subset=PRIMARY_KEY_COLUMNS).sum())
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate rows for key {PRIMARY_KEY_COLUMNS}.")

    observed = SchemaCapabilities.from_dataframe(panel, source_name=declared.source_name)
    if observed != declared:
        raise ValueError(
            f"Panel observation flags {observed} contradict declared capabilities {declared}."
        )

    report = missing_vs_zero_report(panel)

    if output_path is not None:
        metadata: dict[str, object] = {
            "source": source,
            "source_file": _resolve_source_file(source, raw_dir),
            "currency": SOURCE_CURRENCIES[source],
            "lookback_days": lookback_days,
            "stores": resolved_stores,
            "categories": resolved_categories,
            "contract_version": CONTRACT_VERSION,
            "generated_at": datetime.now(UTC).isoformat(),
        }
        if source == "m5":
            if m5_cleaning_report is not None:
                metadata["cleaning_report"] = m5_cleaning_report.as_dict()
        elif source == "online_retail":
            metadata["countries"] = (
                list(resolved_countries) if resolved_countries is not None else None
            )
            metadata["densified"] = bool(densify)
            if cleaning_report is not None:
                metadata["cleaning_report"] = cleaning_report.as_dict()
        save_sales_parquet(
            panel, output_path, strict_columns=strict_columns, metadata=metadata
        )

    return panel, declared, report


def build_daily_panel(
    source: str,
    raw_dir: Path | str,
    *,
    stores: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    countries: Sequence[str] | str | _UnsetType | None = _UNSET,
    lookback_days: int | None = 730,
    output_path: Path | str | None = None,
    strict_columns: bool = True,
    densify: bool = True,
) -> tuple[pd.DataFrame, SchemaCapabilities]:
    """Build, validate, and optionally save a daily panel for ``source``.

    ``stores`` / ``categories`` default to the source defaults (M5: CA_1 + TX_1, FOODS).
    ``countries`` applies to ``online_retail`` (default ``("United Kingdom",)``; pass
    ``None`` or ``"all"`` to disable country filtering).
    ``strict_columns=True`` keeps exactly the 12 contract columns at the hand-off boundary.
    ``densify`` controls Active-Span Open-Days Densification for ``online_retail`` (default ``True``).
    """
    panel, capabilities, _ = _build_daily_panel_with_report(
        source,
        raw_dir,
        stores=stores,
        categories=categories,
        countries=countries,
        lookback_days=lookback_days,
        output_path=output_path,
        strict_columns=strict_columns,
        densify=densify,
    )
    return panel, capabilities


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a SYNCORE v0.3 daily panel.")
    parser.add_argument("--source", required=True,
                        choices=sorted(SUPPORTED_SOURCES + tuple(UPCOMING_SOURCES)))
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", "--output-path", dest="output_path", type=Path, default=None)
    parser.add_argument("--stores", nargs="+", default=None)
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument(
        "--countries",
        nargs="+",
        default=None,
        help=(
            "Country filter for online_retail (defaults to ['United Kingdom'] when omitted "
            "for online_retail; pass 'all' to disable country filtering)."
        ),
    )
    parser.add_argument("--lookback-days", type=m5.parse_lookback, default=730,
                        help="Last N inclusive calendar days (default 730); 'none' = full history.")
    parser.add_argument(
        "--no-densify",
        action="store_false",
        dest="densify",
        default=True,
        help="Disable active-span open-days densification (online_retail only; keeps sparse rows).",
    )
    args = parser.parse_args(argv)

    panel, capabilities, report = _build_daily_panel_with_report(
        args.source,
        args.raw_dir,
        stores=args.stores,
        categories=args.categories,
        countries=_UNSET if args.countries is None else args.countries,
        lookback_days=args.lookback_days,
        output_path=args.output_path,
        densify=args.densify,
    )

    with pd.option_context("display.width", 120, "display.float_format", "{:.2f}".format):
        print(f"Daily panel built (source={args.source})")
        print(f"  Shape:        {panel.shape}")
        print(f"  Date range:   {panel['date'].min().date()} -> {panel['date'].max().date()}")
        print(f"  Capabilities: {capabilities}")
        if args.output_path is not None:
            size_mb = Path(args.output_path).stat().st_size / (1024 * 1024)
            print(f"  Output:       {args.output_path} ({size_mb:.2f} MB)")
        print("  missing_vs_zero_report:")
        print(report.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
