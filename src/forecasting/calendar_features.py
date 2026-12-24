"""Standalone calendar / event / SNAP / holiday features (Part A, outside the 12-column hand-off).

This module is deliberately NOT part of ``DAILY_PANEL_COLUMNS``: the contract hand-off stays
exactly 12 columns. Calendar features are known exogenous inputs (calendar, events, SNAP and
holidays are known in advance), so they are kept as a separate one-row-per-date table that can
be attached to a panel on demand with :func:`attach_calendar_features`.

Rules:
* ``date`` is always parsed with ``errors="raise"`` and stored as ``datetime64[us]``.
* Missing event / holiday information stays ``pd.NA`` (never a placeholder string).
* No silent regional weekend assumption: callers MUST explicitly specify either
  ``country`` (from :data:`COUNTRY_WEEKEND_DAYS`: ``"EG"``, ``"US"``, ``"UK"``, ``"GB"``)
  or ``weekend_days`` (e.g. ``(4, 5)`` for Egypt Fri/Sat, ``(5, 6)`` for US/UK Sat/Sun).
* No holiday date is hardcoded here; Egypt holidays come only from an external CSV (such as
  :data:`DEFAULT_EGYPT_HOLIDAYS_PATH`, which lists official-decree Egypt public holidays
  including movable religious/lunar dates (e.g. Eid, Mawlid, Sham El-Nessim) plus
  statutory fixed-date projections tagged ``source="statutory_fixed_projection"``).
* Future calendar rows (beyond the sales file) are preserved.

CLI (read-only unless ``--output`` is given)::

    python src/forecasting/calendar_features.py --calendar-path data/raw/m5/calendar.csv --country US
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

DATE_DTYPE = "datetime64[us]"
COUNTRY_WEEKEND_DAYS: dict[str, tuple[int, ...]] = {
    "EG": (4, 5),  # Egypt: Friday (4), Saturday (5)
    "US": (5, 6),  # United States: Saturday (5), Sunday (6)
    "UK": (5, 6),  # United Kingdom: Saturday (5), Sunday (6)
    "GB": (5, 6),  # Great Britain (ISO-3166): Saturday (5), Sunday (6)
}
DEFAULT_WEEKEND_DAYS: tuple[int, ...] = COUNTRY_WEEKEND_DAYS["EG"]
DEFAULT_EGYPT_HOLIDAYS_PATH = Path("data/reference/egypt_holidays.csv")
EVENT_COLUMNS: tuple[str, ...] = ("event_name_1", "event_type_1", "event_name_2", "event_type_2")
SNAP_PREFIX = "snap_"


# --------------------------------------------------------------------------- helpers
def _normalize_date_column(df: pd.DataFrame, label: str) -> pd.Series:
    """Return ``df["date"]`` parsed with ``errors="raise"`` as datetime64[us]; reject nulls."""
    if "date" not in df.columns:
        raise ValueError(f"{label} is missing required column 'date'.")
    raw = df["date"]
    if raw.isna().any():
        raise ValueError(f"{label} has {int(raw.isna().sum())} null 'date' value(s).")
    parsed = pd.to_datetime(raw, errors="raise")
    if parsed.isna().any():  # defensive: e.g. NaT slipped through
        raise ValueError(f"{label} has unparseable 'date' value(s).")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed.astype(DATE_DTYPE)


def _reject_duplicate_dates(dates: pd.Series, label: str) -> None:
    dup = dates.duplicated(keep=False)
    if dup.any():
        sample = dates[dup].drop_duplicates().dt.strftime("%Y-%m-%d").head(5).tolist()
        raise ValueError(f"{label} has duplicate 'date' keys: {sample}")


def _validate_weekend_days(weekend_days: Sequence[int]) -> tuple[int, ...]:
    if isinstance(weekend_days, (str, bytes)) or not hasattr(weekend_days, "__iter__"):
        raise ValueError(f"weekend_days must be a sequence of ints in 0..6, got {weekend_days!r}.")
    days = tuple(weekend_days)
    if not days:
        raise ValueError("weekend_days must contain at least one weekday (0=Mon .. 6=Sun).")
    for d in days:
        if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)):
            raise ValueError(f"weekend_days values must be integers in 0..6, got {d!r}.")
        if not 0 <= int(d) <= 6:
            raise ValueError(f"weekend_days values must be in 0..6 (0=Mon .. 6=Sun), got {d!r}.")
    return tuple(int(d) for d in days)


def _resolve_weekend_days(
    *,
    weekend_days: Sequence[int] | None,
    country: str | None,
) -> tuple[int, ...]:
    """Resolve weekend days from explicit ``country`` and/or ``weekend_days``.

    Requires at least one of ``country`` or ``weekend_days`` to be specified explicitly,
    and rejects inconsistent combinations when both are provided.
    """
    if weekend_days is None and country is None:
        raise ValueError(
            "Must specify either 'country' "
            f"(one of {sorted(COUNTRY_WEEKEND_DAYS)}) or 'weekend_days' "
            "(e.g. (4, 5) for EG or (5, 6) for US/UK) explicitly."
        )

    country_days: tuple[int, ...] | None = None
    if country is not None:
        if not isinstance(country, str) or not country.strip():
            raise ValueError(
                f"country must be a non-empty string in {sorted(COUNTRY_WEEKEND_DAYS)}, "
                f"got {country!r}."
            )
        code = country.strip().upper()
        if code not in COUNTRY_WEEKEND_DAYS:
            raise ValueError(
                f"Unsupported country {country!r}; expected one of "
                f"{sorted(COUNTRY_WEEKEND_DAYS)} or pass explicit weekend_days."
            )
        country_days = COUNTRY_WEEKEND_DAYS[code]

    explicit_days: tuple[int, ...] | None = None
    if weekend_days is not None:
        explicit_days = _validate_weekend_days(weekend_days)

    if country_days is not None and explicit_days is not None:
        if set(explicit_days) != set(country_days):
            raise ValueError(
                f"Inconsistent country={country!r} (weekend_days={country_days}) "
                f"and explicit weekend_days={explicit_days}."
            )
        return explicit_days

    if explicit_days is not None:
        return explicit_days
    assert country_days is not None
    return country_days


def _to_clean_string(series: pd.Series) -> pd.Series:
    """Nullable ``string``; missing, empty and whitespace-only values become ``pd.NA``."""
    out = series.astype("string")
    return out.mask(out.str.strip() == "", pd.NA)


def _normalize_snap(series: pd.Series, col: str) -> pd.Series:
    """Strictly validate a snap column as 0/1 or bool and return ``bool``."""
    if series.isna().any():
        raise ValueError(f"{col} contains null values; expected 0/1 or bool.")
    if not series.isin([0, 1, True, False]).all():
        bad = series[~series.isin([0, 1, True, False])].unique()[:5].tolist()
        raise ValueError(f"{col} must contain only 0/1 or bool values, found: {bad}")
    return series.astype(bool)


def _snap_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if str(c).startswith(SNAP_PREFIX)]


# --------------------------------------------------------------------------- 1. load
def load_m5_calendar(calendar_path: str | Path) -> pd.DataFrame:
    """Read M5 ``calendar.csv``; ``date`` -> ``datetime64[us]``. Future rows are kept."""
    path = Path(calendar_path)
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Calendar file is empty: {path}") from exc
    if "date" not in df.columns:
        raise ValueError(f"Calendar file {path} is missing required column 'date'.")
    if df.empty:
        raise ValueError(f"Calendar file has no rows: {path}")
    df = df.copy()
    df["date"] = _normalize_date_column(df, "calendar")
    _reject_duplicate_dates(df["date"], "calendar")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- 2. build
def _validate_holiday_sources(holiday_sources: Sequence[str]) -> set[str]:
    if isinstance(holiday_sources, (str, bytes)) or not hasattr(holiday_sources, "__iter__"):
        raise ValueError(
            f"holiday_sources must be a sequence of non-empty strings, got {holiday_sources!r}."
        )
    sources = list(holiday_sources)
    if not sources:
        raise ValueError("holiday_sources must contain at least one source name.")
    cleaned: set[str] = set()
    for s in sources:
        if not isinstance(s, str) or not s.strip():
            raise ValueError(
                f"holiday_sources values must be non-empty strings, got {s!r}."
            )
        cleaned.add(s.strip())
    return cleaned


def _load_holidays(
    holidays_path: str | Path,
    *,
    holiday_sources: Sequence[str] | None = None,
) -> pd.DataFrame:
    path = Path(holidays_path)
    try:
        hol = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Holidays file is empty: {path}") from exc
    missing = [c for c in ("date", "holiday_name") if c not in hol.columns]
    if missing:
        raise ValueError(f"Holidays file {path} is missing required column(s): {missing}")
    hol = hol.copy()
    hol["date"] = _normalize_date_column(hol, "holidays")
    _reject_duplicate_dates(hol["date"], "holidays")
    names = _to_clean_string(hol["holiday_name"])
    if names.isna().any():
        raise ValueError("holidays has null/empty 'holiday_name' value(s).")
    if holiday_sources is not None:
        allowed = _validate_holiday_sources(holiday_sources)
        if "source" not in hol.columns:
            raise ValueError(
                f"Holidays file {path} is missing required column 'source' for holiday_sources filtering."
            )
        sources = _to_clean_string(hol["source"])
        if sources.isna().any():
            raise ValueError("holidays has null/empty 'source' value(s).")
        mask = sources.isin(allowed)
        hol = hol.loc[mask]
        names = names.loc[mask]
    return pd.DataFrame(
        {
            "date": hol["date"].astype(DATE_DTYPE),
            "egypt_holiday_name": names.astype("string"),
        }
    )


def build_calendar_features(
    calendar_df: pd.DataFrame,
    *,
    holidays_path: str | Path | None = None,
    holiday_sources: Sequence[str] | None = None,
    weekend_days: tuple[int, ...] | None = None,
    country: str | None = None,
) -> pd.DataFrame:
    """Return one row per unique ``date`` (ascending) with calendar/event/SNAP/holiday features.

    Callers MUST specify either ``country`` (one of :data:`COUNTRY_WEEKEND_DAYS`, e.g.
    ``"EG"``, ``"US"``, ``"UK"``, ``"GB"``) or ``weekend_days`` (0=Mon .. 6=Sun, e.g.
    ``(4, 5)`` for Egypt Fri/Sat or ``(5, 6)`` for US/UK Sat/Sun). Providing neither, or
    providing inconsistent ``country`` and ``weekend_days``, raises :class:`ValueError`.
    ``holidays_path`` defaults to ``None`` (pass :data:`DEFAULT_EGYPT_HOLIDAYS_PATH` or a
    custom CSV to attach Egypt holiday flags). Optional ``holiday_sources`` filters rows by
    the CSV's ``source`` column (e.g. ``("official_decree",)`` to exclude projected dates);
    CSVs without a ``source`` column remain fully supported when ``holiday_sources=None``.
    ``holiday_type`` in the holidays CSV is accepted but unused. If ``event_name_1`` /
    ``event_type_1`` are absent from the input they are returned as all-NA.
    """
    weekend = _resolve_weekend_days(weekend_days=weekend_days, country=country)
    if holiday_sources is not None and holidays_path is None:
        raise ValueError("holiday_sources requires holidays_path to be specified.")
    if not isinstance(calendar_df, pd.DataFrame):
        raise ValueError("calendar_df must be a pandas DataFrame.")
    if calendar_df.empty:
        raise ValueError("calendar_df is empty.")
    dates = _normalize_date_column(calendar_df, "calendar_df")
    _reject_duplicate_dates(dates, "calendar_df")

    src = calendar_df.assign(date=dates).sort_values("date").reset_index(drop=True)
    dt = src["date"].dt
    dow = dt.day_of_week.astype("int64")
    month = dt.month.astype("int64")

    out = pd.DataFrame({"date": src["date"]})
    out["day_of_week"] = dow
    out["is_weekend"] = dow.isin(weekend)
    out["day_of_month"] = dt.day.astype("int64")
    out["month"] = month
    out["is_month_start"] = dt.is_month_start.astype(bool)
    out["is_month_end"] = dt.is_month_end.astype(bool)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)

    # Events: absent optional columns are handled; missing stays pd.NA (no placeholders).
    events = {
        c: _to_clean_string(src[c]) if c in src.columns else pd.Series(pd.NA, index=src.index, dtype="string")
        for c in EVENT_COLUMNS
    }
    has_event = events["event_name_1"].notna() | events["event_name_2"].notna()
    out["has_event"] = has_event.astype(bool)
    for c in EVENT_COLUMNS:
        if c in ("event_name_1", "event_type_1") or c in src.columns:
            out[c] = events[c]

    for col in _snap_columns(src):
        out[col] = _normalize_snap(src[col], col)

    if holidays_path is not None:
        hol = _load_holidays(holidays_path, holiday_sources=holiday_sources)
        n = len(out)
        out = out.merge(hol, on="date", how="left", validate="1:1")
        if len(out) != n:
            raise ValueError("Row count changed after holidays merge.")
        out["is_egypt_holiday"] = out["egypt_holiday_name"].notna().astype(bool)
        out["egypt_holiday_name"] = out["egypt_holiday_name"].astype("string")
        cols = [c for c in out.columns if c not in ("is_egypt_holiday", "egypt_holiday_name")]
        out = out[[*cols, "is_egypt_holiday", "egypt_holiday_name"]]

    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- 3. attach
def attach_calendar_features(
    panel_df: pd.DataFrame,
    calendar_features: pd.DataFrame,
    *,
    include_store_snap: bool = True,
    weekend_days: tuple[int, ...] | None = None,
    country: str | None = None,
) -> pd.DataFrame:
    """Left-merge calendar features onto a panel by ``date`` (m:1). Inputs are never mutated.

    Callers MUST explicitly specify either ``country`` (one of :data:`COUNTRY_WEEKEND_DAYS`)
    or ``weekend_days``. When ``calendar_features`` contains ``is_weekend``, it is verified
    against the resolved weekend schedule so a calendar built for one region cannot be
    silently attached to another.

    With ``include_store_snap`` and a ``warehouse_id`` column, derives ``is_snap_day``
    (nullable ``boolean``) from the state prefix of ``warehouse_id`` (``CA_1`` -> ``snap_CA``);
    stays ``pd.NA`` where the state has no matching ``snap_*`` column.
    """
    weekend = _resolve_weekend_days(weekend_days=weekend_days, country=country)
    panel_dates = _normalize_date_column(panel_df, "panel_df")
    cal = calendar_features.copy()
    cal["date"] = _normalize_date_column(calendar_features, "calendar_features")
    _reject_duplicate_dates(cal["date"], "calendar_features")

    if "is_weekend" in cal.columns:
        if cal["is_weekend"].isna().any():
            raise ValueError("calendar_features['is_weekend'] contains null values.")
        expected_weekend = cal["date"].dt.day_of_week.isin(weekend).to_numpy(dtype=bool)
        actual_weekend = cal["is_weekend"].to_numpy(dtype=bool)
        if not np.array_equal(actual_weekend, expected_weekend):
            raise ValueError(
                "calendar_features['is_weekend'] does not match the specified "
                f"weekend schedule {weekend} (country={country!r})."
            )

    overlap = sorted(set(panel_df.columns) & (set(cal.columns) - {"date"}))
    if overlap:
        raise ValueError(f"panel_df already has calendar feature column(s): {overlap}")
    if include_store_snap and "is_snap_day" in panel_df.columns:
        raise ValueError("panel_df already has column 'is_snap_day'.")

    missing = panel_dates[~panel_dates.isin(cal["date"])]
    if not missing.empty:
        sample = missing.drop_duplicates().dt.strftime("%Y-%m-%d").head(5).tolist()
        raise ValueError(f"panel_df has {missing.nunique()} date(s) missing from calendar_features: {sample}")

    for col in _snap_columns(cal):
        cal[col] = _normalize_snap(cal[col], col)

    left = panel_df.copy()
    left["date"] = panel_dates
    out = left.merge(cal, on="date", how="left", validate="m:1")
    if len(out) != len(panel_df):
        raise ValueError("Row count changed after calendar merge.")
    out.index = panel_df.index

    if include_store_snap and "warehouse_id" in out.columns and _snap_columns(cal):
        state = out["warehouse_id"].astype("string").str.split("_").str[0]
        is_snap = pd.Series(pd.NA, index=out.index, dtype="boolean")
        for st in state.dropna().unique():
            col = f"{SNAP_PREFIX}{st}"
            if col in out.columns:
                mask = (state == st).fillna(False).to_numpy(dtype=bool)
                is_snap[mask] = out.loc[mask, col].astype("boolean")
        out["is_snap_day"] = is_snap

    return out


# --------------------------------------------------------------------------- 4. CLI
def _parse_weekend_days(value: str) -> tuple[int, ...]:
    """Parse comma-separated weekday integers (0=Mon .. 6=Sun), e.g. '4,5' or '5,6'."""
    parts = [p.strip() for p in value.split(",") if p.strip() != ""]
    if not parts:
        raise argparse.ArgumentTypeError(
            "weekend-days must be comma-separated ints in 0..6 (e.g. '4,5')."
        )
    try:
        days = [int(p) for p in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid --weekend-days value {value!r}; expected comma-separated ints in 0..6."
        ) from exc
    try:
        return _validate_weekend_days(days)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build standalone calendar features (M5 calendar.csv).")
    parser.add_argument("--calendar-path", required=True, help="Path to M5 calendar.csv.")
    parser.add_argument(
        "--holidays-path",
        default=None,
        help="Optional external holidays CSV (e.g. data/reference/egypt_holidays.csv).",
    )
    parser.add_argument(
        "--country",
        default=None,
        help=f"Country code for weekend days ({', '.join(sorted(COUNTRY_WEEKEND_DAYS))}).",
    )
    parser.add_argument(
        "--weekend-days",
        type=_parse_weekend_days,
        default=None,
        help="Comma-separated weekend weekday ints (0=Mon .. 6=Sun), e.g. '4,5' (EG) or '5,6' (US/UK).",
    )
    parser.add_argument("--output", default=None, help="Optional Parquet output path (not written if omitted).")
    args = parser.parse_args(argv)

    try:
        features = build_calendar_features(
            load_m5_calendar(args.calendar_path),
            holidays_path=args.holidays_path,
            weekend_days=args.weekend_days,
            country=args.country,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"shape: {features.shape}")
    print(f"date range: {features['date'].min().date()} -> {features['date'].max().date()}")
    print(f"columns: {list(features.columns)}")
    print(f"has_event days: {int(features['has_event'].sum())}")
    for col in _snap_columns(features):
        print(f"{col} days: {int(features[col].sum())}")
    if "is_egypt_holiday" in features.columns:
        print(f"is_egypt_holiday days: {int(features['is_egypt_holiday'].sum())}")
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        features.to_parquet(out_path, engine="pyarrow", index=False)
        print(f"wrote: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
