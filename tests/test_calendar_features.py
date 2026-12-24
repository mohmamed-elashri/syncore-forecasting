"""Tests for forecasting.calendar_features (all fixtures self-contained; no conftest changes)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.calendar_features import (
    COUNTRY_WEEKEND_DAYS,
    DEFAULT_EGYPT_HOLIDAYS_PATH,
    DEFAULT_WEEKEND_DAYS,
    attach_calendar_features,
    build_calendar_features,
    load_m5_calendar,
    main,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

CAL_COLUMNS = [
    "date", "wm_yr_wk", "weekday", "wday", "month", "year", "d",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
    "snap_CA", "snap_TX", "snap_WI",
]


def _calendar_frame(n: int = 10, start: str = "2016-04-18") -> pd.DataFrame:
    dates = pd.date_range(start, periods=n, freq="D")
    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11612,
            "weekday": dates.day_name(),
            "wday": 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i}" for i in range(1, n + 1)],
            "event_name_1": [None] * n,
            "event_type_1": [None] * n,
            "event_name_2": [None] * n,
            "event_type_2": [None] * n,
            "snap_CA": [i % 2 for i in range(n)],
            "snap_TX": [(i + 1) % 2 for i in range(n)],
            "snap_WI": [0] * n,
        }
    )
    # 2016-04-20 (idx 2): single event; 2016-04-22 (idx 4): event_name_2 only.
    df.loc[2, ["event_name_1", "event_type_1"]] = ["TestDay", "Cultural"]
    df.loc[4, ["event_name_2", "event_type_2"]] = ["Second", "Religious"]
    return df


@pytest.fixture
def calendar_csv(tmp_path: Path) -> Path:
    path = tmp_path / "calendar.csv"
    _calendar_frame().to_csv(path, index=False)
    return path


def _write(tmp_path: Path, name: str, df: pd.DataFrame) -> Path:
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


# ------------------------------------------------------------------ load_m5_calendar
def test_load_dtype_unique_and_future_rows_preserved(calendar_csv):
    cal = load_m5_calendar(calendar_csv)
    assert str(cal["date"].dtype) == "datetime64[us]"
    assert cal["date"].is_unique
    assert len(cal) == 10  # nothing dropped, including "future" rows
    assert cal["date"].max() == pd.Timestamp("2016-04-27")


@pytest.mark.parametrize("case", ["duplicate", "null", "missing", "empty_rows", "empty_file", "unparseable"])
def test_load_rejects_bad_input(tmp_path, case):
    df = _calendar_frame()
    if case == "duplicate":
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    elif case == "null":
        df.loc[3, "date"] = None
    elif case == "missing":
        df = df.drop(columns=["date"])
    elif case == "empty_rows":
        df = df.iloc[0:0]
    elif case == "unparseable":
        df.loc[3, "date"] = "not-a-date"
    path = _write(tmp_path, "bad.csv", df)
    if case == "empty_file":
        path.write_text("")
    with pytest.raises(ValueError):
        load_m5_calendar(path)


# ------------------------------------------------------------------ build_calendar_features
def test_build_unique_sorted_us_dates(calendar_csv):
    cal = load_m5_calendar(calendar_csv).iloc[::-1].reset_index(drop=True)  # shuffle order
    feats = build_calendar_features(cal, country="US")
    assert str(feats["date"].dtype) == "datetime64[us]"
    assert feats["date"].is_unique
    assert feats["date"].is_monotonic_increasing
    assert len(feats) == len(cal)


def test_build_rejects_bad_calendars():
    good = _calendar_frame()
    with pytest.raises(ValueError):
        build_calendar_features(good.iloc[0:0], country="US")
    with pytest.raises(ValueError):
        build_calendar_features(good.drop(columns=["date"]), country="US")
    with pytest.raises(ValueError):
        build_calendar_features(pd.concat([good, good.iloc[[0]]], ignore_index=True), country="US")
    nulls = good.copy()
    nulls.loc[1, "date"] = None
    with pytest.raises(ValueError):
        build_calendar_features(nulls, country="US")


@pytest.mark.parametrize("bad", [(7,), (-1, 5), (5.0, 6), ("5",), (True, 6), (), 5])
def test_invalid_weekend_days_rejected(bad):
    with pytest.raises(ValueError):
        build_calendar_features(_calendar_frame(), weekend_days=bad)


def test_missing_country_and_weekend_days_raises():
    cal = _calendar_frame()
    with pytest.raises(ValueError, match="country.*weekend_days"):
        build_calendar_features(cal)

    feats = build_calendar_features(cal, country="US")
    with pytest.raises(ValueError, match="country.*weekend_days"):
        attach_calendar_features(_panel(), feats)


def test_country_mapping_and_conflict_validation():
    assert COUNTRY_WEEKEND_DAYS == {
        "EG": (4, 5),
        "US": (5, 6),
        "UK": (5, 6),
        "GB": (5, 6),
    }
    cal = _calendar_frame(20, start="2016-04-25")

    eg = build_calendar_features(cal, country="EG")
    assert eg[eg["is_weekend"]]["day_of_week"].isin([4, 5]).all()
    assert int(eg["is_weekend"].sum()) == 6

    for code in ("US", "us", "UK", "GB", " gb "):
        western = build_calendar_features(cal, country=code)
        assert western[western["is_weekend"]]["day_of_week"].isin([5, 6]).all()
        assert int(western["is_weekend"].sum()) == 5
        assert not western.loc[western["day_of_week"] == 4, "is_weekend"].any()

    # Consistent country + weekend_days accepted
    consistent = build_calendar_features(cal, country="US", weekend_days=(5, 6))
    pd.testing.assert_frame_equal(consistent, build_calendar_features(cal, country="US"))

    # Inconsistent country + weekend_days rejected
    with pytest.raises(ValueError, match="Inconsistent"):
        build_calendar_features(cal, country="EG", weekend_days=(5, 6))
    with pytest.raises(ValueError, match="Inconsistent"):
        build_calendar_features(cal, country="US", weekend_days=(4, 5))

    # Unsupported or blank country rejected
    with pytest.raises(ValueError, match="Unsupported country"):
        build_calendar_features(cal, country="FR")
    with pytest.raises(ValueError, match="country"):
        build_calendar_features(cal, country="   ")

    # attach_calendar_features rejects mismatched calendar is_weekend vs requested country
    with pytest.raises(ValueError, match="does not match"):
        attach_calendar_features(_panel(), build_calendar_features(_calendar_frame(), country="EG"), country="US")


@pytest.mark.parametrize("bad_value", [2, "yes", -1, 0.5])
def test_bad_snap_values_rejected(bad_value):
    cal = _calendar_frame().astype({"snap_CA": "object"})
    cal.loc[1, "snap_CA"] = bad_value
    with pytest.raises(ValueError, match="snap_CA"):
        build_calendar_features(cal, country="US")


def test_null_snap_rejected():
    cal = _calendar_frame().astype({"snap_TX": "float64"})
    cal.loc[1, "snap_TX"] = np.nan
    with pytest.raises(ValueError, match="snap_TX"):
        build_calendar_features(cal, country="US")


def test_snap_normalized_to_bool_and_bool_input_accepted():
    cal = _calendar_frame()
    cal["snap_WI"] = cal["snap_WI"].astype(bool)
    feats = build_calendar_features(cal, country="US")
    for col in ("snap_CA", "snap_TX", "snap_WI"):
        assert feats[col].dtype == bool
    assert int(feats["snap_CA"].sum()) == 5


def test_events_stay_na_and_has_event_accurate(calendar_csv):
    feats = build_calendar_features(load_m5_calendar(calendar_csv), country="US")
    for col in ("event_name_1", "event_type_1", "event_name_2", "event_type_2"):
        assert str(feats[col].dtype) == "string"
    assert feats["has_event"].dtype == bool
    assert feats.loc[feats["has_event"], "date"].dt.strftime("%Y-%m-%d").tolist() == ["2016-04-20", "2016-04-22"]
    no_event = feats[~feats["has_event"]]
    assert no_event["event_name_1"].isna().all() and no_event["event_type_1"].isna().all()
    assert "none" not in set(feats["event_name_1"].dropna().str.lower())
    assert feats.loc[feats["date"] == "2016-04-20", "event_name_1"].iloc[0] == "TestDay"


def test_empty_string_events_become_na():
    cal = _calendar_frame()
    cal["event_name_1"] = cal["event_name_1"].fillna("")
    cal.loc[0, "event_name_1"] = "   "
    feats = build_calendar_features(cal, country="US")
    assert feats["event_name_1"].dropna().tolist() == ["TestDay"]


def test_absent_event_columns_handled():
    cal = _calendar_frame().drop(columns=["event_name_2", "event_type_2"])
    feats = build_calendar_features(cal, country="US")
    assert "event_name_2" not in feats.columns and "event_type_2" not in feats.columns
    assert int(feats["has_event"].sum()) == 1

    bare = _calendar_frame()[["date"]]
    feats = build_calendar_features(bare, country="US")
    assert not feats["has_event"].any()
    assert feats["event_name_1"].isna().all()
    assert not [c for c in feats.columns if c.startswith("snap_")]


def test_cyclical_bounds_and_values():
    feats = build_calendar_features(_calendar_frame(60), country="US")
    for col in ("dow_sin", "dow_cos", "month_sin", "month_cos"):
        assert feats[col].between(-1.0, 1.0).all()
    monday = feats[feats["day_of_week"] == 0].iloc[0]
    assert monday["dow_sin"] == pytest.approx(0.0) and monday["dow_cos"] == pytest.approx(1.0)
    april = feats[feats["month"] == 4].iloc[0]
    assert april["month_sin"] == pytest.approx(np.sin(2 * np.pi * 3 / 12))


def test_calendar_basics_and_explicit_regional_weekends():
    # 2016-04-25 is a Monday; 20 days -> through Saturday 2016-05-14 (spans Apr 30 / May 1).
    cal = _calendar_frame(20, start="2016-04-25")

    # Egypt Friday (4) / Saturday (5) via country="EG"
    assert DEFAULT_WEEKEND_DAYS == (4, 5)
    egypt = build_calendar_features(cal, country="EG")
    assert egypt.loc[0, "day_of_week"] == 0
    assert egypt[egypt["is_weekend"]]["day_of_week"].isin([4, 5]).all()
    assert egypt["is_weekend"].sum() == 6  # Fri/Sat: Apr 29, 30, May 6, 7, 13, 14
    assert egypt.loc[egypt["day_of_week"].isin([4, 5]), "is_weekend"].all()
    assert not egypt.loc[egypt["day_of_week"] == 6, "is_weekend"].any()
    assert bool(egypt.loc[egypt["date"] == "2016-04-30", "is_month_end"].iloc[0])
    assert bool(egypt.loc[egypt["date"] == "2016-05-01", "is_month_start"].iloc[0])
    assert egypt["day_of_month"].between(1, 31).all()

    # Explicit US Sat/Sun (5, 6)
    us = build_calendar_features(cal, weekend_days=(5, 6))
    assert us[us["is_weekend"]]["day_of_week"].isin([5, 6]).all()
    assert us["is_weekend"].sum() == 5  # Sat/Sun: Apr 30, May 1, 7, 8, 14
    assert not us.loc[us["day_of_week"] == 4, "is_weekend"].any()


def test_reference_egypt_holidays_csv_end_to_end():
    assert DEFAULT_EGYPT_HOLIDAYS_PATH == Path("data/reference/egypt_holidays.csv")
    holidays_path = (
        DEFAULT_EGYPT_HOLIDAYS_PATH
        if DEFAULT_EGYPT_HOLIDAYS_PATH.exists()
        else REPO_ROOT / DEFAULT_EGYPT_HOLIDAYS_PATH
    )
    assert holidays_path.is_file()

    raw_hol = pd.read_csv(holidays_path)
    assert list(raw_hol.columns) == ["date", "holiday_name", "holiday_type", "source"]
    assert raw_hol["date"].is_unique
    assert int(raw_hol["date"].duplicated().sum()) == 0
    assert raw_hol["date"].is_monotonic_increasing
    assert set(raw_hol["holiday_type"]) == {"fixed_national", "movable_national", "religious"}
    assert len(raw_hol) == 125
    assert raw_hol["date"].nunique() == 125
    source_counts = raw_hol["source"].value_counts().to_dict()
    assert source_counts == {"official_decree": 118, "statutory_fixed_projection": 7}

    dates = pd.date_range("2014-01-01", "2027-12-31", freq="D")
    feats = build_calendar_features(
        pd.DataFrame({"date": dates}), holidays_path=holidays_path, country="EG"
    )
    assert int(feats["is_egypt_holiday"].sum()) == 125

    # Filtering by holiday_sources=("official_decree",) excludes 2027 projections while keeping 2014-2026
    official_only = build_calendar_features(
        pd.DataFrame({"date": dates}),
        holidays_path=holidays_path,
        holiday_sources=("official_decree",),
        country="EG",
    )
    assert int(official_only["is_egypt_holiday"].sum()) == 118
    assert not official_only.loc[official_only["date"].dt.year == 2027, "is_egypt_holiday"].any()
    assert int(official_only.loc[official_only["date"].dt.year <= 2026, "is_egypt_holiday"].sum()) == 118

    projected_only = build_calendar_features(
        pd.DataFrame({"date": dates}),
        holidays_path=holidays_path,
        holiday_sources=("statutory_fixed_projection",),
        country="EG",
    )
    assert int(projected_only["is_egypt_holiday"].sum()) == 7
    assert projected_only.loc[projected_only["is_egypt_holiday"], "date"].dt.year.unique().tolist() == [2027]

    indexed = feats.set_index("date")
    for dt_str, expected_name in [
        ("2015-01-25", "January 25 Revolution & Police Day"),
        ("2015-10-06", "Armed Forces Day"),
        ("2026-01-29", "January 25 Revolution & Police Day"),  # Cabinet-shifted from 2026-01-25
        ("2026-10-06", "Armed Forces Day"),
        ("2014-10-06", "Armed Forces Day / Eid al-Adha - Day 3"),
        ("2014-04-21", "Sham El-Nessim"),
        ("2014-07-28", "Eid al-Fitr - Day 1"),
    ]:
        row = indexed.loc[pd.Timestamp(dt_str)]
        assert bool(row["is_egypt_holiday"]) is True
        assert pd.notna(row["egypt_holiday_name"])
        assert row["egypt_holiday_name"] == expected_name

    for non_holiday_str in [
        "2026-01-25",  # Observed on 2026-01-29 by Cabinet decree
        "2014-06-30",  # June 30 was not a public holiday in 2014
        "2015-03-10",
    ]:
        row = indexed.loc[pd.Timestamp(non_holiday_str)]
        assert bool(row["is_egypt_holiday"]) is False
        assert row["egypt_holiday_name"] is pd.NA


def test_no_egypt_columns_without_holidays(calendar_csv):
    feats = build_calendar_features(load_m5_calendar(calendar_csv), country="US")
    assert "is_egypt_holiday" not in feats.columns
    assert "egypt_holiday_name" not in feats.columns


def test_holidays_left_merge(tmp_path, calendar_csv):
    hol = pd.DataFrame(
        {
            "date": ["2016-04-19", "2016-04-24", "2020-01-01"],  # last one outside calendar
            "holiday_name": ["Fake Holiday A", "Fake Holiday B", "Out Of Range"],
            "holiday_type": ["national", "religious", "national"],
        }
    )
    hol_path = _write(tmp_path, "holidays.csv", hol)
    cal = load_m5_calendar(calendar_csv)
    feats = build_calendar_features(cal, holidays_path=hol_path, country="EG")
    assert len(feats) == len(cal)  # left merge: no extra rows
    assert feats["is_egypt_holiday"].dtype == bool
    assert str(feats["egypt_holiday_name"].dtype) == "string"
    assert feats["is_egypt_holiday"].sum() == 2
    assert feats.loc[feats["is_egypt_holiday"], "egypt_holiday_name"].tolist() == ["Fake Holiday A", "Fake Holiday B"]
    assert feats.loc[~feats["is_egypt_holiday"], "egypt_holiday_name"].isna().all()


def test_holidays_validation(tmp_path):
    cal = _calendar_frame()
    dup = pd.DataFrame({"date": ["2016-04-19", "2016-04-19"], "holiday_name": ["A", "B"]})
    with pytest.raises(ValueError, match="duplicate"):
        build_calendar_features(cal, holidays_path=_write(tmp_path, "dup.csv", dup), country="EG")
    no_name = pd.DataFrame({"date": ["2016-04-19"]})
    with pytest.raises(ValueError, match="holiday_name"):
        build_calendar_features(cal, holidays_path=_write(tmp_path, "noname.csv", no_name), country="EG")
    null_date = pd.DataFrame({"date": [None], "holiday_name": ["A"]})
    with pytest.raises(ValueError):
        build_calendar_features(cal, holidays_path=_write(tmp_path, "nulld.csv", null_date), country="EG")
    bad_date = pd.DataFrame({"date": ["garbage"], "holiday_name": ["A"]})
    with pytest.raises(ValueError):
        build_calendar_features(cal, holidays_path=_write(tmp_path, "badd.csv", bad_date), country="EG")

    # Backward compatibility: CSV without 'source' works when holiday_sources=None,
    # and raises clearly if holiday_sources is requested
    no_source_csv = _write(
        tmp_path,
        "no_source.csv",
        pd.DataFrame({"date": ["2016-04-19"], "holiday_name": ["Legacy Holiday"]}),
    )
    feats_legacy = build_calendar_features(cal, holidays_path=no_source_csv, country="EG")
    assert int(feats_legacy["is_egypt_holiday"].sum()) == 1
    with pytest.raises(ValueError, match="source"):
        build_calendar_features(
            cal, holidays_path=no_source_csv, holiday_sources=("official_decree",), country="EG"
        )

    # holiday_sources without holidays_path or with invalid values raises ValueError
    with pytest.raises(ValueError, match="holidays_path"):
        build_calendar_features(cal, holiday_sources=("official_decree",), country="EG")
    with pytest.raises(ValueError, match="holiday_sources"):
        build_calendar_features(
            cal, holidays_path=no_source_csv, holiday_sources="official_decree", country="EG"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="holiday_sources"):
        build_calendar_features(cal, holidays_path=no_source_csv, holiday_sources=(), country="EG")


# ------------------------------------------------------------------ attach_calendar_features
def _panel() -> pd.DataFrame:
    dates = pd.to_datetime(["2016-04-18", "2016-04-19", "2016-04-18", "2016-04-19", "2016-04-18"])
    return pd.DataFrame(
        {
            "date": dates.astype("datetime64[us]"),
            "product_id": pd.array(["A", "A", "B", "B", "C"], dtype="string"),
            "warehouse_id": pd.array(["CA_1", "CA_1", "TX_1", "TX_1", "UK_MAIN"], dtype="string"),
            "gross_sales_qty": [1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=[10, 11, 12, 13, 14],
    )


def test_attach_row_count_columns_and_no_mutation():
    panel = _panel()
    feats = build_calendar_features(_calendar_frame(), country="US")
    panel_before, feats_before = panel.copy(deep=True), feats.copy(deep=True)
    out = attach_calendar_features(panel, feats, country="US")
    assert len(out) == len(panel)
    assert out is not panel
    pd.testing.assert_frame_equal(panel, panel_before)
    pd.testing.assert_frame_equal(feats, feats_before)
    pd.testing.assert_frame_equal(out[list(panel.columns)], panel)  # panel columns untouched
    assert out.index.equals(panel.index)
    assert str(out["date"].dtype) == "datetime64[us]"
    assert {"day_of_week", "has_event", "snap_CA"} <= set(out.columns)


def test_attach_is_snap_day_mapping():
    # snap_CA: 1 on odd offsets -> 2016-04-19 is offset 1; snap_TX: 1 on even offsets -> 2016-04-18.
    out = attach_calendar_features(
        _panel(), build_calendar_features(_calendar_frame(), country="US"), country="US"
    )
    assert str(out["is_snap_day"].dtype) == "boolean"
    snap = out["is_snap_day"]
    assert snap.iloc[0] is np.False_ or snap.iloc[0] == False  # CA_1, 04-18  # noqa: E712
    assert snap.iloc[1] == True  # CA_1, 04-19  # noqa: E712
    assert snap.iloc[2] == True  # TX_1, 04-18  # noqa: E712
    assert snap.iloc[3] == False  # TX_1, 04-19  # noqa: E712
    assert snap.iloc[4] is pd.NA  # UK_MAIN has no snap_UK column -> never fabricated False


def test_attach_snap_optional_and_absent_cases():
    feats = build_calendar_features(_calendar_frame(), country="US")
    assert (
        "is_snap_day"
        not in attach_calendar_features(_panel(), feats, include_store_snap=False, country="US").columns
    )
    no_snap = build_calendar_features(_calendar_frame()[["date"]], country="US")
    assert "is_snap_day" not in attach_calendar_features(_panel(), no_snap, country="US").columns
    no_wh = _panel().drop(columns=["warehouse_id"])
    assert "is_snap_day" not in attach_calendar_features(no_wh, feats, country="US").columns


def test_attach_missing_panel_date_raises():
    panel = _panel()
    panel.loc[10, "date"] = pd.Timestamp("2030-01-01")
    with pytest.raises(ValueError, match="missing from calendar_features"):
        attach_calendar_features(
            panel, build_calendar_features(_calendar_frame(), country="US"), country="US"
        )


def test_attach_rejects_null_dates_and_duplicate_calendar_dates():
    feats = build_calendar_features(_calendar_frame(), country="US")
    panel = _panel()
    panel.loc[10, "date"] = pd.NaT
    with pytest.raises(ValueError):
        attach_calendar_features(panel, feats, country="US")
    dup = pd.concat([feats, feats.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        attach_calendar_features(_panel(), dup, country="US")


def test_attach_accepts_string_panel_dates_and_rejects_column_overlap():
    feats = build_calendar_features(_calendar_frame(), country="US")
    panel = _panel()
    panel["date"] = panel["date"].dt.strftime("%Y-%m-%d")
    out = attach_calendar_features(panel, feats, country="US")
    assert str(out["date"].dtype) == "datetime64[us]"
    assert panel["date"].dtype != out["date"].dtype  # input untouched
    clash = _panel().assign(month=1)
    with pytest.raises(ValueError, match="month"):
        attach_calendar_features(clash, feats, country="US")


# ------------------------------------------------------------------ CLI / Parquet
def test_cli_output_parquet_round_trip(tmp_path, calendar_csv, capsys):
    hol_path = _write(tmp_path, "h.csv", pd.DataFrame({"date": ["2016-04-19"], "holiday_name": ["Fake"]}))
    out_path = tmp_path / "nested" / "dir" / "features.parquet"
    assert main([
        "--calendar-path", str(calendar_csv),
        "--holidays-path", str(hol_path),
        "--country", "EG",
        "--output", str(out_path),
    ]) == 0
    printed = capsys.readouterr().out
    assert "shape: (10," in printed and "has_event days: 2" in printed and "snap_CA days: 5" in printed
    assert out_path.exists()

    back = pd.read_parquet(out_path)
    assert str(back["date"].dtype) == "datetime64[us]"
    for col in ("event_name_1", "event_type_1", "event_name_2", "event_type_2", "egypt_holiday_name"):
        assert str(back[col].dtype) == "string"
    assert back["is_egypt_holiday"].dtype == bool and back["has_event"].dtype == bool
    assert back["event_name_1"].isna().sum() == 9
    pd.testing.assert_frame_equal(
        back, build_calendar_features(load_m5_calendar(calendar_csv), holidays_path=hol_path, country="EG")
    )

    # nullable boolean (is_snap_day) also survives a Parquet round trip
    attached = attach_calendar_features(_panel(), back, country="EG")
    p = tmp_path / "attached.parquet"
    attached.to_parquet(p, index=False)
    again = pd.read_parquet(p)
    assert str(again["is_snap_day"].dtype) == "boolean"
    assert str(again["date"].dtype) == "datetime64[us]"
    assert again["is_snap_day"].isna().sum() == 1


def test_cli_does_not_write_without_output(tmp_path, calendar_csv):
    before = {p.name for p in tmp_path.iterdir()}
    assert main(["--calendar-path", str(calendar_csv), "--country", "US"]) == 0
    assert {p.name for p in tmp_path.iterdir()} == before


def test_cli_requires_country_or_weekend_days_and_supports_overrides(tmp_path, calendar_csv):
    # Omitting both --country and --weekend-days fails cleanly
    with pytest.raises(SystemExit):
        main(["--calendar-path", str(calendar_csv)])

    out_us = tmp_path / "us_cal.parquet"
    assert main(["--calendar-path", str(calendar_csv), "--weekend-days", "5,6", "--output", str(out_us)]) == 0
    us_df = pd.read_parquet(out_us)
    assert us_df[us_df["is_weekend"]]["day_of_week"].isin([5, 6]).all()
    assert not us_df.loc[us_df["day_of_week"] == 4, "is_weekend"].any()

    # Conflicting --country and --weekend-days exits with error
    with pytest.raises(SystemExit):
        main(["--calendar-path", str(calendar_csv), "--country", "EG", "--weekend-days", "5,6"])

    with pytest.raises(SystemExit):
        main(["--calendar-path", str(calendar_csv), "--weekend-days", "7,8"])
