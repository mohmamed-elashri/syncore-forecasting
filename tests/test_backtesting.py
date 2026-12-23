import hashlib

import pandas as pd
import pytest

from src.forecasting.features import DATE_DTYPE, DEFAULT_VALUE_COL
from src.forecasting.backtesting import (
    ACTIVITY_WINDOW_DAYS,
    HEADLINE_ORIGINS,
    calculate_metrics,
    rolling_origin_backtest,
    weekly_sweep_origins,
)

ORIGINS = ["2026-01-28", "2026-02-07", "2026-02-17", "2026-02-27"]


def make_sample_data(series=("SKU_001", "SKU_002")):
    dates = pd.date_range("2026-01-01", periods=90, freq="D")

    frames = []
    for offset, sku in enumerate(series):
        frames.append(pd.DataFrame({
            "date": dates,
            "product_id": sku,
            "warehouse_id": "WH_001",
            "net_sales_qty": [float(x + 10 + 10 * offset) for x in range(90)],
            "gross_sales_qty": [float(x + 10 + 10 * offset) for x in range(90)],
            "stockout_flag": False,
            "is_inventory_observed": True,
        }))
    return pd.concat(frames, ignore_index=True)


def test_calculate_metrics():
    actual = pd.Series([10.0, 20.0, 30.0])
    predicted = pd.Series([12.0, 18.0, 33.0])

    result = calculate_metrics(actual, predicted)

    assert result["MAE"] == pytest.approx(7 / 3)
    assert result["WAPE"] == pytest.approx(7 / 60)
    assert result["Forecast_Bias"] == pytest.approx(3 / 60)


def test_metrics_reject_null_values():
    actual = pd.Series([10.0, None])
    predicted = pd.Series([12.0, 15.0])

    with pytest.raises(ValueError):
        calculate_metrics(actual, predicted)


def test_rejects_origin_without_full_target_window():
    df = make_sample_data()

    with pytest.raises(ValueError, match="full 7-day target window"):
        backtest(df, ["2026-03-28"])


def test_rejects_duplicate_origins():
    df = make_sample_data()

    with pytest.raises(ValueError, match="must be unique"):
        backtest(df, ["2026-02-07", "2026-02-07"])


def test_a_single_origin_is_accepted():
    df = make_sample_data()

    result = backtest(df, ["2026-02-01"])

    assert set(result["origin_date"]) == {pd.Timestamp("2026-02-01")}


def test_more_than_one_origin_is_accepted():
    df = make_sample_data()
    origins = ["2026-02-01", "2026-02-10"]

    result = backtest(df, origins)

    assert set(result["origin_date"]) == {pd.Timestamp(o) for o in origins}


def test_an_empty_origin_list_is_rejected():
    df = make_sample_data()

    with pytest.raises(ValueError, match="At least one rolling origin"):
        backtest(df, [])


def test_rejects_non_seven_day_horizon():
    df = make_sample_data()

    with pytest.raises(ValueError):
        backtest(df, ORIGINS, horizon=5)


def test_rejects_duplicate_rows():
    df = make_sample_data()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError):
        backtest(df, ORIGINS)


def test_backtesting_returns_expected_levels():
    result = backtest(make_sample_data(), ORIGINS)

    assert not result.empty
    assert set(result["evaluation_level"]) == {
        "daily_overall",
        "daily_by_horizon",
        "7_day_cumulative",
    }
    assert set(result["model"]) == {
        "seasonal_naive",
        "ma7",
        "ma14",
        "ma28",
    }
    assert str(result["origin_date"].dtype) == DATE_DTYPE


def test_all_models_are_scored_on_the_same_keys():
    result = backtest(make_sample_data(), ORIGINS)

    daily = result[result["evaluation_level"] == "daily_overall"]
    per_origin = daily.groupby("origin_date")["n_observations"].nunique()
    assert (per_origin == 1).all()

    by_horizon = result[result["evaluation_level"] == "daily_by_horizon"]
    per_day = by_horizon.groupby(
        ["origin_date", "horizon_day"]
    )["n_observations"].nunique()
    assert (per_day == 1).all()


def test_cumulative_level_survives_several_origins():
    df = make_sample_data()

    diagnostics = {}
    result = backtest(df, ORIGINS, diagnostics=diagnostics)

    cumulative = result[result["evaluation_level"] == "7_day_cumulative"]
    assert set(pd.to_datetime(cumulative["origin_date"]).dt.normalize()) == {
        pd.Timestamp(o).normalize() for o in ORIGINS
    }
    # Two series, one complete window each, per origin and model.
    assert (cumulative["n_observations"] == 2).all()
    assert diagnostics["coverage"]["n_cumulative_windows"].tolist() == [2, 2, 2, 2]


def test_partial_window_is_excluded_and_counted():
    df = make_sample_data()
    # Censor one target day for one series at the first origin.
    mask = (
        (df["product_id"] == "SKU_001")
        & (df["date"] == pd.Timestamp("2026-01-30"))
    )
    df.loc[mask, "stockout_flag"] = True

    diagnostics = {}
    result = backtest(
        df, ["2026-01-28"], diagnostics=diagnostics
    )

    coverage = diagnostics["coverage"].iloc[0]
    assert coverage["n_target_stockout"] == 1
    assert coverage["n_valid_target"] == coverage["n_target_rows"] - 1

    cumulative = result[result["evaluation_level"] == "7_day_cumulative"]
    # Only the untouched series still has a complete seven-day window.
    assert (cumulative["n_observations"] == 1).all()

    daily = result[result["evaluation_level"] == "daily_overall"]
    # The censored day is gone for every model, not just some of them.
    assert (daily["n_observations"] == 13).all()


def test_target_stockout_is_not_scored_as_demand():
    df = make_sample_data()
    df.loc[
        (df["product_id"] == "SKU_001")
        & (df["date"] == pd.Timestamp("2026-01-29")),
        "stockout_flag",
    ] = True

    diagnostics = {}
    result = backtest(
        df, ["2026-01-28"], diagnostics=diagnostics
    )

    assert diagnostics["coverage"]["n_target_stockout"].iloc[0] == 1
    # The censored target day contributes no scored row.
    assert (
        result.loc[result["evaluation_level"] == "daily_overall", "n_observations"]
        == 13
    ).all()


def test_dormant_series_is_excluded_without_aborting_the_run():
    df = make_sample_data()
    dead = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=10, freq="D"),
        "product_id": "SKU_DEAD",
        "warehouse_id": "WH_001",
        "net_sales_qty": [5.0] * 10,
        "gross_sales_qty": [5.0] * 10,
        "stockout_flag": False,
        "is_inventory_observed": True,
    })
    df = pd.concat([df, dead], ignore_index=True)

    diagnostics = {}
    result = backtest(
        df, ["2026-02-07"], diagnostics=diagnostics
    )

    assert not result.empty
    excluded = diagnostics["excluded_series"]
    reasons = excluded.loc[
        excluded["product_id"] == "SKU_DEAD", "reason"
    ].unique()
    assert list(reasons) == ["dormant"]


def test_missing_origin_record_is_a_logged_data_quality_exclusion():
    df = make_sample_data()
    df = df[
        ~(
            (df["product_id"] == "SKU_001")
            & (df["date"] == pd.Timestamp("2026-02-07"))
        )
    ].copy()

    diagnostics = {}
    result = backtest(
        df, ["2026-02-07"], diagnostics=diagnostics
    )

    assert not result.empty
    excluded = diagnostics["excluded_series"]
    reasons = excluded.loc[
        excluded["product_id"] == "SKU_001", "reason"
    ].unique()
    assert list(reasons) == ["missing_origin_record"]


def test_activity_window_constant_is_used():
    assert ACTIVITY_WINDOW_DAYS == 14

    df = make_sample_data()
    # A record exactly ACTIVITY_WINDOW_DAYS - 1 days before the origin is
    # inside the window; one day older is not.
    df.loc[
        (df["product_id"] == "SKU_002")
        & (df["date"] >= pd.Timestamp("2026-01-25")),
        "stockout_flag",
    ] = False

    diagnostics = {}
    backtest(df, ["2026-02-07"], diagnostics=diagnostics)
    assert diagnostics["excluded_series"].empty


def test_target_column_is_a_parameter():
    df = make_sample_data()
    df["gross_sales_qty"] = df["net_sales_qty"] * 2

    net = backtest(df, ["2026-02-07"], target_col="net_sales_qty")
    gross = backtest(
        df, ["2026-02-07"], target_col="gross_sales_qty"
    )

    net_cum = net.loc[
        net["evaluation_level"] == "7_day_cumulative", "MAE"
    ].to_numpy()
    gross_cum = gross.loc[
        gross["evaluation_level"] == "7_day_cumulative", "MAE"
    ].to_numpy()
    assert not (net_cum == gross_cum).all()


def test_empty_result_is_typed():
    df = make_sample_data()
    # Nothing in the 14 days before the origin: every series is dormant.
    df = df[
        ~(
            (df["date"] >= pd.Timestamp("2026-01-19"))
            & (df["date"] <= pd.Timestamp("2026-02-01"))
        )
    ].copy()

    diagnostics = {}
    result = backtest(
        df, ["2026-02-01"], diagnostics=diagnostics
    )

    assert result.empty
    assert "evaluation_level" in result.columns
    assert "MAE" in result.columns


def test_weekly_sweep_is_off_by_default_and_optional():
    df = make_sample_data()

    default = backtest(df, ORIGINS)
    swept = backtest(df, ORIGINS, weekly_sweep=True)

    assert set(default["origin_date"]) < set(swept["origin_date"])


def test_weekly_sweep_origins_are_seven_days_apart():
    df = make_sample_data()

    origins = weekly_sweep_origins(df)

    assert len(origins) > 1
    stamps = pd.to_datetime(origins)
    assert (stamps[1:] - stamps[:-1] == pd.Timedelta(days=7)).all()


def test_model_coverage_is_reported_per_model_and_origin():
    diagnostics = {}
    backtest(make_sample_data(), ORIGINS, diagnostics=diagnostics)

    coverage = diagnostics["model_coverage"]

    assert set(coverage["model"]) == {
        "seasonal_naive", "ma7", "ma14", "ma28",
    }
    assert len(coverage) == 4 * len(ORIGINS)
    for _, group in coverage.groupby("origin_date"):
        assert group["n_scored_keys"].nunique() == 1
        assert (group["n_dropped_missing_prediction"] == 0).all()
        assert (group["n_stockout_target"] == 0).all()
        assert (group["n_absent_target"] == 0).all()


def test_coverage_shows_which_model_was_missing_predictions():
    df = make_sample_data()
    # A series whose history starts 5 days before the origin: seasonal naive has
    # nothing at or before origin-6 for h=1, while the moving averages do.
    new = pd.DataFrame({
        "date": pd.date_range("2026-02-02", periods=13, freq="D"),
        "product_id": "SKU_NEW",
        "warehouse_id": "WH_001",
        "net_sales_qty": [4.0] * 13,
        "gross_sales_qty": [4.0] * 13,
        "stockout_flag": False,
        "is_inventory_observed": True,
    })
    df = pd.concat([df, new], ignore_index=True)

    diagnostics = {}
    result = backtest(
        df, ["2026-02-07"], diagnostics=diagnostics
    )

    coverage = diagnostics["model_coverage"].set_index("model")

    # The per-model cost is visible: seasonal naive misses one horizon for the
    # new series, and MA14/MA28 miss all seven because six usable days is below
    # their 10-day and 20-day minimums.
    assert coverage.loc["seasonal_naive", "n_dropped_missing_prediction"] == 1
    assert coverage.loc["ma7", "n_dropped_missing_prediction"] == 0
    assert coverage.loc["ma14", "n_dropped_missing_prediction"] == 7
    assert coverage.loc["ma28", "n_dropped_missing_prediction"] == 7

    # The union is dropped for every model, which is the point of the common
    # mask, and the coverage table says so instead of leaving it to inference.
    assert coverage["n_scored_keys"].nunique() == 1
    n_valid = int(diagnostics["coverage"]["n_valid_target"].iloc[0])
    assert int(coverage["n_scored_keys"].iloc[0]) == n_valid - 7
    assert not result.empty


def test_stockout_censoring_is_reported_when_inventory_is_not_observed():
    df = make_sample_data()
    # v0.3: not observed means no verdict, not a synthetic False.
    df["is_inventory_observed"] = False
    df["stockout_flag"] = pd.array([pd.NA] * len(df), dtype="boolean")

    diagnostics = {}
    backtest(df, ORIGINS, diagnostics=diagnostics)

    status = diagnostics["stockout_censoring"]

    assert status["modelled"] is False
    assert "not modelled" in status["reason"].lower()
    assert (diagnostics["coverage"]["stockout_censoring_modelled"] == False).all()  # noqa: E712


def test_stockout_censoring_is_modelled_when_inventory_is_observed():
    df = make_sample_data()
    df["is_inventory_observed"] = True

    diagnostics = {}
    backtest(df, ORIGINS, diagnostics=diagnostics)

    assert diagnostics["stockout_censoring"]["modelled"] is True


def test_headline_origins_are_the_four_agreed_dates():
    assert HEADLINE_ORIGINS == (
        "2015-06-01",
        "2015-11-02",
        "2016-02-01",
        "2016-05-09",
    )


def backtest(frame, origins, target_col=DEFAULT_VALUE_COL, **kwargs):
    """Every test calls the backtest through here.

    The target column is provisional (gross versus net is still open with Part
    A), so it is passed explicitly everywhere rather than inherited from the
    default; tests/test_value_col.py enforces that for the whole repository.
    """
    return rolling_origin_backtest(
        frame, origins, target_col=target_col, **kwargs
    )


# --- the frozen headline and the fallback measured outside it ---------------

FROZEN_ORIGINS = ["2016-02-10", "2016-02-20", "2016-03-01", "2016-03-10"]

# Captured from the branch head 4a5e226 before the fallback was added, at full
# float precision. If any of these move, the headline comparison changed and
# that is a defect, not an improvement: the fallback is measured outside this
# table on purpose. The comparison is exact, not approximate, because the same
# run on 4a5e226 produces these floats bit for bit.
FROZEN_DAILY = {
    ("2016-02-10", "ma14"): (2.4591836734693877, 21),
    ("2016-02-10", "ma28"): (2.4362244897959178, 21),
    ("2016-02-10", "ma7"): (2.4285714285714284, 21),
    ("2016-02-10", "seasonal_naive"): (2.7142857142857144, 21),
    ("2016-02-20", "ma14"): (1.5148155416012556, 28),
    ("2016-02-20", "ma28"): (1.5088151927437643, 28),
    ("2016-02-20", "ma7"): (1.5488945578231288, 28),
    ("2016-02-20", "seasonal_naive"): (2.6964285714285716, 28),
    ("2016-03-01", "ma14"): (1.5096153846153848, 28),
    ("2016-03-01", "ma28"): (1.5083852985638697, 28),
    ("2016-03-01", "ma7"): (1.5102040816326532, 28),
    ("2016-03-01", "seasonal_naive"): (2.7142857142857144, 28),
    ("2016-03-10", "ma14"): (2.102040816326531, 28),
    ("2016-03-10", "ma28"): (2.111607142857143, 28),
    ("2016-03-10", "ma7"): (2.132653061224489, 28),
    ("2016-03-10", "seasonal_naive"): (2.7857142857142856, 28),
}

FROZEN_CUMULATIVE = {
    ("2016-02-10", "ma14"): (1.5, 3),
    ("2016-02-10", "ma28"): (1.125, 3),
    ("2016-02-10", "ma7"): (1.0, 3),
    ("2016-02-10", "seasonal_naive"): (1.0, 3),
    ("2016-02-20", "ma14"): (1.10096153846154, 4),
    ("2016-02-20", "ma28"): (1.5430555555555614, 4),
    ("2016-02-20", "ma7"): (3.6041666666666607, 4),
    ("2016-02-20", "seasonal_naive"): (3.875, 4),
    ("2016-03-01", "ma14"): (1.9711538461538467, 4),
    ("2016-03-01", "ma28"): (1.3483796296296298, 4),
    ("2016-03-01", "ma7"): (1.0, 4),
    ("2016-03-01", "seasonal_naive"): (1.0, 4),
    ("2016-03-10", "ma14"): (4.0, 4),
    ("2016-03-10", "ma28"): (4.15625, 4),
    ("2016-03-10", "ma7"): (4.5, 4),
    ("2016-03-10", "seasonal_naive"): (4.5, 4),
}

# One hash over the serialised daily, cumulative and coverage frames of the same
# run on 4a5e226. It covers the figures the per-cell assertions do not name
# (WAPE, Forecast_Bias, the coverage counters) at full precision, and it is the
# in-repo form of the byte comparison run on the real sample.
FROZEN_HEADLINE_SHA256 = (
    "80721db80fd197ae59d88e7252b85fe22568822cb9ddeba4d1e18f0da188294f"
)

# series, target rows, valid targets, scored keys, dropped for comparability,
# cumulative windows
FROZEN_COVERAGE = {
    "2016-02-10": (4, 28, 28, 21, 7, 3),
    "2016-02-20": (4, 28, 28, 28, 0, 4),
    "2016-03-01": (4, 28, 28, 28, 0, 4),
    "2016-03-10": (4, 28, 28, 28, 0, 4),
}


def frozen_fixture():
    """Four series, one of which starts too late for ma28 at the first origin."""
    dates = pd.date_range("2016-01-01", periods=90, freq="D")
    rows = []
    for i, pid in enumerate(["A", "B", "C", "D"]):
        for day in dates:
            idx = (day - dates[0]).days
            rows.append({
                "date": day, "product_id": pid, "warehouse_id": "W1",
                # Returns were not observed, so there is no net column at all:
                # gross is the only value this fixture carries.
                "gross_sales_qty": float(
                    10 + i * 3 + (idx % 7) + ((idx * 37) % 11) * 0.5
                ),
                # v0.3: returns and inventory were never observed here, so the
                # verdict is unknown rather than a synthetic False.
                "stockout_flag": pd.NA,
                "is_returns_observed": False,
                "is_inventory_observed": False,
            })
    frame = pd.DataFrame(rows)
    frame = frame[
        ~((frame["product_id"] == "D") & (frame["date"] < pd.Timestamp("2016-02-01")))
    ]
    censored = (frame["product_id"] == "A") & (
        frame["date"] == pd.Timestamp("2016-02-20")
    )
    # A confirmed stockout needs the inventory observation that licenses it,
    # so that one row is observed and carries the verdict.
    frame.loc[censored, "is_inventory_observed"] = True
    frame.loc[censored, "stockout_flag"] = True
    return frame


def run_frozen():
    diag = {}
    result = rolling_origin_backtest(
        frozen_fixture(), FROZEN_ORIGINS,
        target_col=DEFAULT_VALUE_COL, diagnostics=diag,
    )
    return result, diag


def headline_sha256(result, diag):
    """Hash the headline the way the byte comparison serialises it.

    Every figure is written at full precision (``repr`` of the float), so two
    runs agree only if the underlying values are identical, not merely equal at
    six decimals.
    """
    chunks = []
    for level in ("daily_overall", "7_day_cumulative"):
        frame = result[result.evaluation_level == level].copy()
        frame["origin_date"] = frame["origin_date"].astype(str)
        frame = frame.sort_values(["origin_date", "model"])
        for _, row in frame.iterrows():
            chunks.append("|".join([
                level,
                str(row["origin_date"])[:10],
                str(row["model"]),
                repr(float(row["MAE"])),
                repr(float(row["WAPE"])),
                repr(float(row["Forecast_Bias"])),
                str(int(row["n_observations"])),
            ]))

    coverage = diag["coverage"].copy()
    coverage["origin_date"] = coverage["origin_date"].astype(str)
    coverage = coverage.sort_values(["origin_date"])
    for _, row in coverage.iterrows():
        chunks.append("|".join(["coverage", str(row["origin_date"])[:10]] + [
            str(int(row[c])) for c in (
                "n_series", "n_target_rows", "n_valid_target", "n_scored_keys",
                "n_dropped_missing_prediction", "n_cumulative_windows",
            )
        ]))

    return hashlib.sha256(("\n".join(chunks) + "\n").encode()).hexdigest()


def test_headline_numbers_are_frozen_against_the_4a5e226_baseline():
    result, diag = run_frozen()

    daily = result[result.evaluation_level == "daily_overall"]
    for _, row in daily.iterrows():
        key = (str(pd.Timestamp(row["origin_date"]).date()), row["model"])
        expected_mae, expected_n = FROZEN_DAILY[key]
        # Exact equality, not a tolerance: the same run on 4a5e226 produces
        # this float bit for bit, so any drift at all is a change of terms.
        assert row["MAE"] == expected_mae, key
        assert int(row["n_observations"]) == expected_n, key

    cumulative = result[result.evaluation_level == "7_day_cumulative"]
    for _, row in cumulative.iterrows():
        key = (str(pd.Timestamp(row["origin_date"]).date()), row["model"])
        expected_mae, expected_n = FROZEN_CUMULATIVE[key]
        assert row["MAE"] == expected_mae, key
        assert int(row["n_observations"]) == expected_n, key

    for _, row in diag["coverage"].iterrows():
        key = str(pd.Timestamp(row["origin_date"]).date())
        assert (
            int(row["n_series"]), int(row["n_target_rows"]), int(row["n_valid_target"]),
            int(row["n_scored_keys"]), int(row["n_dropped_missing_prediction"]),
            int(row["n_cumulative_windows"]),
        ) == FROZEN_COVERAGE[key], key

    # Second line of defence: one hash over the whole serialised headline, so a
    # drift in a figure no assertion above names still fails here.
    assert headline_sha256(result, diag) == FROZEN_HEADLINE_SHA256


def test_common_mask_ignores_filled_fallback_values():
    """The mask is built before the fallback runs, so it cannot widen."""
    result, diag = run_frozen()

    first = result[
        (result.evaluation_level == "daily_overall")
        & (result.origin_date == pd.Timestamp("2016-02-10"))
    ]
    assert (first["n_observations"] == 21).all()

    coverage = diag["coverage"]
    row = coverage[coverage["origin_date"] == pd.Timestamp("2016-02-10")].iloc[0]
    assert int(row["n_scored_keys"]) == 21
    assert int(row["n_dropped_missing_prediction"]) == 7

    fallback = diag["fallback_evaluation"]
    first_fallback = fallback[
        fallback["origin_date"] == pd.Timestamp("2016-02-10")
    ].iloc[0]
    assert int(first_fallback["n_keys_filled"]) == 7
    assert int(first_fallback["coverage_gained_rows"]) == 7


def test_results_frame_contains_no_fallback_rows():
    result, diag = run_frozen()

    assert list(result.columns) == [
        "origin_date", "model", "evaluation_level", "horizon_day",
        "n_observations", "MAE", "WAPE", "Forecast_Bias",
    ]
    assert "forecast_source" not in result.columns
    assert set(result["evaluation_level"].unique()) == {
        "daily_overall", "daily_by_horizon", "7_day_cumulative"
    }
    assert len(result[result.evaluation_level == "daily_overall"]) == len(FROZEN_DAILY)
    assert len(result[result.evaluation_level == "7_day_cumulative"]) == len(FROZEN_CUMULATIVE)


def test_coverage_table_separates_unavailable_from_excluded_for_comparability():
    _, diag = run_frozen()
    coverage = diag["model_coverage"]

    # Coverage is measured before the fallback, so it carries no fallback
    # column: what the fallback then covers lives in its own table.
    assert "n_from_fallback" not in coverage.columns

    first = coverage[coverage["origin_date"] == pd.Timestamp("2016-02-10")]

    for _, row in first.iterrows():
        # Available and unavailable partition the scorable-target population,
        # not every horizon row: n_target_rows is the wider denominator.
        assert int(row["n_valid_target"]) == (
            int(row["n_forecast_available"]) + int(row["n_forecast_unavailable"])
        )
        assert int(row["n_scored_keys"]) == (
            int(row["n_forecast_available"])
            - int(row["n_excluded_only_for_comparability"])
        )

    ma28 = first[first["model"] == "ma28"].iloc[0]
    assert int(ma28["n_forecast_unavailable"]) == 7
    assert ma28["unavailable_reason"] == "fewer_numeric_days_than_minimum"
    assert int(ma28["n_excluded_only_for_comparability"]) == 0

    for model in ("ma7", "ma14", "seasonal_naive"):
        row = first[first["model"] == model].iloc[0]
        assert int(row["n_forecast_unavailable"]) == 0
        assert row["unavailable_reason"] == "none"
        assert int(row["n_excluded_only_for_comparability"]) == 7


def test_coverage_partitions_scorable_targets_when_the_horizon_has_invalid_ones():
    df = make_sample_data()
    # One target day for one series is a confirmed stockout, so it is not a
    # scorable target. The horizon then has more rows than valid targets, and
    # the coverage numbers must still describe one population.
    mask = (df["product_id"] == "SKU_001") & (
        df["date"] == pd.Timestamp("2026-02-03")
    )
    df.loc[mask, "stockout_flag"] = True

    diagnostics = {}
    backtest(df, ["2026-02-01"], diagnostics=diagnostics)

    per_origin = diagnostics["coverage"].iloc[0]
    assert int(per_origin["n_target_rows"]) > int(per_origin["n_valid_target"])

    coverage = diagnostics["model_coverage"]
    for _, row in coverage.iterrows():
        assert int(row["n_forecast_available"]) + int(
            row["n_forecast_unavailable"]
        ) == int(row["n_valid_target"])
        # A model can never be credited with more rows than there are scorable
        # targets, which is what counting against n_target_rows did.
        assert int(row["n_forecast_available"]) <= int(row["n_valid_target"])
        assert int(row["n_forecast_available"]) + int(
            row["n_excluded_only_for_comparability"]
        ) == int(row["n_scored_keys"])


def test_fallback_evaluation_reports_filled_rows_and_their_mae():
    _, diag = run_frozen()
    table = diag["fallback_evaluation"]

    first = table[table["origin_date"] == pd.Timestamp("2016-02-10")].iloc[0]
    assert int(first["n_keys_filled"]) == 7
    assert int(first["n_filled_ma14"]) + int(first["n_filled_ma7"]) == 7
    assert int(first["n_shared_rows"]) == 7
    # The counters are in keys and split cleanly: every candidate key either
    # gained a forecast or was refused.
    assert int(first["coverage_gained_rows"]) == 7
    assert int(first["n_insufficient"]) == 0
    assert int(first["n_shared_rows"]) == (
        int(first["coverage_gained_rows"]) + int(first["n_insufficient"])
    )
    assert int(first["n_common_scored"]) == 7
    assert first["mae_ma28_fallback"] is not None
    assert first["mae_ma14"] is not None
    assert first["mae_ma7"] is not None
    assert first["mae_original_ma28"] is None or pd.isna(first["mae_original_ma28"])
    assert int(first["n_scored_original_ma28"]) == 0
    assert first["fallback_note"] == "outside_headline_comparison"

    later = table[table["origin_date"] == pd.Timestamp("2016-02-20")].iloc[0]
    assert int(later["n_keys_filled"]) == 0
    assert int(later["coverage_gained_rows"]) == 0


def insufficient_history_fixture():
    """One series with too little history for any window, and one target day.

    ``LATE`` has four numeric days on or before the origin, below ma7's minimum
    of five, so ma28, ma14 and ma7 all refuse it. It still has a real value on
    the one target day it reaches, so the key is a valid candidate that no
    window could cover: exactly the case that must not count as gained coverage.
    """
    dates = pd.date_range("2016-01-01", periods=70, freq="D")
    rows = []
    for day in dates:
        idx = (day - dates[0]).days
        rows.append({
            "date": day, "product_id": "FULL", "warehouse_id": "W1",
            # No returns observation, so no net column.
            "gross_sales_qty": float(10 + (idx % 7) + ((idx * 37) % 11) * 0.5),
            # v0.3: no returns and no inventory observation, so no verdict.
            "stockout_flag": pd.NA,
            "is_returns_observed": False,
            "is_inventory_observed": False,
        })
    frame = pd.DataFrame(rows)
    late = frame[
        (frame["date"] >= pd.Timestamp("2016-02-27"))
        & (frame["date"] <= pd.Timestamp("2016-03-02"))
    ].copy()
    late["product_id"] = "LATE"
    return pd.concat([frame, late], ignore_index=True)


def test_insufficient_history_does_not_count_as_gained_coverage():
    diag = {}
    rolling_origin_backtest(
        insufficient_history_fixture(), ["2016-03-01"],
        target_col=DEFAULT_VALUE_COL, diagnostics=diag,
    )

    table = diag["fallback_evaluation"]
    assert len(table) == 1
    row = table.iloc[0]

    # The key is present, and it is visible as refused rather than missing.
    assert int(row["n_insufficient"]) == 1
    assert int(row["n_shared_rows"]) == 1

    # A refusal is not a fill and not coverage: neither counter moves.
    assert int(row["n_keys_filled"]) == 0
    assert int(row["coverage_gained_rows"]) == 0
    assert int(row["n_common_scored"]) == 0
    assert row["mae_ma28_fallback"] is None
    assert row["mae_original_ma28"] is None
    assert int(row["n_scored_original_ma28"]) == 0

    # And the same key is counted once in the coverage table, as unavailable to
    # ma28 rather than as excluded for comparability.
    coverage = diag["model_coverage"]
    ma28 = coverage[coverage["model"] == "ma28"].iloc[0]
    assert int(ma28["n_forecast_unavailable"]) == 1
    assert int(ma28["n_excluded_only_for_comparability"]) == 0
