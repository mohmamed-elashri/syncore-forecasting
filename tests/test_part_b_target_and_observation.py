"""The V1 target, conditional nullability, and unobserved-stockout integrity.

Four changes landed together and each one is pinned here:

* the forecast target is ``gross_sales_qty``, settled with Part A, so returns
  and net stay in the input contract for accounting and are never clipped;
* ``availability``, ``stockout_flag``, ``returned_qty`` and ``net_sales_qty``
  are conditionally nullable, driven by the two observation flags;
* an unknown stockout verdict is a state (the day was never observed) and is
  not read as a confirmed non-stockout anywhere;
* ``review_period_days`` cannot index past the end of ``daily_forecast``.
"""
from __future__ import annotations

import inspect
from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from src.forecasting.backtesting import rolling_origin_backtest
from src.forecasting.baselines import (
    moving_average_forecast,
    run_all_baselines,
    seasonal_naive_forecast,
)
from src.forecasting.decision_engine import (
    InventorySnapshot,
    LeadTimePolicy,
    RecommendationRequest,
    _prorated_demand,
    build_recommendation,
)
from src.forecasting.features import DEFAULT_VALUE_COL, build_direct_features
from src.forecasting.features_vec import (
    DEFAULT_TARGET_COL,
    build_direct_features_vectorized,
)
from src.forecasting.schemas import STANDARD_SALES_SCHEMA, validate_sales_df

D = Decimal


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def online_retail_frame(days: int = 60) -> pd.DataFrame:
    """A frame shaped like Online Retail II: returns exist and gross != net.

    Every fourth day carries returns, and one of them is return-heavy enough
    that net goes negative. That is the case the contract keeps unclipped, and
    the case where the target column actually changes the number.
    """
    dates = pd.date_range("2011-01-01", periods=days, freq="D")
    gross = [float(10 + (index % 5)) for index in range(days)]
    returned = [3.0 if index % 4 == 3 else 0.0 for index in range(days)]
    returned[7] = 14.0  # gross 12, returned 14: net -2

    return pd.DataFrame(
        {
            "date": dates,
            "product_id": "SKU_001",
            "warehouse_id": "WH_001",
            "category_id": "HOUSEHOLD",
            "gross_sales_qty": gross,
            "returned_qty": returned,
            "net_sales_qty": [g - r for g, r in zip(gross, returned)],
            "unit_price": 2.5,
            "stockout_flag": False,
            "availability": 1.0,
            "is_returns_observed": True,
            "is_inventory_observed": True,
        }
    )


def m5_shaped_frame(days: int = 90) -> pd.DataFrame:
    """M5 as v0.3 describes it: no returns and no inventory observation.

    ``gross_sales_qty`` is the only real number. Returns and net carry no value,
    there is no stockout verdict, and there is no availability, because none of
    those were observed.
    """
    rows = []
    dates = pd.date_range("2015-03-01", periods=days, freq="D")
    for offset, product in enumerate(["FOODS_1", "FOODS_2", "FOODS_3"]):
        for index, day in enumerate(dates):
            gross = float(10 + offset * 3 + index % 7)
            rows.append(
                {
                    "date": day,
                    "product_id": product,
                    "warehouse_id": "CA_1",
                    "gross_sales_qty": gross,
                    "net_sales_qty": np.nan,
                    "returned_qty": np.nan,
                    "stockout_flag": pd.NA,
                    "is_returns_observed": False,
                    "is_inventory_observed": False,
                }
            )
    return pd.DataFrame(rows)


def contract_frame(**overrides) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02"],
            "product_id": ["SKU_001", "SKU_001"],
            "warehouse_id": ["WH_001", "WH_001"],
            "category_id": ["FOODS", "FOODS"],
            "gross_sales_qty": [10.0, 12.0],
            "returned_qty": [1.0, 0.0],
            "net_sales_qty": [9.0, 12.0],
            "unit_price": [5.0, 5.0],
            "stockout_flag": [False, False],
            "availability": [1.0, 1.0],
            "is_returns_observed": [True, True],
            "is_inventory_observed": [True, True],
        }
    )
    for key, value in overrides.items():
        frame[key] = value
    return frame


def unknown_stockout_frame(days: int = 60) -> pd.DataFrame:
    """A dataset that never observes inventory: no verdict on any day."""
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "product_id": "SKU_001",
            "warehouse_id": "WH_001",
            "gross_sales_qty": [float(x + 10) for x in range(days)],
            "net_sales_qty": [float(x + 10) for x in range(days)],
            "stockout_flag": pd.array([pd.NA] * days, dtype="boolean"),
            "is_inventory_observed": False,
        }
    )


# ---------------------------------------------------------------------------
# 1. The target is gross_sales_qty
# ---------------------------------------------------------------------------
def test_a_confirmed_stockout_is_dropped_and_an_unknown_verdict_is_kept():
    """The baselines' stockout policy, both halves, on purpose.

    A confirmed stockout is censored and leaves the history. An unknown verdict
    stays, as a sales proxy for demand, because dropping it would empty M5
    entirely: M5 never observes inventory, so every row would be excluded and
    no baseline could be computed at all.
    """
    dates = pd.date_range("2026-01-01", periods=35, freq="D")
    frame = pd.DataFrame(
        {
            "date": dates,
            "product_id": "SKU_001",
            "warehouse_id": "WH_001",
            "gross_sales_qty": [float(x + 1) for x in range(35)],
            "stockout_flag": pd.array([pd.NA] * 35, dtype="boolean"),
            "is_inventory_observed": False,
            "is_returns_observed": False,
        }
    )
    # 2026-02-02 is a confirmed stockout, so that row carries the inventory
    # observation that licenses the verdict. Every other row was never observed
    # and keeps pd.NA, including 2026-01-31 inside the same window.
    censored = frame["date"] == pd.Timestamp("2026-02-02")
    frame.loc[censored, "is_inventory_observed"] = True
    frame.loc[censored, "stockout_flag"] = True

    result = moving_average_forecast(
        frame, "2026-02-04", 7, target_col="gross_sales_qty"
    )
    predicted = float(result["predicted_demand"].iloc[0])

    window = [29.0, 30.0, 31.0, 32.0, 34.0, 35.0]  # Feb 2 dropped, Jan 31 kept
    assert predicted == pytest.approx(sum(window) / len(window))
    # And the two ways of getting this wrong are excluded by name.
    assert predicted != pytest.approx(sum(window[:4] + window[5:]) / 5)  # NA dropped
    assert predicted != pytest.approx(sum(window + [33.0]) / 7)  # True kept


def test_the_forecast_target_is_gross_sales_qty():
    assert DEFAULT_VALUE_COL == "gross_sales_qty"
    assert DEFAULT_TARGET_COL == "gross_sales_qty"

    for function in (
        seasonal_naive_forecast,
        moving_average_forecast,
        run_all_baselines,
    ):
        assert (
            inspect.signature(function).parameters["target_col"].default
            == "gross_sales_qty"
        ), function.__name__

    assert (
        inspect.signature(rolling_origin_backtest)
        .parameters["target_col"]
        .default
        == "gross_sales_qty"
    )


def test_returns_change_the_forecast_only_when_the_target_is_net():
    frame = validate_sales_df(online_retail_frame())

    gross = run_all_baselines(
        frame, origin_date="2011-01-30", horizon=7, target_col="gross_sales_qty"
    )
    net = run_all_baselines(
        frame, origin_date="2011-01-30", horizon=7, target_col="net_sales_qty"
    )

    keys = ["product_id", "warehouse_id", "target_date", "horizon_day", "model"]
    merged = gross.merge(net, on=keys, suffixes=("_gross", "_net"))

    assert len(merged) == len(gross) == len(net)
    assert not np.allclose(
        merged["predicted_demand_gross"].to_numpy(dtype="float64"),
        merged["predicted_demand_net"].to_numpy(dtype="float64"),
        equal_nan=True,
    )


def test_the_backtest_scores_returns_data_differently_under_gross_and_net():
    frame = validate_sales_df(online_retail_frame())
    origins = ["2011-02-05"]

    gross = rolling_origin_backtest(
        frame, origins, target_col="gross_sales_qty"
    )
    net = rolling_origin_backtest(frame, origins, target_col="net_sales_qty")

    def daily_mae(result: pd.DataFrame) -> pd.Series:
        daily = result.loc[result["evaluation_level"] == "daily_overall"]
        return daily.set_index("model")["MAE"].sort_index()

    gross_mae = daily_mae(gross)
    net_mae = daily_mae(net)

    assert list(gross_mae.index) == list(net_mae.index)
    assert not np.allclose(
        gross_mae.to_numpy(dtype="float64"),
        net_mae.to_numpy(dtype="float64"),
        equal_nan=True,
    )


def test_a_return_heavy_day_keeps_a_negative_net_and_is_not_clipped():
    validated = validate_sales_df(online_retail_frame())

    negative = validated.loc[validated["net_sales_qty"] < 0]

    assert len(negative) == 1
    assert negative["gross_sales_qty"].iloc[0] == 12.0
    assert negative["returned_qty"].iloc[0] == 14.0
    assert negative["net_sales_qty"].iloc[0] == -2.0


def test_m5_shaped_data_scores_gross_and_has_no_net_to_score():
    """M5 has no returns, so gross is the only target it can be scored on."""
    frame = m5_shaped_frame()

    gross_diagnostics = {}
    gross = rolling_origin_backtest(
        frame,
        ["2015-05-01"],
        target_col="gross_sales_qty",
        diagnostics=gross_diagnostics,
    )
    assert not gross.empty
    assert (gross["n_observations"] > 0).all()
    # Scored on the proxy basis, and the report says so: no target day was a
    # confirmed observation on M5.
    assert gross_diagnostics["coverage"]["n_valid_observed_targets"].iloc[0] == 0
    assert gross_diagnostics["coverage"]["n_valid_target"].iloc[0] > 0

    # The unobserved columns are not read at all: the same run on the frame
    # without them is identical, so gross is the only number being scored.
    minimal = frame.drop(columns=["net_sales_qty", "returned_qty"])
    pd.testing.assert_frame_equal(
        gross,
        rolling_origin_backtest(
            minimal, ["2015-05-01"], target_col="gross_sales_qty"
        ),
    )

    # net_sales_qty was never observed on M5, so it cannot be scored at all.
    diagnostics = {}
    net = rolling_origin_backtest(
        frame,
        ["2015-05-01"],
        target_col="net_sales_qty",
        diagnostics=diagnostics,
    )
    assert net.empty
    assert diagnostics["coverage"].empty


# ---------------------------------------------------------------------------
# 2. Conditional nullability in the sales contract
# ---------------------------------------------------------------------------
def test_stockout_flag_is_declared_as_a_nullable_boolean():
    assert STANDARD_SALES_SCHEMA["stockout_flag"] == "boolean"

    validated = validate_sales_df(
        contract_frame(
            is_inventory_observed=[False, True],
            availability=[np.nan, 1.0],
            stockout_flag=[pd.NA, False],
        )
    )

    assert str(validated["stockout_flag"].dtype) == "boolean"
    assert validated["stockout_flag"].isna().tolist() == [True, False]


def test_observed_inventory_forbids_a_missing_availability():
    frame = contract_frame(
        is_inventory_observed=[True, True],
        availability=[np.nan, 1.0],
    )

    with pytest.raises(ValueError, match="but null availability"):
        validate_sales_df(frame)


def test_unobserved_inventory_forbids_carrying_a_value():
    frame = contract_frame(
        is_inventory_observed=[False, True],
        availability=[1.0, 1.0],
    )

    with pytest.raises(ValueError, match="must be null"):
        validate_sales_df(frame)


def test_unobserved_returns_require_null_accounting():
    accepted = validate_sales_df(
        contract_frame(
            is_returns_observed=[False, True],
            returned_qty=[np.nan, 0.0],
            net_sales_qty=[np.nan, 12.0],
        )
    )
    assert accepted["net_sales_qty"].isna().tolist() == [True, False]

    with pytest.raises(ValueError, match="must be null"):
        validate_sales_df(contract_frame(is_returns_observed=[False, True]))


def test_observed_returns_still_require_the_accounting_identity():
    frame = contract_frame(
        is_returns_observed=[True, True],
        net_sales_qty=[9.0, 13.0],
    )

    with pytest.raises(ValueError, match="net_sales_qty"):
        validate_sales_df(frame)


@pytest.mark.parametrize("verdict", [True, False])
def test_no_stockout_verdict_survives_an_unobserved_inventory(verdict):
    """The rule is literal: not observed means availability NaN and verdict NA.

    There is no exception for a producer who would have called the day a
    stockout: without the observation there is no verdict to report.
    """
    frame = contract_frame(
        is_inventory_observed=[False, True],
        availability=[np.nan, 1.0],
        stockout_flag=[verdict, False],
    )

    with pytest.raises(ValueError, match="stockout_flag must be null"):
        validate_sales_df(frame)


def test_a_frame_without_the_flags_is_rejected():
    frame = contract_frame().drop(
        columns=["is_returns_observed", "is_inventory_observed"]
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_sales_df(frame)


def test_a_null_flag_is_rejected():
    frame = contract_frame(is_inventory_observed=[None, True])

    with pytest.raises(ValueError, match="Null values"):
        validate_sales_df(frame)


# ---------------------------------------------------------------------------
# 3. An unknown stockout verdict is reported, never assumed
# ---------------------------------------------------------------------------
def test_an_unknown_verdict_is_reported_as_unobserved():
    frame = unknown_stockout_frame()

    row = build_direct_features(
        frame, "2026-01-20", 7, value_col="gross_sales_qty"
    ).iloc[0]

    assert pd.isna(row["stockout_flag"])
    assert row["demand_observation"] == "unobserved_inventory"
    assert row["observed_observations_7"] == 0
    assert row["unobserved_observations_7"] == 7
    assert row["stockout_observations_7"] == 0


def verdict_frame(verdict, days: int = 40) -> pd.DataFrame:
    """One frame per legal verdict: True, False, and NA with no observation."""
    frame = unknown_stockout_frame(days)
    if verdict is pd.NA:
        return frame
    frame = frame.copy()
    frame["is_inventory_observed"] = True
    frame["stockout_flag"] = pd.array([verdict] * days, dtype="boolean")
    return frame


@pytest.mark.parametrize(
    "verdict, expected_state",
    [
        (True, "censored_stockout"),
        (False, "observed"),
        (pd.NA, "unobserved_inventory"),
    ],
)
def test_loop_and_vectorized_builders_agree_on_every_verdict(verdict, expected_state):
    frame = verdict_frame(verdict)

    loop = build_direct_features(
        frame, "2026-01-20", 7, value_col="gross_sales_qty"
    )
    vectorized = build_direct_features_vectorized(
        frame, ["2026-01-20"], value_col="gross_sales_qty"
    )

    assert loop["demand_observation"].iloc[0] == expected_state
    assert vectorized["demand_observation"].iloc[0] == expected_state

    for column in (
        "stockout_flag",
        "demand_observation",
        "observed_observations_7",
        "unobserved_observations_7",
        "stockout_observations_7",
        "missing_observations_7",
        "numeric_observations_7",
        "rolling_mean_7",
        "lag_1",
        "lag_7",
    ):
        left = loop[column].iloc[0]
        right = vectorized[column].iloc[0]
        assert (pd.isna(left) and pd.isna(right)) or left == right, column


def test_the_loop_and_vectorized_builders_agree_on_an_unknown_verdict():
    frame = unknown_stockout_frame()

    loop = build_direct_features(
        frame, "2026-01-20", 7, value_col="gross_sales_qty"
    )
    vectorized = build_direct_features_vectorized(
        frame, ["2026-01-20"], value_col="gross_sales_qty"
    )

    for column in (
        "stockout_flag",
        "demand_observation",
        "observed_observations_7",
        "unobserved_observations_7",
        "stockout_observations_7",
        "rolling_mean_7",
    ):
        left = loop[column].iloc[0]
        right = vectorized[column].iloc[0]
        assert (pd.isna(left) and pd.isna(right)) or left == right, column


def test_the_backtest_reports_unknown_verdicts_instead_of_assuming_none():
    diagnostics = {}

    rolling_origin_backtest(
        unknown_stockout_frame(),
        ["2026-02-10"],
        target_col="gross_sales_qty",
        diagnostics=diagnostics,
    )

    censoring = diagnostics["stockout_censoring"]
    assert censoring["modelled"] is False
    assert censoring["n_rows_stockout_unknown"] == 60

    coverage = diagnostics["coverage"].iloc[0]
    # Nothing was confirmed censored, and nothing was confirmed observed
    # either: the report says which, instead of implying a clean dataset.
    assert coverage["n_target_stockout"] == 0
    assert coverage["n_valid_observed_targets"] == 0
    assert coverage["n_valid_target"] > 0


# ---------------------------------------------------------------------------
# 4. review_period_days cannot index past the forecast
# ---------------------------------------------------------------------------
def decision_request(**overrides) -> RecommendationRequest:
    base = dict(
        item_id="SKU_001",
        warehouse_id="WH_CAIRO",
        start_date=date(2026, 3, 1),
        snapshot=InventorySnapshot(on_hand=D("500")),
        daily_forecast=[D("20")] * 7,
        lead_time=LeadTimePolicy(static_days=D("5")),
        horizon_days=7,
        review_period_days=D("7"),
        pack_size=D("1"),
    )
    base.update(overrides)
    return RecommendationRequest(**base)


def test_a_review_period_longer_than_the_forecast_is_rejected():
    request = decision_request(review_period_days=D("10"))

    with pytest.raises(ValueError, match="review period"):
        build_recommendation(request)


def test_a_fractional_review_period_needs_its_tail_day():
    request = decision_request(review_period_days=D("7.5"))

    with pytest.raises(ValueError, match="review period"):
        build_recommendation(request)


def test_a_fractional_review_period_inside_the_forecast_is_prorated():
    recommendation = build_recommendation(
        decision_request(review_period_days=D("2.5"))
    )

    # 20 + 20 + 0.5 * 20
    assert recommendation.review_period_demand == D("50.0000")


def test_prorated_demand_refuses_a_window_longer_than_the_forecast():
    forecast = [D("20")] * 7

    assert _prorated_demand(forecast, D("7")) == D("140.0000")

    with pytest.raises(ValueError, match="at least 8 days"):
        _prorated_demand(forecast, D("8"))

    with pytest.raises(ValueError, match="at least 8 days"):
        _prorated_demand(forecast, D("7.5"))
