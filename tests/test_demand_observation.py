"""Tri-state demand observation, and rows that must not vanish.

A stored ``stockout_flag`` of False only means "no stockout" when inventory was
observed. These tests pin the three states the frame has to distinguish, the
per-window counts, and the loud rejection of rows that would otherwise be
dropped silently by the history filter or by ``groupby``.
"""
import pandas as pd
import pytest

from src.forecasting.backtesting import rolling_origin_backtest
from src.forecasting.features import (
    DEFAULT_VALUE_COL,
    OBSERVATION_CENSORED,
    OBSERVATION_MISSING_RECORD,
    OBSERVATION_OBSERVED,
    OBSERVATION_UNOBSERVED,
    build_direct_features,
)
from src.forecasting.features_vec import (
    build_direct_features_vectorized,
    expand_to_direct_multi_step,
)


def panel(days=40, start="2026-01-01", **overrides):
    dates = pd.date_range(start, periods=days, freq="D")
    frame = pd.DataFrame({
        "date": dates,
        "product_id": ["SKU_001"] * days,
        "warehouse_id": ["WH_001"] * days,
        "net_sales_qty": [float(x + 10) for x in range(days)],
        "gross_sales_qty": [float(x + 10) for x in range(days)],
        "stockout_flag": [False] * days,
        "is_inventory_observed": True,
    })
    for key, value in overrides.items():
        frame[key] = value
    return frame


def features(frame, origin="2026-01-20", **kwargs):
    return build_direct_features(
        frame, origin, 7, value_col=DEFAULT_VALUE_COL, **kwargs
    )


# --------------------------------------------------------------------------
# the three states
# --------------------------------------------------------------------------
def test_stockout_confirmed_false_is_observed_demand():
    frame = panel(is_inventory_observed=[True] * 40)

    row = features(frame).iloc[0]

    assert row["demand_observation"] == OBSERVATION_OBSERVED
    assert row["observed_observations_7"] == 7
    assert row["unobserved_observations_7"] == 0
    assert row["stockout_observations_7"] == 0


def test_stockout_confirmed_true_is_censored_demand():
    frame = panel(is_inventory_observed=[True] * 40)
    frame.loc[frame["date"] == "2026-01-18", "stockout_flag"] = True

    row = features(frame).iloc[0]

    assert row["stockout_observations_7"] == 1
    assert row["observed_observations_7"] == 6
    assert row["unobserved_observations_7"] == 0
    # The stored value is not rewritten; only the feature calculation masks it.
    assert frame.loc[frame["date"] == "2026-01-18", "net_sales_qty"].iloc[0] == 27.0


def test_inventory_unobserved_is_its_own_state():
    """M5: no inventory observation, so no verdict, and the numbers are a proxy."""
    frame = panel(
        is_inventory_observed=[False] * 40,
        stockout_flag=pd.array([pd.NA] * 40, dtype="boolean"),
    )

    result = features(frame)

    assert (result["demand_observation"] == OBSERVATION_UNOBSERVED).all()
    assert (result["observed_observations_7"] == 0).all()
    assert (result["unobserved_observations_7"] == 7).all()
    # numeric_observations counts days that carry a number, not observed demand.
    assert (result["numeric_observations_7"] == 7).all()
    assert result["stockout_flag"].isna().all()


def test_unobserved_is_a_state_and_not_a_fillna():
    frame = panel(
        is_inventory_observed=[False] * 40,
        stockout_flag=pd.array([pd.NA] * 40, dtype="boolean"),
    )

    row = features(frame).iloc[0]

    assert row["demand_observation"] == OBSERVATION_UNOBSERVED
    assert row["observed_observations_7"] == 0


def test_a_verdict_without_an_observation_is_rejected_by_every_entry_point():
    """One rule, checked at the boundary, not answered differently per builder.

    Inventory not observed means stockout_flag is pd.NA, with no exception for
    a True claim, so a frame that carries a verdict there is refused before
    either builder can interpret it.
    """
    frame = panel(is_inventory_observed=[False] * 40)
    frame.loc[frame["date"] == "2026-01-18", "stockout_flag"] = True

    with pytest.raises(ValueError, match="inventory was not observed"):
        features(frame)

    with pytest.raises(ValueError, match="inventory was not observed"):
        build_direct_features_vectorized(
            frame, ["2026-01-20"], value_col=DEFAULT_VALUE_COL
        )


def test_origin_without_a_record_is_missing_record():
    frame = panel()
    frame = frame[frame["date"] != "2026-01-20"]

    row = build_direct_features_vectorized(
        frame,
        ["2026-01-20"],
        value_col=DEFAULT_VALUE_COL,
        require_origin_record=False,
    ).iloc[0]

    assert row["demand_observation"] == OBSERVATION_MISSING_RECORD


def test_window_states_partition_the_window():
    frame = panel(is_inventory_observed=[True] * 40)
    frame.loc[frame["date"] == "2026-01-18", "stockout_flag"] = True
    frame = frame[frame["date"] != "2026-01-16"]

    row = features(frame).iloc[0]

    total = (
        row["observed_observations_7"]
        + row["stockout_observations_7"]
        + row["unobserved_observations_7"]
        + row["missing_observations_7"]
    )
    assert total == 7
    assert row["missing_observations_7"] == 1


def test_loop_and_vectorized_agree_on_the_state_columns():
    frame = panel(is_inventory_observed=[True] * 40)
    frame.loc[frame["date"] == "2026-01-18", "stockout_flag"] = True
    frame = frame[frame["date"] != "2026-01-16"]

    loop = features(frame).iloc[0]
    vectorized = build_direct_features_vectorized(
        frame, ["2026-01-20"], value_col=DEFAULT_VALUE_COL
    ).iloc[0]

    assert loop["demand_observation"] == vectorized["demand_observation"]
    for column in (
        "observed_observations_7",
        "unobserved_observations_7",
        "stockout_observations_7",
        "missing_observations_7",
        "observed_observations_14",
        "unobserved_observations_14",
        "stockout_observations_14",
        "missing_observations_14",
    ):
        assert loop[column] == vectorized[column], column


# --------------------------------------------------------------------------
# rows that must not vanish
# --------------------------------------------------------------------------
def test_null_date_is_rejected_with_count_and_examples():
    frame = panel()
    frame.loc[3, "date"] = None

    with pytest.raises(ValueError) as error:
        features(frame)

    message = str(error.value)
    assert "1 rows have a null or unparseable date" in message
    assert "Examples:" in message


def test_unparseable_date_is_rejected():
    frame = panel()
    frame["date"] = frame["date"].astype(object)
    frame.loc[5, "date"] = "not-a-date"

    with pytest.raises(ValueError, match="null or unparseable date"):
        features(frame)


def test_null_product_id_is_rejected():
    frame = panel()
    frame.loc[7, "product_id"] = None

    with pytest.raises(ValueError, match="null product_id"):
        features(frame)


def test_null_warehouse_id_is_rejected():
    frame = panel()
    frame.loc[9, "warehouse_id"] = None

    with pytest.raises(ValueError, match="null warehouse_id"):
        features(frame)


def test_vectorized_builder_rejects_the_same_rows():
    frame = panel()
    frame.loc[3, "product_id"] = None

    with pytest.raises(ValueError, match="null product_id"):
        build_direct_features_vectorized(
            frame, ["2026-01-20"], value_col=DEFAULT_VALUE_COL
        )


def test_backtest_rejects_the_same_rows():
    frame = panel(days=90)
    frame.loc[3, "warehouse_id"] = None

    with pytest.raises(ValueError, match="null warehouse_id"):
        rolling_origin_backtest(
            frame, ["2026-02-01"], target_col=DEFAULT_VALUE_COL
        )


def test_series_starting_on_the_origin_is_kept():
    """The removed first_date > origin guard was dead code, not protection."""
    frame = panel(days=40)
    late = pd.DataFrame({
        "date": [pd.Timestamp("2026-01-20")],
        "product_id": ["SKU_NEW"],
        "warehouse_id": ["WH_001"],
        "net_sales_qty": [5.0],
        "gross_sales_qty": [5.0],
        "stockout_flag": [False],
        "is_inventory_observed": [True],
    })
    frame = pd.concat([frame, late], ignore_index=True)

    result = build_direct_features(
        frame, "2026-01-20", 7, value_col=DEFAULT_VALUE_COL
    )

    new_rows = result[result["product_id"] == "SKU_NEW"]
    assert len(new_rows) == 7
    assert (new_rows["origin_date"] == pd.Timestamp("2026-01-20")).all()


# --------------------------------------------------------------------------
# the states reach the backtest diagnostics and the target side
# --------------------------------------------------------------------------
def test_backtest_diagnostics_report_the_origin_states():
    # No inventory observation anywhere, so no verdict anywhere: the M5 shape.
    frame = panel(
        days=90,
        is_inventory_observed=[False] * 90,
        stockout_flag=pd.array([pd.NA] * 90, dtype="boolean"),
    )

    diagnostics = {}
    rolling_origin_backtest(
        frame,
        ["2026-02-01"],
        target_col=DEFAULT_VALUE_COL,
        diagnostics=diagnostics,
    )

    states = diagnostics["observation_state"].set_index("demand_observation")
    assert states.loc[OBSERVATION_UNOBSERVED, "n_origin_rows"] == 1
    assert states.loc[OBSERVATION_OBSERVED, "n_origin_rows"] == 0
    # Nothing in the coverage table may look like observed demand.
    coverage = diagnostics["coverage"].iloc[0]
    assert coverage["n_valid_observed_targets"] == 0
    assert coverage["stockout_censoring_modelled"] == False  # noqa: E712


def test_target_observation_is_carried_on_the_expanded_frame():
    frame = panel(is_inventory_observed=[True] * 40)
    frame.loc[frame["date"] == "2026-01-23", "stockout_flag"] = True

    features_frame = build_direct_features_vectorized(
        frame, ["2026-01-20"], value_col=DEFAULT_VALUE_COL
    )
    expanded = expand_to_direct_multi_step(
        features_frame, 7, targets=frame, target_col=DEFAULT_VALUE_COL
    )

    by_day = expanded.set_index("horizon_day")["target_observation"]
    assert by_day.loc[3] == OBSERVATION_CENSORED
    assert by_day.loc[1] == OBSERVATION_OBSERVED


def test_blank_product_id_is_rejected():
    frame = panel()
    frame["product_id"] = frame["product_id"].astype(object)
    frame.loc[5, "product_id"] = ""

    with pytest.raises(ValueError, match="blank product_id"):
        features(frame)


def test_whitespace_warehouse_id_is_rejected():
    frame = panel()
    frame["warehouse_id"] = frame["warehouse_id"].astype(object)
    frame.loc[6, "warehouse_id"] = "   "

    with pytest.raises(ValueError, match="blank warehouse_id"):
        features(frame)


def test_blank_ids_are_rejected_by_the_vectorized_builder_and_the_backtest():
    frame = panel(days=90)
    frame["product_id"] = frame["product_id"].astype(object)
    frame.loc[5, "product_id"] = "  "

    with pytest.raises(ValueError, match="blank product_id"):
        build_direct_features_vectorized(
            frame, ["2026-02-01"], value_col=DEFAULT_VALUE_COL
        )

    with pytest.raises(ValueError, match="blank product_id"):
        rolling_origin_backtest(
            frame, ["2026-02-01"], target_col=DEFAULT_VALUE_COL
        )


def test_nat_origin_is_rejected():
    with pytest.raises(ValueError, match="origin_date is null"):
        build_direct_features(
            panel(), pd.NaT, 7, value_col=DEFAULT_VALUE_COL
        )


def test_unparseable_origin_is_rejected():
    with pytest.raises(ValueError, match="not a valid date"):
        build_direct_features(
            panel(), "not-a-date", 7, value_col=DEFAULT_VALUE_COL
        )


def test_nat_origin_is_rejected_by_the_vectorized_builder():
    with pytest.raises(ValueError, match="origin_date is null"):
        build_direct_features_vectorized(
            panel(), [pd.NaT], value_col=DEFAULT_VALUE_COL
        )


def test_valid_origin_outside_the_data_keeps_its_own_error():
    with pytest.raises(ValueError, match="outside the data range"):
        build_direct_features_vectorized(
            panel(), ["2027-01-01"], value_col=DEFAULT_VALUE_COL
        )


def test_nat_origin_is_rejected_by_the_backtest():
    with pytest.raises(ValueError, match="origin_date is null"):
        rolling_origin_backtest(
            panel(days=90), [pd.NaT], target_col=DEFAULT_VALUE_COL
        )


def test_numeric_observations_is_the_count_name():
    row = features(panel(is_inventory_observed=[True] * 40)).iloc[0]

    assert "numeric_observations_7" in row.index
    assert "valid_" + "observations_7" not in row.index
    assert row["numeric_observations_7"] == 7


def test_backtest_states_the_demand_proxy_basis():
    diagnostics = {}
    rolling_origin_backtest(
        panel(days=90),
        ["2026-02-01"],
        target_col=DEFAULT_VALUE_COL,
        diagnostics=diagnostics,
    )

    assert diagnostics["demand_proxy_basis"] == "sales_numbers_unadjusted"


def test_ids_are_stripped_so_whitespace_cannot_create_a_second_series():
    first = panel(days=10)
    second = panel(days=10)
    second["date"] = pd.date_range("2026-01-11", periods=10, freq="D")
    second["product_id"] = " SKU_001 "
    second["net_sales_qty"] = [5.0] * 10
    second["gross_sales_qty"] = [5.0] * 10

    combined = pd.concat([first, second], ignore_index=True)
    result = build_direct_features(
        combined, "2026-01-18", 7, value_col=DEFAULT_VALUE_COL
    )

    assert set(result["product_id"].astype(str)) == {"SKU_001"}


def test_id_normalization_reaches_the_backtest():
    padded = panel(days=90)
    padded["product_id"] = " SKU_001 "
    padded["warehouse_id"] = "WH_001 "

    plain = panel(days=90)

    padded_result = rolling_origin_backtest(
        padded, ["2026-02-01"], target_col=DEFAULT_VALUE_COL
    )
    plain_result = rolling_origin_backtest(
        plain, ["2026-02-01"], target_col=DEFAULT_VALUE_COL
    )

    pd.testing.assert_frame_equal(
        padded_result.reset_index(drop=True), plain_result.reset_index(drop=True)
    )
