import numpy as np
import pandas as pd
import pytest

from src.forecasting.features import (
    DATE_DTYPE,
    DEFAULT_VALUE_COL,
    build_direct_features,
)
from src.forecasting.features_vec import (
    build_direct_features_vectorized,
    expand_to_direct_multi_step,
    feature_matrix,
)

KEY = ["product_id", "warehouse_id", "origin_date"]


def base(days=40, pid="A"):
    dates = pd.date_range("2016-01-01", periods=days, freq="D")
    return pd.DataFrame({
        "date": dates, "product_id": pid, "warehouse_id": "W1",
        "gross_sales_qty": np.arange(len(dates), dtype="float64"),
        "stockout_flag": False,
        "is_returns_observed": False, "is_inventory_observed": True,
    })


def test_matches_loop_version():
    df = pd.concat([base(40, "A"), base(40, "B")], ignore_index=True)
    origins = ["2016-01-25", "2016-02-05"]
    slow = pd.concat([loop_features(df, o, 7) for o in origins], ignore_index=True)
    slow = slow[slow["horizon_day"] == 1].drop(columns=["target_date", "horizon_day"])
    fast = vec_features(df, origins)
    m = slow.merge(fast, on=KEY, suffixes=("_s", "_f"))
    assert len(m) == len(slow) == len(fast)
    for c in ["lag_1", "lag_7", "rolling_mean_7", "rolling_mean_14"]:
        assert np.allclose(m[c + "_s"], m[c + "_f"], equal_nan=True)


def test_keys_are_unique():
    df = base(40)
    out = vec_features(df, ["2016-01-20", "2016-01-30"])
    assert not out.duplicated(subset=KEY).any()


def test_rejects_active_series_without_origin_record():
    df = base(40)
    df = df[df["date"] != "2016-01-30"]
    with pytest.raises(ValueError, match="no record at origin"):
        vec_features(df, ["2016-01-30"])


def test_missing_origin_record_allowed_when_flag_off():
    df = base(40)
    df = df[df["date"] != "2016-01-30"]
    out = vec_features(df, ["2016-01-30"], require_origin_record=False)
    assert len(out) == 1
    assert pd.isna(out["lag_1"].iloc[0])


def test_stockout_is_masked_in_features_only():
    df = base(40)
    df.loc[df["date"] == "2016-01-25", "stockout_flag"] = True
    out = vec_features(df, ["2016-01-28"])
    row = out.iloc[0]
    # origin itself is not a stockout day; the window contains one
    assert bool(row["stockout_flag"]) is False
    assert row["stockout_observations_7"] == 1
    assert row["numeric_observations_7"] == 6


def test_missing_day_counted_not_zero():
    df = base(40)
    df = df[df["date"] != "2016-01-25"]
    out = vec_features(df, ["2016-01-28"])
    row = out.iloc[0]
    assert row["missing_observations_7"] == 1
    assert row["stockout_observations_7"] == 0


def test_prelaunch_series_excluded():
    df = base(40)
    late = base(40, "B")
    late = late[late["date"] >= "2016-02-05"]
    df = pd.concat([df, late], ignore_index=True)
    out = vec_features(df, ["2016-01-20"])
    assert set(out["product_id"]) == {"A"}


def test_lag_7_is_calendar_not_positional():
    df = base(40)
    out = vec_features(df, ["2016-01-20"])
    assert out["lag_1"].iloc[0] == 19.0
    assert out["lag_7"].iloc[0] == 12.0


ALL_COLS = [
    "lag_1", "lag_7",
    "rolling_mean_7", "numeric_observations_7",
    "stockout_observations_7", "observed_observations_7",
    "unobserved_observations_7", "missing_observations_7",
    "rolling_mean_14", "numeric_observations_14",
    "stockout_observations_14", "observed_observations_14",
    "unobserved_observations_14", "missing_observations_14",
    "stockout_flag", "is_returns_observed", "is_inventory_observed",
]


def _to_float(s):
    return pd.to_numeric(s.map(lambda v: np.nan if pd.isna(v) else v), errors="coerce")


def test_full_column_parity_outer_merge():
    """All 13 columns, outer merge, NaN placement included, on a messy dataset."""
    df = pd.concat([base(40, "A"), base(40, "B")], ignore_index=True)
    df.loc[(df["product_id"] == "A") & (df["date"] == "2016-01-25"), "stockout_flag"] = True
    df = df[~((df["product_id"] == "B") & (df["date"] == "2016-02-02"))]
    df.loc[df["product_id"] == "B", "is_returns_observed"] = True

    origins = ["2016-01-20", "2016-01-28", "2016-02-05"]
    slow = pd.concat([loop_features(df, o, 7) for o in origins], ignore_index=True)
    slow = slow[slow["horizon_day"] == 1].drop(columns=["target_date", "horizon_day"])
    fast = vec_features(df, origins, require_origin_record=False)

    m = slow.merge(fast, on=KEY, suffixes=("_s", "_f"), how="outer", indicator=True)
    assert m["_merge"].eq("both").all()
    for c in ALL_COLS:
        a, b = _to_float(m[c + "_s"]), _to_float(m[c + "_f"])
        assert (a.isna() == b.isna()).all(), c
        assert np.allclose(a, b, rtol=1e-9, equal_nan=True), c
    assert m["demand_observation_s"].astype(str).tolist() == m[
        "demand_observation_f"
    ].astype(str).tolist()


def test_rejects_origin_outside_data_range():
    df = base(40)
    with pytest.raises(ValueError, match="outside the data range"):
        vec_features(df, ["2016-03-01"])


def test_origin_outside_range_allowed_when_flag_off():
    df = base(40)
    out = vec_features(df, ["2016-03-01"], require_origins_in_range=False)
    assert out.empty


def test_rejects_duplicate_origins():
    df = base(40)
    with pytest.raises(ValueError, match="duplicate origins"):
        vec_features(df, ["2016-01-20", "2016-01-20"])


def test_expand_rejects_duplicate_feature_keys():
    df = base(40)
    feats = vec_features(df, ["2016-01-20"])
    doubled = pd.concat([feats, feats], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate product/warehouse/origin_date"):
        expand(doubled, 7)


def test_output_dtypes():
    df = base(40)
    df["date"] = pd.to_datetime(df["date"]).astype(DATE_DTYPE)
    feats = vec_features(df, ["2016-01-20"])

    assert str(feats["origin_date"].dtype) == DATE_DTYPE
    assert str(feats["product_id"].dtype) == "string"
    assert str(feats["warehouse_id"].dtype) == "string"
    for c in ["numeric_observations_7", "stockout_observations_7", "missing_observations_7",
              "numeric_observations_14", "stockout_observations_14", "missing_observations_14"]:
        assert str(feats[c].dtype) == "int64", c
    for c in ["stockout_flag", "is_returns_observed", "is_inventory_observed"]:
        assert str(feats[c].dtype) == "boolean", c
    for c in ["lag_1", "lag_7", "rolling_mean_7", "rolling_mean_14"]:
        assert str(feats[c].dtype) == "float64", c

    full = expand(feats, 7)
    assert str(full["target_date"].dtype) == DATE_DTYPE
    assert str(full["horizon_day"].dtype).startswith("int")


def test_expand_keeps_rows_without_target():
    df = base(40)
    feats = vec_features(df, ["2016-02-05"])
    full = expand(feats, 7, targets=df)
    assert len(full) == 7
    tail = full[full["target_date"] > df["date"].max()]
    assert len(tail) == 3
    assert tail["target_value"].isna().all()
    assert not tail["target_available"].any()
    assert tail["target_stockout_flag"].isna().all()


def test_expand_casts_target_keys_to_string():
    df = base(40)
    feats = vec_features(df, ["2016-02-05"])
    t = df.copy()
    t["product_id"] = t["product_id"].astype(object)
    full = expand(feats, 7, targets=t)
    assert int(full["target_available"].sum()) == 4


def test_expand_renames_the_actual_and_keeps_it_out_of_features():
    df = base(40)
    feats = vec_features(df, ["2016-01-20"])
    full = expand(feats, 7, targets=df)

    assert "gross_sales_qty" not in full.columns
    assert "target_value" in full.columns

    matrix = feature_matrix(full)
    for column in ("target_value", "target_available", "target_stockout_flag"):
        assert column not in matrix.columns
    assert "horizon_day" in matrix.columns
    assert "lag_1" in matrix.columns


def test_expand_marks_censored_target_day():
    df = base(40)
    df.loc[df["date"] == "2016-01-23", "stockout_flag"] = True

    feats = vec_features(df, ["2016-01-20"])
    full = expand(feats, 7, targets=df)
    day3 = full.loc[full["horizon_day"] == 3].iloc[0]

    assert bool(day3["target_available"]) is True
    assert bool(day3["target_stockout_flag"]) is True
    # The stored value is not rewritten; it is flagged as censored.
    assert not pd.isna(day3["target_value"])


def test_expand_requires_stockout_flag_in_targets():
    df = base(40)
    feats = vec_features(df, ["2016-01-20"])
    with pytest.raises(ValueError, match="stockout_flag"):
        expand(feats, 7, targets=df.drop(columns=["stockout_flag"]))


def test_vectorized_features_do_not_see_the_future():
    """Mutating every value after an origin must not move that origin's features.

    Same guardrail as tests/test_no_leakage.py, applied to the vectorized
    builder, on a fixture with a stockout day and a missing day inside the
    windows, for several origins.
    """
    df = pd.concat([base(80, "A"), base(80, "B")], ignore_index=True)
    df.loc[
        (df["product_id"] == "A") & (df["date"] == "2016-02-10"), "stockout_flag"
    ] = True
    df = df[
        ~((df["product_id"] == "B") & (df["date"] == "2016-02-20"))
    ].copy()

    origins = ["2016-02-01", "2016-02-15", "2016-03-01"]
    original = vec_features(df, origins)

    for origin in origins:
        mutated = df.copy()
        future = mutated["date"] > pd.Timestamp(origin)
        mutated.loc[future, "gross_sales_qty"] = 999999.0
        mutated.loc[future, "stockout_flag"] = True

        rebuilt = vec_features(mutated, [origin])
        expected = original.loc[
            original["origin_date"] == pd.Timestamp(origin)
        ].reset_index(drop=True)

        # assert_frame_equal checks values, dtypes and NaN placement.
        pd.testing.assert_frame_equal(expected, rebuilt)


def test_empty_feature_frame_is_typed():
    df = base(40)
    out = vec_features(
        df, ["2016-03-01"], require_origins_in_range=False
    )
    assert out.empty
    assert "rolling_mean_14" in out.columns
    assert str(out["origin_date"].dtype) == DATE_DTYPE


def loop_features(frame, origin, horizon=7, value_col=DEFAULT_VALUE_COL):
    """Thin wrapper so the provisional value column is always explicit."""
    return build_direct_features(
        frame, origin, horizon, value_col=value_col
    )


def vec_features(frame, origins, value_col=DEFAULT_VALUE_COL, **kwargs):
    return build_direct_features_vectorized(
        frame, origins, value_col=value_col, **kwargs
    )


def expand(features, horizon=7, targets=None, target_col=DEFAULT_VALUE_COL):
    return expand_to_direct_multi_step(
        features, horizon=horizon, targets=targets, target_col=target_col
    )


# --- the target frame is validated before the join --------------------------


def test_expand_joins_a_padded_target_id():
    df = base(40)
    feats = vec_features(df, ["2016-02-05"])
    padded = df.copy()
    padded["product_id"] = " " + padded["product_id"].astype(str) + " "

    plain_full = expand(feats, 7, targets=df)
    padded_full = expand(feats, 7, targets=padded)

    assert int(padded_full["target_available"].sum()) == 4
    assert padded_full["product_id"].unique().tolist() == ["A"]
    pd.testing.assert_series_equal(
        padded_full["target_value"], plain_full["target_value"]
    )


def test_expand_rejects_a_target_id_blank_after_strip():
    df = base(40)
    feats = vec_features(df, ["2016-01-20"])
    t = df.copy()
    t.loc[t.index[-1], "product_id"] = "   "

    with pytest.raises(ValueError, match="blank product_id"):
        expand(feats, 7, targets=t)


def test_expand_rejects_a_null_target_id():
    df = base(40)
    feats = vec_features(df, ["2016-01-20"])
    t = df.copy()
    t.loc[t.index[-1], "warehouse_id"] = None

    with pytest.raises(ValueError, match="null warehouse_id"):
        expand(feats, 7, targets=t)


def test_expand_rejects_target_keys_that_collide_after_normalization():
    df = base(40)
    feats = vec_features(df, ["2016-01-20"])
    duplicate = df.iloc[[5]].copy()
    duplicate["product_id"] = " A "
    t = pd.concat([df, duplicate], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate series/date rows after id normalization"):
        expand(feats, 7, targets=t)


def test_expand_rejects_a_null_target_date():
    df = base(40)
    feats = vec_features(df, ["2016-01-20"])
    t = df.copy()
    t.loc[t.index[-1], "date"] = pd.NaT

    with pytest.raises(ValueError, match="null or unparseable date"):
        expand(feats, 7, targets=t)
