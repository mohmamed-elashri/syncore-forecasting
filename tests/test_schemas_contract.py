"""Part B's additions to the shared schema contract.

The contract itself lives in schemas.py and belongs to both tracks: Part A's
rules win. These tests pin the two things Part B added (the optional
observation flags) and the one thing Part B depends on (the date resolution).
"""
import pandas as pd
import pytest

from src.forecasting.features import DATE_DTYPE, empty_frame
from src.forecasting.schemas import (
    OPTIONAL_SALES_COLUMNS,
    STANDARD_SALES_SCHEMA,
    contract_columns,
    validate_sales_df,
)


def make_frame(**overrides):
    frame = pd.DataFrame({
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
    })
    for key, value in overrides.items():
        frame[key] = value
    return frame


def test_part_b_date_resolution_matches_the_contract():
    assert STANDARD_SALES_SCHEMA["date"] == "datetime64[us]"
    assert DATE_DTYPE == STANDARD_SALES_SCHEMA["date"]


def test_validate_casts_date_to_the_contract_resolution():
    validated = validate_sales_df(make_frame())

    assert str(validated["date"].dtype) == DATE_DTYPE


def test_strict_columns_keeps_the_optional_extension_columns():
    frame = make_frame(
        is_returns_observed=[True, True],
        is_inventory_observed=[False, False],
        promo_flag=[1, 0],
    )

    validated = validate_sales_df(frame, strict_columns=True)

    for column in OPTIONAL_SALES_COLUMNS:
        assert column in validated.columns
    assert "promo_flag" not in validated.columns


def test_optional_columns_are_nullable_booleans():
    frame = make_frame(
        is_returns_observed=[True, None],
        is_inventory_observed=[False, True],
    )

    validated = validate_sales_df(frame)

    assert str(validated["is_returns_observed"].dtype) == "boolean"
    assert validated["is_returns_observed"].isna().sum() == 1


def test_optional_columns_are_not_required():
    validated = validate_sales_df(make_frame(), strict_columns=True)

    assert "is_returns_observed" not in validated.columns
    assert contract_columns(validated) == list(STANDARD_SALES_SCHEMA.keys())


def test_contract_columns_reports_optional_columns_only_when_present():
    frame = make_frame(is_inventory_observed=[True, True])

    columns = contract_columns(frame)

    assert "is_inventory_observed" in columns
    assert "is_returns_observed" not in columns


def test_empty_frame_is_typed():
    frame = empty_frame({"date": DATE_DTYPE, "product_id": "string"})

    assert frame.empty
    assert list(frame.columns) == ["date", "product_id"]
    assert str(frame["date"].dtype) == DATE_DTYPE


def test_validate_still_rejects_bad_net_sales():
    frame = make_frame(net_sales_qty=[9.0, 13.0])

    with pytest.raises(ValueError, match="net_sales_qty"):
        validate_sales_df(frame)


def test_validate_still_enforces_part_a_stockout_rule():
    frame = make_frame(stockout_flag=[True, False])

    with pytest.raises(ValueError, match="stockout_flag"):
        validate_sales_df(frame)
