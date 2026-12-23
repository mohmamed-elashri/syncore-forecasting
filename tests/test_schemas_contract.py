"""Part B's link to the shared schema contract.

The contract itself lives in schemas.py and belongs to both tracks: Part A's
rules win, and Part A's tests own them. What is left here is only what Part B
adds on top: the date resolution its builder depends on, and its own empty
frame helper.
"""
from src.forecasting.features import DATE_DTYPE, empty_frame
from src.forecasting.schemas import STANDARD_SALES_SCHEMA


def test_part_b_date_resolution_matches_the_contract():
    assert STANDARD_SALES_SCHEMA["date"] == "datetime64[us]"
    assert DATE_DTYPE == STANDARD_SALES_SCHEMA["date"]


def test_empty_frame_is_typed():
    frame = empty_frame({"date": DATE_DTYPE, "product_id": "string"})

    assert frame.empty
    assert list(frame.columns) == ["date", "product_id"]
    assert str(frame["date"].dtype) == DATE_DTYPE
