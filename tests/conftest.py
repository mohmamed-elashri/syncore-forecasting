"""Shared synthetic fixtures (tiny M5-style raw files written to tmp_path)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

N_SALES_DAYS = 10
# Calendar has 2 extra future days not present in the sales file (like real M5).
CALENDAR_DATES = pd.date_range("2011-01-29", periods=N_SALES_DAYS + 2, freq="D")
SALES_DAYS = [f"d_{i}" for i in range(1, N_SALES_DAYS + 1)]

# item_id -> (dept_id, cat_id, store_id, state_id)
ITEMS = {
    "FOODS_1_001": ("FOODS_1", "FOODS", "CA_1", "CA"),      # launched week 11101
    "FOODS_1_002": ("FOODS_1", "FOODS", "CA_1", "CA"),      # launched week 11102
    "FOODS_2_001": ("FOODS_2", "FOODS", "TX_1", "TX"),      # launched week 11101
    "HOBBIES_1_001": ("HOBBIES_1", "HOBBIES", "CA_1", "CA"),  # other category
    "FOODS_1_003": ("FOODS_1", "FOODS", "CA_2", "CA"),      # other store
}


def week_of(day_index: int) -> int:
    """1-based day index -> wm_yr_wk (days 1-7 -> 11101, 8-14 -> 11102)."""
    return 11101 if day_index <= 7 else 11102


def qty(item_index: int, day_index: int) -> int:
    return 0 if day_index % 4 == 0 else item_index + day_index


def write_m5_raw(
    raw_dir: Path,
    *,
    sales_name: str = "sales_train_evaluation.csv",
    extra_price_rows: list[dict] | None = None,
    duplicate_calendar_day: bool = False,
    drop_calendar_day: str | None = None,
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)

    calendar = pd.DataFrame(
        {
            "date": CALENDAR_DATES.strftime("%Y-%m-%d"),
            "wm_yr_wk": [week_of(i) for i in range(1, len(CALENDAR_DATES) + 1)],
            "weekday": CALENDAR_DATES.day_name(),
            "d": [f"d_{i}" for i in range(1, len(CALENDAR_DATES) + 1)],
            "event_name_1": [None] * len(CALENDAR_DATES),
            "snap_CA": [i % 2 for i in range(len(CALENDAR_DATES))],
        }
    )
    if duplicate_calendar_day:
        calendar = pd.concat([calendar, calendar.iloc[[0]]], ignore_index=True)
    if drop_calendar_day is not None:
        calendar = calendar[calendar["d"] != drop_calendar_day]
    calendar.to_csv(raw_dir / "calendar.csv", index=False)

    rows = []
    for item_index, (item, (dept, cat, store, state)) in enumerate(ITEMS.items(), start=1):
        row = {"id": f"{item}_{store}_evaluation", "item_id": item, "dept_id": dept,
               "cat_id": cat, "store_id": store, "state_id": state}
        row.update({d: qty(item_index, i) for i, d in enumerate(SALES_DAYS, start=1)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(raw_dir / sales_name, index=False)

    prices = [
        {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11101, "sell_price": 2.50},
        {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11102, "sell_price": 2.75},
        {"store_id": "CA_1", "item_id": "FOODS_1_002", "wm_yr_wk": 11102, "sell_price": 1.00},
        {"store_id": "TX_1", "item_id": "FOODS_2_001", "wm_yr_wk": 11101, "sell_price": 4.00},
        {"store_id": "TX_1", "item_id": "FOODS_2_001", "wm_yr_wk": 11102, "sell_price": 4.25},
        {"store_id": "CA_1", "item_id": "HOBBIES_1_001", "wm_yr_wk": 11101, "sell_price": 9.99},
        {"store_id": "CA_1", "item_id": "HOBBIES_1_001", "wm_yr_wk": 11102, "sell_price": 9.99},
        {"store_id": "CA_2", "item_id": "FOODS_1_003", "wm_yr_wk": 11101, "sell_price": 3.00},
        {"store_id": "CA_2", "item_id": "FOODS_1_003", "wm_yr_wk": 11102, "sell_price": 3.00},
    ]
    prices += extra_price_rows or []
    pd.DataFrame(prices).to_csv(raw_dir / "sell_prices.csv", index=False)
    return raw_dir


@pytest.fixture
def m5_raw_dir(tmp_path: Path) -> Path:
    return write_m5_raw(tmp_path / "raw" / "m5")


@pytest.fixture
def make_m5_raw(tmp_path: Path):
    """Factory: make_m5_raw(**write_m5_raw_kwargs) -> raw dir under a fresh tmp subfolder."""
    counter = {"n": 0}

    def _make(**kwargs) -> Path:
        counter["n"] += 1
        return write_m5_raw(tmp_path / f"raw_{counter['n']}" / "m5", **kwargs)

    return _make
