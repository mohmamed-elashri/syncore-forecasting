"""Real-data regression checks for the locally generated 2M-row M5 daily panel.

Skips cleanly in CI or fresh clones where the gitignored Parquet artifact is absent.
Real Kaggle M5 raw CSVs (``sales_train_*.csv``, ``calendar.csv``, ``sell_prices.csv``)
and derived multi-million-row Parquet panels cannot be committed to Git due to Kaggle
competition license terms and repository size limits.

For the deterministic, never-skipped M5-format end-to-end pipeline test that runs in
CI on every push/PR, see ``tests/test_real_ci_pipeline.py``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from forecasting.schemas import DAILY_PANEL_COLUMNS, load_sales_parquet

REPO_ROOT = Path(__file__).resolve().parent.parent
M5_PANEL_PATH = REPO_ROOT / "data" / "processed" / "m5_sample_panel.parquet"
SKIP_REASON = "data/processed/m5_sample_panel.parquet not present (gitignored local artifact)"


@pytest.fixture(scope="module")
def real_m5_panel() -> pd.DataFrame:
    if not M5_PANEL_PATH.exists():
        pytest.skip(SKIP_REASON)
    return load_sales_parquet(M5_PANEL_PATH, strict_columns=True)


def test_real_m5_panel_schema_and_dtypes(real_m5_panel: pd.DataFrame) -> None:
    assert list(real_m5_panel.columns) == list(DAILY_PANEL_COLUMNS)
    assert len(real_m5_panel.columns) == 12
    for col, expected_dtype in DAILY_PANEL_COLUMNS.items():
        assert str(real_m5_panel[col].dtype) == expected_dtype, (
            col,
            str(real_m5_panel[col].dtype),
        )


def test_real_m5_panel_dimensions_and_date_range(real_m5_panel: pd.DataFrame) -> None:
    assert len(real_m5_panel) == 2_065_736
    assert real_m5_panel["date"].min() == pd.Timestamp("2014-05-24")
    assert real_m5_panel["date"].max() == pd.Timestamp("2016-05-22")
    n_pairs = len(real_m5_panel[["product_id", "warehouse_id"]].drop_duplicates())
    assert n_pairs == 2_874


def test_real_m5_panel_nullability_and_observation_flags(real_m5_panel: pd.DataFrame) -> None:
    assert int(real_m5_panel["unit_price"].isna().sum()) == 0

    for col in ("returned_qty", "net_sales_qty", "stockout_flag", "availability"):
        assert real_m5_panel[col].isna().all(), f"{col} must be 100% null"

    for col in ("is_returns_observed", "is_inventory_observed"):
        assert int(real_m5_panel[col].isna().sum()) == 0, f"{col} must have zero nulls"
        assert (~real_m5_panel[col].astype(bool)).all(), f"{col} must be 100% False"
