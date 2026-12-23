"""The value column is explicit, and V1 predicts gross demand.

``gross_sales_qty`` is the target settled with Part A, so it is the default.
Every caller inside this repository still has to say which column it means, so
a silent reliance on the default cannot creep in and quietly survive a later
change of terms.
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.features import DEFAULT_VALUE_COL, build_direct_features
from src.forecasting.features_vec import build_direct_features_vectorized

REPO = Path(__file__).resolve().parents[1]

# function name -> the keyword that must be passed explicitly
GUARDED = {
    "build_direct_features": "value_col",
    "build_feature_matrix": "value_col",
    "build_direct_features_vectorized": "value_col",
    "expand_to_direct_multi_step": "target_col",
    "seasonal_naive_forecast": "target_col",
    "moving_average_forecast": "target_col",
    "run_all_baselines": "target_col",
    "rolling_origin_backtest": "target_col",
}


def _python_files():
    for folder in ("src", "scripts", "tests"):
        yield from sorted((REPO / folder).rglob("*.py"))


def test_every_caller_passes_the_value_column_explicitly():
    violations = []

    for path in _python_files():
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            else:
                continue
            keyword = GUARDED.get(name)
            if keyword is None:
                continue
            if not any(k.arg == keyword for k in node.keywords):
                violations.append(
                    f"{path.relative_to(REPO)}:{node.lineno} {name}() is missing {keyword}="
                )

    assert not violations, "Callers relying on the provisional default:\n" + "\n".join(
        violations
    )


def test_default_is_gross_sales_and_only_a_default():
    assert DEFAULT_VALUE_COL == "gross_sales_qty"


def test_features_are_built_from_the_column_that_was_passed():
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    frame = pd.DataFrame({
        "date": dates,
        "product_id": ["SKU_001"] * 30,
        "warehouse_id": ["WH_001"] * 30,
        "net_sales_qty": [1.0] * 30,
        "gross_sales_qty": [float(x) for x in range(30)],
        "stockout_flag": [False] * 30,
        "is_inventory_observed": [True] * 30,
    })

    net = build_direct_features(
        frame, "2026-01-20", 7, value_col="net_sales_qty"
    )
    gross = build_direct_features(
        frame, "2026-01-20", 7, value_col="gross_sales_qty"
    )

    assert net["lag_1"].iloc[0] == 1.0
    assert gross["lag_1"].iloc[0] == 19.0

    vectorized_net = build_direct_features_vectorized(
        frame, ["2026-01-20"], value_col="net_sales_qty"
    )
    vectorized_gross = build_direct_features_vectorized(
        frame, ["2026-01-20"], value_col="gross_sales_qty"
    )

    assert vectorized_net["lag_1"].iloc[0] == 1.0
    assert vectorized_gross["lag_1"].iloc[0] == 19.0
    assert np.isclose(
        vectorized_gross["rolling_mean_14"].iloc[0],
        gross["rolling_mean_14"].iloc[0],
    )
