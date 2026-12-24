# Part B → Sprint 3 Django / DRF Integration Handoff

> **Audience:** Member A (Mohamed Awad — ERP Extractor, Django/DRF API & Frontend Contract)
> **Verified against `main`:** `dc95963` (`589 passed, 0 skipped, 0 failed`)
> **Canonical public import path:** Always import from `forecasting.*` (never `src.forecasting.*`).

---

## 1. Operational Entry Point for Background Jobs (`forecasting.cli`)

Use `run_forecast` from a Django management command or Celery/scheduled task when persisting forecasts (and optionally recommendations) to SQLite v4:

```python
from forecasting.cli import health_check, run_forecast
from forecasting.decision_engine import SafetyStockPolicy

result = run_forecast(
    panel_df=panel_df,               # Contract v0.3 DataFrame (gross_sales_qty)
    origin_date="2026-05-01",        # Latest historical cutoff date
    db_path="/path/to/syncore.db",   # SQLite v4 database path
    dataset_id="syncore_erp_eg",
    run_id="run-2026-05-01-wh01",    # Unique run identifier
    artifact_dir=None,               # None -> automatic MA14 fallback; or SHA-256 verified artifact dir
    horizon=7,                       # 1..7 days
    target_col="gross_sales_qty",
    generate_recommendations=True,   # Connects SQLiteERPAdapter + Decision Engine
    safety_stock=SafetyStockPolicy(method="safety_days", safety_days=3),
    replace_run=False,               # Idempotent default
)
```

### Operational Guarantees

- **Idempotency & Cross-Dataset Protection:**
  - If `run_id` already exists for the **same** `dataset_id` and `replace_run=False`, `run_forecast` returns `{"status": "already_exists", "skipped": True, ...}` without duplicating or overwriting rows.
  - If `run_id` already exists for a **different** `dataset_id`, `run_forecast` raises a `ValueError` before writing anything.
- **Health Check Endpoint (`/api/forecasting/health/`):**
  ```python
  report = health_check(db_path=db_path, artifact_dir=artifact_dir)
  # Returns status: "ok" or "degraded_fallback_ready",
  # db_schema_version, artifact_status, and fallback_ready=True
  ```

---

## 2. Fail-Safe Forecast Generation Only (`forecasting.inference`)

If Django persists forecasts directly into PostgreSQL/Django ORM models (`DemandForecast`, `ForecastRun`, `ModelArtifact`) rather than SQLite v4, call `predict_with_fallback`:

```python
from forecasting.inference import predict_with_fallback

forecasts_df, run_info = predict_with_fallback(
    panel_df,
    origin_date="2026-05-01",
    artifact_dir=artifact_dir,       # or None to run baseline fallback directly
    horizon=7,                       # 1..7 days
    target_col="gross_sales_qty",
)
```

### Reliability & Output Guarantees

- **SHA-256 Verification + Automatic Fallback:** If `artifact_dir` is `None`, missing, corrupted, fails SHA-256 verification, or raises at inference time, `predict_with_fallback` logs a warning and falls back to `ma14` (then `seasonal_naive`, then `0.0`), tagging every row with `"fallback_to_baseline"` in `quality_flags`.
- **Provenance Metadata:** Inspect `run_info["model_version"]`, `run_info["fallback_used"]`, and `run_info["fallback_reason"]` for `ForecastRun` persistence.
- **Schema & Cold-Start Flags:** `forecasts_df` is validated against `FORECAST_OUTPUT_SCHEMA` and includes `"is_cold_start"` (`< 14` valid days) and `"low_history"` (`14..59` valid days) in `quality_flags`.

---

## 3. Deterministic Recommendations in Django / DRF (`forecasting.erp` + `forecasting.decision_engine`)

`decision_engine.py` is **pure and deterministic** (zero I/O, zero DB access, `Decimal(18, 4)` arithmetic, review-only `review_state = "PENDING"` — never auto-creates purchase orders or stock movements).

```python
from datetime import date

from forecasting.decision_engine import SafetyStockPolicy, build_recommendation
from forecasting.erp import build_recommendation_request

# provider implements ERPDataProvider (e.g., DjangoERPAdapter or SQLiteERPAdapter)
req = build_recommendation_request(
    provider=provider,
    item_id=str(item_id),
    warehouse_id=str(warehouse_id),
    start_date=date(2026, 5, 1),
    daily_forecast=daily_preds,      # Sequence of length == horizon_days
    horizon_days=7,                  # Must match len(daily_forecast)
    safety_stock=SafetyStockPolicy(method="safety_days", safety_days=3),
    forecast_quality_flags=row_flags,
)
rec = build_recommendation(req)
```

### Integration Rules for Django / DRF / React

1. **Horizon & Review-Period Synchronization (Approved Option A):**
   - `build_recommendation_request` explicitly synchronizes `horizon_days` with `daily_forecast` and validates `lead_time + review_period_days <= horizon_days`.
   - Invalid combinations raise an informative `ValueError` before reaching `build_recommendation`. Never silently pad or extend forecasts.
2. **Tenant Isolation & RBAC Cost/Margin Hiding:**
   - `Recommendation` carries cost fields (`unit_cost` / cost estimates). DRF serializers must enforce tenant/warehouse scoping and strip cost/margin fields for non-privileged roles.
3. **Settings Conflict Surfacing:**
   - When `min_order_qty > max_order_qty`, `build_recommendation` does not silently pick one; it returns `review_state = "PENDING_SETTINGS_CONFLICT"` with `suggested_order_quantity = Decimal("0.0000")` and conflict evidence for human review in `SmartReorderTable.tsx`.
4. **Calendar & Data Semantics:**
   - Always pass explicit `country="EG"` (or `"US"` / `"UK"`) when building calendar features; never rely on implicit weekend defaults.
   - Keep `gross_sales_qty` as the default forecasting target; never fabricate returns or coerce `stockout_flag=pd.NA` into `False`.
5. **Active Model Benchmark Note (Post-V2 Evaluation):**
   - After controlled V2 real-data experiments (Steps 2B & 2C), `MA28` remains the current 7-day cumulative benchmark on `main` (`dc95963`). For initial Shadow Mode, running baselines (`artifact_dir=None` or explicit baseline outputs) is recommended until ML / Velocity-Routed Hybrid candidates are evaluated on real SYNCORE ERP data with exogenous promo/event drivers.
