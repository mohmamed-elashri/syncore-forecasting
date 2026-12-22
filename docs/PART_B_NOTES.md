# Part B notes: backtesting decisions, open items, and TODOs

This file records the choices behind `src/forecasting/backtesting.py`,
`baselines.py`, `features.py` and `features_vec.py` that are not obvious from
the code, and the items that still need agreement with Part A. It is not part
of the data contract; `docs/DATA_CONTRACT.md` remains the source of truth for
the interface.

---

## 1. TODO: Forecast Output and Decision Output are two different artifacts

`FORECAST_OUTPUT_SCHEMA` in `schemas.py` currently carries `reorder_point`
next to the forecast columns. That mixes two layers. A forecast model produces
a demand distribution for a date and a series: `predicted_demand` and its
bounds. `reorder_point` is a decision: it needs `available_to_sell`, lead-time
demand, safety stock, service level and pack size, all of which belong to
`decision_engine.py` and none of which a forecast model should see. Keeping
them in one schema forces the forecasting layer to import decision parameters
and makes it impossible to score a forecast without inventing a reorder policy.
The split we want is a `FORECAST_OUTPUT_SCHEMA` without `reorder_point` and
`is_anomaly`, plus a separate `DECISION_OUTPUT_SCHEMA` that carries
`reorder_point`, `target_stock`, `available_to_sell`, `risk_level` and
`reason_codes`, joined to the forecast on `(date, product_id, warehouse_id)`.
This is deliberately **not changed in this branch**: it is a breaking contract
change and needs Part A's agreement and a contract version bump.

---

## 2. Seasonal naive: exact definition and fallback

Seasonal naive is `y(t + h - 7)`, the value exactly one week before the target
date, not "the latest observation on the same weekday". The exact form matters
because the two differ whenever the calendar has a hole.

Fallback, and it is a real one, not an accident: when the seasonal reference
date has no usable observation (no record that day, a stockout day, or a null
value), the forecast is the most recent usable observation at or before that
date. It never looks past the seasonal reference date, and never past the
origin, so it cannot leak. When no usable observation exists on or before that
date, the forecast is NaN; the backtest then drops that key for every model
through the common evaluation mask and counts it in `model_coverage`.

The fallback is a choice, not a law. The alternative is to let seasonal naive
return NaN whenever the exact day is missing, which is more literal but costs
coverage for every model through the common mask.

---

## 3. `stockout_flag` versus `is_inventory_observed`

A stockout flag only means something when inventory was actually observed. In
M5 it was not: every row carries `stockout_flag = False` as a placeholder, and
`is_inventory_observed = False`. Reading that as "no stockout occurred" would
be wrong, and a coverage table full of zeros would look like a clean dataset
when it is really an unobserved one.

So the backtest reports it explicitly. `rolling_origin_backtest` fills
`diagnostics["stockout_censoring"]` with `modelled`, a `reason` string and
`n_rows_inventory_observed`, every coverage row carries
`stockout_censoring_modelled`, and a warning is logged when censoring was not
modelled. For any dataset where `is_inventory_observed` is absent or False
everywhere, the report must say "stockout censoring was not modelled", not
"there were no stockouts".

---

## 4. Coverage reporting

`rolling_origin_backtest(..., diagnostics={})` fills:

- `coverage`: one row per origin. Target rows, absent targets, stockout
  targets, null-valued targets, valid targets, scored keys, keys dropped for
  missing predictions, complete cumulative windows, and whether censoring was
  modelled.
- `model_coverage`: one row per origin and model. The same counts plus
  `n_dropped_missing_prediction` **for that model**, which is what makes the
  cost of a model's gaps visible instead of inferred. The keys actually
  dropped are the union across models, because every model is scored on the
  same keys.
- `excluded_series`: one row per excluded series and origin, with `reason`
  either `dormant` (no record in the activity window) or
  `missing_origin_record` (records in the window but none on the origin day).

Series activity: a series is active at an origin when it has at least one
record in the `ACTIVITY_WINDOW_DAYS` (14) calendar days before it. The window
length is a named constant, and one bad series never aborts a run.

---

## 5. Open with Part A

- **Target column.** `gross_sales_qty` versus `net_sales_qty` is still open.
  Everything is parameterised (`value_col` in the feature builders,
  `target_col` in the baselines and the backtest) and defaults to
  `net_sales_qty`. This must be settled before any Ridge work, because the
  target defines the label, not just a column.
- **Optional observation flags.** `is_returns_observed` and
  `is_inventory_observed` are Part B's proposal for Open Decision 4. They are
  marked as needing joint agreement in `schemas.py` and are not part of the
  required contract yet.
- **Environment.** The pins in `requirements.txt` (numpy 2.4.6, pandas 3.1.2,
  pyarrow 27.0.0, python-dateutil 4.0.0) require Python 3.11 or newer. The suite
  passes on that stack (Python 3.11.18, 145 passed) and on Python 3.10.12 with
  pandas 2.3.3, numpy 2.2.6, pyarrow 25.0.1 and python-dateutil 3.0.0 (145
  passed), and the full-sample backtest returns identical metrics on both. One
  test fixture needed a portable way to write a missing value into a bool
  column, because pandas 3 refuses `df.loc[i, col] = None` there. See
  `docs/DATA_CONTRACT.md` section 2.

---

## 6. Demand observation is tri-state, not boolean

`stockout_flag` alone cannot answer "what does this day's number mean". A
False flag only means "no stockout" when inventory was observed; in a dataset
that never observes inventory the flag is a placeholder and a zero is not
evidence of demand. Every feature row therefore carries `demand_observation`
for the origin day and `target_observation` for the target day, one of:

| state | meaning |
| :--- | :--- |
| `observed` | inventory observed, no stockout, value present: a real demand observation |
| `censored_stockout` | a confirmed stockout: the value is censored demand |
| `unobserved_inventory` | a record exists but inventory was not observed: neither confirmed demand nor confirmed censoring |
| `missing_record` | no record for that day |
| `missing_value` | inventory observed, no stockout, no value |

A confirmed stockout is honoured even when inventory was not observed: a True
flag is an explicit claim by whoever produced the data, while a False flag is
only confirmed when inventory was observed.

The windows carry the same split as counts: `observed_observations_*`,
`stockout_observations_*` (censored), `unobserved_observations_*` and
`missing_observations_*` partition the active days of the window.

`numeric_observations_*` replaces the earlier count column, renamed to say what
it actually counts: **a numeric sales value exists**. It is not confirmed
uncensored demand, and it is not the same as `observed_observations_*`. On a
dataset where inventory was never observed, a numeric observation is a sales
number used as a demand proxy with censoring not modelled, which is exactly the
M5 case: every row is `unobserved_inventory`, `observed_observations_*` is 0,
and `numeric_observations_*` still counts the numbers. The backtest states that
basis explicitly as `diagnostics["demand_proxy_basis"] =
"sales_numbers_unadjusted"`, so no report can be read as if the demand had been
observed.

The backtest reports the same thing four ways:
`diagnostics["observation_state"]` (origin rows per state, per origin),
`diagnostics["demand_proxy_basis"]`, `coverage["n_valid_observed_targets"]`
(valid target days whose demand was actually observed, 0 on M5) and
`coverage["stockout_censoring_modelled"]`.

**If the team later decides that the count must mean confirmed uncensored
demand**, the rule would be: only `observed` counts. `censored_stockout` is not
treated as a full demand value, `unobserved_inventory` is not assumed to be
uncensored, and `missing_record` and `missing_value` stay invalid. That is not a
variable rename. The min-numeric thresholds (`MIN_NUMERIC_7`,
`MIN_NUMERIC_14` and the baselines' `min_numeric_days`) would gate on observed
days instead of numeric ones, so on any dataset without inventory observation
every rolling mean and every moving average would become NaN: M5 could not
produce features at all until Part A supplies an inventory or availability
proxy. Handling censored demand also needs an explicit policy, either a
correction for the censoring or a modelling assumption stated per dataset,
before those days can carry weight. Which days a window may count, and whether
this dataset is usable at all, are decisions for the team, not a silent rename,
which is why the current name says "numeric" and the basis is recorded in every
diagnostics block.

---

## 7. Rows that would vanish are rejected

A NaT date drops out of the `date <= origin` filter and a null `product_id` or
`warehouse_id` disappears from `groupby`. Both shrink the panel without a
trace, so `features.validate_series_frame` raises on null or unparseable dates
and on null ids before anything is built, with the row count and a few
examples. The loop builder, the vectorized builder and the backtest all go
through it, and they use the frame it returns.

**Ids are normalized, not rejected.** `product_id` and `warehouse_id` are
stripped of surrounding whitespace and the stripped value is the key, so
`" P001 "` and `"P001"` cannot become two series. Only a value that is empty
after stripping raises, because that is a missing id rather than a series. The
normalization is applied in `validate_series_frame`, so the feature panel, the
activity rule, the target join and the backtest all agree on the same keys; the
target side is stripped too, or a padded id would silently fail to join.
Because stripping could merge series that differed only by surrounding
whitespace, it was measured on the real M5 sample: 0 of 2,260,241 rows change,
0 ids are blank after stripping, and the series count is 1437 before and 1437
after, so nothing merged and no number moved.

The `first_date > origin` guard that used to sit in the loop builder was dead
code: `history` is already filtered to `date <= origin`, so a group's first
record is always on or before the origin. It and its misleading comment are
gone, and `tests/test_demand_observation.py` pins the behaviour it pretended
to protect (a series whose only record is on the origin day still produces
rows).

---

## 8. The value column is provisional and always explicit

`net_sales_qty` versus `gross_sales_qty` is still open with Part A, so the
value column is a parameter everywhere and `DEFAULT_VALUE_COL` is only a
default of convenience. Every caller in this repository passes it explicitly,
including the tests, and `tests/test_value_col.py` walks the AST of `src/`,
`scripts/` and `tests/` to fail if any call to a builder, baseline, expansion
or backtest omits `value_col=` or `target_col=`. That way the provisional
default cannot quietly become the answer before the decision is made.

---

## 9. One identity rule, on every entry point

The id rule has to hold wherever a series is keyed, not only where the
backtester happens to call it. `features.normalize_series_ids` is the single
place that decides what a series is: ids are stripped, a null id raises, and an
id that is empty after stripping raises. `validate_series_frame` calls it, the
loop builder and the vectorized builder use the frame it returns, and now so
does everything else that keys by a series:

- `baselines._prepare_data` runs `validate_series_frame` and `validate_origin`.
  The baselines are public functions, so a direct call on `" SKU_001 "` no
  longer produces a key that is a different series from `"SKU_001"`, and
  `origin_date=pd.NaT` or an unparseable origin raises the same message the
  backtester raises instead of quietly emptying the history. `tests/test_baselines.py`
  exercises `seasonal_naive_forecast`, `moving_average_forecast` and
  `run_all_baselines` directly for the padded, blank, null and bad-origin cases.
- `features_vec.expand_to_direct_multi_step` validates the target frame before
  the join: null ids, ids empty after stripping, and null or unparseable target
  dates raise, and a target frame whose ids collide after stripping is rejected
  as duplicate keys. A padded target id still joins, which is what the strip is
  for. A bad target row used to disappear as an unmatched key in the left join,
  which reads as "that day has no target" rather than as a data problem.

The measurement behind the strip is unchanged and still stands: on the M5
sample 0 of 2,260,241 rows change, 1,437 series before and after, no merge, and
the four-origin backtest output is byte-identical.

---

## 10. The ma28 fallback, and why it sits outside the headline

ma28 needs 20 numeric days in its 28-day window. A series that has not existed
that long gets no forecast at all, which is honest but costs coverage: on M5 one
series at each of the first three origins, and in the crafted late-start frame
three of six series at the first origin. So the fallback fills only those rows,
in this order: ma28 when eligible, else ma14, else ma7, else nothing.
`forecast_source` records which window produced the value, and the model name
stays `ma28` so nothing is renamed or hidden. The four values are `ma28`,
`ma14_fallback`, `ma7_fallback` and `insufficient_history`; the last keeps the
row with a null prediction, so a refusal stays visible as a refusal.

The fallback does not enter the headline comparison. That table keeps the common
evaluation mask it has always had, built from ma28's availability before the
fallback runs, so its numbers are unchanged: the scored keys, the daily and
cumulative MAE and the coverage tuples at 4a5e226 are the same with the fallback
present. `tests/test_backtesting.py` pins them twice against that commit: exact
float equality per cell, and one SHA-256 over the serialised daily, cumulative
and coverage frames, so a drift in a figure no cell assertion names (WAPE, bias,
a coverage counter) still fails. Widening the shared evaluation set would have
changed every model's numbers without changing any model's prediction, which is
a change of terms, not an improvement.

A repeated key is a defect, never something to collapse: `apply_ma28_fallback`
raises `ValueError` naming how many rows repeat a key, how many keys that is,
and a few examples, instead of dropping the extra row and scoring whichever one
survived.

Where the fallback is measured instead:

- `diagnostics["fallback_evaluation"]`, one row per origin, with every counter
  in keys rather than rows: `n_keys_filled` (keys a shorter window forecast),
  `n_filled_ma14`, `n_filled_ma7`, `n_insufficient` (keys every window refused,
  disjoint from the filled ones), `n_shared_rows` (the candidate keys: ma28 had
  no number there and a valid target existed, so
  `n_shared_rows = coverage_gained_rows + n_insufficient`), and
  `coverage_gained_rows` (candidates a shorter window actually forecast). A key
  left `insufficient_history` therefore appears in `n_insufficient` and in the
  candidate count, and in neither `n_keys_filled` nor `coverage_gained_rows`.
  The three MAE columns are computed on exactly the rows where every compared
  model has a number, and `n_common_scored` is their shared denominator, printed
  beside them. The original ma28 is reported as `not computable` with
  `n_scored_original_ma28 = 0`, because those keys are exactly where it had no
  number. Every row carries `fallback_note = outside_headline_comparison`.
- `diagnostics["model_coverage"]`, one row per origin and model, separating
  `n_forecast_available`, `n_forecast_unavailable`, `unavailable_reason` and
  `n_excluded_only_for_comparability`. That is the difference between a model
  that could not forecast and a forecast excluded only to keep the comparison
  like-for-like. This table measures coverage **before** the fallback, which is
  why it has no fallback column: what the fallback then covers lives in its own
  table above, so neither number can be read as the other.

On M5, at each of the first three origins, seven keys are filled, all from
ma14 (`n_filled_ma7 = 0`), and on those rows ma28-with-fallback and ma14 agree by
construction at 1.3878, 0.9571 and 0.7347, against ma7 at 1.5102, 0.9388 and
0.6122. Twenty-one rows in total: direction and magnitude, not a statistical
result, and not a reason to prefer one window over another.
