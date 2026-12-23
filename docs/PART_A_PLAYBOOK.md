# SYNCORE — الدليل التقني وخطة التنفيذ (Part A Playbook)

> **المشروع:** SYNCORE Inventory Intelligence Engine (`mohmamed-elashri/syncore-forecasting`)  
> **النطاق:** الدليل التنفيذي لـ **Part A (Data Engineering & Integration)** والتكامل مع **Part B (ML & Decision Engine)**  
> **نسخة العقد:** Contract v0.3 (`CONTRACT_VERSION = "0.3"`)  
> **بيئة العمل:** Windows PowerShell + Python 3.11 (`.venv`) + GitHub + Google Antigravity + GitHub Copilot  
> **المرجع الموازي:** `docs/DATA_CONTRACT.md` و `src/forecasting/schemas.py`

---

## 1. الصورة الكبيرة: المعمارية المفصولة (Decoupled Architecture)

بدلاً من استخدام داتاسيت "وهمية" فيها كل الأعمدة جاهزة لكن أرقامها غير واقعية، المشروع مبني على **فصل الطلب الحقيقي عن محاكاة المخزون**، وعدم اختلاق أي إشارات غير مرصودة في المصدر (المصدر الذي لا يرصد المرتجعات أو المخزون يترك أعمدتها `NULL` ويُصرّح بذلك عبر `SchemaCapabilities`):

```text
[Raw CSVs: M5 (الحالي) / Online Retail II (PR #3 القادم)]
               │
               ▼  (مسؤوليتك: Part A - Ingestion & dataset_builder.py)
[data/processed/<source>_sample_panel.parquet]
   <── محكوم بـ schemas.py: 12 عموداً إلزامياً (DAILY_PANEL_COLUMNS) + SchemaCapabilities
               │
               ▼  (مسؤولية العشري: Part B - Features, Modeling & Decision Engine)
[Baselines & Backtesting → Ridge أولاً (ثم LightGBM فقط لو تفوّق) + Decision Engine / Simulator]
               │
               ▼  (مخرجات Part B - Forecast Parquet)
   [forecast_output.parquet] <── محكوم بـ FORECAST_OUTPUT_SCHEMA / ForecastOutputRow
               │
               ▼  (مسؤوليتك لاحقاً: Part A - API / ERP Layer)
       [ERP / Dashboard]
```

> **قاعدة معمارية:** المصادر لا تُدمج أبداً في جدول تدريب واحد — كل مصدر ينتج ملف Panel مستقل (`data/processed/<source>_sample_panel.parquet`).

### حدود المسؤولية بوضوح (عشان ما تضيعش وقتك في شغل غيرك)
- **شغلك إنت (Part A):** تنظيف وتحويل الداتا الخام ← التحقق من العقد (`schemas.py`) ← بناء الـ Panel الموحّد (`dataset_builder.py`) وتصدير ملفات Parquet نظيفة (`strict_columns=True`) ← اختبارات `pytest` ← لاحقاً `calendar_features.py` و `online_retail.py` ثم طبقة الـ API لقراءة مخرجات Part B.
- **شغل العشري (Part B):** الـ Feature Engineering (lags, rolling means) ← الـ Baselines والـ Backtesting ← تدريب موديلات التوقع (**Ridge** أولاً، و**LightGBM** فقط لو تفوّق على Ridge) ← بناء الـ **Decision Engine / Inventory Simulator** وطبقة الشرح (Explainer) وحساب نقاط إعادة الطلب (Reorder Point).

---

## 2. التكنولوجيا المستخدمة (إيه هي؟ ليه اختارناها؟ وبديلها لو احتجناه)

| الفئة | الأداة / المكتبة | دورها الفعلي في المشروع | ليه اختارناها (بدل البدائل)؟ |
| :--- | :--- | :--- | :--- |
| **لغة وبيئة** | **Python 3.11.9 + `.venv`** | عزل مكتبات المشروع في `requirements.txt` | يضمن إن الكود يشتغل بنفس الإصدارات على جهازك وجهاز العشري بدون تعارض. نستخدم دائماً `.\.venv\Scripts\python.exe` و `.\.venv\Scripts\pytest.exe`. |
| **معالجة الداتا** | **`pandas==3.1.2`** + **`numpy==2.4.6`** | تحميل وتنظيف ودمج الجداول (ETL) | مناسبة جداً للعينات (Subsets) وسهلة القراءة والاختبار. *(ملاحظة: لو الرامات ضاقت لاحقاً عند تشغيل M5 الكاملة، نقدر نبدّل خطوة الـ Ingestion فقط إلى **DuckDB** أو **Polars** بدون تغيير أي شيء في العقد).* |
| **صيغة التخزين** | **Apache Parquet (`pyarrow==27.0.0`)** | الملف الوسيط بين Part A و Part B | أسرع وأصغر بـ 5–10 مرات من CSV، ويحفظ أنواع الأعمدة (`datetime64[us]`, `float64`, `bool`, `boolean`, `string`) مع حماية round-trip للأعمدة كلها-NULL في `load_sales_parquet`. |
| **حماية البيانات** | **`src/forecasting/schemas.py`** | عقد بيانات صارم (`CONTRACT_VERSION = "0.3"`) | يفرض الـ 12 عموداً، قواعد الـ Conditional Nullability، منع القيم المختلقة، عدم تكرار المفتاح الأساسي، وصحة عقد التوقعات. |
| **الاختبارات الآلية** | **`pytest==9.2.0`** + `pytest.ini` | تشغيل اختبارات سريعة تتأكد إن الكود مش بيكسر العقد | مُثبّتة ومُعدّة بـ `pythonpath = . src` و `testpaths = tests` بحيث `.\.venv\Scripts\pytest.exe -q` و `.\.venv\Scripts\python.exe -m pytest -q` يجمعان نفس الاختبارات بالضبط. |
| **تنظيف الكود** | **`ruff`** *(اختياري ومُوصى به)* | فحص أخطاء الـ syntax وترتيب الكود تلقائياً | بيمنع فوضى الـ imports والكود غير المستخدم اللي أدوات الـ AI بتسيبه أحياناً. |
| **إدارة الكود** | **Git + GitHub (Branches & PRs)** | حفظ التاريخ والعمل بالتوازي مع العشري | `main` يفضل أخضر وشغال دائماً؛ كل ميزة على branch مستقل وتندمج بـ Pull Request. |
| **طبقة API (لاحقاً)** | **FastAPI** *(مش دلوقتي — بعد V1)* | تقديم التوقعات وتنبيهات إعادة الطلب كـ endpoints | خفيفة وسريعة ومبنية على Validation واضح؛ ما تنزلهاش إلا بعد ما أول موديل يشتغل. |

---

## 3. هيكل المجلدات الحالي والمستهدف (Part A)

```text
syncore-forecasting/
├── .venv/                                       # محلي فقط (متجاهل في .gitignore)
├── .gitignore
├── pytest.ini                                   # pythonpath = . src, testpaths = tests
├── requirements.txt                             # مكتبات مُثبّتة الإصدار
├── docs/
│   ├── DATA_CONTRACT.md                         # العقد المشترك v0.3 بين Part A و Part B
│   └── PART_A_PLAYBOOK.md                       # هذا الملف
├── data/                                        # محلي فقط (متجاهل في .gitignore عدا .gitkeep)
│   ├── raw/
│   │   ├── m5/                                  # calendar.csv, sell_prices.csv, sales_train_*.csv
│   │   └── online_retail/                       # (PR #3 القادم)
│   └── processed/
│       ├── m5_sample_panel.parquet              # مخرج التسليم الفعلي لـ M5 (CA_1 + TX_1, 730 يوماً)
│       └── online_retail_sample_panel.parquet   # (PR #3 القادم)
├── artifacts/                                   # محلي فقط (متجاهل في .gitignore عدا .gitkeep)
├── src/
│   └── forecasting/
│       ├── __init__.py
│       ├── schemas.py                           # [مُنجز] عقد v0.3 + SchemaCapabilities + ForecastOutputRow + missing_vs_zero_report
│       ├── dataset_builder.py                   # [مُنجز] نقطة الدخول الموحدة لبناء الـ Panel والتحقق والتقرير
│       ├── calendar_features.py                 # [PR قادم — غير مُنفَّذ بعد] ميزات التقويم والأحداث و SNAP
│       └── ingestion/
│           ├── __init__.py
│           ├── m5.py                            # [مُنجز] محوّل M5 Walmart (CA_1 + TX_1, FOODS, 730 يوماً pre-melt)
│           └── online_retail.py                 # [PR #3 قادم — غير مُنفَّذ بعد] محوّل Online Retail II
└── tests/
    ├── conftest.py                              # [مُنجز] Fixtures مصطنعة مشتركة لـ M5
    ├── test_schemas.py                          # [مُنجز] اختبارات عقد v0.3 والـ Parquet round-trip
    ├── test_m5_ingestion.py                     # [مُنجز] اختبارات محوّل M5 والـ pre-melt slicing
    └── test_dataset_builder.py                  # [مُنجز] اختبارات dataset_builder end-to-end
```

---

## 4. خطة التنفيذ التقنية خطوة بخطوة

### المرحلة 0: عقد البيانات v0.3 والاختبارات (`src/forecasting/schemas.py`) — ✅ مُنجز ومُختبر

تم تثبيت **Contract v0.3** في `src/forecasting/schemas.py` (مُختبر في `tests/test_schemas.py`):
1. **الجدول القياسي `DAILY_PANEL_COLUMNS` (`STANDARD_SALES_SCHEMA`):** **12 عموداً إلزامياً** بترتيب وأنواع صارمة:
   - `date` (`datetime64[us]`), `product_id` (`string`), `warehouse_id` (`string`), `category_id` (`string`), `gross_sales_qty` (`float64`), `returned_qty` (`float64`), `net_sales_qty` (`float64`), `unit_price` (`float64`), `stockout_flag` (`boolean` القابل للـ `pd.NA`), `availability` (`float64`), `is_returns_observed` (`boolean`), `is_inventory_observed` (`boolean`).
   - **المفتاح الأساسي (`PRIMARY_KEY_COLUMNS`):** `["date", "product_id", "warehouse_id"]` (مطابق لـ `FORECAST_PRIMARY_KEY_COLUMNS`).
   - **هدف التوقع (`TARGET_COLUMN`):** **`gross_sales_qty`** (دائماً غير فارغ؛ لأن `net_sales_qty` يكون `NULL` حين لا تُرصد المرتجعات).
   - تم الإبقاء على `unit_price` و `category_id` ضمن الأعمدة الـ 12 الأساسية، وترقية `is_returns_observed` و `is_inventory_observed` (`boolean`) لأعمدة إلزامية (بدون `promotion_flag` في العقد الأساسي).
2. **إلغاء الافتراضات الثابتة لـ v0.2 (Supersede Note) وفرض Conditional Nullability:**
   - **ممنوع تماماً** ملء الإشارات غير المرصودة بقيم افتراضية (`returned_qty = 0.0`, `net_sales_qty = gross_sales_qty`, `availability = 1.0`, `stockout_flag = False`). دالة `validate_sales_df` **ترفضها** فوراً برسالة تحتوي `"{col} must be null ..."`.
   - عندما `is_inventory_observed == False` ← يجب أن يكون `availability` و `stockout_flag` كليهما `NULL`. وعندما `True` ← كلاهما غير فارغ، `0.0 <= availability <= 1.0`، و `stockout_flag == (availability == 0.0)`.
   - عندما `is_returns_observed == False` ← يجب أن يكون `returned_qty` و `net_sales_qty` كليهما `NULL`. وعندما `True` ← كلاهما غير فارغ، `returned_qty >= 0`، و `np.isclose(net_sales_qty, gross_sales_qty - returned_qty, atol=1e-6)` (القيم السالبة في `net_sales_qty` مسموحة بدون قص).
3. **أدوات العقد الموحّدة في v0.3:**
   - `OBSERVATION_FLAG_COLUMNS`, `ALWAYS_REQUIRED_SALES_COLUMNS` (مع الاسم البديل `ALWAYS_NON_NULL_COLUMNS`), و `contract_columns(df)` المتفق عليها مع Part B.
   - `SchemaCapabilities` (مع `from_dataframe`) للتصريح بقدرات كل مصدر (مثلاً `M5_CAPABILITIES`).
   - `missing_vs_zero_report(df)` للتفريق الصريح بين `NULL` (غير مرصود) و `0` (صفر مؤكد) لكل عمود.
   - حماية PyArrow round-trip في `load_sales_parquet` بحيث تعود جميع الأعمدة الـ `boolean` (`stockout_flag`, `is_returns_observed`, `is_inventory_observed`) وأعمدة الـ `float64` بأنواعها الدقيقة (`stockout_flag` كـ `boolean` بـ `pd.NA` وليس `object`).
4. **عقد المخرجات (`FORECAST_OUTPUT_SCHEMA`):**
   - `validate_forecast_df`, `save_forecast_parquet`, `load_forecast_parquet`, و `ForecastOutputRow` مع التحقق من عدم وجود Nulls أو تكرار على `["date", "product_id", "warehouse_id"]`، و `0 <= lower_bound <= predicted_demand <= upper_bound` و `reorder_point >= 0`.

---

### المرحلة 1 (Core V1): محوّل M5 Walmart + `dataset_builder.py` — ✅ مُنجز ومُختبر

#### الملفات الخام المطلوبة في `data/raw/m5/`
- `sales_train_evaluation.csv` (الأولوية لو موجود؛ وإلا `sales_train_validation.csv`)
- `calendar.csv`
- `sell_prices.csv`

#### التصميم الفعلي في `src/forecasting/ingestion/m5.py` (⚠️ منع انفجار الرامات)

1. **التقطيع قبل فك الجدول (Pre-Melt Slicing — على الأعمدة والصفوف معاً):**
   - الافتراضيات: `DEFAULT_STORES = ("CA_1", "TX_1")`, `DEFAULT_CATEGORIES = ("FOODS",)`, `DEFAULT_LOOKBACK_DAYS = 730` (`None` للتاريخ الكامل)، والمخرج `data/processed/m5_sample_panel.parquet`.
   - يقرأ الهيدر فقط أولاً (`nrows=0`)، ثم يختار عبر `select_day_columns()` أعمدة الـ `d_*` الواقعة ضمن آخر `lookback_days` يوماً شاملة آخر تاريخ (`cutoff = max_date - pd.Timedelta(days=lookback_days - 1)`).
   - يقرأ ملف المبيعات بـ `usecols = ID_VARS + day_cols` على دفعات (`chunksize=2_000`) ويفلتر `store_id` و `cat_id` **قبل** `pd.melt()`.
2. **تحويل Wide إلى Long (`pd.melt`):**
   - `id_vars = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]`
   - `value_vars = day_cols`, `var_name = "d"`, `value_name = "gross_sales_qty"`
3. **الدمج الآمن مع `calendar.csv` و `sell_prices.csv`:**
   - دمج التقويم على `d` بـ `validate="m:1"` وفحص عدم تغيّر عدد الصفوف (أي تكرار في `d` يرفع `MergeError`).
   - قراءة `sell_prices.csv` على دفعات (`chunksize=500_000`) مع فلترة مسبقة بالمتاجر والمنتجات والأسابيع، ثم الدمج على `["store_id", "item_id", "wm_yr_wk"]` بـ `validate="m:1"` وحراسة عدد الصفوف.
4. **حذف أيام ما قبل نزول المنتج (Drop Pre-Launch Rows):**
   - تُحذف الصفوف التي `sell_price` فيها `NaN` — ممنوع تعويض السعر بصفر أو أي قيمة مصطنعة.
5. **المواءمة الكاملة مع Contract v0.3 (`M5_CAPABILITIES`):**
   - `product_id` ← `item_id`، `warehouse_id` ← `store_id`، `category_id` ← `cat_id`، `unit_price` ← `sell_price`، `gross_sales_qty` ← `float64`.
   - `returned_qty` ← `NaN`، `net_sales_qty` ← `NaN`، `availability` ← `NaN`، `stockout_flag` ← `pd.NA` (`boolean`).
   - `is_returns_observed = False`، `is_inventory_observed = False` (بنوع `boolean` عبر `pd.array(..., dtype="boolean")`، `M5_CAPABILITIES`).
   - **ممنوع تماماً** وضع `stockout_flag = (gross_sales_qty == 0)` لأن الأصفار في M5 تعني "لا توجد عملية شراء" وليس "الرف فارغ".

#### نقطة الدخول الموحدة (`src/forecasting/dataset_builder.py`) والتسليم لـ Part B

`build_daily_panel(source, raw_dir, ...)` هي نقطة التسليم الرسمية: تستدعي محوّل المصدر، وتتحقق بـ `validate_sales_df(..., strict_columns=True)` (لإخراج الـ 12 عموداً فقط)، وتتأكد من عدم تكرار المفتاح الأساسي وتطابق أعلام الصفوف مع `SchemaCapabilities`، وتحسب `missing_vs_zero_report`، وتحفظ الملف عند تمرير `output_path`.

أوامر التشغيل (Windows PowerShell من جذر الريبو):

```powershell
# الطريقة الموصى بها للتسليم عبر dataset_builder (تطبع الشكل والقدرات وتقرير missing_vs_zero_report)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m forecasting.dataset_builder --source m5 `
    --raw-dir data/raw/m5 --output data/processed/m5_sample_panel.parquet

# أو تشغيل محوّل M5 مباشرةً
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m forecasting.ingestion.m5 --raw-dir data/raw/m5 `
    --output data/processed/m5_sample_panel.parquet --stores CA_1 TX_1 --lookback-days 730
```

- **نتيجة التشغيل المرجعية على ملفات M5 المحلية (CA_1 + TX_1, FOODS, 730 يوماً):** `2,065,736` صف × `12` عموداً، النطاق الزمني `2014-05-24 -> 2016-05-22`، حجم ملف Parquet `1.67 MB` (~13 ثانية).
- **الاختبارات المُنجزة:** `tests/test_m5_ingestion.py` و `tests/test_dataset_builder.py` (باستخدام fixtures مصطنعة في `tests/conftest.py`).

---

### المرحلة 2: التكامل مع Part B (دلالات التسليم ومحاكاة المخزون)

> **تنبيه مهم:** كتابة الموديلات والـ Simulator مسؤولية **العشري (Part B)**، مش مسؤوليتك في Part A — لكن لازم تكون المصطلحات متطابقة 100% في الـ PRs والمناقشة.

كيف يستهلك Part B مخرجك `data/processed/m5_sample_panel.parquet`؟
1. يقرأ الملف عبر `load_sales_parquet()` ويستخدم **`gross_sales_qty`** كهدف التوقع (`TARGET_COLUMN`) — وليس `net_sales_qty` لأن `net_sales_qty` يكون `NULL` في M5.
2. **تعريف صف المبيعات المغلق المرصود لـ `origin`:** أي صف في الـ Panel يمثل يوماً مغلقاً بالكامل (بدون بيانات جزئية أثناء اليوم)، لمنتج نازل فعلياً في المستودع (له `unit_price` معروف)، وقيمة `gross_sales_qty` فيه غير فارغة. تاريخ أصل التوقع (`origin = t`) لسلسلة `(product_id, warehouse_id)` هو تاريخ صف من هذا النوع؛ كل ميزات الـ lag / rolling / price / availability يجب أن تستخدم فقط صفوف `date <= t`، وأهداف التقييم هي الصفوف `t < date <= t + h`.
3. يبني العشري الـ Baselines والـ Rolling Backtesting، ويدرّب **Ridge** أولاً ثم **LightGBM** فقط لو تفوّق على Ridge، ويشغّل **Decision Engine / Inventory Simulator** فوق الطلب الحقيقي لحساب Safety Stock و Reorder Point (ROP) ومحاكاة نفاد المخزون عند غياب عمود المخزون في M5.
4. يصدّر النتيجة عبر `save_forecast_parquet()` (وصفوف `ForecastOutputRow`) ليطابق `FORECAST_OUTPUT_SCHEMA`.

---

### المرحلة 3 (PRs قادمة — غير مُنفَّذة بعد): `calendar_features.py` و `online_retail.py`

> **حالة التنفيذ:** كلٌّ من `src/forecasting/calendar_features.py` و `src/forecasting/ingestion/online_retail.py` **غير مُنفَّذَين بعد** ومجدولان في PRs لاحقة. حالياً، استدعاء `dataset_builder` بـ `--source online_retail` يرفع `NotImplementedError` صراحةً (مجدول في **PR #3**).

#### 3.1 ميزات التقويم والأحداث (`src/forecasting/calendar_features.py`) — ⏳ PR قادم
- **الهدف:** استخراج ميزات التقويم والأحداث و SNAP (من `calendar.csv` وغيره) في وحدة مستقلة تُربط على `date` (أو `(date, warehouse_id)` حسب الحاجة).
- **القاعدة:** لا تُحقن هذه الأعمدة أبداً داخل ملف التسليم الأساسي (`DAILY_PANEL_COLUMNS` ذو الـ 12 عموداً) حتى يظل عقد التسليم نظيفاً وموحداً بين المصادر.

#### 3.2 محوّل Online Retail II (`src/forecasting/ingestion/online_retail.py`) — ⏳ PR #3 قادم
**لا تبدأ هذه المرحلة قبل دمج PR #1 والتنسيق مع Part B.**

الهدف: أول مصدر حقيقي في SYNCORE يرصد **المرتجعات والـ `net_sales_qty` السالب** (`is_returns_observed = True`, `is_inventory_observed = False`).

قواعد التحويل المتوافقة مع Contract v0.3:
1. **فحص أسماء الأعمدة أولاً:** عادةً `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country` (أو `InvoiceNo` و `UnitPrice`).
2. **تنظيف الصفوف غير السلعية:** استبعاد أكواد التشغيل غير السلعية (`POST`, `D`, `M`, `DOT`, `BANK CHARGES`, `CRUK`, `AMAZONFEE`, `ADJUST`, `S`)، والصفوف التي `Price <= 0` أو `StockCode` فارغ أو `Quantity == 0`.
3. **فصل المبيعات عن المرتجعات قبل التجميع:**
   - الفواتير التي تبدأ بـ `"C"` أو `Quantity < 0` هي مرتجعات/إلغاءات.
   - `gross_sales_qty = Quantity` إذا `Quantity > 0` وإلا `0.0`.
   - `returned_qty = abs(Quantity)` إذا `Quantity < 0` وإلا `0.0`.
4. **التجميع اليومي:**
   - `date = pd.to_datetime(InvoiceDate).dt.floor("D")`.
   - `warehouse_id` مُعرّف بوضوح ومُوثَّق (بدون اختلاق مخازن وهمية، مثلاً قيمة مستودع موحّدة أو `Country` بالاتفاق مع Part B)، و `category_id` قيمة ثابتة موثّقة مثل `"GENERAL"` (بما أن الداتاسيت لا تحتوي عمود فئة).
   - التجميع على `["date", "product_id", "warehouse_id", "category_id"]`: `gross_sales_qty` (`sum`)، `returned_qty` (`sum`)، `unit_price` (`median` أو متوسط مرجّح — ممنوع `sum` للسعر!).
5. **المواءمة مع v0.3 (ممنوع الافتراضات الثابتة لـ v0.2):**
   - `net_sales_qty = gross_sales_qty - returned_qty` (**ممنوع `clip(0)`** — القيم السالبة مسموحة ومقصودة).
   - `is_returns_observed = True`، `is_inventory_observed = False` (كلاهما بنوع `boolean`).
   - **بما أن المخزون غير مرصود:** `availability = NaN` و `stockout_flag = pd.NA` (`boolean`) — **ممنوع** وضع `availability = 1.0` أو `stockout_flag = False`.
6. **التكامل مع `dataset_builder.py` والتصدير:** ربطه بـ `source="online_retail"` وإخراج `data/processed/online_retail_sample_panel.parquet` عبر `save_sales_parquet(..., strict_columns=True)`.

---

## 5. قواعد الـ Vibe Coding بـ Antigravity و GitHub Copilot (بدون ما تبوّظ الريبو)

### إزاي تقسّم الشغل بين الأداتين؟
- **Google Antigravity (المهندس المنفّذ للمهام الكبيرة):** استخدمه لإنشاء ملفات جديدة كاملة (`calendar_features.py`, `online_retail.py`, ملفات `tests/`)، تعديل أكتر من ملف مع بعض (`src/` + `tests/` + `docs/`)، وتشغيل أوامر الـ Terminal (`.\.venv\Scripts\pytest.exe -q`) ومراجعة الناتج.
- **GitHub Copilot (المساعد السريع جوه الكود):** استخدمه للإكمال التلقائي أثناء التعديل اليدوي، كتابة docstrings، شرح سطر كود مش فاهمه، أو إصلاح bug صغير في دالة واحدة.

### 5 قواعد ذهبية تمنع هلوسة الـ AI في مشاريع الداتا
1. **ممنوع البرومبت العائم:** دايماً أشر للملفات المرجعية بالاسم (`src/forecasting/schemas.py` و `docs/DATA_CONTRACT.md` و `docs/PART_A_PLAYBOOK.md`).
2. **مهمة واحدة في كل Prompt:** قسّم العمل لخطوات واضحة مع تشغيل `pytest` بعد كل خطوة.
3. **اطلب `validate="m:1"` في كل `merge`:** عشان أي تكرار في مفتاح الدمج يوقف التشغيل فوراً بدل ما يضاعف الصفوف بصمت.
4. **ممنوع `Accept All` قبل مراجعة 4 حاجات بنفسك:**
   - هل الفلترة والتقطيع الزمني (`lookback_days`, `stores`, `categories`) تمّا **قبل** `pd.melt()`؟
   - هل الأعمدة غير المرصودة مضبوطة على `NULL` (`NaN` / `pd.NA`) وليس افتراضات v0.2 القديمة (`0.0`, `1.0`, `False`)، ولا يوجد `stockout_flag = (sales == 0)`؟
   - هل نجح الأمران `.\.venv\Scripts\pytest.exe -q` و `.\.venv\Scripts\python.exe -m pytest -q` فعلاً؟
   - هل `git status` نضيف ومفيهوش ملفات `.csv` أو `.parquet`؟
5. **افحص الأرقام بعينك (Sanity Print):** بعد تشغيل `dataset_builder` راجع الـ shape والنطاق الزمني و `SchemaCapabilities` و `missing_vs_zero_report` للتأكد إن نسب الـ missing والأصفار منطقية 100%.

### برومبتات جاهزة للاستخدام المباشر مع Antigravity (للـ PRs القادمة)

#### البرومبت 1 (PR قادم — بناء `src/forecasting/calendar_features.py`):
```text
Read `docs/DATA_CONTRACT.md`, `docs/PART_A_PLAYBOOK.md` (Section 3.1), and `src/forecasting/ingestion/m5.py`.
Create `src/forecasting/calendar_features.py` as a standalone calendar/event/SNAP feature module that:
- Reads `calendar.csv` and produces date-indexed calendar/event/SNAP features joinable on `date` (kept strictly outside the 12-column `DAILY_PANEL_COLUMNS` hand-off).
- Validates uniqueness on `date` and uses `datetime64[us]` to match `schemas.py`.
- Includes unit tests in `tests/test_calendar_features.py` using synthetic fixtures in `tmp_path`.
Run `.\.venv\Scripts\pytest.exe -q` and `.\.venv\Scripts\python.exe -m pytest -q`, and show the exact output. Do not modify Part B files or `.gitignore`.
```

#### البرومبت 2 (PR #3 القادم — بناء محوّل Online Retail II):
```text
Read `src/forecasting/schemas.py`, `src/forecasting/dataset_builder.py`, `docs/DATA_CONTRACT.md`, and Section 3.2 of `docs/PART_A_PLAYBOOK.md`.
1. Create `src/forecasting/ingestion/online_retail.py` conforming to Contract v0.3:
   - Cleans non-product stock codes, invalid prices (<= 0), and zero-quantity rows.
   - Separates sales vs returns (invoices starting with 'C' or Quantity < 0) before daily aggregation on `["date", "product_id", "warehouse_id", "category_id"]` (mapping `unit_price` via median or weighted average).
   - Computes `net_sales_qty = gross_sales_qty - returned_qty` without clipping negative values.
   - Sets `is_returns_observed = True`, `is_inventory_observed = False` (both pandas `boolean`), `availability = NaN`, `stockout_flag = pd.NA` (`boolean`) (NO v0.2 static defaults).
   - Declares `ONLINE_RETAIL_CAPABILITIES` and saves to `data/processed/online_retail_sample_panel.parquet` with `strict_columns=True`.
2. Wire `source="online_retail"` into `src/forecasting/dataset_builder.py` (removing its `NotImplementedError`).
3. Add unit tests in `tests/test_online_retail_ingestion.py` and update `tests/test_dataset_builder.py`.
Run `.\.venv\Scripts\pytest.exe -q` and `.\.venv\Scripts\python.exe -m pytest -q`, and show the exact output.
```

---

## 6. روتين Git و GitHub اليومي (عشان الشغل ما يضربش مع العشري)

```powershell
# 1. بداية كل يوم شغل: هات آخر تحديثات main
git checkout main
git pull

# 2. افتح Branch جديد للمهمة الحالية (لو مش مفتوح)
git checkout -b feat/part-a-<topic>

# 3. بعد ما تخلص وتختبر (وتتأكد إن الأمرين عدّوا بنجاح):
.\.venv\Scripts\pytest.exe -q
.\.venv\Scripts\python.exe -m pytest -q
git status --short
git diff --stat

# 4. ارفع شغلك على فرعك فقط (ممنوع push مباشر على main)
git add src/ tests/ docs/ requirements.txt
git commit -m "feat(part-a): describe your change"
git push -u origin feat/part-a-<topic>
```

بعد الـ Push، افتح GitHub ← دوس **Compare & pull request** ← اعمل Assign/Review للعشري قبل الدمج في `main`.
