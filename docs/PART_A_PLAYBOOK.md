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
[Raw Data: M5 (CSV) / Online Retail II (.xlsx / .csv)]
               │
               ▼  (مسؤوليتك: Part A - Ingestion & dataset_builder.py)
[data/processed/<source>_sample_panel.parquet]
   <── محكوم بـ schemas.py: 12 عموداً إلزامياً (DAILY_PANEL_COLUMNS) + SchemaCapabilities
   <── (اختياري) calendar_features.py: جدول مستقل يُربط على date خارج الـ 12 عموداً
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
- **شغلك إنت (Part A):** تنظيف وتحويل الداتا الخام (M5 + Online Retail II) ← التحقق من العقد (`schemas.py`) ← بناء الـ Panel الموحّد (`dataset_builder.py`) وتصدير ملفات Parquet نظيفة (`strict_columns=True`) ← ميزات التقويم المستقلة (`calendar_features.py`) ← اختبارات `pytest` ← ثم لاحقاً طبقة الـ API لقراءة مخرجات Part B.
- **شغل العشري (Part B):** الـ Feature Engineering (lags, rolling means) ← الـ Baselines والـ Backtesting ← تدريب موديلات التوقع (**Ridge** أولاً، و**LightGBM** فقط لو تفوّق على Ridge) ← بناء الـ **Decision Engine / Inventory Simulator** وطبقة الشرح (Explainer) وحساب نقاط إعادة الطلب (Reorder Point).

---

## 2. التكنولوجيا المستخدمة (إيه هي؟ ليه اختارناها؟ وبديلها لو احتجناه)

| الفئة | الأداة / المكتبة | دورها الفعلي في المشروع | ليه اختارناها (بدل البدائل)؟ |
| :--- | :--- | :--- | :--- |
| **لغة وبيئة** | **Python 3.11.9 + `.venv`** | عزل مكتبات المشروع في `requirements.txt` | يضمن إن الكود يشتغل بنفس الإصدارات على جهازك وجهاز العشري بدون تعارض. نستخدم دائماً `.\.venv\Scripts\python.exe` و `.\.venv\Scripts\pytest.exe`. |
| **معالجة الداتا** | **`pandas==3.1.2`** + **`numpy==2.4.6`** + **`openpyxl==3.1.5`** | تحميل وتنظيف ودمج الجداول (ETL) وقراءة ملفات Excel متعددة الشيتات لـ Online Retail II | مناسبة جداً للعينات (Subsets) وسهلة القراءة والاختبار؛ و`openpyxl==3.1.5` مُثبّتة في `requirements.txt` لقراءة `.xlsx`. *(تذكير: بعد كل `git pull` شغّل `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` لتحديث البيئة. ولو الرامات ضاقت لاحقاً عند تشغيل M5 الكاملة، نقدر نبدّل خطوة الـ Ingestion فقط إلى **DuckDB** أو **Polars** بدون تغيير أي شيء في العقد).* |
| **صيغة التخزين** | **Apache Parquet (`pyarrow==27.0.0`)** | الملف الوسيط بين Part A و Part B | أسرع وأصغر بـ 5–10 مرات من CSV، ويحفظ أنواع الأعمدة (`datetime64[us]`, `float64`, `bool`, `boolean`, `string`) مع حماية round-trip للأعمدة كلها-NULL في `load_sales_parquet`. |
| **حماية البيانات** | **`src/forecasting/schemas.py`** | عقد بيانات صارم (`CONTRACT_VERSION = "0.3"`) | يفرض الـ 12 عموداً، قواعد الـ Conditional Nullability، منع القيم المختلقة، عدم تكرار المفتاح الأساسي، وصحة عقد التوقعات. |
| **الاختبارات الآلية** | **`pytest==9.2.0`** + `pytest.ini` | تشغيل اختبارات سريعة تتأكد إن الكود مش بيكسر العقد | مُثبّتة ومُعدّة بـ `pythonpath = . src` و `testpaths = tests` بحيث `.\.venv\Scripts\pytest.exe -q` و `.\.venv\Scripts\python.exe -m pytest -q` يجمعان نفس الاختبارات بالضبط (بما في ذلك اختبارات الـ CI غير المتخطّاة لكل من Online Retail II و M5). |
| **بوابات الجودة في CI** | **AST guard + `ruff` + `mypy` + `pytest-cov`** | فحص منع استيراد الرموز الخاصة (`scripts/check_private_imports.py`) + lint + فحص الأنواع + تغطية اختبارات Part A (`>= 85%`) في `.github/workflows/tests.yml` | تمنع انحراف الجودة والأخطاء الصامتة في Part A تلقائياً على كل PR بدون المساس بـ `requirements-ml.txt` أو ملفات Part B. |
| **إدارة الكود** | **Git + GitHub (Branches & PRs)** | حفظ التاريخ والعمل بالتوازي مع العشري | `main` يفضل أخضر وشغال دائماً؛ كل ميزة على branch مستقل وتندمج بـ Pull Request. |
| **طبقة API (لاحقاً)** | **FastAPI** *(مش دلوقتي — بعد V1)* | تقديم التوقعات وتنبيهات إعادة الطلب كـ endpoints | خفيفة وسريعة ومبنية على Validation واضح؛ ما تنزلهاش إلا بعد ما أول موديل يشتغل. |

---

## 3. هيكل المجلدات الحالي والمستهدف (Part A)

```text
syncore-forecasting/
├── .venv/                                       # محلي فقط (متجاهل في .gitignore)
├── .gitignore
├── pytest.ini                                   # pythonpath = . src, testpaths = tests
├── requirements.txt                             # مكتبات مُثبّتة الإصدار (بما فيها openpyxl==3.1.5)
├── docs/
│   ├── BENCHMARKS.md                            # [مُنجز] تقرير قياس أداء SQLite الموثّق على Windows (M5 و Online Retail II)
│   ├── DATA_CONTRACT.md                         # العقد المشترك v0.3 بين Part A و Part B
│   └── PART_A_PLAYBOOK.md                       # هذا الملف
├── data/                                        # raw و processed محلي فقط (متجاهلة في .gitignore وتُسلَّم منفصلاً عبر GitHub Release / مخرجات مشتركة)؛ reference مُتتبّع في Git
│   ├── reference/
│   │   └── egypt_holidays.csv                   # الأعياد الرسمية المصرية (125 صفاً: 2014-2016 و 2024-2026 official_decree + الثابتة 2027 statutory_fixed_projection؛ فجوات معروفة في 2009-2013 و 2017-2023)
│   ├── raw/
│   │   ├── m5/                                  # calendar.csv, sell_prices.csv, sales_train_*.csv (لا تُرفع لقيود ترخيص Kaggle)
│   │   └── online_retail/                       # online_retail_II.xlsx أو .csv
│   └── processed/
│       ├── m5_sample_panel.parquet              # مخرج التسليم المحلي لـ M5 (CA_1 + TX_1, 730 يوماً — متجاهل في Git)
│       └── online_retail_sample_panel.parquet   # مخرج التسليم المحلي لـ Online Retail II (UK_MAIN, 730 يوماً — متجاهل في Git)
├── artifacts/                                   # محلي فقط (متجاهل في .gitignore عدا .gitkeep)
├── scripts/
│   ├── benchmark_db.py                          # [مُنجز] قياس أداء import_sales_parquet والاستعلامات على SQLite (بـ tracemalloc)
│   └── check_private_imports.py                 # [مُنجز] حارس AST مستقل لمنع استيراد أو استدعاء الرموز الخاصة (_...) عبر الوحدات
├── ruff.toml                                    # [مُنجز] إعدادات ruff لملفات Part A
├── src/
│   └── forecasting/
│       ├── __init__.py
│       ├── schemas.py                           # [مُنجز] عقد v0.3 + SchemaCapabilities + ForecastOutputRow + missing_vs_zero_report
│       ├── dataset_builder.py                   # [مُنجز] نقطة الدخول الموحدة لـ m5 و online_retail (UPCOMING_SOURCES = {})
│       ├── calendar_features.py                 # [مُنجز] ميزات التقويم والأحداث و SNAP والأعياد (تتطلب تحديد country أو weekend_days صراحةً خارج الـ 12 عموداً)
│       ├── erp/
│       │   ├── __init__.py                      # [مُنجز] تصدير واجهة ERP ومحوّلاتها
│       │   ├── interface.py                     # [مُنجز] بروتوكول ERPDataProvider + build_recommendation_request + attach_inventory_snapshots
│       │   └── adapters.py                      # [مُنجز] DataFrameERPAdapter و FileERPAdapter (Parquet/CSV) للجداول الـ 4
│       ├── db/
│       │   ├── __init__.py                      # [مُنجز] تصدير DB_SCHEMA_VERSION, DB_USER_VERSION, DB_DDL_SHA256, DEFAULT_QUERY_LIMIT, SchemaVersionError, connect_db, init_db, migrate_db, SyncoreDB, SQLiteERPAdapter
│       │   ├── schema.py                        # [مُنجز] مخطط SQLite (DB_SCHEMA_VERSION = "0.3.4" / user_version=4) مع جدول runs ومفاتيح أجنبية وحارس DDL SHA-256 وترقية شاملة متعددة الجداول (migrate_db)
│       │   ├── erp_adapter.py                   # [مُنجز] SQLiteERPAdapter مباشر ينفّذ ERPDataProvider باستعلامات مفهرسة وآمن للخيوط على :memory:
│       │   └── repository.py                    # [مُنجز] SyncoreDB باستيراد متدفق import_sales_parquet و create_run/get_run/list_runs و limit=None افتراضياً وتجميعات SQL صارمة للفترات الكاملة
│       └── ingestion/
│           ├── __init__.py
│           ├── m5.py                            # [مُنجز] محوّل M5 Walmart (CA_1 + TX_1, FOODS, 730 يوماً pre-melt)
│           └── online_retail.py                 # [مُنجز] محوّل Online Retail II (ONLINE_RETAIL_CAPABILITIES)
└── tests/                                       # اختبارات Part A + Part B
    ├── conftest.py                              # [مُنجز] Fixtures مصطنعة مشتركة لـ M5
    ├── fixtures/
    │   ├── README.md                            # [مُنجز] إسناد وترخيص شريحة UCI Online Retail II (CC BY 4.0)
    │   └── online_retail_real_sample.csv        # [مُنجز] شريحة فواتير حقيقية غير معدّلة (497 صفاً) من UCI Online Retail II تعمل في CI
    ├── test_schemas.py                          # [مُنجز] اختبارات عقد v0.3 والـ Parquet round-trip
    ├── test_m5_ingestion.py                     # [مُنجز] اختبارات محوّل M5 والـ pre-melt slicing
    ├── test_online_retail_ingestion.py          # [مُنجز] اختبارات محوّل Online Retail II وتداخل الشيتات والمرتجعات وتقرير التنظيف
    ├── test_calendar_features.py                # [مُنجز] اختبارات ميزات التقويم والأحداث و SNAP والأعياد
    ├── test_erp_interface.py                    # [مُنجز] اختبارات طبقة ERP وجسر Part A -> Part B و attach_inventory_snapshots (بيانات اختبار مصطنعة)
    ├── test_db_layer.py                         # [مُنجز] اختبارات طبقة SQLite وتكافؤ SQLiteERPAdapter وحارس AST الشامل على src/forecasting/
    ├── test_real_ci_pipeline.py                 # [مُنجز] اختبارات E2E لا تُتخطّى في CI (شريحة Online Retail II الحقيقية + fixture مصطنع حتمي بصيغة M5)
    ├── test_real_panel.py                       # [مُنجز] تحقق محلي على لوحة M5 الكاملة (~2M صف؛ يُتخطّى في CI لقيود ترخيص Kaggle)
    └── test_dataset_builder.py                  # [مُنجز] اختبارات dataset_builder لـ m5 و online_retail end-to-end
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

`build_daily_panel(source, raw_dir, ...)` هي نقطة التسليم الرسمية وتدعم حالياً كلاً من `m5` و `online_retail` (`SUPPORTED_SOURCES = ("m5", "online_retail")`, `UPCOMING_SOURCES = {}`): تستدعي محوّل المصدر، وتتحقق بـ `validate_sales_df(..., strict_columns=True)` (لإخراج الـ 12 عموداً فقط)، وتتأكد من عدم تكرار المفتاح الأساسي وتطابق أعلام الصفوف مع `SchemaCapabilities`، وتحسب `missing_vs_zero_report`، وتحفظ الملف عند تمرير `output_path`.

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

### المرحلة 3: `calendar_features.py` و `online_retail.py` — ✅ مُنجز ومُختبر (مُدمج في `main`)

> **حالة التنفيذ:** تم تنفيذ واختبار ودمج كلٌّ من `src/forecasting/calendar_features.py` (PR #9، commit `af1f4bf`) و `src/forecasting/ingestion/online_retail.py` + ربطه في `dataset_builder.py` (PR #11، commit `3ba6f06`). حالياً `dataset_builder.py` يدعم `m5` و `online_retail` بالكامل (`UPCOMING_SOURCES = {}`) ويختم تلقائياً عملة ISO-4217 (`USD` لـ M5 و `GBP` لـ Online Retail II) وتقرير التنظيف (`cleaning_report`) لكلٍّ من المصدرَين في Parquet metadata، مع تصفية افتراضية للمملكة المتحدة (`countries=("United Kingdom",)`) في Online Retail II (قابلة للتخصيص عبر `--countries` أو التعطيل عبر `--countries all`). ملفات الـ `.parquet` الكاملة متجاهلة في Git وتُسلَّم منفصلاً (GitHub Release أو مخرجات مشتركة)، بينما يشغّل CI دائماً في `tests/test_real_ci_pipeline.py` شريحة Online Retail II الحقيقية و **fixture مصطنع حتمي بصيغة M5** end-to-end، ويتحقق `tests/test_real_panel.py` محلياً من لوحة M5 الحقيقية ذات المليونَي صف.

#### 3.1 ميزات التقويم والأحداث والأعياد (`src/forecasting/calendar_features.py`) — ✅ مُنجز ومُختبر
- **الدور:** وحدة مستقلة للميزات الزمنية الخارجية المعروفة مسبقاً (`load_m5_calendar`, `build_calendar_features`, `attach_calendar_features`) تُربط بالـ Panel عند الحاجة على `date` (`validate="m:1"`) بدون تعديل البيانات الأصلية.
- **القاعدة المعمارية:** تبقى هذه الأعمدة **خارج** جدول التسليم الأساسي ذي الـ 12 عموداً (`DAILY_PANEL_COLUMNS`) بالكامل.
- **ما تُخرجه وتتحقق منه:**
  - صف واحد لكل `date` فريد ومرتب تصاعدياً بنوع `datetime64[us]`، مع الحفاظ على التواريخ المستقبلية.
  - ميزات التقويم والدورية (`day_of_week`, `is_weekend`, `day_of_month`, `month`, `is_month_start`, `is_month_end`, `dow_sin/cos`, `month_sin/cos`): **بدون أي افتراض مصري صامت** — يجب تمرير `country` (من `COUNTRY_WEEKEND_DAYS`: `"EG": (4, 5)`، `"US": (5, 6)`، `"UK": (5, 6)`، `"GB": (5, 6)`) أو `weekend_days` صراحةً لكلٍّ من `build_calendar_features` و `attach_calendar_features` و CLI، وإلا يُرفع `ValueError`.
  - أحداث M5 (`has_event`, `event_name_1/2`, `event_type_1/2`) بحيث تبقى القيم المفقودة `pd.NA` (بدون نصوص وهمية)، والتحقق الصارم من أعمدة `snap_*` (`0/1` أو `bool`).
  - أعياد مصر عبر ملف CSV خارجي اختياري (`holidays_path` ← `is_egypt_holiday`, `egypt_holiday_name`): يوفّر المستودع ملفاً مرجعياً مُتتبّعاً في Git في `data/reference/egypt_holidays.csv` (`DEFAULT_EGYPT_HOLIDAYS_PATH`، مستثنى صراحةً من `.gitignore`) بأربعة أعمدة (`date,holiday_name,holiday_type,source`) يضم **125** عطلة رسمية مصرية: **118** صفاً بمصدر `official_decree` للسنوات `2014–2016` و`2024–2026` — شاملة الأعياد الدينية المتحركة (عيد الفطر، عيد الأضحى، وقفة عرفات، رأس السنة الهجرية، المولد النبوي)، وشم النسيم، والإجازات الثابتة المُرحَّلة بقرارات مجلس الوزراء — بالإضافة إلى **7** صفوف بمصدر `statutory_fixed_projection` للأعياد الثابتة لسنة `2027`. **فجوات التغطية المعروفة:** السنوات `2009–2013` و `2017–2023` (والأعياد المتحركة لـ `2027`) غير مغطاة عمداً لعدم توافر قرارات رسمية لها في الملف. يمكن للمستدعي التصفية عبر `holiday_sources=("official_decree",)` لاستبعاد التوقعات الثابتة لـ 2027 (مع الحفاظ على التوافق الخلفي لملفات CSV بدون عمود `source`). **سياسة صارمة:** التواريخ الدينية/القمرية المتحركة أو الترحيلات لا تُخمَّن ولا تُكتب كقيم ثابتة في الكود، بل تُضاف فقط من قرارات رسمية لمجلس الوزراء المصري.
  - **ملاحظة سلوك Online Retail II مع أعياد مصر (مقصود):** تغطي بيانات Online Retail II معاملات المملكة المتحدة في الفترة `2009-12-01` حتى `2011-12-09`، وهي خارج نطاق ملف الأعياد المصرية (`2014–2016` و`2024–2027`)، لذلك تكون `is_egypt_holiday` بقيمة `False` عمداً في جميع صفوف Online Retail II.
  - دالة `attach_calendar_features(..., include_store_snap=True, country=..., weekend_days=...)` تتحقق من تطابق `is_weekend` مع عطلة المنطقة وتشتق عمود `is_snap_day` (`boolean` قابل للـ `pd.NA`) من بادئة الولاية في `warehouse_id` (مثل `CA_1 -> snap_CA`).
- **الاختبارات والتشغيل:** مُختبر في `tests/test_calendar_features.py`؛ والتشغيل عبر CLI:
```powershell
.\.venv\Scripts\python.exe src/forecasting/calendar_features.py --calendar-path data/raw/m5/calendar.csv --holidays-path data/reference/egypt_holidays.csv --country US
```

#### 3.2 محوّل Online Retail II (`src/forecasting/ingestion/online_retail.py`) — ✅ مُنجز ومُختبر
أول مصدر حقيقي في SYNCORE يرصد **المرتجعات والـ `net_sales_qty` السالب** (`ONLINE_RETAIL_CAPABILITIES`: `is_returns_observed = True`, `is_inventory_observed = False`).

التصميم المُنفّذ والمتوافق مع Contract v0.3:
1. **قراءة `.xlsx` متعددة الشيتات وحل تداخل التواريخ (`load_online_retail_raw`):**
   - يدعم `.xlsx` (باستخدام `openpyxl==3.1.5` المُثبّتة في `requirements.txt`) و `.csv` مع توحيد أسماء الأعمدة (`InvoiceNo -> Invoice`, `UnitPrice -> Price`, `CustomerID -> Customer ID`).
   - عند وجود عدة شيتات في ملف Excel، تُرتَّب الشيتات زمنياً حسب أصغر `InvoiceDate`، ويُقتطع كل شيت أقدم إلى `InvoiceDate.dt.floor("D") < next_sheet_min_date` لمنع تكرار أيام التداخل (مثل `2010-12-01` حتى `2010-12-09`) واعتماد الشيت الأحدث كمرجع.
2. **تنظيف الصفوف غير السلعية وفصل المبيعات عن المرتجعات قبل التجميع:**
   - استبعاد فواتير التسوية (`A*`)، وأكواد/بادئات التشغيل غير السلعية (`NON_PRODUCT_STOCK_CODES`, `NON_PRODUCT_STOCK_PREFIXES`)، والصفوف التي `Price <= 0` أو `Quantity == 0`، والإلغاءات الشاذة (`C*` بكمية موجبة).
   - الفواتير التي تبدأ بـ `"C"` أو `Quantity < 0` تُفصل كمرتجعات (`returned_qty = abs(Quantity)`) والمبيعات الموجبة في `gross_sales_qty` قبل التجميع اليومي، مع تطبيق نافذة `lookback_days` (افتراضياً `730` يوماً).
3. **التجميع اليومي وتكثيف أيام التشغيل النشطة (Active-Span Open-Days Densification) والمواءمة مع v0.3:**
   - الافتراضيات: `DEFAULT_WAREHOUSE_ID = "UK_MAIN"` (بدون اختلاق مخازن متعددة)، `DEFAULT_CATEGORY_ID = "GENERAL"`، و `densify = True` (مع إمكانية الإيقاف عبر `--no-densify` لإرجاع الصفوف المتفرقة فقط).
   - التجميع اليومي على `["date", "product_id"]`: `gross_sales_qty` (`sum`)، `returned_qty` (`sum`)، و `unit_price` بـ **`median`** اليومي (**ممنوع `sum`** للسعر).
   - **Active-Span Open-Days Densification (افتراضياً `densify=True`):** لسد فجوات الأيام الصفرية بدون تشويه أيام الإغلاق، تُستخرج تواريخ فتح المتجر الفعلية `store_open_dates` فقط (أيام الإغلاق مثل أيام السبت والعطلات البريطانية بدون أي معاملات لا تُضاف أبداً)، ويُوسَّع كل `product_id` داخل نطاقه النشط `[min_date, max_date]` فقط. الصفوف المضافة تأخذ `gross_sales_qty = 0.0`، `returned_qty = 0.0`، `net_sales_qty = 0.0`، و `unit_price` بـ `ffill` لكل منتج فقط (**ممنوع `bfill`** لمنع تسريب الأسعار المستقبلية).
   - `net_sales_qty = gross_sales_qty - returned_qty` (**ممنوع `clip(0)`** — القيم السالبة مسموحة ومقصودة).
   - `is_returns_observed = True`، `is_inventory_observed = False` (كلاهما `boolean`)، و `availability = NaN` و `stockout_flag = pd.NA` (`boolean`).
4. **التكامل مع `dataset_builder.py` وتقرير التنظيف والاختبارات:**
   - يوفّر `build_online_retail_sales(..., return_report=True)` كائن `OnlineRetailCleaningReport` (مع `.as_dict()`) لتوثيق عدد صفوف الدخل والصفوف المستبعدة لكل قاعدة تنظيف بالضبط، بينما يحافظ الافتراضي `return_report=False` على التوافق الكامل.
   - مربوط في `dataset_builder.py` (`source="online_retail"`، `UPCOMING_SOURCES = {}`) مع تمرير `densify` (و `--no-densify` في CLI) وتسجيل `"currency": "GBP"` و `"densified"` و `"cleaning_report"` داخل Parquet provenance metadata، ويصدّر إلى `data/processed/online_retail_sample_panel.parquet` عبر `strict_columns=True`.
   - مُختبر في `tests/test_online_retail_ingestion.py` و `tests/test_dataset_builder.py` و `tests/test_real_ci_pipeline.py`.

أوامر التشغيل لـ Online Retail II:
```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m forecasting.dataset_builder --source online_retail `
    --raw-dir data/raw/online_retail --output data/processed/online_retail_sample_panel.parquet
```

#### 3.3 طبقة لقطات المخزون وواجهة الـ ERP (`src/forecasting/erp/`) — ✅ مُنجز ومُختبر (على بيانات اختبار مصطنعة)
> **تنبيه شفافية:** محوّلات الـ ERP (`DataFrameERPAdapter`, `FileERPAdapter`, `SQLiteERPAdapter`) و `attach_inventory_snapshots` مُتحقَّق منها حالياً على **DataFrames وملفات اختبار مصطنعة (synthetic/fixture)** فقط، ولم تُختبَر بعد على تصدير فعلي من نظام ERP حي لعميل/مورّد. العملة الافتراضية لسياسات المخزون في مصر هي `EGP`.

جسر Part A المباشر إلى محرك القرار غير المعدّل في Part B (`decision_engine.RecommendationRequest`) وإلى جداول المبيعات اليومية بعقد v0.3، مع استيراد جميع الـ dataclasses من `forecasting.decision_engine` مباشرةً دون تكرار وتحويل آمن عبر `to_decimal` / `q4`:
1. **الجداول الأربعة الموحّدة (`DataFrameERPAdapter` و `FileERPAdapter.from_dir` من `.parquet` أو `.csv`):**
   - `inventory_snapshots` (إلزامي): `date, product_id, warehouse_id, on_hand, reserved, quarantined, expired_non_sellable` (مع عمود `availability` اختياري). يرفض التكرار والقيم السالبة وتجاوز غير القابل للبيع لـ `on_hand`، ويعيد فقط لقطة يوم `as_of_date` بالضبط (أو `None` دون النظر للمستقبل).
   - `stock_movements` (اختياري): `event_date, product_id, warehouse_id, event_type, quantity, reference` لأنواع الحركة الأربعة (`confirmed_receipt`, `transfer_in`, `transfer_out`, `other_outflow`) ضمن النافذة `1 <= (event_date - as_of_date).days <= horizon_days` فقط.
   - `grn_history` (اختياري): `po_date, grn_date, product_id, warehouse_id, supplier_id`. يرفض `grn_date < po_date`، ويفلتر بصرامة `grn_date <= as_of_date` (منع تام لتسريب المستقبل)، ويحسب `empirical_days` كوسيط `(grn_date - po_date).days` (أو يرجع للثابت `STATIC_FALLBACK` عند غياب السجل).
   - `item_policies` (إلزامي): `product_id, warehouse_id, static_lead_time_days` مع إعدادات إعادة الطلب الاختيارية (`supplier_id`, `pack_size`, `min_order_qty`, `max_order_qty`, `min_target_stock`, `max_target_stock`, `review_period_days`, `unit_cost`, `currency`).
2. **جسر التوصية (`build_recommendation_request`):** يجمع اللقطة والحركات ومدة التوريد وإعدادات الصنف في `RecommendationRequest` صالح لـ `decision_engine.build_recommendation`، ويشترط `datetime.date` صرفاً لـ `start_date`، ويرفض اختلاق لقطة صفرية عند غياب اللقطة (`None`).
3. **إثراء الـ Panel بالرصد الحقيقي للمخزون (`attach_inventory_snapshots`):** يفعّل `is_inventory_observed=True` و `availability` و `stockout_flag = (availability == 0.0)` **فقط** على الصفوف المطابقة `(date, product_id, warehouse_id)` التي توفر قيمة يومية صريحة غير فارغة لـ `availability` (دون اختلاق نسبة توافر من لقطات رصيد لحظية)، ويترك الصفوف غير المطابقة أو التي تفتقر لـ `availability` كما هي (`is_inventory_observed=False`, `availability=NaN`, `stockout_flag=pd.NA`) مع إعادة التحقق بـ `validate_sales_df` بدون تعديل المدخلات. مُختبر في `tests/test_erp_interface.py`.

#### 3.4 طبقة التخزين والمستودع SQLite (`src/forecasting/db/`) — ✅ مُنجز ومُختبر
طبقة تخزين محلية مبنية على `sqlite3` القياسية في Python (بدون أي مكتبات خارجية جديدة، `DB_SCHEMA_VERSION = "0.3.4"` و `DB_USER_VERSION = 4`) لتجهيز طبقة الـ API القادمة، مع تجاهل ملفات `*.db` و `*.sqlite*` في `.gitignore`:
1. **المخطط وحماية الإصدار والترقية الشاملة (`schema.py` — `init_db`, `connect_db`, `migrate_db`, `DB_DDL_SHA256`, `SchemaVersionError`):** تهيئة idempotent مع حراسة `PRAGMA user_version = 4` وفحص بصمة الـ DDL في `schema_meta` وبصمة `sqlite_master` الحية (`DB_DDL_SHA256`)، وإضافة جدول البيانات الوصفية `runs` (`run_id`, `created_at`, `model_version`, `params_json`, `dataset_id`, `notes`) مع مفاتيح أجنبية `FOREIGN KEY (run_id) REFERENCES runs(run_id)` على `forecasts` و `recommendations`، وترقية ذرية شاملة متعددة الجداول عبر `migrate_db(db_path)` من `v0/v1/v2/v3 -> v4` تفحص **جميع** الجداول المُدارة مقابل المخطط المرجعي (`PRAGMA table_info` و canonical DDL) وتُعبّئ قيم `run_id` القائمة في `runs` قبل إعادة بناء `forecasts`/`recommendations` مع فحص `PRAGMA foreign_key_check`.
2. **المستودع (`repository.py` — `SyncoreDB`, `DEFAULT_QUERY_LIMIT`):** يتحقق من صحة البيانات قبل الكتابة داخل معاملات ذرية بدفعات محدودة الذاكرة (`batch_size=100_000`)، ويوفر إدارة تشغيلات التوقع عبر `create_run` / `get_run` / `list_runs` مع تسجيل تلقائي متوافق خلفياً (`INSERT OR IGNORE`) في `save_forecasts` و `save_recommendations`، ويوفر استيراداً متدفقاً حقيقياً من Parquet عبر `import_sales_parquet` باستخدام `ParquetFile.iter_batches`، ويفرض `CONTRACT_VERSION` المعتمد في `panel_runs`، ويستخدم `ON CONFLICT (...) DO NOTHING` المستهدف لحركات المخزون والـ GRN، ويحمي اتصالات `:memory:` بقفل `threading.RLock`، ويضبط `limit=None` افتراضياً (بدون اقتطاع صامت لـ 10,000 صف) مع دعم التصفح الصريح عبر `limit` و `offset` وتحذير `UserWarning` عند الاقتطاع، ويدعم التجميع المباشر في SQL عبر `query_sales_aggregates(freq="W"|"M")` بمعالجة صارمة للرصد الجزئي (`total_returned_qty`/`total_net_sales_qty` تُحسب فقط عند `returns_observed_days == n_days` و `stockout_days` فقط عند `inventory_observed_days == n_days` وإلا `NULL`).
3. **مزوّد ERP المباشر (`erp_adapter.py` — `SQLiteERPAdapter`):** ينفّذ `ERPDataProvider` مباشرة عبر استعلامات SQL مفهرسة ومُعمَّاة (parameterized) بتكافؤ تام مع `DataFrameERPAdapter` وبدون أي استيراد لدوال خاصة (`_...`) بين الوحدات على مستوى `src/forecasting/` بالكامل (محمي عبر `scripts/check_private_imports.py` في CI و `tests/test_db_layer.py`).
4. **سكربت قياس الأداء وبوابات CI (`.github/workflows/tests.yml`, `scripts/benchmark_db.py`, `scripts/check_private_imports.py`):** يقيس `benchmark_db.py` زمن وذاكرة `tracemalloc` وحجم ملف SQLite والنتائج موثّقة في `docs/BENCHMARKS.md`. ويشغّل CI أربع بوابات إلزامية: (1) `python scripts/check_private_imports.py`، (2) `ruff check` على Part A، (3) `mypy --ignore-missing-imports` على Part A، و(4) `pytest -q` مع تغطية Part A لا تقل عن `85%`. كما يشغّل `tests/test_real_ci_pipeline.py` دون تخطّي في CI خط Part A end-to-end على شريحة Online Retail II الحقيقية (497 صفاً) و **fixture مصطنع حتمي بصيغة M5**، بينما يتحقق `tests/test_real_panel.py` محلياً من لوحة M5 الحقيقية ذات المليونَي صف.
5. **القيود والمكونات المؤجّلة عمداً:** طبقة الـ API (FastAPI) مؤجّلة عمداً لما بعد استقرار V1 وفق القسم 2 أعلاه.
```powershell
.\.venv\Scripts\python.exe scripts/benchmark_db.py --parquet-path data/processed/m5_sample_panel.parquet
```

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

### حالة البرومبتات المرجعية (للمراحل المُنجَزة)
> كلٌّ من `calendar_features.py` (PR #9) و `online_retail.py` + ربط `dataset_builder.py` (PR #11) **مُنجَزان ومُدمجان على `main`** بالفعل. المرحلة القادمة لـ Part A بعد استقرار مخرجات Part B V1 هي طبقة الـ API / ERP (`FORECAST_OUTPUT_SCHEMA`).

---

## 6. روتين Git و GitHub اليومي (عشان الشغل ما يضربش مع العشري)

```powershell
# 1. بداية كل يوم شغل: هات آخر تحديثات main وحدّث مكتبات البيئة (مثل openpyxl==3.1.5)
git checkout main
git pull
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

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
