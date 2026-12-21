# SYNCORE — الدليل التقني وخطة التنفيذ (Part A Playbook)

> **المشروع:** SYNCORE Inventory Intelligence Engine (`mohmamed-elashri/syncore-forecasting`)  
> **النطاق:** الدليل التنفيذي لـ **Part A (Data Engineering & Integration)** والتكامل مع **Part B (ML & Simulation)**  
> **بيئة العمل:** Windows PowerShell + Python 3.11 + GitHub + Google Antigravity + GitHub Copilot  
> **المرجع الموازي:** `docs/DATA_CONTRACT.md` و `src/forecasting/schemas.py`

---

## 1. الصورة الكبيرة: المعمارية المفصولة (Decoupled Architecture)

بدلاً من استخدام داتاسيت "وهمية" فيها كل الأعمدة جاهزة لكن أرقامها غير واقعية، المشروع مبني على **فصل الطلب الحقيقي عن محاكاة المخزون**:

```text
[Raw CSVs: M5 / Online Retail II]
               │
               ▼  (مسؤوليتك: Part A - Ingestion & Validation)
    [Standardized Parquet]  <── محكوم بـ schemas.py (10 أعمدة + Flags)
               │
               ▼  (مسؤولية العشري: Part B - Modeling & Decision Engine)
  [LightGBM / XGBoost + Isolation Forest + Inventory Simulator]
               │
               ▼  (مخرجات Part B - Forecast Parquet)
   [forecast_output.parquet] <── محكوم بـ FORECAST_OUTPUT_SCHEMA
               │
               ▼  (مسؤوليتك لاحقاً: Part A - API / ERP Layer)
       [ERP / Dashboard]
```

### حدود المسؤولية بوضوح (عشان ما تضيعش وقتك في شغل غيرك)
- **شغلك إنت (Part A):** تنظيف وتحويل الداتا الخام ← التحقق من العقد (`schemas.py`) ← تصدير ملفات Parquet نظيفة وسريعة ← كتابة اختبارات `pytest` ← لاحقاً بناء طبقة الـ API لقراءة مخرجات Part B.
- **شغل العشري (Part B):** الـ Feature Engineering (lags, rolling means) ← تدريب موديلات التوقع (LightGBM / XGBoost) ← كشف الشذوذ (Isolation Forest) ← بناء الـ **Inventory Simulator** وحساب نقاط إعادة الطلب (Reorder Point).

---

## 2. التكنولوجيا المستخدمة (إيه هي؟ ليه اختارناها؟ وبديلها لو احتجناه)

| الفئة | الأداة / المكتبة | دورها الفعلي في المشروع | ليه اختارناها (بدل البدائل)؟ |
| :--- | :--- | :--- | :--- |
| **لغة وبيئة** | **Python 3.11 + `.venv`** | عزل مكتبات المشروع في `requirements.txt` | يضمن إن الكود يشتغل بنفس الإصدارات على جهازك وجهاز العشري بدون تعارض. |
| **معالجة الداتا** | **`pandas==3.1.2`** + **`numpy==2.4.6`** | تحميل وتنظيف ودمج الجداول (ETL) | مناسبة جداً للعينات (Subsets) وسهلة القراءة والاختبار. *(ملاحظة: لو الرامات ضاقت لاحقاً عند تشغيل M5 الكاملة، نقدر نبدّل خطوة الـ Ingestion فقط إلى **DuckDB** أو **Polars** بدون تغيير أي شيء في العقد).* |
| **صيغة التخزين** | **Apache Parquet (`pyarrow==27.0.0`)** | الملف الوسيط بين Part A و Part B | أسرع وأصغر بـ 5–10 مرات من CSV، والأهم إنه **بيحفظ أنواع الأعمدة** (`datetime`, `float64`, `bool`, `string`) فالعشري مش هيعيد التحويل. |
| **حماية البيانات** | **`src/forecasting/schemas.py`** | عقد بيانات صارم (Data Contract) | يمنع أي Nulls أو صفوف مكررة أو معادلات مبيعات مكسورة قبل ما توصل للموديل. |
| **الاختبارات الآلية** | **`pytest`** *(هنضيفها)* | تشغيل اختبارات سريعة تتأكد إن الكود مش بيكسر العقد | الأمان الأساسي مع الـ Vibe Coding — أي تعديل من AI لازم يعدّي الـ tests الأول. |
| **تنظيف الكود** | **`ruff`** *(اختياري ومُوصى به)* | فحص أخطاء الـ syntax وترتيب الكود تلقائياً | بيمنع فوضى الـ imports والكود غير المستخدم اللي أدوات الـ AI بتسيبه أحياناً. |
| **إدارة الكود** | **Git + GitHub (Branches & PRs)** | حفظ التاريخ والعمل بالتوازي مع العشري | `main` يفضل شغال دائماً؛ كل ميزة على branch مستقل وتندمج بـ Pull Request. |
| **طبقة API (لاحقاً)** | **FastAPI** *(مش دلوقتي — بعد V1)* | تقديم التوقعات وتنبيهات إعادة الطلب كـ endpoints | خفيفة وسريعة ومبنية على Validation واضح؛ ما تنزلهاش إلا بعد ما أول موديل يشتغل. |

---

## 3. هيكل المجلدات المستهدف لشغلك (Part A)

ما تعملش كل الملفات دي مرة واحدة — هتتبني تدريجياً حسب المراحل تحت:

```text
syncore-forecasting/
├── .venv/                         # محلي فقط (متجاهل في .gitignore)
├── .gitignore
├── requirements.txt
├── docs/
│   ├── DATA_CONTRACT.md           # العقد المشترك بين Part A و Part B
│   └── PART_A_PLAYBOOK.md         # هذا الملف
├── data/                          # محلي فقط (متجاهل في .gitignore)
│   ├── raw/
│   │   ├── m5/                    # calendar.csv, sell_prices.csv, sales_train_*.csv
│   │   └── online_retail/         # (المرحلة 3)
│   └── processed/
│       ├── m5_ca1_foods.parquet   # أول مخرج حقيقي لـ V1
│       └── online_retail.parquet  # (المرحلة 3)
├── src/
│   └── forecasting/
│       ├── __init__.py
│       ├── schemas.py             # العقد + دوال التحقق والحفظ والقراءة
│       └── ingestion/
│           ├── __init__.py
│           ├── m5.py              # محوّل M5 Walmart (المرحلة 1)
│           └── online_retail.py   # محوّل Online Retail II (المرحلة 3)
└── tests/
    ├── test_schemas.py            # اختبارات العقد والـ Parquet round-trip
    └── test_m5_ingestion.py       # اختبار تحويل عينة صغيرة من M5
```

---

## 4. خطة التنفيذ التقنية خطوة بخطوة

### المرحلة 0: تثبيت العقد وإضافة الاختبارات (قبل كتابة أي Ingestion)

لازم نصلّح 3 حاجات في `src/forecasting/schemas.py` قبل ما نبني فوقه:
1. **توحيد نوع `date`:** تعديله في `STANDARD_SALES_SCHEMA` و `FORECAST_OUTPUT_SCHEMA` إلى `datetime64[us]` (المتوافق مع `pandas==3.1.2`) وتحويله صراحةً بـ `.astype("datetime64[us]")`.
2. **تشديد قيود `availability` و `stockout_flag`:**
   - `availability` يجب أن تكون بين `0.0` و `1.0`.
   - `stockout_flag` يجب أن يساوي `(availability == 0.0)` (قاعدة V1 اليومية).
3. **استكمال عقد المخرجات:** إضافة `validate_forecast_df()` و `save_forecast_parquet()` و `load_forecast_parquet()` مع التحقق من:
   - عدم وجود Nulls أو صفوف مكررة على `["date", "product_id", "warehouse_id"]`.
   - `0 <= lower_bound <= predicted_demand <= upper_bound` و `reorder_point >= 0`.
4. **كتابة `tests/test_schemas.py`:** تثبيت `pytest` (`pip install pytest` ثم تحديث `requirements.txt`) واختبار:
   - نجاح بيانات سليمة + حفظها في `tmp_path` كـ Parquet وقراءتها تاني (Round-Trip test).
   - فشل كل حالة خطأ عمداً (Null، تكرار Primary Key، سعر سالب، `availability = 1.5`، تناقض `stockout_flag`، كسر `net == gross - returned`).

---

### المرحلة 1 (Core V1 — شغلك الأساسي الآن): محوّل M5 Walmart (`src/forecasting/ingestion/m5.py`)

#### الملفات الخام المطلوبة في `data/raw/m5/`
- `sales_train_evaluation.csv` (الأفضل لو موجود لأنه أحدث 28 يوم؛ وإلا `sales_train_validation.csv`)
- `calendar.csv`
- `sell_prices.csv`

#### الترتيب التقني الإجباري للتحويل (⚠️ ترتيب الخطوات هنا يمنع انفجار الرامات)

1. **الفلترة قبل فك الجدول (Filter BEFORE Melt):**
   - ملف المبيعات في M5 جاي بالشكل العريض (Wide): كل يوم عمود (`d_1`, `d_2`, ..., `d_1941`).
   - لو عملت `pd.melt()` للملف كله مرة واحدة هيتحول لـ ~59 مليون صف ويهنج جهازك فوراً.
   - **القاعدة:** اقرأ `sales_train_*.csv` واعمل فلترة فوراً على `store_id == "CA_1"` و `cat_id == "FOODS"` (أو أي قائمة متاجر/فئات تمرَّر كـ parameters للدالة)، وبعدها بس اعمل `melt`.
2. **تحويل Wide إلى Long (`pd.melt`):**
   - `id_vars = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]`
   - `value_vars = [c for c in df.columns if c.startswith("d_")]`
   - `var_name = "d"`, `value_name = "gross_sales_qty"`
3. **الدمج مع `calendar.csv`:**
   - Merge على عمود `d` لجلب `date` و `wm_yr_wk` (وممكن نحتفظ بـ `event_name_1` و `snap_CA` كـ extra columns لو العشري عاوزها).
   - **فحص أمان:** تأكد إن عدد الصفوف بعد الـ merge لم يزد (علاقة `many_to_one` باستخدام `validate="m:1"`).
4. **الدمج مع `sell_prices.csv`:**
   - Merge بنوع `left` على `["store_id", "item_id", "wm_yr_wk"]` مع `validate="m:1"` لجلب `sell_price`.
5. **حذف أيام ما قبل نزول المنتج (Drop Pre-Launch Rows):**
   - الصفوف اللي `sell_price` فيها `NaN` معناها إن المنتج ما كانش نزل المتجر في الأسبوع ده أصلاً.
   - **احذفها** (`df = df.dropna(subset=["sell_price"])`) — ممنوع تعوّض السعر بصفر.
6. **توحيد أسماء الأعمدة لتطابق العقد (`STANDARD_SALES_SCHEMA`):**
   - `product_id` ← `item_id`
   - `warehouse_id` ← `store_id`
   - `category_id` ← `cat_id`
   - `unit_price` ← `sell_price`
   - `gross_sales_qty` ← `gross_sales_qty` (كـ `float64`)
   - `returned_qty` ← `0.0`
   - `net_sales_qty` ← `gross_sales_qty` (لأن المرتجعات 0)
   - `availability` ← `1.0`
   - `stockout_flag` ← `False`
   - **ممنوع تماماً** وضع `stockout_flag = (gross_sales_qty == 0)` لأن أغلب الأصفار في M5 معناها "محدش اشترى" مش "الرف فاضي".
7. **إضافة أعمدة الشفافية (Provenance Flags):**
   - `is_returns_observed = False`
   - `is_inventory_observed = False`
   - (مسموح بيهم في العقد لأن `strict_columns=False`).
8. **التحقق والتصدير:**
   - استدعِ `save_sales_parquet(df, "data/processed/m5_ca1_foods.parquet")`.
   - لو الدالة عدّت من غير Exception، يبقى الملف جاهز 100% للعشري.

#### معايير القبول للمرحلة 1 (Definition of Done)
- تشغيل أمر واحد من الـ Terminal يقرأ من `data/raw/m5` ويطلّع `data/processed/m5_ca1_foods.parquet`.
- زمن التشغيل واستهلاك الرامات منطقيين (ثواني مش دقايق).
- الملف الناتج يعدّي `load_sales_parquet()` بنجاح.
- وجود اختبار في `tests/test_m5_ingestion.py` يختبر المنطق على DataFrame صغير (5–10 صفوف) شامل صف pre-launch عشان نتأكد إنه بيتحذف فعلاً.

---

### المرحلة 2: طبقة محاكاة المخزون ونقاط إعادة الطلب (الربط مع Part B)

> **تنبيه مهم:** كتابة الموديل والـ Simulator مسؤولية **العشري (Part B)**، مش مسؤوليتك في Part A — لكن لازم تفهم الآلية عشان تبقوا متكلمين نفس اللغة في الـ PRs والمناقشة.

كيف يعوّض Part B غياب عمود المخزون في M5؟
1. يقرأ ملفك `m5_ca1_foods.parquet` ويستخدم `net_sales_qty` كـ **طلب يومي حقيقي (True Demand)**.
2. يدرّب موديلات التوقع (**LightGBM / XGBoost**) بتقسيم زمني صارم (Time-based Split / Rolling Backtesting — ممنوع random split عشان ما يحصلش Data Leakage) ويطلّع `predicted_demand` و `lower_bound` و `upper_bound`.
3. يشغّل **Inventory Simulator** شفاف فوق الطلب الحقيقي لكل SKU بمُدخلات واضحة:
   - `initial_stock` (مخزون افتتاحي محسوب مثلاً كـ 14 يوم من متوسط الطلب).
   - `lead_time_days` (مدة التوريد، مثلاً 3 أو 7 أيام).
   - `service_level` (مثلاً 95% ← `z = 1.65`).
   - يحسب **Safety Stock** و **Reorder Point (ROP)** ويحاكي حركة المخزون يومياً:
     `ending_stock = max(0, starting_stock + arrivals - true_demand)`
   - أي يوم الطلب فيه يتعدى المتاح يُسجَّل كـ Simulated Stockout لقياس جودة التوقعات والسياسة المخزنية.
4. يصدّر النتيجة عبر `save_forecast_parquet()` ليطابق `FORECAST_OUTPUT_SCHEMA`.

---

### المرحلة 3 (بعد نجاح V1 بالكامل): محوّل Online Retail II (`src/forecasting/ingestion/online_retail.py`)

**لا تبدأ هذه المرحلة قبل ما أول موديل من Part B يشتغل على M5 ويطلّع نتائج.**

الهدف من هذه المرحلة: إثبات إن منظومة SYNCORE بتتعامل فعلياً مع **المرتجعات والـ `net_sales_qty` السالب** على داتا فواتير حقيقية.

#### خطوات التحويل التقنية وأبرز فخاخ Online Retail II
1. **فحص أسماء الأعمدة أولاً:** حسب النسخة اللي هتنزلها (CSV أو Excel من UCI)، الأعمدة بتكون غالباً `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country` (أحياناً `InvoiceNo` و `UnitPrice`).
2. **تنظيف الصفوف غير السلعية (Non-Product Adjustments):**
   - احذف الصفوف اللي `StockCode` فيها قيم تشغيلية مش منتجات حقيقية مثل: `POST`, `D`, `M`, `DOT`, `BANK CHARGES`, `CRUK`, `AMAZONFEE`, `ADJUST`, `S`.
   - احذف الصفوف اللي `Price <= 0` أو `StockCode` فاضي أو `Quantity == 0`.
3. **فصل المبيعات عن المرتجعات (قبل التجميع):**
   - الفواتير اللي بتبدأ بـ `"C"` أو `Quantity < 0` هي مرتجعات/إلغاءات.
   - `gross_sales_qty = Quantity` لما `Quantity > 0` وإلا `0.0`.
   - `returned_qty = abs(Quantity)` لما `Quantity < 0` وإلا `0.0`.
4. **التجميع اليومي (Daily Aggregation):**
   - استخرج التاريخ اليومي: `date = pd.to_datetime(InvoiceDate).dt.floor("D")`.
   - ثبّت `warehouse_id = "UK_MAIN"` (أو `Country` لو اتفقتوا) و `category_id = "GENERAL"` (مع توثيق إن الداتاسيت مفيهاش تصنيفات مخازن/فئات).
   - جمّع على `["date", "product_id", "warehouse_id", "category_id"]`:
     - `gross_sales_qty`: مجموع (`sum`)
     - `returned_qty`: مجموع (`sum`)
     - `unit_price`: متوسط مرجّح أو `median` (ممنوع `sum` للسعر!).
5. **حساب الصافي وشفافية البيانات:**
   - `net_sales_qty = gross_sales_qty - returned_qty` (**ممنوع `clip(0)`** — القيم السالبة مقصودة ومحاسبياً صحيحة).
   - `is_returns_observed = True` و `is_inventory_observed = False` (`availability = 1.0`, `stockout_flag = False`).
6. **التحقق والتصدير:** `save_sales_parquet(df, "data/processed/online_retail.parquet")`.

---

## 5. قواعد الـ Vibe Coding بـ Antigravity و GitHub Copilot (بدون ما تبوّظ الريبو)

### إزاي تقسّم الشغل بين الأداتين؟
- **Google Antigravity (المهندس المنفّذ للمهام الكبيرة):** استخدمه لإنشاء ملفات جديدة كاملة (`m5.py`, `test_schemas.py`)، تعديل أكتر من ملف مع بعض (`schemas.py` + `tests/` + `docs/`)، وتشغيل أوامر الـ Terminal (`pytest` وسكريبتات الفحص) ومراجعة الناتج.
- **GitHub Copilot (المساعد السريع جوه الكود):** استخدمه للإكمال التلقائي أثناء التعديل اليدوي، كتابة docstrings، شرح سطر كود مش فاهمه، أو إصلاح bug صغير في دالة واحدة.

### 5 قواعد ذهبية تمنع هلوسة الـ AI في مشاريع الداتا
1. **ممنوع البرومبت العائم:** ما تقولش *"اعمل لي كود ينظف M5"*. دايماً أشر للملفات المرجعية بالاسم (`src/forecasting/schemas.py` و `docs/DATA_CONTRACT.md` و `docs/PART_A_PLAYBOOK.md`).
2. **مهمة واحدة في كل Prompt:** ما تطلبش من الـ AI يعدّل العقد ويكتب الـ Adapter ويكتب الـ Tests في رسالة واحدة. قسّمها (1. عدّل `schemas.py` واختبره → 2. اعمل `m5.py` → 3. شغّل وراجع الأرقام).
3. **اطلب `validate="m:1"` في كل `merge`:** لو الـ AI نسيها ومفتاح الدمج فيه تكرار، الداتا هتتضاعف بصمت من غير ما يطلع Error.
4. **ممنوع `Accept All` قبل مراجعة 4 حاجات بنفسك:**
   - هل `pd.melt()` جه **بعد** الفلترة مش قبلها؟
   - هل فيه أي `stockout_flag = (sales == 0)` اتكتبت بالغلط؟
   - هل `pytest` نجح فعلاً (مش بس الكود اشتغل)؟
   - هل `git status` نضيف ومفيهوش ملفات `.csv` أو `.parquet`؟
5. **افحص الأرقام بعينك (Sanity Print):** بعد كل تشغيل لأي Adapter، اطبع `df.shape` و `df.head()` و `df["date"].min() / max()` و `df.describe()` — عينك هتكشف في 5 ثواني لو الأسعار كلها صفر أو التواريخ غلط.

### برومبتات جاهزة للاستخدام المباشر مع Antigravity

#### البرومبت 1 (للمرحلة 0 — تحديث العقد وكتابة الاختبارات):
```text
Read `src/forecasting/schemas.py`, `docs/DATA_CONTRACT.md`, and Stage 0 of `docs/PART_A_PLAYBOOK.md`.
1. Update `src/forecasting/schemas.py` to:
   - Standardize `date` dtype to `datetime64[us]` in both schemas and enforce `.astype("datetime64[us]")`.
   - Enforce `0.0 <= availability <= 1.0` and `stockout_flag == (availability == 0.0)` in `validate_sales_df`.
   - Add `validate_forecast_df`, `save_forecast_parquet`, and `load_forecast_parquet` for `FORECAST_OUTPUT_SCHEMA` (non-empty, required columns, non-null, unique primary key, `0 <= lower_bound <= predicted_demand <= upper_bound`, `reorder_point >= 0`).
2. Install `pytest` inside `.venv` if missing, update `requirements.txt` in UTF-8, and create `tests/test_schemas.py` covering valid Parquet round-trips (using `tmp_path`) and all invalid edge cases.
3. Run `pytest` and show me the exact output. Do not modify `.gitignore` or commit anything yet.
```

#### البرومبت 2 (للمرحلة 1 — بناء محوّل M5 لشريحة صغيرة):
```text
Read `src/forecasting/schemas.py` and Stage 1 of `docs/PART_A_PLAYBOOK.md`.
Create `src/forecasting/ingestion/__init__.py` and `src/forecasting/ingestion/m5.py` that:
- Accepts `raw_dir`, `output_path`, `stores=["CA_1"]`, and `categories=["FOODS"]` (plus CLI arguments via `argparse`).
- Filters `store_id` and `cat_id` BEFORE calling `pd.melt` to keep memory low.
- Auto-detects `sales_train_evaluation.csv` first, falling back to `sales_train_validation.csv`.
- Merges `calendar.csv` and `sell_prices.csv` using `validate="m:1"`.
- Drops pre-launch rows where `sell_price` is NaN.
- Maps columns to `STANDARD_SALES_SCHEMA` with `returned_qty=0.0`, `availability=1.0`, `stockout_flag=False`, `is_returns_observed=False`, `is_inventory_observed=False`.
- Saves via `save_sales_parquet` and prints a summary (rows, date range, unique products, file size in MB).
Also create `tests/test_m5_ingestion.py` using tiny synthetic fixtures in `tmp_path` to verify pre-launch row dropping, merge safety, and contract compliance. Run `pytest`.
```

---

## 6. روتين Git و GitHub اليومي (عشان الشغل ما يضربش مع العشري)

```powershell
# 1. بداية كل يوم شغل: هات آخر تحديثات main
git checkout main
git pull

# 2. افتح Branch جديد للمهمة الحالية (لو مش مفتوح)
git checkout -b feat/part-a-m5-ingestion

# 3. بعد ما تخلص وتختبر (وتتأكد إن pytest عدّى):
pytest
git status
git diff --stat

# 4. ارفع شغلك على فرعك فقط (ممنوع push مباشر على main)
git add src/ tests/ docs/ requirements.txt
git commit -m "feat(ingestion): add M5 subset ingestion pipeline and tests"
git push -u origin feat/part-a-m5-ingestion
```

بعد الـ Push، افتح GitHub ← دوس **Compare & pull request** ← اعمل Assign/Review للعشري قبل الدمج في `main`.
