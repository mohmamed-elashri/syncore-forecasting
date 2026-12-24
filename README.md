# SYNCORE — Hyper Model V1 (Demand Forecasting + Inventory Decision Engine)

مستودع الشغل المشترك للبروتوتايب. خاص (Private) ومخصص للفريق في المرحلة دي.

الهدف: نموذج ML يتوقع الطلب اليومي لكل (صنف × مخزن × تاريخ) لأفق 7 أيام، ومحرك قرارات حتمي منفصل بيحسب إمتى هينفد المخزون وكم نطلب. التوصيات للمراجعة البشرية فقط (Review-Only) — مفيش أوامر شراء أوتوماتيك.

## مين مسؤول عن إيه

| | Person A (محمد عوض) | Person B (محمد العشري) |
|---|---|---|
| الدور | البيانات والـ ERP والـ API | النمذجة ومحرك القرارات |
| الملفات | `ingestion/m5.py`, `ingestion/online_retail.py`, `dataset_builder.py`, `calendar_features.py`, `erp/*`, `db/*`, `scripts/benchmark_db.py`, `scripts/check_private_imports.py`, `ruff.toml`, `docs/BENCHMARKS.md`, `tests/conftest.py`, `tests/fixtures/online_retail_real_sample.csv`, `tests/fixtures/README.md`, `tests/test_schemas.py`, `tests/test_m5_ingestion.py`, `tests/test_online_retail_ingestion.py`, `tests/test_dataset_builder.py`, `tests/test_calendar_features.py`, `tests/test_erp_interface.py`, `tests/test_db_layer.py`, `tests/test_real_ci_pipeline.py`, `tests/test_real_panel.py` | `baselines.py`, `backtesting.py`, `features.py`, `features_vec.py`, `training.py`, `inference.py`, `cli.py`, `decision_engine.py`, `explainer.py`, `tests/test_baselines.py`, `tests/test_backtesting.py`, `tests/test_decision_engine.py`, `tests/test_demand_observation.py`, `tests/test_features_vec.py`, `tests/test_no_leakage.py`, `tests/test_part_b_integration.py`, `tests/test_part_b_target_and_observation.py`, `tests/test_schemas_contract.py`, `tests/test_training_inference.py`, `tests/test_value_col.py` |
| مشترك | `src/forecasting/schemas.py` (عقد البيانات v0.3 + التحقق validation — لا يوجد `validator.py` منفصل) + `.cursorrules` + مراجعة الـ 10 حالات اليدوية لمحرك القرارات + اختبارات E2E | نفس الحاجة — أي تعديل على `schemas.py` محتاج موافقة الاتنين |

## هيكل المجلدات

```
syncore-forecasting/
├── .cursorrules            # قواعد Vibe Coding الإلزامية
├── .gitattributes          # توحيد نهايات الأسطر (LF)
├── .github/
│   └── workflows/
│       └── tests.yml       # CI على Python 3.11 (حارس AST + ruff + mypy + pytest مع تغطية Part A >= 85%)
├── .gitignore
├── pytest.ini              # إعدادات pythonpath و testpaths
├── ruff.toml               # إعدادات فحص ruff لجميع ملفات src/forecasting
├── requirements.txt        # الحزم الأساسية المثبّتة (Part A / CI)
├── requirements-ml.txt     # يبني فوق requirements.txt ويضيف حزم ML (مُثبّت أيضًا في CI)
├── README.md
├── docs/
│   ├── BENCHMARKS.md             # نتائج قياس الأداء الموثّقة على Windows (M5 و Online Retail II)
│   ├── DATA_CONTRACT.md          # مواصفة عقد البيانات v0.3
│   ├── PART_A_PLAYBOOK.md        # دليل تشغيل Part A
│   └── PART_B_DJANGO_HANDOFF.md  # دليل تسليم Part B لتكامل Sprint 3 Django/DRF
├── data/
│   ├── reference/
│   │   └── egypt_holidays.csv # تقويم الأعياد الرسمية المصرية (مُتتبّع في Git: 2014–2016 و 2024–2026 بقرارات رسمية + الثابتة 2027؛ فجوات معروفة في 2009–2013 و 2017–2023)
│   ├── raw/                # M5, Online Retail II (مش بيتعملها commit)
│   └── processed/          # لوحات يومية .parquet (مش بيتعملها commit — تُسلَّم منفصلاً عبر GitHub Release / مخرجات مشتركة)
├── artifacts/              # الأوزان + metadata.json + SHA-256 (مش بيتعملها commit)
├── scripts/
│   ├── benchmark_db.py         # قياس أداء الاستيراد المتدفق (import_sales_parquet) والاستعلامات على SQLite
│   ├── benchmark_models.py     # أداة قياس طبقية (60 صنفًا) لمقارنة النماذج على البيانات الحقيقية
│   └── check_private_imports.py # حارس AST مستقل لمنع استيراد أو استدعاء الرموز الخاصة (_...) عبر الوحدات
├── src/forecasting/
│   ├── __init__.py
│   ├── schemas.py          # عقد البيانات v0.3 + التحقق validation + Parquet I/O (مشترك — لا يوجد validator.py منفصل)
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── m5.py           # محوّل M5 Walmart
│   │   └── online_retail.py # محوّل Online Retail II
│   ├── erp/
│   │   ├── __init__.py
│   │   ├── interface.py    # بروتوكول ERPDataProvider + جسر RecommendationRequest + attach_inventory_snapshots
│   │   └── adapters.py     # DataFrameERPAdapter و FileERPAdapter للجداول الـ 4
│   ├── db/
│   │   ├── __init__.py
│   │   ├── schema.py       # مخطط SQLite (DB_SCHEMA_VERSION = "0.3.4", user_version=4) مع جدول runs ومفاتيح أجنبية وحارس DDL SHA-256 وترقية شاملة متعددة الجداول (migrate_db)
│   │   ├── erp_adapter.py  # SQLiteERPAdapter مباشر ينفّذ ERPDataProvider
│   │   └── repository.py   # SyncoreDB (import_sales_parquet المتدفق، limit=None افتراضياً بدون اقتطاع صامت، create_run/get_run/list_runs، تجميعات صارمة للفترات الكاملة، جداول ERP والتوقعات والتوصيات)
│   ├── dataset_builder.py  # نقطة الدخول الموحدة لبناء اللوحة اليومية
│   ├── calendar_features.py # خصائص التقويم والأعياد (تتطلب تحديد country أو weekend_days صراحةً بدون افتراض مصري صامت)
│   ├── baselines.py        # نماذج خط الأساس: Seasonal Naive, MA7/14/28 (Part B)
│   ├── backtesting.py      # التقييم المتدحرج Rolling-Origin لأي مجموعة origins غير فارغة (Part B)
│   ├── features.py         # بناء خصائص Direct Multi-Step المرجعي (Part B)
│   ├── features_vec.py     # بناء خصائص Direct Multi-Step المتجه (Part B)
│   ├── training.py         # تدريب وتقييم Pooled Global Ridge مع منع التسرب (Part B)
│   ├── inference.py        # حفظ/تحميل الـ artifacts بـ SHA-256 + تحقق التوافق + MA14 fallback (Part B)
│   ├── cli.py              # نقاط التشغيل (run_forecast, evaluate_forecasts, health_check؛ أمر CLI: health-check)
│   ├── decision_engine.py  # محرك قرارات المخزون الحتمي Review-Only بـ Decimal(18,4) (Part B)
│   └── explainer.py        # تفسير التوصيات (Part B)
└── tests/
    ├── conftest.py
    ├── fixtures/
    │   ├── README.md                     # إسناد وترخيص شريحة UCI Online Retail II (CC BY 4.0)
    │   └── online_retail_real_sample.csv # شريحة فواتير حقيقية غير معدّلة (497 صفاً) من UCI Online Retail II للـ CI
    ├── test_backtesting.py
    ├── test_baselines.py
    ├── test_benchmark_models.py
    ├── test_calendar_features.py
    ├── test_dataset_builder.py
    ├── test_db_layer.py
    ├── test_decision_engine.py
    ├── test_demand_observation.py
    ├── test_erp_interface.py
    ├── test_features_vec.py
    ├── test_m5_ingestion.py
    ├── test_no_leakage.py
    ├── test_online_retail_ingestion.py
    ├── test_part_b_integration.py
    ├── test_part_b_target_and_observation.py
    ├── test_real_ci_pipeline.py # اختبار E2E لا يُتخطّى في CI (شريحة Online Retail II الحقيقية + fixture مصطنع حتمي بصيغة M5)
    ├── test_real_panel.py       # تحقق محلي على لوحة M5 الكاملة (~2M صف؛ يُتخطّى في CI لقيود ترخيص Kaggle)
    ├── test_schemas.py
    ├── test_schemas_contract.py
    ├── test_training_inference.py
    └── test_value_col.py
```

> ملاحظة: منطق التحقق من العقد (`validate_sales_df` و `validate_forecast_df`) موجود بالكامل داخل `src/forecasting/schemas.py` ولا يوجد ملف `validator.py` منفصل.

## الحالة الفعلية للتحقق والبيانات (Scope & Verification Honesty)

- **اللوحات الكاملة (`.parquet`) والبيانات الخام:** جميع ملفات `data/raw/` و `data/processed/*.parquet` مستبعدة عبر `.gitignore` وتُسلَّم منفصلاً (مثلاً عبر GitHub Release أو ملفات مشتركة أو إعادة التوليد محلياً). في الـ CI، يتحقق [`tests/test_real_ci_pipeline.py`](tests/test_real_ci_pipeline.py) دائماً (دون تخطّي) من خط أنابيب **Online Retail II الحقيقي** (شريحة 497 صفاً) و **fixture مصطنع حتمي بصيغة M5** (end-to-end synthetic M5-format fixture)، بينما يختبر [`tests/test_real_panel.py`](tests/test_real_panel.py) محلياً لوحة M5 الحقيقية ذات المليونَي صف حين تتوافر (لا يمكن رفع ملفات Kaggle M5 الخام لقيود ترخيص Kaggle).
- **محوّلات الـ ERP ولقطات المخزون (`src/forecasting/erp/` و `SQLiteERPAdapter`):** مُتحقَّق منها حالياً على **جداول وملفات اختبار مصطنعة (synthetic/fixture DataFrames و files)** فقط — لم يتم الاختبار بعد على تصدير فعلي من نظام ERP حي لمورّد أو عميل.
- **تغطية الأعياد الرسمية المصرية (`data/reference/egypt_holidays.csv`):** تغطي السنوات `2014–2016` و `2024–2026` بمصدر `official_decree` (118 صفاً) بالإضافة إلى `2027` للأعياد الثابتة بمصدر `statutory_fixed_projection` (7 صفوف)، مع **فجوات معروفة ومقصودة في `2009–2013` و `2017–2023`** (وكذلك الأعياد الدينية المتحركة لـ `2027`).
- **ترخيص وإسناد بيانات الاختبار:** شريحة [`tests/fixtures/online_retail_real_sample.csv`](tests/fixtures/online_retail_real_sample.csv) مقتطعة بدون تعديل (497 صفاً) من مجموعة بيانات UCI Online Retail II بموجب رخصة **CC BY 4.0** — راجع تفاصيل الإسناد الكاملة في [`tests/fixtures/README.md`](tests/fixtures/README.md).
- **القيود والمكونات المؤجّلة عمداً:** هذا المستودع حالياً **مكتبة تنبؤ وقرارات مخزون Offline-First فقط** (لا يوجد مجلد `/backend` ولا Django/DRF ولا عزل tenants أو RBAC بعد). طبقة الـ API المستهدفة في Sprint 3 هي **Django / DRF** (راجع [`docs/PART_B_DJANGO_HANDOFF.md`](docs/PART_B_DJANGO_HANDOFF.md)). في CI، يُشغّل `ruff` و`mypy` على كامل `src/forecasting/`، بينما تغطي بوابة التغطية (`>= 85%`) وحدات Part A حالياً. جدول البيانات الوصفية `runs` مُنفّذ ضمن مخطط SQLite v4 (`DB_USER_VERSION = 4`).

## إزاي نبدأ (أول ساعتين، مع بعض)

1. **الاستنساخ:** `git clone https://github.com/mohmamed-elashri/syncore-forecasting.git` — والاتنين يشتغلوا على نفس المستودع.
2. **البيئة:** Python 3.11+ ثم `python -m venv .venv` و `.\.venv\Scripts\Activate.ps1` (ويندوز)، وبعدها:
   - لـ Part A أو الـ CI: `pip install -r requirements.txt`
   - للبيئة الكاملة مع حزم ML (Part B / التدريب): `pip install -r requirements-ml.txt` (بيبدأ بـ `-r requirements.txt` عشان الاتنين يشتغلوا بنفس إصدارات `pandas`/`numpy`/`pyarrow` بالظبط).
3. **الملفات:** `.gitignore` و `.cursorrules` و `requirements.txt` و `requirements-ml.txt` جاهزين هنا — مفيش داعي تعملوهم من جديد.
4. **الفروع:** `main` محمي. A يشتغل على `feat/data-*` و B على `feat/ml-*` أو `feat/decision-*`، و PR صغير + مراجعة متبادلة، ومفيش دمج غير بعد `pytest -q` ناجح.
5. **أول ملف مشترك:** `src/forecasting/schemas.py` بيتكتب ويتوقّع من الاتنين، وأول ما يتدمج على `main` الاتنين يقدروا يشتغلوا بالتوازي من غير ما يستنى حد حد.
6. **البيانات:** M5 (شريحة CA_1 و TX_1 لآخر 730 يوم) و Online Retail II بتنزل محلياً في `data/raw/` — مش بتترفع على GitHub أبداً.

## أول أسبوع بالتوازي

- **A:** تحميل وفحص M5 و Online Retail II → `src/forecasting/ingestion/m5.py` → `src/forecasting/schemas.py` (التحقق validation داخل `schemas.py` بدون `validator.py` منفصل) + `src/forecasting/dataset_builder.py` → `src/forecasting/ingestion/online_retail.py` + `tests/test_online_retail_ingestion.py` + `src/forecasting/calendar_features.py`.
- **B:** `backtesting.py` (تقييم Rolling-Origin لأي مجموعة origins غير فارغة + MAE/WAPE/Bias يومي وتراكمي 7 أيام) → `baselines.py` (Seasonal Naive / MA7 / MA14 / MA28) → `features.py` & `features_vec.py` (Direct Multi-Step) + `test_no_leakage.py` → `training.py` (Pooled Global Ridge) + `inference.py` + `cli.py`.

نقطة الالتقاء: لوحة M5 اللي بتعدّي `validate_sales_df` في `src/forecasting/schemas.py` + أول جدول Baselines على نفس نوافذ الاختبار.

## ممنوع يرفع هنا

- أي بيانات أو قواعد بيانات محلية: `data/raw/`, `data/processed/`, `*.parquet`, `*.csv` (عدا `data/reference/egypt_holidays.csv` و `tests/fixtures/online_retail_real_sample.csv`), `*.xlsx`, `*.db`, `*.sqlite`, `*.sqlite3`
- الأوزان والمخرجات: `artifacts/`, `models/`
- `.venv/`, `__pycache__/`
- أي credentials أو `.env` أو نسخ من مستندات الشركة أو كود ERP

الدليل الكامل (Hyper Model V1 Execution Guide) محفوظ عند الفريق ومش جزء من المستودع.
