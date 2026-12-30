[فهرس المسار](../../README.md) · [المستوى المتقدم](../README.md) · [المحطة السابقة: المتانة والعدالة في النماذج](../15-robustness-and-fairness/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المحترف](../../level-4-professional/README.md)

---

# مشروع المستوى المتقدم — `Forecasting or recommendation benchmark` | مشروع معياري للتنبؤ أو التوصية

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`02-machine-learning`) — مشروع المستوى المتقدم (`Level 3 Capstone`) |
| **الوقت الواقعي** | **840 دقيقة (`14 ساعة`)** (`240 د` بناء مسار التنبؤ متعدد السلاسل `8 × 210` بميزات سببية `shift(horizon)` وتقييم `Hyndman MASE` و`sMAPE` وفترات عدم اليقين `MAPIE v1 CQR` + `240 د` بناء مسار التوصية ذي المرحلتين `200 × 100` عبر `Sparse Item-CF` و`Implicit ALS` ثم `LGBMRanker` وحل البداية الباردة + `180 د` عقد التقرير الصارم `Pydantic v2` (`L3BenchmarkReport`) وواجهة الطرفية + `180 د` اختبارات `pytest` وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | `CPU` محلي (حزمة `Python` معيارية عبر `starter/pyproject.toml` مع اختبارات `pytest` حتمية) |
| **المتطلبات السابقة** | إكمال محطات المستوى المتقدم (`10b` إلى `15`) |
| **الحزم الفعلية** | `numpy>=1.26`، `pandas>=2.2`، `scipy>=1.13`، `scikit-learn>=1.5`، `lightgbm>=4.5`، `mapie>=1.0`، `pydantic>=2.9` |
| **الشهادة المقترحة** | [AWS Certified Machine Learning Engineer – Associate (MLA-C01)](https://aws.amazon.com/certification/certified-machine-learning-engineer-associate/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/l3_benchmark_pkg/`](starter/l3_benchmark_pkg/__init__.py) · [`starter/l3_benchmark_pkg/run_l3_benchmark.py`](starter/l3_benchmark_pkg/run_l3_benchmark.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

تختلف أنظمة **التنبؤ الزمني متعدد السلاسل (`Multi-Series Demand Forecasting`)** و**التوصية الضمنية ذات المرحلتين (`Two-Stage Implicit Recommendation`)** جذرياً عن المسائل الجدولية المستقلة؛ فأي تقسيم عشوائي (`train_test_split`) يُسرّب المستقبل إلى الماضي، وأي مقارنة مع خطوط أساس غير منضبطة تُنتج ثقة زائفة تنهار فور النشر الإنتاجي.

يجمع هذا المشروع الختامي مهارات المستوى المتقدم (`10b` التنبؤ التوافقي `CQR`، و`11` التنبؤ الزمني `Hyndman MASE`، و`12` التوصية ذات المرحلتين `Sparse CF + ALS + LGBMRanker`) في حزمة معيارية متعددة الملفات (`l3_benchmark_pkg`) تُصدر تقريراً موحّداً محكوم المخطط عبر `Pydantic v2` (`L3BenchmarkReport`):

1. **مسار التنبؤ الزمني (`forecasting_bench.py`):** لوحة طلب يومي متعددة السلاسل (`8` سلاسل × `210` يوماً = `1,680` صفاً) تتضمن اتجاهاً وموسمية أسبوعية وسنوية وحملات ترويجية وعطلات معروفة مسبقاً وضوضاء متغيرة التباين، مع نموذج **`Global LightGBM` (`LGBMRegressor(n_jobs=1, verbose=-1)`)** بميزات سببية صارمة (`shift(horizon)`) وتدقيق آلي لانعدام تسرّب المستقبل (`+10,000` على المستقبل -> `max_abs_leakage_diff == 0.0`)، وتقييم متدحرج عبر الزمن بمقياس **`Hyndman MASE`** الحقيقي و`sMAPE` مقابل `SeasonalNaive`، بالإضافة إلى فترات تنبؤ توافقية مضمونة عبر **`MAPIE v1` (`ConformalizedQuantileRegressor`)** مقسّمة زمنياً دون تسرّب!
2. **مسار التوصية ذي المرحلتين (`recsys_bench.py`):** سجل تفاعلات ضمنية متناثر (`200` مستخدماً × `100` عنصر بتوزيع شعبية `Zipf` ومستخدمين وعناصر باردة محجوزة) بتقسيم زمني صارم لكل مستخدم (`Per-User Chronological Holdout`) دون تداخل مع العناصر المشاهدة:
   - **المرحلة الأولى (`Retrieval`):** خط أساس الشعبية مقابل **`Item-Item Cosine CF` (`scipy.sparse`)** و**`Implicit ALS`** الموزون.
   - **المرحلة الثانية (`Reranking`):** **`LGBMRanker(objective="lambdarank", n_jobs=1, verbose=-1)`** مدرّب على تقسيم زمني داخلي خالٍ من التسرّب، يُحقق قفزة واضحة في `NDCG@K` وتغطية الكتالوج (`Catalog Coverage`) وخفض تحيز الشعبية (`Exposure Gini` و`ARP`).
   - **مسار البداية الباردة (`Cold-Start Fallback`):** توليد توصيات غير فارغة صالحة للمستخدمين غير المرئيين وإظهار العناصر الحديثة ذات التفاعل الصفري.
3. **المُشغّل الموحّد وتقرير العقد الصارم (`run_l3_benchmark.py`):** واجهة طرفية موحّدة (`--seed` و`--json`) تُصدر `L3BenchmarkReport` بعقد `ConfigDict(extra="forbid")` وتتحقق آلياً من جميع بوابات القبول.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **التنبؤ متعدد السلاسل** | **نموذج عالمي واحد (`Global LightGBM`) بميزات `shift(horizon)` + `Fourier` + `CQR` (`MAPIE v1`)** | استخدم `ETS` / `AutoARIMA` عند وجود سلسلة واحدة قصيرة جداً لا تشارك أنماطاً مع سلاسل أخرى | استخدام إزاحات `lag_1` لتنبؤ متعدد الخطوات (`h=14`) دون تدوير سببي أو استخدام `RelMAE` بدلاً من `Hyndman MASE` |
| **عدم اليقين الزمني** | **معايرة `ConformalizedQuantileRegressor` على نافذة زمنية سابقة مباشرة لأفق الاختبار** | أضف تحديثاً متكيفاً (`Adaptive Conformal Inference`) عند تغير سريع في نظام التوزيع | معايرة الفواصل التوافقية بخلط عشوائي عبر الزمن مما يكسر التسلسل الزمني |
| **هندسة التوصية الإنتاجية** | **استرجاع سريع (`Sparse Item-CF` + `Implicit ALS`) ثم إعادة ترتيب (`LGBMRanker`) + بديل `Cold-Start`** | أضف `Two-Tower ANN` (`FAISS`) عند تجاوز الكتالوج `100,000` عنصر | تشغيل `LGBMRanker` مباشرة على كامل الكتالوج لكل طلب أو تقييم التوصية بتقسيم عشوائي غير زمني |
| **تقييم جودة التوصية** | **مصفوفة متوازنة: `Recall@K` + `NDCG@K` + `Catalog Coverage` + `Exposure Gini` + `Cold-Start`** | أضف مقاييس الأعمال النهائية (`CTR` / `GMV` / `Long-Tail Lift`) في تجارب `A/B` | تحسين `NDCG@K` على حساب تضخيم شعبية العناصر السائدة وتجاهل العناصر الجديدة تماماً |

> **متى لا تحتاج نموذجاً عالمياً أو توصية من مرحلتين؟**
> لا تبنِ نموذج `Global LightGBM` مع ميزات متقدمة عندما تكون لديك `1–3` سلاسل قصيرة ذات نمط موسمي مستقر فقط؛ فالنموذج المحلي البسيط (`SeasonalNaive` / `Holt-Winters`) أسرع وأسهل تدقيقاً. وبالمثل لا تبنِ معمارية توصية من مرحلتين إذا كان الكتالوج صغيراً جداً (`< 50` عنصراً) أو كانت التفاعلات نادرة للغاية؛ فمرشّح محتوى/فئة بسيط مع شعبية متلاشية زمنياً سيتفوق بأقل تكلفة هندسية.

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    FC["1. forecasting_bench.py<br/>8 سلاسل × 210 يوماً<br/>shift(horizon) + Rolling-Origin"] --> FCM["Global LightGBM vs SeasonalNaive<br/>Hyndman MASE · sMAPE · MAPIE v1 CQR"]
    RC["2. recsys_bench.py<br/>200 مستخدم × 100 عنصر<br/>Per-User Chronological Split"] --> RCM["Stage-1 Sparse Item-CF + Implicit ALS<br/>Stage-2 LGBMRanker + Cold-Start"]
    FCM --> REP["3. run_l3_benchmark.py<br/>Pydantic v2 L3BenchmarkReport<br/>All Acceptance Gates Verified"]
    RCM --> REP
```

### المعادلات الحاكمة للتنبؤ والتوافق والتوصية

1. **مقياس `Hyndman MASE` الحقيقي (المعيّر على خطأ التدريب داخل العينة لموسمية $m=7$):**

$$\text{MASE} = \frac{\frac{1}{H}\sum_{h=1}^{H} \left| y_{T+h} - \hat{y}_{T+h} \right|}{\frac{1}{T - m}\sum_{t=m+1}^{T} \left| y_t - y_{t-m} \right|}$$

2. **فترة التنبؤ التوافقي الكمّي (`CQR`) عند مستوى ثقة $1 - \alpha$:**

$$E_i = \max\!\bigl(\hat{q}_{\alpha/2}(x_i) - y_i,\; y_i - \hat{q}_{1-\alpha/2}(x_i)\bigr), \qquad \mathcal{C}(x) = \left[\hat{q}_{\alpha/2}(x) - Q_{1-\alpha}(E_{\text{cal}}),\; \hat{q}_{1-\alpha/2}(x) + Q_{1-\alpha}(E_{\text{cal}})\right]$$

3. **جودة الترتيب المخفّضة (`NDCG@K`) ومؤشر تركّز الشعبية (`Exposure Gini`):**

$$\text{NDCG}@K = \frac{1}{\text{IDCG}@K}\sum_{r=1}^{K} \frac{\mathbb{I}(i_r \in \mathcal{R}_u)}{\log_2(r + 1)}, \qquad G = \frac{2\sum_{j=1}^{M} j\, e_{(j)}}{M \sum_{j=1}^{M} e_{(j)}} - \frac{M + 1}{M}$$

---

## 3. أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب المستقبل في ميزات السلاسل الزمنية** | هبوط خيالي في `MASE` إلى `< 0.15` ثم فشل في الإنتاج | حساب متوسطات متحركة أو `lag_1` دون إزاحة `shift(horizon)` | تشغيل اختبار اضطراب المستقبل (`+10,000`) والتحقق من `max_abs_leakage_diff == 0.0` |
| **2. تسرّب زمني في تدريب `LGBMRanker`** | تفوّق زائف للمرحلة الثانية يختفي بعد الإطلاق | تدريب `Stage-1` و`Stage-2` على نفس التفاعلات دون تقسيم داخلي | استخدام تقسيم زمني داخلي معزول لتدريب `LGBMRanker` وحجب العناصر المشاهدة |
| **3. تجاهل البداية الباردة (`Cold-Start`)** | قوائم توصية فارغة أو فشل استعلام للمستخدمين والمنتجات الجديدة | الاعتماد الحصري على مصفوفة التفاعل في `CF` و`ALS` | بناء مسار بديل بالمحتوى والفئة والحداثة (`recommend_cold_start_fallback`) |
| **4. تقاطع الفواصل الكمّية أو تضيقها المفرط** | تغطية تجريبية أقل بكثير من `80%` أثناء الحملات الترويجية | الاكتفاء بكميات شجرية غير معايرة دون `CQR` | معايرة الكميات عبر `MAPIE v1 ConformalizedQuantileRegressor` على نافذة زمنية مستقلة |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة معيارية متعددة الملفات جاهزة للتشغيل والتوسيع:
- [`starter/README.md`](starter/README.md) — تعليمات التشغيل السريع وهيكلة الحزمة.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف الحزمة وتبعياتها ومجموعة التطوير `dev` (`PEP 735`).
- [`starter/l3_benchmark_pkg/forecasting_bench.py`](starter/l3_benchmark_pkg/forecasting_bench.py) — لوحة الطلب (`8 × 210`) وتدقيق التسرب و`Global LightGBM` و`Hyndman MASE` و`MAPIE v1 CQR`.
- [`starter/l3_benchmark_pkg/recsys_bench.py`](starter/l3_benchmark_pkg/recsys_bench.py) — سجل التفاعل الضمني (`200 × 100`) و`Sparse Item-CF` و`Implicit ALS` و`LGBMRanker` وبديل البداية الباردة.
- [`starter/l3_benchmark_pkg/run_l3_benchmark.py`](starter/l3_benchmark_pkg/run_l3_benchmark.py) — المشغّل الموحّد من الطرفية وإصدار `L3BenchmarkReport`.

```bash
# التشغيل الكامل للمنصة المعيارية المزدوجة وإصدار L3BenchmarkReport
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 starter/l3_benchmark_pkg/run_l3_benchmark.py

# تصدير التقرير الكامل بصيغة JSON للتحقق الآلي
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 starter/l3_benchmark_pkg/run_l3_benchmark.py --json

# تشغيل حزمة اختبارات القبول الكاملة
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **صحة التقسيم ومنع التسرّب الزمني في المسارين** | 25% | `zero_leakage_verified == True` و`temporal_leakage_violations == 0` و`seen_mask_violations == 0` |
| **التنبؤ العالمي و`Hyndman MASE` وفترات `MAPIE CQR`** | 25% | تفوّق `Global LightGBM` على `SeasonalNaive` (`MASE < 0.70`) وتغطية `CQR` سليمة دون تقاطع |
| **توصية المرحلتين ورفع `NDCG@K` وتغطية الكتالوج والبداية الباردة** | 25% | قفزة `Stage2_LGBMRanker` في `NDCG@K` فوق الشعبية والمرحلة الأولى وتوصيات صالحة للحالات الباردة |
| **هيكلة الحزمة وعقد `Pydantic v2` واجتياز `pytest`** | 25% | صلاحية `L3BenchmarkReport` عبر `CLI` واجتياز [`tests/test_capstone.py`](tests/test_capstone.py) بنسبة `100%` |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [AWS Certified Machine Learning Engineer – Associate (MLA-C01)](https://aws.amazon.com/certification/certified-machine-learning-engineer-associate/) — الشهادة المهنية الموصى بها بعد إتمام المستوى المتقدم؛ تغطي إعداد البيانات وهندسة النماذج ونشرها ومراقبتها على AWS.
- [Forecasting: Principles and Practice (FPP3) — Evaluating Forecast Accuracy](https://otexts.com/fpp3/accuracy.html) — المرجع القياسي لاشتقاق `Hyndman MASE` و`sMAPE` والتقييم المتدحرج عبر الزمن.
- [MAPIE Official Documentation — Conformal Prediction](https://mapie.readthedocs.io/en/stable/) — التوثيق الرسمي لمكتبة `MAPIE v1` و`ConformalizedQuantileRegressor` لفترات عدم اليقين المضمونة.
- [LightGBM API Reference — LGBMRanker](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html) — التوثيق الرسمي لتعلّم الترتيب (`LambdaRank`) في المرحلة الثانية من أنظمة التوصية.
- [SciPy Reference — Sparse Matrices (`scipy.sparse`)](https://docs.scipy.org/doc/scipy/reference/sparse.html) — بناء مصفوفات التفاعل الضمني والتشابه الجيبي عالية الكفاءة.

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع الاختبارات في [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات.
- [ ] نشر حزمة `l3_benchmark_pkg` على GitHub مع تقرير `L3BenchmarkReport` وتحليل التنبؤ الزمني و`CQR` وتوصية المرحلتين.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

[فهرس المسار](../../README.md) · [المستوى المتقدم](../README.md) · [المستوى التالي: المحترف](../../level-4-professional/README.md)
