# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | مجموعات التقييم واختبارات التراجع

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء وتشغيل منصة تقييم ثنائية اللغة تحسب `Hit@K` و`Recall@K` و`MRR` و`NDCG@K` عبر `numpy`، وتدقق تحيز الموضع والإطالة في `LLM-as-a-Judge` عبر `respx`، وتفرض بوابة تراجع آلية داخل `pytest`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء العتبات التالية آلياً في [`tests/test_evals_checkpoint.py`](tests/test_evals_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **صلاحية المجموعة الذهبية (`JSONL`)** | `12 records (25% abstain)` | تحميل `bilingual_golden_dataset.jsonl` عبر `Pydantic v2` بتغطية `ar` و`en` و`mixed` ورفض السجلات المتناقضة أو ذات الدرجات خارج `0..3` |
| **دقة مقاييس `numpy` المتدرجة** | `approx 1e-6` | مطابقة معادلة `NDCG@K` الرياضية بدقة وحماية الحساب من تضخيم المعرفات المكررة |
| **التأكيدات الحتمية المجانية** | `5 checks / case` | رصد أخطاء صلاحية المخطط، ومطابقة الحقول الدقيقة، وقرار الامتناع، وسقف الكمون، وسقف الكلفة |
| **تخفيف تحيز الموضع (`Position-Swap`)** | `100% detected` | الحفاظ على الفائز المتسق عبر `(A, B)` و`(B, A)`، ورصد التناقض في `PAIR-POSBIAS-02` مع خفض النتيجة إلى `tie` ووسم `position_biased=True` |
| **تدقيق تحيز الإطالة (`Verbosity Audit`)** | `calibrated vs biased` | التمييز الواضح بين المحكّم المعاير الذي ينصر الإجابة الموجزة الصحيحة والمحكّم المنحاز للإطالة الخاطئة |
| **بوابة التراجع (`CI Gate`)** | `Promote v2 / Block v3` | تمرير `v2_candidate_improved` وحظر `v3_candidate_regressed` وأي مرشح يخترق سقف `p95` أو الكلفة |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — فحص المجموعة الذهبية ومقاييس الترتيب المتدرج (10 دقائق)
افحص [`examples/fixtures/bilingual_golden_dataset.jsonl`](examples/fixtures/bilingual_golden_dataset.jsonl) و[`examples/rag_eval_harness.py`](examples/rag_eval_harness.py) وتأكد من فهمك الدقيق لما يلي:
1. كيف يفرق `NDCG@3` بين استرجاع `[KB-06, KB-02, KB-08]` بدرجات `(3, 2, 1)` وبين `[KB-08, KB-02, KB-06]` بدرجات `(1, 2, 3)` رغم تساوي `Hit@3 = 1.0` و`Recall@3 = 1.0`؟
2. لماذا تزيل دالة `_deduplicate_top_k()` التكرار قبل حساب `DCG@K`؟
3. كيف تجمع دالة `evaluate_run()` بين التأكيدات البرمجية الحتمية وحساب `np.percentile(latencies, 95)`؟

### المهمة 2 — تدقيق تحيزات `LLM-as-a-Judge` وبوابة التراجع (15 دقيقة)
راجع الحالات الأربع المسجلة في [`examples/fixtures/recorded_judge_cassette.json`](examples/fixtures/recorded_judge_cassette.json) ثم تحقق من اجتياز الاختبارات لكل حالة:

| الحالة الاختبارية | المعرف في الشريط | السلوك المطلوب |
| :--- | :--- | :--- |
| **1. حكم متسق عبر التبديل** | `PAIR-CONSISTENT-01` | فوز المرشح `B` في كل من تمريرة `(A, B)` وتمريرة `(B, A)` مع `position_biased == False` |
| **2. كشف تحيز الموضع الأول** | `PAIR-POSBIAS-02` | اختيار المحكّم للخيار الأول في التمريرتين ← رصد `position_biased == True` وخفض القرار إلى `final_winner == "tie"` |
| **3. محكّم معاير ضد الإطالة** | `PAIR-VERBOSE-CALIBRATED-03` | تفوق الإجابة الموجزة الدقيقة على الإجابة المطوّلة ذات الرقم الخاطئ (`verbosity_biased == False`) |
| **4. كشف محكّم منحاز للإطالة** | `PAIR-VERBOSE-BIASED-04` | انخداع المحكّم بطول الصياغة رغم خطأ نسبة `SLA` ← رصد `verbosity_biased == True` |
| **5. حظر التراجع والكمون** | `v3_candidate_regressed` | رفض الدمج عبر `evaluate_regression_gate()` مع سرد جميع الانتهاكات بدقة |

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. أضف سجلّين جديدين إلى قائمة `records` داخل الدفتر: سجل استرجاع متعدد المصادر (`EV-13`) بدرجات صلة متدرجة (`3` و`2`)، وسجل امتناع إلزامي جديد (`EV-14` مع `must_abstain=True`).
2. ابنِ سياسة تراجع أكثر تشدداً (`RegressionPolicy`) تفرض `min_recall_at_k=0.90` و`max_mrr_drop=0.01` و`max_p95_latency_ms=900.0`.
3. اختبر السياسة الجديدة على مرشح يخرق `max_p95_latency_ms` وتأكد أن `evaluate_regression_gate()` يعيد `passed=False` مع سبب الرفض الواضح.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتيازها بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/rag_eval_harness.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_evals_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `04`

- [ ] تشغيل [`examples/rag_eval_harness.py`](examples/rag_eval_harness.py) والتحقق من ظهور شعار `MODE=OFFLINE_VCR_CASSETTE` (أو `MODE=LIVE_API` عند ضبط المفتاح).
- [ ] اجتياز جميع اختبارات [`tests/test_evals_checkpoint.py`](tests/test_evals_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من حساسية `NDCG@K` وتشديد `RegressionPolicy`.
- [ ] التأكد من تغطية حالات `must_abstain=True` وتدقيق تحيز الموضع والإطالة قبل اعتماد أي محكّم لغوي في `CI`.

[العودة إلى صفحة المحطة](README.md)
