# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | هندسة السياق وأنماط السياق الطويل

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات القدرة العملية على حساب نقطة التعادل الكمية بين `Long-Context + Prompt Caching` و`Chunked RAG`، ومعالجة ظاهرة `Lost in the Middle`، وتوليد ترويسات `Contextual Retrieval` عبر شريط `respx` مسجّل، وضغط المحادثات دون إبطال بصمة البادئة المجمدة `prefix_sha256`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند اجتياز جميع المؤشرات التالية آلياً في [`tests/test_context_engineering_checkpoint.py`](tests/test_context_engineering_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **دقة حساب `tiktoken` + المسار الاحتياطي** | `tokens > 0` + عزل شبكي آمن | حساب رموز عربية وإنجليزية بترميز `o200k_base` مع نجاح المسار الاحتياطي دون اتصال |
| **حساسية نقطة التعادل (`Break-Even`)** | قرار صحيح لحالتي الطرفين | تفضيل `long_context_cached` لمستند ثابت (`25K`) وتفضيل `chunked_rag` لمجموعة ضخمة (`400K`) مع إرجاع نقطة التقاطع |
| **رصد ومعالجة `Lost in the Middle`** | `edges_vs_middle_drop >= 0.50` ورفع المنتصف | إثبات الهبوط في المنتصف ووضع أعلى دليلين في الطرفين (`index 0` و`index -1`) داخل `<evidence>` |
| **أثر `Contextual Retrieval` عبر `respx`** | `contextual_top1_recall == 1.00` و`lift >= 0.20` | تفوق المقاطع المزوّدة بترويسة سياقية على المقاطع الخام في التفريق بين `SEC-01-C1` و`BILL-02-C1` |
| **ثبات البادئة عند ضغط المحادثة** | `prefix_sha256_before == prefix_sha256_after` و`tokens_saved > 0` | ضغط الدورات القديمة إلى `CompactedHistory` دون تعديل بايت واحد من البادئة المجمدة |
| **مخطط OpenAI الصارم (`strict: true`)** | `additionalProperties: false` و`0 default` | إزالة كافة مفاتيح `default` وإلزام كافة الحقول داخل `required` تكرارياً |
| **زمن التنفيذ دون اتصال** | `< 5s` و`0 warnings` | اجتياز `12` اختباراً حتمياً دون أي استدعاء شبكي خارجي |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — تحليل منحنى التعادل واختيار `TTL` (10 دقائق)
افحص الدالة `analyze_long_context_vs_rag()` في [`examples/context_engineering_lab.py`](examples/context_engineering_lab.py) ونفّذ المقارنتين التاليتين:
1. قارن بين سيناريو مستند سياسات ثابت (`25,000` رمز عند `120 QPH`) وبين أرشيف مؤسسي كبير (`400,000` رمز عند `4` تحديثات في الساعة)، وسجّل `crossover_corpus_tokens`.
2. قارن بين نافذتي `5m` و`1h` في Anthropic عند حركة مرور منخفضة (`6 QPH` وصفر تحديثات) وتأكد أن `1h` يخفض `cache_refreshes_per_hour`.

### المهمة 2 — إعادة ترتيب الأدلة والتفريق بين المقاطع المبتورة (15 دقيقة)
1. شغّل `evaluate_lost_in_the_middle()` و`render_evidence_xml_block()` وتأكد أن أعلى دليل أهمية يحتل `start_edge` وثاني أعلى دليل يحتل `end_edge`، بينما تستقر الأدلة الأقل صلة في `middle_zone`.
2. افحص شريط `respx` في [`examples/fixtures/bilingual_corpus_and_cassette.json`](examples/fixtures/bilingual_corpus_and_cassette.json) ولاحظ كيف يخلط البحث الخام بين `SEC-01-C1` (إلغاء مفاتيح API بعد 14 يوماً) و`BILL-02-C1` (إلغاء الفواتير بعد 14 يوماً) وكيف تحسم الترويسة السياقية النتيجة بنسبة `100%`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الخامس**:
1. عرّف سيناريو `BreakEvenScenario` لقاعدة معرفة ثنائية اللغة بحجم `85,000` رمز وقارن بين ملفي `("anthropic", "5m")` و`("openai", "5m")`.
2. أضف `EvidenceItem` جديداً بأعلى درجة أهمية (`0.99`) وتحقق من تموضعه في الفهرس `0` بعد `reorder_evidence_edges_first()`.
3. أضف دورتي محادثة جديدتين وتأكد أن `compact_conversation_preserving_prefix()` يحفظ تطابق `prefix_sha256` ويحقق توفيراً إيجابياً في عدد الرموز.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء وصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/context_engineering_lab.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_context_engineering_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `12`

- [ ] تشغيل [`examples/context_engineering_lab.py`](examples/context_engineering_lab.py) والتحقق من ظهور شعار الوضع الصريح (`MODE=OFFLINE_VCR_CASSETTE` أو `MODE=LIVE_API`).
- [ ] اجتياز جميع اختبارات [`tests/test_context_engineering_checkpoint.py`](tests/test_context_engineering_checkpoint.py) بنسبة `100%` وبصفر تحذيرات.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) وتشغيل الدفتر دون أخطاء.
- [ ] التأكد من ثبات بصمة `prefix_sha256` قبل وبعد ضغط المحادثات متعددة الدورات.

[العودة إلى صفحة المحطة](README.md)
