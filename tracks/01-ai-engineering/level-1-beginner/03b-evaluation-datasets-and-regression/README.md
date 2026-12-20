[المحطة السابقة: هندسة الأوامر والمخرجات المهيكلة](../03-prompt-design-and-structured-output/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تجربة مستخدم الذكاء الاصطناعي ومعالجة الأخطاء](../04-ai-ux-and-error-handling/README.md)

# مجموعات التقييم واختبارات التراجع (`Evaluation Datasets & Regression Gates`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/03b-evaluation-datasets-and-regression/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` قراءة وقرارات معمارية + `55 د` بناء وتجربة Colab + `30 د` تدقيق تحيز المحكّم وبوابة التراجع + `35 د` واجب واختبار `pytest`) |
| **المتطلبات السابقة** | هندسة الأوامر والمخرجات المهيكلة (`03-prompt-design-and-structured-output`) |
| **الحزم الفعلية** | `pydantic>=2.9`، `numpy>=2.0`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rag_eval_harness.py`](examples/rag_eval_harness.py) · [`examples/fixtures/bilingual_golden_dataset.jsonl`](examples/fixtures/bilingual_golden_dataset.jsonl) · [`examples/fixtures/recorded_judge_cassette.json`](examples/fixtures/recorded_judge_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_evals_checkpoint.py`](tests/test_evals_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

لماذا نضع التقييم ومجموعات الاختبار الذهبية هنا في المستوى المبتدئ مباشرة بعد المخرجات المهيكلة، قبل الانتقال إلى الواجهات والوكلاء وخطوط **RAG**؟ لأن تطوير تطبيقات الذكاء الاصطناعي دون بوابة تقييم آلية (`Eval Harness`) يؤدي إلى ظاهرتين مدمرتين في الإنتاج:

1. **التراجع الصامت (`Silent Regression`):** تعديل سطر واحد في الأمر الهندسي أو ترقية نسخة النموذج لإصلاح تذكرة عميل واحدة قد يخفض جودة الاسترجاع أو يكسر الامتناع في `5` حالات أخرى دون أن ينتبه أحد إذا كان التحقق يقتصر على `"الفحص بالعين"` (`Vibe Checking`).
2. **المحكّم اللغوي المنحاز (`Biased LLM-as-a-Judge`):** عند الاعتماد على نموذج لغوي آخر لتقييم الإجابات، يقع المحكّم غير المعاير في **تحيز الموضع (`Position Bias`)** (تفضيل الإجابة المعروضة أولاً أياً كانت) و**تحيز الإطالة (`Verbosity Bias`)** (تفضيل إجابة طويلة مليئة بالحشو وخاطئة رقمياً على إجابة موجزة وصحيحة).

بنهاية هذه المحطة ستبني وتختبر منصة تقييم وبوابة تراجع متكاملة تقوم بما يلي:
- تقرأ وتتحقق صارماً عبر `Pydantic v2` من مجموعة تقييم ذهبية ثنائية اللغة بصيغة `JSONL` ([`examples/fixtures/bilingual_golden_dataset.jsonl`](examples/fixtures/bilingual_golden_dataset.jsonl)) تضم `12` حالة عربية وإنجليزية ومختلطة تشمل درجات صلة متدرجة (`0..3`) وحالات امتناع إلزامية (`must_abstain=true` بنسبة `25%`).
- تطبق أولاً **تأكيدات برمجية حتمية (`Deterministic Code-Based Assertions`)** بصفر كلفة: صلاحية المخطط، ومطابقة الحقول المهيكلة، ودقة الامتناع، وسقف الكمون `p95`، وسقف التكلفة.
- تحسب مقاييس الاسترجاع والترتيب الفعلية باستخدام `numpy`: `Hit@K`، و`Recall@K`، و`MRR`، ومقياس الصلة المتدرجة **`NDCG@K`** مع الحماية من تضخيم النتائج بتكرار المعرفات.
- تشغّل محكّماً لغوياً معايراً (`RubricLLMJudge`) عبر `httpx` و`respx` يطبق **تبديل الموضع الثنائي (`Position-Swap Mitigation`)** بين `(A, B)` و`(B, A)` و**تدقيق تحيز الإطالة (`Verbosity Bias Audit`)**.
- تفحص كل إصدار مرشح عبر **بوابة تراجع آلية (`evaluate_regression_gate`)** قابلة للتشغيل داخل `pytest` و`Promptfoo` في مسار التكامل المستمر (`CI`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

قبل نشر أي تعديل على الأوامر أو النماذج أو المسترجع، اعتمد هذا الهرم الإنتاجي المتدرج:

| طبقة التقييم | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تنسيق المجموعة الذهبية** | ملف `JSONL` تحت التحكم بالإصدارات (`Git`) مع تحقق `Pydantic v2` وشريحة `15%–25%` حالات `must_abstain` | مستودع بيانات منفصل (`DVC` / `Parquet`) إذا تجاوزت الحالات `10,000` سجل مع مرفقات متعددة الوسائط | حفظ حالات التقييم في جداول مؤقتة غير مرقمة أو إهمال حالات الامتناع خارج النطاق |
| **الطبقة الأولى: تأكيدات برمجية** | فحوص `pytest` حتمية (صلاحية `Schema`، ومطابقة الحقول الدقيقة، والامتناع، وسقف الكمون والكلفة) عند كل `Pull Request` | `Promptfoo` لتشغيل مصفوفة مقارنات متعددة النماذج والأوامر بتقرير موحد داخل `CI` | إرسال كل اختبار بسيط إلى نموذج محكّم مكلف بينما يمكن فحصه ببرمجة حتمية |
| **مقاييس الترتيب والاسترجاع** | حساب `MRR` و`NDCG@K` المتدرج عبر `numpy` (مع إزالة التكرار) لالتقاط جودة الترتيب الفعلي | الاكتفاء بمقياس `Recall@K` فقط عندما تكون جميع الوثائق المسترجعة متساوية الأهمية وغير متدرجة | الاعتماد على `Hit@K` وحده لأنه يخفي تراجع الوثيقة الأهم من المركز `1` إلى المركز `3` |
| **الطبقة الثانية: محكّم لغوي** | `LLM-as-a-Judge` بمقياس تقييم صارم (`Rubric` من `1–5`) + تبديل الموضع `(A, B)` مقابل `(B, A)` + معايرة ضد حكم بشري | مراجعة بشرية كاملة (`Human Annotation`) في المجالات الطبية والقانونية عالية المخاطر | قبول حكم `LLM-as-a-Judge` من تمريرة واحدة بلا تبديل موضع أو تدقيق تحيز الإطالة |
| **بوابة الدمج (`CI Gate`)** | دالة سياسة تراجع صريحة (`RegressionPolicy`) تمنع الدمج عند هبوط `MRR` أو `NDCG@K` أو كسر الأمان والامتناع | تدرج عبر بوابة تحذير (`Soft Gate`) أسبوعاً واحداً فقط أثناء جمع أول `50` حالة ذهبية | السماح بالنشر اليدوي بناءً على تحسن مثالين جديدين مع تجاهل تراجع بقية الحالات |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُشغّل **محكّماً لغوياً (`LLM-as-a-Judge`)** على خاصية يمكن حسمها بفحص برمجي حتمي (`Deterministic Assertion`) — مثل مطابقة `JSON Schema`، أو استخراج رمز خطأ دقيق (`ERR_409`)، أو التحقق من `category == "security"`، أو فحص عدم تسرب رقم خاطئ. المحكّم اللغوي أبطأ، وأكثر كلفة، ويحمل تبايناً إحصائياً وتحيزات موضع وإطالة؛ لذلك احصره في الأبعاد الدلالية المفتوحة (مثل اكتمال الصياغة، ونبرة الرد، وجودة التلخيص) بعد اجتياز طبقة التأكيدات الحتمية أولاً. وبالمثل، لا تستثمر أياماً في بناء مجموعة ذهبية من `500` حالة قبل أن تختبر الفكرة الأولية على `12–25` حالة واقعية مشتقة من أخطاء مستخدمين فعليين.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    GOLD["Golden JSONL Dataset (12+ Bilingual Cases)"] --> RUN["Candidate Run (v1 vs v2)"]
    RUN --> DET["Layer 1: Deterministic Assertions (Schema, Fields, Abstain, p95, Cost)"]
    RUN --> RET["Layer 2: NumPy Retrieval Metrics (Hit@K, Recall@K, MRR, NDCG@K)"]
    RUN --> JDG["Layer 3: Rubric LLM-as-a-Judge (Position-Swap AB/BA + Verbosity Audit)"]
    DET --> GATE{"CI Regression Gate (Policy Thresholds)"}
    RET --> GATE
    JDG --> GATE
    GATE -- "All Pass" --> PROMOTE["Promote Candidate Build"]
    GATE -- "Violation" --> BLOCK["Block Merge + Report Deltas"]
```

### 1. مقاييس الاسترجاع والترتيب (`Hit@K`، و`Recall@K`، و`MRR`)

لمجموعة استعلامات داخل النطاق عددها $N$، ومع قائمة المستندات المسترجعة غير المكررة $R_q^{@K}$ والمستندات المرجعية $E_q$:

$$\text{Hit@}K = \frac{1}{N}\sum_{q=1}^{N} \mathbb{I}\!\left(|R_q^{@K} \cap E_q| > 0\right), \qquad \text{Recall@}K = \frac{1}{N}\sum_{q=1}^{N} \frac{|R_q^{@K} \cap E_q|}{|E_q|}$$

$$\text{MRR} = \frac{1}{N}\sum_{q=1}^{N} \frac{1}{\text{rank}_q}$$

حيث $\text{rank}_q \in \{1, \dots, K\}$ هي أول رتبة يظهر عندها مستند صحيح داخل $R_q^{@K}$ (وتُحسب $0$ إذا لم يظهر أي مستند صحيح أو امتنع النظام خطأً).

### 2. الكسب التراكمي المخصوم المطبّع (`NDCG@K`)

عندما تتفاوت أهمية الوثائق (درجة `3` للمصدر الأساسي، و`2` للمصدر المساند، و`1` للسياق الجزئي، و`0` لغير ذي الصلة)، يقيس `NDCG@K` جودة الترتيب المتدرج مقارنة بالترتيب المثالي (`IDCG@K`):

$$\text{DCG@}K = \sum_{i=1}^{K} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \qquad \text{NDCG@}K = \frac{\text{DCG@}K}{\text{IDCG@}K} \in [0, 1]$$

انخفاض `NDCG@K` حتى مع ثبات `Hit@K = 1.0` يكشف فوراً أن الوثيقة الأعلى صلة (`grade=3`) تراجعت إلى المركز الثاني أو الثالث مما يرفع احتمال تشتت النموذج اللغوي.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تحيز الموضع في المحكّم اللغوي** | النموذج المرشح يفوز عند وضعه أولاً (`Option A`) ويخسر عند تبديله إلى (`Option B`) | ميل طبيعي لدى النماذج اللغوية لتفضيل الخيار الأول في المقارنات الزوجية | تنفيذ تمريرتين متعاكستين `(A, B)` و`(B, A)` في `evaluate_with_position_swap()` وخفض النتيجة المتناقضة إلى `tie` مع وسم `position_biased=True` |
| **2. تحيز الإطالة (`Verbosity Bias`)** | إجابة طويلة من `80` كلمة تحوي رقماً خاطئاً (`60` يوماً) تهزم إجابة دقيقة من `18` كلمة (`30` يوماً) | خلط المحكّم بين طول الشرح وجودته المعلوماتية | فرض قاعدة ترجيح الدقة الرقمية في موجه المحكّم + تشغيل اختبار `audit_verbosity_bias()` الدوري قبل اعتماد أي محكّم جديد |
| **3. ثبات `Hit@3` مع تدهور جودة الإجابات** | `Hit@3` يبقى `1.00` بينما يشتكي المستخدمون من بطء وضعف إجابات التوليد | تراجع المستند الرئيسي من الرتبة `1` إلى الرتبة `3` لا يظهر في `Hit@3` الثنائي | تتبع `MRR` و`NDCG@K` المتدرج في بوابة التراجع لمنع أي هبوط خفي في ترتيب المصادر |
| **4. إغفال شريحة الامتناع في المجموعة الذهبية** | قفز `Recall@3` إلى `0.98` مع ارتفاع الهلوسة على الأسئلة خارج النطاق في الإنتاج | احتواء مجموعة التقييم على أسئلة داخل النطاق فقط بلا حالات `must_abstain=True` | تخصيص `15%–25%` من ملف `JSONL` الذهبي لحالات `must_abstain=True` مع حد أدنى صارم (`min_abstention_accuracy = 1.0`) في البوابة |
| **5. تضخيم `NDCG@K` بمعرفات مكررة** | درجة `NDCG@3` تتجاوز `1.0` أو تخفي غياب وثيقة ثانية مطلوبة | حساب الكسب التراكمي على قائمة مسترجعة تحوي `["KB-02", "KB-02", "KB-02"]` دون إزالة التكرار | إزالة التكرار مع حفظ الترتيب (`_deduplicate_top_k`) قبل حساب جميع مقاييس الاسترجاع |
| **6. تجاهل انفجار الكمون والتكلفة** | الإصدار `v2` يرفع `MRR` بنسبة `0.01` لكنه يضاعف الكمون `p95` والتكلفة ثلاث مرات | بوابة التراجع تراقب الدقة فقط وتغفل قيود التشغيل الإنتاجية | إدراج `max_p95_latency_ms` و`max_mean_cost_usd` كشروط حظر إلزامية داخل `RegressionPolicy` |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل الكود في [`examples/rag_eval_harness.py`](examples/rag_eval_harness.py) بوضعين واضحين عبر مسار `httpx` نفسه:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` عبر `resolve_api_key()` (من `google.colab.userdata` في Colab أولاً ثم متغيرات البيئة) لاستدعاء محكّم `OpenAI Responses API` بمخطط `RubricJudgeVerdict` الصارم.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يحمّل المجموعة الذهبية [`examples/fixtures/bilingual_golden_dataset.jsonl`](examples/fixtures/bilingual_golden_dataset.jsonl) ويركّب شريط أحكام المحكّم المسجل ([`examples/fixtures/recorded_judge_cassette.json`](examples/fixtures/recorded_judge_cassette.json)) عبر `respx` فوق `httpx` لتشغيل كامل الاختبارات حتمياً في `CI` دون اتصال شبكي.

```bash
# تشغيل منصة التقييم وتدقيق تحيزات المحكّم وبوابة التراجع محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/rag_eval_harness.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_evals_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **القراءة والقرارات المعمارية (30 دقيقة):** استيعاب هرم التقييم (تأكيدات برمجية أولاً ثم مقاييس الترتيب ثم المحكّم المعاير)، ومعادلة `NDCG@K`، وأنماط التحيز والأعطال الستة.
2. **البناء والتشغيل في Colab (55 دقيقة):** تنفيذ خلايا [`notebook.ipynb`](notebook.ipynb) لتحليل `12` حالة ثنائية اللغة وحساب `Hit@K` و`Recall@K` و`MRR` و`NDCG@K` عبر `numpy`.
3. **تدقيق المحكّم وبوابة التراجع (30 دقيقة):** تجربة تمريرتي تبديل الموضع `(A, B)` و`(B, A)`، وكشف تحيز الإطالة، ورؤية حظر الإصدار المتراجع `v3` في بوابة CI.
4. **بوابة إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` ومهام [`assignment.md`](assignment.md) واجتياز حزمة `pytest` كاملة.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وتوثيق رسمي
- [Promptfoo — Automated LLM Evaluation & Regression Docs](https://www.promptfoo.dev/docs/intro/) — الدليل العملي لبناء مجموعات تقييم ومقارنة الأوامر والنماذج وتشغيل بوابات التراجع في `CI`.
- [Evidently AI — Complete Guide to LLM-as-a-Judge](https://www.evidentlyai.com/llm-guide/llm-as-a-judge) — مرجع مفصّل لتصميم مقاييس التحكيم (`Rubrics`) ومعالجة تحيز الموضع والإطالة.
- [Evidently AI — Complete Guide to RAG Evaluation](https://www.evidentlyai.com/llm-guide/rag-evaluation) — شرح منهجي لمقاييس الاسترجاع والترتيب (`Hit@K`، و`MRR`، و`NDCG@K`) وتقييم التوليد.
- [Claude Platform Docs — Develop Tests & Evaluations](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests) — منهجية تصميم حالات اختبار ذهبية عالية التغطية واختيار المقيّمين المناسبين.
- [OpenAI API — Graders Guide](https://developers.openai.com/api/docs/guides/graders) — التوثيق الرسمي لبناء مقيّمات برمجية حتمية ومقيّمات نموذجية (`Model Graders`).
- [pytest Documentation](https://docs.pytest.org/en/stable/) — المرجع الرسمي لكتابة حزم اختبارات التراجع الآلية وعزل التجهيزات (`Fixtures`).

### شروحات مرئية منتقاة (YouTube)
- [StatQuest — The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) *(EN)* — أساس كمي واضح لبناء مقاييس الدقة والتصنيف وحالات الامتناع.
- [IBM Technology — RAG vs Fine-Tuning vs Prompt Engineering](https://www.youtube.com/watch?v=zYGDpG-pTho) *(EN)* — مقارنة معمارية تساعد على تحديد متى تقيس وتحسّن الأوامر مقابل الاسترجاع أو الضبط الدقيق.

[المحطة السابقة: هندسة الأوامر والمخرجات المهيكلة](../03-prompt-design-and-structured-output/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تجربة مستخدم الذكاء الاصطناعي ومعالجة الأخطاء](../04-ai-ux-and-error-handling/README.md)
