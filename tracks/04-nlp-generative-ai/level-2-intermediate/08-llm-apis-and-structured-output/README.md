[المحطة السابقة: استخراج الكيانات والتصنيف](../07-ner-classification-and-summarization/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات التوليد المعزز بالاسترجاع (RAG)](../09-rag-fundamentals/README.md)

---

# المحطة 08 — `LLM APIs & Constrained Decoding` | فكّ التشفير المقيّد بالقواعد (`LogitsProcessor` + `FSM` + `Pydantic v2`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-2-intermediate/08-llm-apis-and-structured-output/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` بحتمية كاملة باستخدام `Qwen2ForCausalLM` مدمج مع `transformers.LogitsProcessor` وآلة حالة محدودة `FSM` و`Pydantic v2` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` الانتقال من محاكاة إعادة المحاولة إلى فكّ التشفير المقيّد بالآلات المحدودة `FSM` والقواعد النحوية `CFG` + `35 د` بناء `FSMConstrainedLogitsProcessor` و`MinPLogitsProcessor` فوق `Qwen2ForCausalLM` مع `KV-Cache` (`use_cache=True`) + `35 د` قياس زمن التخزين المسبق لقناع البتات `Precompiled Bitmask Cache` مقابل المسح النمطي في كل خطوة + `35 د` عقد `Pydantic v2 (extra="forbid")` ومعضلة `Let Me Speak Freely` والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 07 — استخراج الكيانات والتصنيف و`CRF`](../07-ner-classification-and-summarization/README.md) · لأساسيات تصميم الأوامر وعقود الإخراج التطبيقية راجع [المسار 01 — المحطة 03: تصميم الأوامر والمخرجات المهيكلة](../../../01-ai-engineering/level-1-beginner/03-prompt-design-and-structured-output/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/structured_llm_adapter.py`](examples/structured_llm_adapter.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_constrained_decoding_checkpoint.py`](tests/test_constrained_decoding_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

الاعتماد على رجاء النموذج اللغوي داخل النص (`"أعد JSON فقط بلا شرح"`) أو على حلقات إعادة المحاولة بعد الفشل (`Retry Loops`) لا يمنح ضماناً رياضياً لصحة الإخراج؛ إذ تسرّب النماذج أسوار `Markdown` (`json` code fences) أو عبارات ترحيب أو قيماً خارج القائمة المسموحة (`Enum Drift`) أو حقولاً مخترعة تكسر العقود البرمجية. تعالج الأنظمة الإنتاجية الحديثة هذه المشكلة **داخل خطوة التوليد نفسها** عبر **فكّ التشفير المقيّد بالقواعد (`Constrained / Grammar-Guided Decoding`)**:

1. **آلة الحالة المحدودة (`FSM`) فوق `transformers.LogitsProcessor`:** نُترجم مخطط `Pydantic v2` (`extra="forbid"`) إلى آلة حالة محدودة تحدّد عند كل حالة $s$ مجموعة الرموز المسموحة $\mathcal{A}(s) \subseteq \mathcal{V}$. في كل خطوة توليد داخل `Qwen2ForCausalLM.generate(..., use_cache=True)`، يضبط **`FSMConstrainedLogitsProcessor`** قيم `logits` لجميع الرموز المحظورة على $-\infty$ قبل `softmax` وقبل استراتيجية العينات `Min-p`، فتصبح احتمالية أي رمز مخالف للمخطط تساوي **`0.0` بالضبط** ويصل معدل الامتثال لعقد `JSON + Pydantic v2` إلى **`100%`** عبر كل التشغيلات!
2. **التجميع المسبق لقناع البتات (`Precompiled State-to-Token Bitmask Cache`):** مسح كامل القاموس (`|V| = 128k–152k` رمز في نماذج `Llama 3` و`Qwen2.5`) بالتعبيرات النمطية في كل خطوة توليد يدمر زمن الاستجابة! لذلك تحسب المحركات الحديثة مثل **`Outlines`** و**`XGrammar`** جدولاً مسبقاً يربط كل حالة $s$ بقناع بتات جاهز لمرة واحدة، فينخفض زمن التطبيق أثناء التوليد إلى عملية **`O(1)`** على المتجه بتسريع يفوق عشرات الأضعاف.
3. **التكامل مع `KV-Cache` و`Min-p` دون كسر التماسك:** يعمل قناع `FSM` بسلاسة مع `use_cache=True` (بتطابق رقمي كامل `max_abs_diff < 1e-4` مع إعادة الحساب الكاملة) ويمكن تركيبه داخل `transformers.LogitsProcessorList` مع **`MinPLogitsProcessor`** لاختيار القيم المسموحة بحرية مضبوطة مع حماية كاملة لهيكل `JSON`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **الاستدلال المحلي أو الذاتي الاستضافة (`vLLM` / `SGLang` / `transformers`)** | **`XGrammar` أو `Outlines` بقناع بتات مجمّع مسبقاً + عقد `Pydantic v2 (extra="forbid")`** | استخدم `LogitsProcessor` مخصصاً خفيفاً لقواعد صغيرة ثابتة داخل أنظمة مدمجة | مسح كامل القاموس بالتعبيرات النمطية في كل خطوة توليد أثناء التشغيل |
| **استدعاء واجهات سحابية (`OpenAI` / `Anthropic` / `Gemini`)** | **وضع `Structured Outputs` المقيّد بالقواعد (`strict: true`) + التحقق المحلي عبر `Pydantic v2`** | أضف `Retry` واحد فقط لفشل الشبكة أو تجاوز سقف الرموز (`max_tokens`) | الاكتفاء بوضع `json_object` غير المقيّد بمخطط أو تحليل المخرجات عبر `regex` هش |
| **مهام تتطلب استدلالاً متعدد الخطوات قبل ملء الحقول** | **فصل خطوة التفكير ثم استخراج `JSON` (أو وضع حقل `reasoning` أول حقل في المخطط)** | استخدم مخططاً صارماً مباشراً بلا حقل تفكير لمهام التصنيف والاستخراج المباشر | إجبار النموذج على بدء الإجابة مباشرةً بقيمة القرار النهائي قبل التحليل |
| **اختيار استراتيجية العينات مع فكّ التشفير المقيّد** | **`Greedy` أو `Min-p` منخفض الحرارة (`T <= 0.3`) للاستخراج الحتمي** | ارفع الحرارة مع `Min-p` فقط في توليد حقول نصية إبداعية محمية بقواعد | وضع `Temperature >= 1.2` على حقول رقمية (`confidence`) أو تصنيفية حرجة |

> **متى يضر فكّ التشفير المقيّد بجودة الاستدلال (`Let Me Speak Freely` / التفكير قبل JSON)؟**
> أثبتت دراسة **`Tam et al. (2024)` — *"Let Me Speak Freely?"*** أن فرض قيود `JSON` صارمة مباشرةً على مهام الاستدلال الرياضي والمنطقي ومتعدد الخطوات يخفض دقة الإجابة بشكل ملموس مقارنةً بالنص الحر؛ لأن النموذج يُحرم من رموز المسودة التفكيرية (`Scratchpad / Chain-of-Thought`) ويُجبر على إخراج الحقل النهائي فوراً! **الحل الهندسي القياسي في 2026:** إمّا تطبيق **خطوتين (`Two-Pass`)** — توليد التحليل بحرية ثم تمريره لاستخلاص `JSON` مقيّد — أو وضع حقل **`"reasoning": str` كأول مفتاح في مخطط `JSON`** قبل حقول القرار (`"intent"` و`"priority"`) ليتمكّن الانتباه السببي من قراءة التحليل قبل حسم القيم النهائية.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    PROMPT["Prompt Tokens<br/>(Arabic / English)"] --> QWEN["Offline Qwen2ForCausalLM<br/>(use_cache=True · KV-Cache)"]
    QWEN --> LOGITS["Raw Next-Token Logits z"]
    FSM["Precompiled FSM Table<br/>State s -> Bitmask A(s)"] --> PROC["FSMConstrainedLogitsProcessor<br/>(z[u] = -inf for u not in A(s))"]
    LOGITS --> PROC
    PROC --> MINP["MinPLogitsProcessor<br/>(Optional Controlled Sampling)"]
    MINP --> JSON["100% Valid JSON"]
    JSON --> PYD["Strict Pydantic v2<br/>(extra='forbid')"]
```

### 1. التوزيع الاحتمالي المقنّع بآلة الحالة المحدودة (`FSM Masked Distribution`)

$$p_{\text{FSM}}(v \mid s) = \frac{\mathbb{I}\!\left[v \in \mathcal{A}(s)\right]\,\exp(z_v / T)}{\sum_{u \in \mathcal{A}(s)} \exp(z_u / T)}$$

حيث تمثّل $\mathcal{A}(s) \subseteq \mathcal{V}$ مجموعة الرموز المسموح بها في الحالة الحالية $s$، فتؤول احتمالية كل رمز محظور $u \notin \mathcal{A}(s)$ إلى $0$ بالضبط ويبقى $\sum_{v \in \mathcal{A}(s)} p_{\text{FSM}}(v \mid s) = 1$.

### 2. تعقيد التجميع المسبق لقناع البتات مقابل المسح النمطي في كل خطوة

$$\mathcal{C}_{\text{compile}} = O(|S| \cdot |\mathcal{V}|) \quad \text{(مرة واحدة قبل التشغيل)}, \qquad \mathcal{C}_{\text{step}}^{\text{cached}} = O(1)\text{ lookup} + O(|\mathcal{V}|)\text{ vectorized mask}$$

مقابل المسح النمطي الساذج لكل خطوة توليد بتكلفة $O(L_{\text{gen}} \cdot |\mathcal{V}| \cdot c_{\text{regex}})$ الذي يتضخم خطياً مع حجم القاموس وطول الاستجابة.

---

## 3. أعطال المخرجات المهيكلة الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرب أسوار `Markdown` أو نصوص ترحيبية** | فشل `json.loads()` برغم وضوح التعليمات | النموذج غير مقيّد على مستوى `logits` فيختار الرموز الأكثر شيوعاً في بيانات المحادثة | تطبيق `FSMConstrainedLogitsProcessor` داخل `generate()` لحجب كل رمز خارج المخطط |
| **2. قبول حقول إضافية مهلوسة بصمت** | تمرير مفاتيح غير معروفة لقاعدة البيانات أو تجاهل أخطاء التسمية | استخدام `Pydantic` الافتراضي (`extra="ignore"`) | ضبط `model_config = ConfigDict(extra="forbid")` مع مطابقة صارمة في `FSM` |
| **3. بطء شديد عند التوليد المقيّد بقواميس كبيرة** | ارتفاع زمن الرمز الواحد عدة مللي ثوانٍ في وحدة المعالجة | إعادة فحص تعبيرات `regex` على كامل القاموس في كل خطوة توليد | تجميع جدول `state -> bool bitmask` مسبقاً قبل التوليد (أو استخدام `XGrammar`/`Outlines`) |
| **4. هبوط دقة الاستدلال عند تقييد المخرج فوراً** | استخراج `JSON` سليم نحوياً لكنه خاطئ منطقياً (`Valid JSON, Wrong Answer`) | حرمان النموذج من رموز التفكير قبل حقول القرار | فصل التفكير في تمرير أول أو وضع حقل `"reasoning"` أولاً داخل المخطط |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab**) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: مقارنة نسبة الامتثال لعقد `Pydantic v2` بين التوليد الحر والتوليد المقيّد عبر `FSM` (`0%` مقابل `100%`)، ومنحنى زمن القناع المجمّع مسبقاً مقابل المسح النمطي عبر أحجام قاموس حتى `2048`، وإعادة توزيع الكتلة الاحتمالية عند حالة `VAL_INTENT`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/structured_llm_adapter.py --out /tmp/sdc_t04_s08.png
PYTHONDONTWRITEBYTECODE=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_constrained_decoding_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [OpenAI API — Structured Model Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) — الدليل الرسمي لفرض المخططات الصارمة (`JSON Schema`) في استجابات النماذج.
- [Anthropic — Structured JSON & Tool Use Patterns](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) — أنماط العقود المهيكلة واستدعاء الأدوات الموثوقة.
- [Hugging Face Transformers — Text Generation & LogitsProcessor API](https://huggingface.co/docs/transformers/main_classes/text_generation) — التوثيق الرسمي لدوال `generate()` و`LogitsProcessorList` و`KV-Cache`.
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/) — التوثيق الرسمي لعقود البيانات الصارمة (`ConfigDict(extra="forbid")`).
- [Willard & Louf (2023) — Efficient Guided Generation for Large Language Models (Outlines)](https://arxiv.org/abs/2307.09702) — الورقة التأسيسية لتحويل التعبيرات النمطية والمخططات إلى آلات حالة محدودة (`FSM`) بتجميع مسبق لقناع الرموز.
- [Tam et al. (2024) — Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models](https://arxiv.org/abs/2408.02442) — الدراسة المحورية حول أثر قيود التنسيق الصارمة على جودة الاستدلال وكيفية تجاوزها.
- [Outlines — Structured Text Generation (GitHub)](https://github.com/dottxt-ai/outlines) — المكتبة المرجعية مفتوحة المصدر لفكّ التشفير المقيّد باستخدام `FSM`.
- [XGrammar — Flexible and Efficient Structured Generation Engine (GitHub)](https://github.com/mlc-ai/xgrammar) — محرك الإنتاج عالي السرعة لقناع القواعد النحوية المجمّع مسبقاً.

### شروحات فيديو مختارة (YouTube)
- [Efficient NLP — Structured Output from LLMs: Grammars, Regex, and State Machines](https://www.youtube.com/watch?v=xpvFinvqRCA) *(EN — تشريح هندسي لكيفية تحويل القواعد والتعبيرات النمطية إلى آلات حالة محدودة أثناء التوليد)*.
- [AI Engineer — No More Bad Outputs with Structured Generation (Remi Louf)](https://www.youtube.com/watch?v=aNmfvN6S_n4) *(EN — محاضرة مؤسّس مكتبة `Outlines` حول ضمان `100%` مخرجات مهيكلة دون تعديل أوزان النموذج)*.
- [Mehdi Hosseini Moghadam — Constrained Decoding and Structured Output](https://www.youtube.com/watch?v=btMNL18Q4d8) *(EN — بناء حلقة قناع `Logits` خطوة بخطوة فوق `FSM` لضمان صحة `JSON`)*.

---

[المحطة السابقة: استخراج الكيانات والتصنيف](../07-ner-classification-and-summarization/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات التوليد المعزز بالاسترجاع (RAG)](../09-rag-fundamentals/README.md)
