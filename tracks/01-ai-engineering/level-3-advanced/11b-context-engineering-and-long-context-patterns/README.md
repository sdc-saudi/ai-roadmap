[المحطة السابقة: التكامل متعدد الوسائط](../11-multimodal-integrations/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: توجيه النماذج والتخزين المؤقت](../12-model-routing-and-caching/README.md)

# هندسة السياق وأنماط السياق الطويل (`Context Engineering & Long-Context Patterns`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/11b-context-engineering-and-long-context-patterns/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` قرارات معمارية ومعادلات التكلفة + `45 د` بناء وتجربة في Colab + `30 د` قياس التدهور الموضعي والضغط + `35 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | بوابة المزودين والتخزين المؤقت للموجه (`05b`)، وخطوط RAG وتوثيق الاستشهادات (`08`)، والاسترجاع المتقدم وإعادة الترتيب (`10`) |
| **الحزم الفعلية** | `tiktoken`، `pydantic`، `numpy`، `httpx`، `respx`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/context_engineering_lab.py`](examples/context_engineering_lab.py) · [`examples/fixtures/bilingual_corpus_and_cassette.json`](examples/fixtures/bilingual_corpus_and_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_context_engineering_checkpoint.py`](tests/test_context_engineering_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

مع وصول نوافذ السياق في أواخر 2026 إلى `128K–1M` رمز وانخفاض كلفة القراءة من ذاكرة التخزين المؤقت للموجه (`Provider Prompt Caching`) بنسبة `75%–90%`، لم يعد بناء خط `RAG` مجزأ هو الخيار الافتراضي لكل قاعدة معرفة. في المقابل، فإن حشو المستندات عشوائياً داخل نافذة السياق الطويلة يخلق ثلاثة أعطال إنتاجية مكلفة:

1. **العمى الاقتصادي عن نقطة التعادل (`Break-Even Blindness`):** تمرير `300K` رمز في كل استعلام مع تحديثات متكررة يضاعف الفاتورة مقارنة باسترجاع `3.2K` رمز عبر `RAG`، بينما بناء مخزن متجهات ومُضمِّن ومُعيد ترتيب لكتيّب سياسات ثابت حجمه `25K` رمز يضيف كلفة تشغيل وأعطال تقطيع بلا مبرر.
2. **تدهور الاسترجاع في منتصف السياق (`Lost in the Middle`):** حتى النماذج ذات النوافذ الطويلة تُظهر منحنى انتباه على شكل حرف `U` — دقة عالية في البداية والنهاية، وهبوطاً حاداً للحقائق المدفونة في المنتصف (`40%–60%` من عمق السياق).
3. **كسر بادئة التخزين المؤقت أثناء ضغط المحادثة (`Cache-Busting Compaction`):** تلخيص الجلسات الطويلة عبر تعديل التعليمات العليا أو خلط الملخص داخل البادئة الثابتة يُبطل ذاكرة `KV` لدى المزود عند كل دورة محادثة، فتُدفع كلفة كتابة كاملة (`1.25x–2.0x`) بدلاً من القراءة المخفّضة (`0.10x–0.25x`).

بنهاية هذه المحطة ستبني وتتحقق برمجياً من الركائز الأربع لهندسة السياق الإنتاجية:
- **حاسبة نقطة التعادل الكمية (`Break-Even Calculator`)** باستخدام `tiktoken` و`Pydantic v2` و`numpy` للموازنة الرقمية بين `Long-Context + Prompt Caching` وبين `Chunked RAG`.
- **مقيّم التدهور الموضعي (`Lost-in-the-Middle Evaluator`)** لقياس فجوة المنتصف وإعادة ترتيب الأدلة بنمط الأطراف أولاً (`Edges-First`) داخل وسوم `<evidence>` صريحة.
- **توليد الترويسات السياقية (`Anthropic Contextual Retrieval`)** بنمط ثنائي (`httpx` حي + `respx` مسجّل) لإزالة الغموض عن المقاطع العربية والإنجليزية المبتورة وإثبات تحسن `Top-1 Recall`.
- **ضغط المحادثات متعددة الدورات (`Prefix-Preserving Compaction`)** بتلخيص الدورات القديمة في كائن `CompactedHistory` مهيكَل دون تغيير بايت واحد من بصمة البادئة المجمدة (`prefix_sha256`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **قواعد معرفة ثابتة `< 100K` رمز** | **السياق الطويل + `Provider Prompt Caching`** (بادئة مجمدة: النظام + الأدوات المرتبة + الوثائق) | `Contextual RAG` إذا كانت الوثائق تتطلب ترشيح صلاحيات (`RBAC`) لكل مقطع على حدة | بناء مخزن متجهات ومُعيد ترتيب لكتيب سياسات واحد ثابت |
| **قواعد معرفة كبيرة `> 100K` أو متغيرة لحظياً** | **`Contextual Retrieval` + بحث هجين (`BM25` + `Dense`) + `Rerank`** | تخزين مؤقت للوثائق الأكثر طلباً (`Hot Docs`) مع `RAG` لبقية الأرشيف | إرسال `500K` رمز في كل استعلام مع تحديثات كل دقيقة (إبطال متكرر للكاش) |
| **مدة صلاحية كاش المزود (`TTL`)** | `5m` (`1.25x` كتابة / `0.10x` قراءة في Anthropic، أو `1.0x` / `0.25x` في OpenAI) للحركة المنتظمة (`>= 15 QPH`) | `1h` (`2.0x` كتابة في Anthropic) عند انخفاض وتيرة الاستعلامات (`< 10 QPH`) مع وثائق شبه ساكنة | استخدام `1h` لبيانات تتغير كل 10 دقائق (دفع مضاعف بلا استفادة) |
| **ترتيب الأدلة داخل السياق** | **ترتيب الأطراف أولاً (`Edges-First`)** (أعلى أهمية في البداية والنهاية) + وسوم `<evidence>` صريحة | تقليص عدد المقاطع عبر Cross-Encoder إلى `4–6` مقاطع عالية الكثافة | رمي `20` مقطعاً بترتيب عشوائي أو تصاعدي يدفن أهم دليل في المنتصف |
| **إدارة الجلسات الطويلة** | **تجميد البادئة العليا + ضغط الدورات القديمة** في مخطط `CompactedHistory` مع إبقاء آخر `2–4` دورات حرفياً | ترحيل الذاكرة طويلة المدى إلى مخزن خارجي منظم عند الجلسات الممتدة لأيام | تعديل تعليمات النظام أو إدراج طابع زمني داخل البادئة المجمدة في كل دورة |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستخدم **حشو السياق الطويل الكامل (`Long-Context Stuffing`)** عندما:
> 1. تتجاوز قاعدة المعرفة نقطة التعادل الاقتصادية (عادةً فوق `50K–100K` رمز عند حركة استعلامات مرتفعة) أو تتغير الوثائق بمعدل أسرع من نافذة `TTL`.
> 2. تحتاج إلى عزل صلاحيات دقيق على مستوى المقطع (`Row/Chunk-Level RBAC`) بين مستأجرين مختلفين، إذ إن مشاركة بادئة واحدة تضم وثائق مقيدة يعرّض النظام لتسرب بيانات فادح.
> 3. يتطلب التطبيق كمون استجابة أول رمز (`TTFT`) أقل من `500ms`؛ لأن معالجة مئات الآلاف من الرموز ترفع الكمون حتى مع وجود قراءة مخزّنة.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    CORPUS["Corpus Docs (tiktoken Size + Update Rate)"] --> CALC{"Break-Even Gate"}
    CALC -- "Small & Static" --> LC["Frozen Prefix + Prompt Cache (5m / 1h)"]
    CALC -- "Large or Volatile" --> CTX["Contextual Retrieval Headers (Anthropic / OpenAI)"]
    CTX --> ORDER["Edges-First Ordering + XML Evidence Framing"]
    LC --> ORDER
    ORDER --> TURN["Multi-Turn Session"]
    TURN --> COMP{"History > Budget?"}
    COMP -- "Yes" --> SUM["Compact Older Turns -> CompactedHistory (Prefix SHA-256 Frozen)"]
    COMP -- "No" --> MODEL["LLM Response"]
    SUM --> MODEL
```

### 1. نموذج التكلفة الساعية ونقطة التعادل (`Long-Context + Cache` مقابل `Chunked RAG`)

لنفترض حجم قاعدة المعرفة $C$ (بالرموز المقاسة عبر `tiktoken`)، ومعدل الاستعلامات $Q$ في الساعة، ومعدل تحديث الوثائق $U$ في الساعة، ونافذة الصلاحية $T_{\text{ttl}}$ بالساعات. يُقدَّر عدد عمليات إعادة كتابة الكاش في الساعة $R(Q, U, T_{\text{ttl}})$ من ناتج انتهاء الخمول (تحت وصول بواسون بمعدل $Q$) وتحديثات المستندات $U$:

$$R = \min\!\Big(Q,\; \max\!\big(Q e^{-Q T_{\text{ttl}}},\, \min(Q, U)\big) + \tfrac{1}{2}\min\!\big(Q e^{-Q T_{\text{ttl}}},\, \min(Q, U)\big)\Big)$$

بذلك تصبح التكلفة الساعية لنمط **السياق الطويل مع الكاش** (مع سعر الإدخال الأساسي $p_{\text{in}}$ ومضاعفي الكتابة $m_w$ والقراءة $m_r$ وسعر الإخراج $p_{\text{out}}$):

$$\text{Cost}_{\text{LC}}(Q, C) = \frac{C}{10^6} p_{\text{in}} \big( R \cdot m_w + (Q - R) \cdot m_r \big) + Q \left(\frac{q_{\text{tok}} p_{\text{in}} + o_{\text{tok}} p_{\text{out}}}{10^6}\right)$$

مقابل التكلفة الساعية لنمط **الاسترجاع المجزأ (`Chunked RAG`)** بوجود كلفة بنية شهرية ثابتة $F_{\text{infra}}$ على $H$ ساعة تشغيل، وتضمين التحديثات $p_{\text{emb}}$، وإعادة ترتيب $p_{\text{rerank}}$، وحجم سياق مسترجع ثابت $K_{\text{rag}} \ll C$:

$$\text{Cost}_{\text{RAG}}(Q, C) = \frac{F_{\text{infra}}}{H} + \frac{U \cdot C + Q \cdot q_{\text{tok}}}{10^6} p_{\text{emb}} + \frac{Q}{1000} p_{\text{rerank}} + Q \left(\frac{(K_{\text{rag}} + q_{\text{tok}}) p_{\text{in}} + o_{\text{tok}} p_{\text{out}}}{10^6}\right)$$

تتحدد **نقطة التعادل (`Crossover Point`)** عند تساوي المنحنيين $\text{Cost}_{\text{LC}}(Q^*, C^*) = \text{Cost}_{\text{RAG}}(Q^*, C^*)$؛ تحت $C^*$ يتفوق السياق الطويل المخزّن مؤقتاً، وفوقها يتفوق `Chunked RAG`.

### 2. فجوة التدهور الموضعي (`Lost-in-the-Middle Drop`)

نقيس شدة الهبوط الموضعي في الاستدعاء عبر مقارنة متوسط دقة الأطراف (`start` و`end`) بدقة المنتصف (`middle`):

$$\Delta_{\text{middle}} = \frac{\text{Recall}_{\text{start}} + \text{Recall}_{\text{end}}}{2} - \text{Recall}_{\text{middle}}$$

إعادة ترتيب الأدلة بنمط الأطراف أولاً (`Edges-First`) تضع أعلى دليل أهمية في الفهرس `0` وثاني أعلى دليل في الفهرس `-1`، دافعةً الأدلة الأقل صلة إلى منطقة المنتصف الضعيفة، مما يرفع $\text{Recall}_{\text{middle}}$ ويقلص $\Delta_{\text{middle}}$ نحو الصفر.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. إبطال صامت لكاش المزود (`Cache Thrashing`)** | `cache_read_input_tokens == 0` رغم تكرار البادئة كل ثانية | إدراج `timestamp` أو `request_id` أو ترتيب غير حتمي للأدوات داخل البادئة العليا | تجميد البادئة في `FrozenSystemPrefix` والتحقق المستمر من ثبات `prefix_sha256` وترحيل كل قيمة متغيرة إلى رسالة المستخدم الأخيرة |
| **2. تآكل الاستدعاء في منتصف السياق (`Lost in the Middle`)** | دقة الاستخراج تهبط من `100%` عند الأطراف إلى `25%` عند عمق `50%` | حشو مقاطع متعددة بترتيب خام دون مراعاة منحنى الانتباه الموضعي | تطبيق `reorder_evidence_edges_first()` مع تغليف صريح بوسوم `<evidence id="..." slot="...">` |
| **3. غموض المقاطع المبتورة (`Orphan Chunk Ambiguity`)** | الاستعلام `"متى تُلغى مفاتيح API؟"` يسترجع مقطع الفواتير المتأخرة (`14 يوماً`) | المقطعان يبدآن بعبارة متشابهة (`تُلغى تلقائياً بعد 14 يوماً`) دون ذكر اسم الوثيقة | توليد ترويسة سياقية عبر `ContextualHeaderSynthesizer` قبل الفهرسة لرفع `Top-1 Recall` من `0.60` إلى `1.00` |
| **4. كسر الكاش أثناء ضغط الجلسات الطويلة** | ارتفاع مفاجئ في فاتورة `cache_creation_input_tokens` بعد الدورة السادسة | إعادة كتابة `system_prompt` بملخص المحادثة بدلاً من إلحاق الملخص بعد البادئة المجمدة | حفظ الملخص داخل `<compacted_history>` بعد البادئة المجمدة وإثبات `prefix_sha256_before == prefix_sha256_after` |
| **5. اختيار نافذة `TTL` غير متوافقة مع حركة المرور** | دفع مضاعف `2.0x` في `1h TTL` بينما الوثائق تُحدَّث كل 15 دقيقة | تفعيل `1h` دون حساب نسبة التحديث إلى الخمول | تشغيل `analyze_long_context_vs_rag()` قبل الإطلاق للمقارنة بين `5m` و`1h` وفق `QPH` و`doc_updates_per_hour` |
| **6. فشل تحميل `tiktoken` في بيئات العزل الشبكي** | تعطل الخدمة عند الإقلاع برسالة `ConnectionError` لجلب ملف `o200k_base` | استدعاء `tiktoken.get_encoding` دون خطة احتياطية للبيئات المعزولة | استخدام `load_tiktoken_encoding()` المزود بمسار احتياطي حتمي (`byte-level BPE fallback`) يعمل دون اتصال |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل الكود المرفق بنمطين صريحين:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `ANTHROPIC_API_KEY` أو `OPENAI_API_KEY` عبر `google.colab.userdata` أولاً ثم متغيرات البيئة، ويرسل طلبات `httpx` حقيقية إلى `/v1/messages` أو `/v1/responses` مع تفعيل `cache_control` والمخطط الصارم `strict: true`.
- **الوضع المسجّل للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يعترض الطلبات عبر `respx.MockRouter` ويعيد استجابات مسجّلة في [`examples/fixtures/bilingual_corpus_and_cassette.json`](examples/fixtures/bilingual_corpus_and_cassette.json) لضمان تشغيل حتمي سريع ومجاني داخل `Colab` و`CI`.

```bash
# تشغيل مختبر الركائز الأربع محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/context_engineering_lab.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_context_engineering_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **القرارات المعمارية ومعادلات التعادل (25 دقيقة):** استيعاب حدود السياق الطويل مع الكاش مقابل `RAG`، ومعادلة الخمول والتحديثات، وأعطال الإنتاج الستة.
2. **التطبيق العملي في Colab (45 دقيقة):** تشغيل خلايا [`notebook.ipynb`](notebook.ipynb) لمسح منحنى التكلفة، وقياس فجوة المنتصف، ومقارنة الاسترجاع الخام بالسياقي.
3. **ضغط السياق والتحقق من ثبات البادئة (30 دقيقة):** اختبار ضغط المحادثة متعددة الدورات ومراجعة تطابق `prefix_sha256` وصلاحية المخطط الصارم `strict: true`.
4. **بوابة إثبات البناء (35 دقيقة):** إنجاز تحديات [`assignment.md`](assignment.md) وإكمال خلية `# TODO` واجتياز حزمة `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Anthropic Research — Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval) — الدراسة المرجعية لإضافة الترويسات السياقية قبل الفهرسة وقياس خفض أخطاء الاسترجاع.
- [Anthropic Engineering — Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) — دليل هندسة السياق وضغط المحادثات وتجنب تآكل الانتباه في الأنظمة الإنتاجية.
- [Claude Platform Docs — Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) — التوثيق الرسمي لمضاعفات الكتابة والقراءة ونوافذ `5m` و`1h` وعلامة `cache_control`.
- [Claude Platform Docs — Context Windows](https://platform.claude.com/docs/en/build-with-claude/context-windows) — إدارة حدود نافذة السياق وحساب الرموز في الجلسات الطويلة.
- [OpenAI API Docs — Prompt Caching Guide](https://developers.openai.com/api/docs/guides/prompt-caching) — كيفية تثبيت البادئة ومراقبة `cached_tokens` لخفض الكمون والفاتورة.
- [Liu et al. (arXiv:2307.03172) — Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) — الورقة البحثية المؤسِّسة لمنحنى التدهور الموضعي (`U-shaped recall`).

### شروحات مرئية مختارة (YouTube)
- [Andrej Karpathy — Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=zYGDpG-pTho) *(EN)* — *شرح عميق لكيفية عمل نافذة السياق والانتباه وحدود الاستدلال العملي.*
- [Andrej Karpathy — Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) *(EN)* — *فهم ترميز BPE و`tiktoken` ولماذا يختلف عدد الرموز بين العربية والإنجليزية.*

[المحطة السابقة: التكامل متعدد الوسائط](../11-multimodal-integrations/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: توجيه النماذج والتخزين المؤقت](../12-model-routing-and-caching/README.md)
