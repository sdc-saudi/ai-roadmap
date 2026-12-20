[المحطة السابقة: أنظمة الذكاء الاصطناعي](../01-ai-systems-and-lifecycle/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: هندسة الأوامر والمخرجات المهيكلة](../03-prompt-design-and-structured-output/README.md)

# واجهات النماذج والرموز وإدارة نافذة السياق

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/02-model-apis-tokens-and-context/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **105 دقائق** (`25 د` قراءة وقرارات معمارية + `30 د` قياس الرموز وتجارب Colab + `20 د` كسر وتشخيص الميزانيات + `30 د` بوابة إثبات البناء `pytest`) |
| **المتطلبات السابقة** | [المحطة 01 — أنظمة الذكاء الاصطناعي ودورة حياتها](../01-ai-systems-and-lifecycle/README.md) |
| **الحزم الفعلية** | `tiktoken>=0.8`، `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/token_budget_manager.py`](examples/token_budget_manager.py) · [`examples/fixtures/recorded_api_contracts.json`](examples/fixtures/recorded_api_contracts.json) · [`assignment.md`](assignment.md) · [`tests/test_tokens_checkpoint.py`](tests/test_tokens_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

كل استدعاء لنموذج لغوي يُقاس ويُسعَّر ويُحدَّد بوحدة **الرموز (`Tokens`)** لا بالكلمات ولا بالأحرف. لكن معظم التطبيقات العربية تفشل في الإنتاج بسبب ثلاثة افتراضات خاطئة مستوردة من أمثلة إنجليزية مبسطة:

1. **ضريبة الخصوبة اللغوية للعربية (`Arabic Token Fertility Penalty`):** في المرمّز الأقدم `cl100k_base` يستهلك النص العربي المقابل للنص الإنجليزي نحو **`3.93×`** رموزاً أكثر (`4.55` رمزاً لكل كلمة عربية مقابل `1.16` للإنجليزية)، مما يضاعف الفاتورة أربع مرات ويستنفد نافذة السياق سريعاً. الانتقال إلى المرمّز الأحدث `o200k_base` يخفض استهلاك العربية من `232` رمزاً إلى `101` رمز على نفس الجمل المتكافئة (انخفاض **`56.5%`** لتصبح النسبة **`1.74×`** فقط).
2. **سوء فهم فروق عقود المزوّدين والتخزين المؤقت (`Inclusive` مقابل `Additive Usage`):** في `OpenAI Responses API` يتضمّن حقل `usage.input_tokens` الرموز المخبّأة (`cached_tokens`)، بينما في `Anthropic Messages API` تُجمع حقول `input_tokens` و`cache_creation_input_tokens` و`cache_read_input_tokens` **تراكمياً**. الخلط بين الدلالتين يفسد حساب الفوترة ويُخفي فعالية التخزين المؤقت.
3. **تجويع المخرجات الظاهرة بسبب رموز الاستدلال (`Reasoning Token Starvation`):** في نماذج الاستدلال الحديثة، يشمل سقف `max_output_tokens` لدى `OpenAI` كلاً من `reasoning_tokens` والنص الظاهر للمستخدم معاً؛ وفي `Anthropic` يجب أن يتجاوز `max_tokens` قيمة `thinking.budget_tokens`. وضع سقف منخفض يلتهمه الاستدلال الداخلي ويعيد إجابة مبتورة أو فارغة.

بنهاية هذه المحطة ستبني وتختبر مديراً إنتاجياً للرموز والسياق يقوم بما يلي:
- يحسب الرموز بدقة عبر `tiktoken` الحقيقي (`o200k_base` و`cl100k_base`) مع بديل بايت آمن (`tiktoken.Encoding`) يُستخدم حصراً في البيئات المعزولة بلا شبكة.
- يقيس خصوبة العربية مقابل الإنجليزية بالأرقام (`tokens/word`، `tokens/char`، ونسبة `AR/EN`).
- يبني ويحلل عقود `OpenAI Responses API` و`Anthropic Messages API` جنباً إلى جنب عبر `httpx` و`respx` مع احتساب دقيق لتكلفة ووفورات **التخزين المؤقت للموجه (`Provider Prompt Caching`)**.
- يطبّق اقتطاع النافذة المنزلقة (`Sliding Window`) مع حجز `max_output_tokens` وميزانية الاستدلال (`reasoning_effort` / `thinking.budget_tokens`) وضمان **عدم حذف رسالة `system` ولا أحدث رسالة `user` أبداً**.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

عند تصميم طبقة الاتصال وحساب الميزانيات لخدمة ثنائية اللغة (عربي/إنجليزي)، اعتمد هذا التكوين الافتراضي:

| طبقة النظام | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **عدّ الرموز محلياً** | `tiktoken` بترميز `o200k_base` لميزانيات OpenAI وقياس تقريبي متحفظ (`+15%` هامش أمان) لبقية المزوّدين | نقطة نهاية عدّ الرموز الرسمية للمزوّد (`count_tokens`) قبل إرسال سياقات ضخمة تتجاوز `50K` رمز | تقدير ساذج مثل `len(text) / 4` الذي يخطئ بأكثر من `3×` في النصوص العربية |
| **واجهة `OpenAI`** | **`Responses API`** (`POST /v1/responses`) مع `instructions` و`max_output_tokens` و`prompt_cache_key` | `Chat Completions` فقط للتوافق مع بوابات خارجية قديمة لم تدعم `Responses API` بعد | خلط حقول `max_tokens` القديمة مع `Responses API` أو طرح `cached_tokens` مرتين |
| **واجهة `Anthropic`** | **`Messages API`** (`POST /v1/messages`) مع كتل `system` المزوّدة بوسم `cache_control: {"type": "ephemeral"}` | إلغاء `cache_control` للطلبات القصيرة جداً الأقل من عتبة التخزين المؤقت (`1024–2048` رمزاً) | افتراض أن `usage.input_tokens` يساوي إجمالي رموز الإدخال وإهمال جمع حقول الكاش |
| **إدارة المحادثة الطويلة** | نافذة منزلقة (`Sliding Window`) تثبّت `system` وأحدث `user` وتقص أقدم الجولات أولاً | تلخيص تدريجي (`Rolling Summary`) لجلسات الدعم الممتدة أكثر من `20` جولة | حذف `messages[0]` عرضياً أو الاعتماد على نافذة `200K` كاملة بلا سقف كلفة |
| **نماذج الاستدلال (`Reasoning`)** | ضبط `reasoning_effort="low"` أو `"medium"` افتراضياً مع هامش واضح للمخرج الظاهر (`max_output_tokens > reasoning_reserve`) | تعطيل الاستدلال (`reasoning_effort="none"`) لمهام التصنيف والاستخراج البسيطة | تفعيل `reasoning_effort="high"` على كل استعلام بسيط مما يضاعف الكمون والتكلفة بلا داعٍ |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تفعّل **التخزين المؤقت للموجه (`Provider Prompt Caching`)** ولا **ميزانية الاستدلال الممتد (`Extended Reasoning`)** في الحالات التالية:
> 1. إذا كانت بادئة الموجه الثابتة **أقصر من `1024` رمزاً** أو تتغيّر في كل طلب بسبب حقن طابع زمني (`timestamp`) أو معرف مستخدم في بداية `system` — عندها ستدفع رسوم كتابة كاش في Anthropic (`1.25×`) دون أي إصابة قراءة (`0% Cache Hit`).
> 2. إذا كانت المهمة استخراجاً مباشراً أو تصنيفاً نمطياً بسيطاً — تفعيل `thinking.budget_tokens` أو `reasoning_effort="high"` يحرق مئات رموز الإخراج عالية السعر ويرفع الكمون دون تحسين ملموس في الدقة.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    WIN["Context Window Limit"] --> RES["Reserved max_output_tokens (Reasoning + Visible Text)"]
    WIN --> AVAIL["Available Input Budget = Limit - max_output_tokens"]
    AVAIL --> FIXED["Fixed: System Prompt + Latest User Query"]
    AVAIL --> SLIDE["Sliding Window History (Newest Turns First via tiktoken)"]
    FIXED --> API["httpx Request (OpenAI Responses / Anthropic Messages)"]
    SLIDE --> API
    API --> CACHE["Usage Accounting: Uncached + Cache Write + Cache Read"]
```

### 1. معادلة ميزانية السياق وهامش المخرجات الظاهرة

قبل إرسال أي محادثة، نحسب السعة المتاحة للإدخال وهامش النص الظاهر بدقة:

$$B_{\text{in}} = L_{\text{ctx}} - T_{\max,\text{out}}, \qquad H_{\text{visible}} = T_{\max,\text{out}} - T_{\text{reasoning}}$$

حيث $L_{\text{ctx}}$ هو حد نافذة السياق، و$T_{\max,\text{out}}$ هو سقف الإخراج الإجمالي المحجوز، و$T_{\text{reasoning}}$ هو الميزانية المحجوزة لرموز الاستدلال الداخلي. يجب دائماً تحقق الشرطين:
1. $T_{\text{system}} + T_{\text{user,latest}} \le B_{\text{in}}$ (وإلا يُرفع `ContextBudgetExceededError` قبل استدعاء الشبكة).
2. $H_{\text{visible}} > 0$ حتى لا تلتهم رموز الاستدلال كامل سقف الإخراج.

### 2. معادلة تكلفة التخزين المؤقت للموجه (`Provider Prompt Caching`)

تُحسب التكلفة الفعلية للطلب بالدولار (`USD`) ومقدار الوفورات مقارنة بالتنفيذ بلا تخزين مؤقت كما يلي:

$$\text{Cost}_{\text{USD}} = \frac{T_{\text{in,uncached}} \cdot P_{\text{in}} + T_{\text{cache,write}} \cdot (m_w P_{\text{in}}) + T_{\text{cache,read}} \cdot (m_r P_{\text{in}}) + T_{\text{out}} \cdot P_{\text{out}}}{10^6}$$

| المزوّد والنموذج | سعر الإدخال ($P_{\text{in}}$) | معامل كتابة الكاش ($m_w$) | معامل قراءة الكاش ($m_r$) | دلالة `usage.input_tokens` |
| :--- | :---: | :---: | :---: | :--- |
| **OpenAI (`gpt-4.1-mini`)** | `$0.40 / 1M` | `1.00×` (مجاني) | `0.25×` (خصم `75%`) | **شامل (`Inclusive`):** يضم `cached_tokens` داخله |
| **Anthropic (`claude-sonnet-4`)** | `$3.00 / 1M` | `1.25×` (مدة 5 دقائق) | `0.10×` (خصم `90%`) | **تراكمي (`Additive`):** يُجمع مع حقلي كتابة وقراءة الكاش |

### 3. القياس التجريبي لخصوبة العربية مقابل الإنجليزية (`tiktoken`)

على مجموعة الجمل الهندسية المتكافئة الثلاث في [`examples/token_budget_manager.py`](examples/token_budget_manager.py):

| المرمّز (`Encoding`) | رموز العربية (`51` كلمة) | رموز/كلمة عربية | رموز الإنجليزية (`51` كلمة) | نسبة العربية إلى الإنجليزية |
| :--- | :---: | :---: | :---: | :---: |
| **`cl100k_base`** | `232` | `4.55` | `59` | **`3.93×`** |
| **`o200k_base`** | `101` | `1.98` | `58` | **`1.74×`** |

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. خطأ `context_length_exceeded` على النصوص العربية** | نجاح الطلبات الإنجليزية وفشل الطلبات العربية المماثلة في الطول برمز `HTTP 400` | استخدام تقريب `len(text) / 4` الذي يقدّر العربية بأقل من نصف رموزها الفعلية | عدّ الرموز الفعلي عبر `tiktoken.get_encoding("o200k_base")` مع احتساب ترويسات الرسائل (`4` رموز لكل رسالة + `3` للرد) |
| **2. كسر التخزين المؤقت بنسبة إصابة `0%`** | `cache_read_input_tokens == 0` رغم تكرار نفس دليل السياسات في كل طلب | وضع تاريخ اللحظة (`datetime.now()`) أو `request_id` في أول `system_prompt` مما يغيّر البادئة | تثبيت البادئة الثابتة (`System + Docs`) في الأعلى دائماً، ووضع البيانات المتغيرة في آخر رسالة `user` فقط |
| **3. فقدان تعليمات النظام في المحادثات الطويلة** | النموذج يتجاهل قواعد التنسيق أو قيود الأمان بعد الجولة العاشرة | قص القائمة بعملية `messages[-6:]` مما يحذف `messages[0]` (`system`) | عزل رسالة `system` وأحدث سؤال `user` قبل تطبيق النافذة المنزلقة عبر `trim_conversation_with_budget()` |
| **4. إجابة فارغة رغم استهلاك كامل `max_output_tokens`** | `output_text == ""` بينما `reasoning_tokens == max_output_tokens` | تعيين سقف إخراج صغير مع `reasoning_effort="high"` فيستهلك الاستدلال الميزانية كلها | فرض التحقق `max_output_tokens > reasoning_tokens_reserve` داخل `ReasoningBudgetConfig` قبل الإرسال |
| **5. خطأ مزدوج في لوحة الفوترة بين المزوّدين** | فواتير `Anthropic` تبدو أقل بنسبة `80%` من الفاتورة الحقيقية في لوحة المراقبة | قراءة `usage.input_tokens` وحده ونسيان جمع `cache_creation_input_tokens` و`cache_read_input_tokens` | توحيد المخرجات داخل `NormalizedUsage` عبر `parse_openai_responses_usage()` و`parse_anthropic_messages_usage()` |
| **6. كتابة كاش مكلفة بلا عائد في Anthropic** | ارتفاع فاتورة الإدخال بنسبة `25%` بعد تفعيل `cache_control` على استعلامات وحيدة | تفعيل التخزين المؤقت على بادئات لا تتكرر خلال نافذة `5` دقائق (`TTL`) | تفعيل `cache_control` فقط للبادئات المشتركة المتكررة (أكثر من استدعاءين خلال نافذة `TTL`) |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل الكود المرفق بوضعين صريحين:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` أو `ANTHROPIC_API_KEY` عبر `resolve_api_key()` (`google.colab.userdata` ثم متغيرات البيئة) ويرسل طلبات `httpx` حقيقية.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب شريط الاستجابات المسجل ([`examples/fixtures/recorded_api_contracts.json`](examples/fixtures/recorded_api_contracts.json)) عبر `respx` لاختبار الكاش البارد والدافئ ورموز الاستدلال حتمياً دون كلفة.

```bash
# تشغيل مختبر خصوبة العربية والنافذة المنزلقة ومحاسبة الكاش عبر VCR Cassette
PYTHONDONTWRITEBYTECODE=1 python3 examples/token_budget_manager.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_tokens_checkpoint.py
```

### توزيع الوقت المقترح (105 دقائق)

1. **القراءة والقرارات المعمارية (25 دقيقة):** استيعاب خصوبة الرموز العربية، وفروق `OpenAI Responses` مقابل `Anthropic Messages`، ومعادلة التخزين المؤقت وميزانية الاستدلال.
2. **البناء والتشغيل في Colab (30 دقيقة):** تنفيذ خلايا [`notebook.ipynb`](notebook.ipynb) لقياس `cl100k_base` مقابل `o200k_base` ومحاكاة الكاش البارد والدافئ عبر `respx`.
3. **الكسر والتشخيص (20 دقيقة):** اختبار تجويع `max_output_tokens` وتجاوز حد نافذة السياق ومقارنة أثر كسر بادئة الكاش.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحديات [`assignment.md`](assignment.md) وخلية `# TODO` في الدفتر واجتياز حزمة [`tests/test_tokens_checkpoint.py`](tests/test_tokens_checkpoint.py) كاملة.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [OpenAI — tiktoken Repository](https://github.com/openai/tiktoken) — المكتبة الرسمية السريعة لترميز BPE (`o200k_base` و`cl100k_base`).
- [OpenAI API Reference — Responses API](https://developers.openai.com/api/docs/api-reference/responses) — التوثيق المرجعي الرسمي لحقول `instructions` و`input` و`max_output_tokens` و`usage`.
- [OpenAI Docs — Prompt Caching Guide](https://developers.openai.com/api/docs/guides/prompt-caching) — آلية التخزين المؤقت التلقائي لبادئات الموجه ومتطلبات الطول والثبات.
- [OpenAI Docs — Reasoning Models Guide](https://developers.openai.com/api/docs/guides/reasoning) — إدارة `reasoning_effort` وحجز `max_output_tokens` لرموز الاستدلال والمخرج الظاهر.
- [Anthropic Docs — Messages API Reference](https://platform.claude.com/docs/en/api/messages) — البنية الرسمية للرسائل وترويسات التفويض وحقول `usage`.
- [Anthropic Docs — Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) — شرح `cache_control` ومعاملات الكتابة (`1.25×`) والقراءة (`0.10×`) وحساب الرموز التراكمي.
- [Anthropic Docs — Context Windows](https://platform.claude.com/docs/en/build-with-claude/context-windows) — إدارة النوافذ الطويلة والتفكير الممتد (`thinking.budget_tokens`).

### مراجع مرئية اختيارية (YouTube — خارج وقت المحطة)
- [Andrej Karpathy — Let's Build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) *(EN — ساعتان و13 دقيقة)* — شرح هندسي عميق لخوارزمية `BPE` ولماذا تختلف خصوبة اللغات غير اللاتينية مثل العربية.
- [freeCodeCamp.org — APIs for Beginners](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN — مرجع تأسيسي)* — مراجعة عملية لترويسات `HTTP` ورموز الحالة وحمولات `JSON` عند الحاجة.

[المحطة السابقة: أنظمة الذكاء الاصطناعي](../01-ai-systems-and-lifecycle/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: هندسة الأوامر والمخرجات المهيكلة](../03-prompt-design-and-structured-output/README.md)
