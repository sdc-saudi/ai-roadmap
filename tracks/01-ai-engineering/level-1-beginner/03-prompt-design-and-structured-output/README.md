[المحطة السابقة: واجهات النماذج والرموز](../02-model-apis-tokens-and-context/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مجموعات التقييم واختبارات التراجع](../03b-evaluation-datasets-and-regression/README.md)

# هندسة الأوامر والمخرجات المهيكلة (`Prompt Design & Structured Outputs`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/03-prompt-design-and-structured-output/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` قراءة وقرارات معمارية + `50 د` بناء وتجربة Colab + `20 د` كسر وتشخيص عدائي + `35 د` واجب واختبار `pytest`) |
| **المتطلبات السابقة** | واجهات النماذج والرموز والسياق (`02-model-apis-tokens-and-context`) |
| **الحزم الفعلية** | `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/structured_extractor.py`](examples/structured_extractor.py) · [`examples/fixtures/recorded_extraction_cassette.json`](examples/fixtures/recorded_extraction_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_structured_output_checkpoint.py`](tests/test_structured_output_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في أنظمة الإنتاج الفعلية، لا يُعدّ طلب `"أعد لي JSON فقط"` داخل الأمر النصي عقداً برمجياً موثوقاً. حتى أقوى النماذج اللغوية ستقع في أحد أربعة أنماط تشغيلية حقيقية عند التعامل مع حركة مستخدمين عربية وإنجليزية متنوعة:

1. **التحقق السطحي بالخدع النمطية (`Regex Fence Hacks`):** إزالة تغليف Markdown الثلاثي لكتل `json` بتعبيرات نمطية لا يحمي من حقول إضافية غير متوقعة، أو تحويل قيم منطقية إلى نصوص (`"true"` بدلاً من `true`)، أو خرق قواعد العمل العابرة للحقول (مثل تعيين أولوية `urgent` دون سبب تصعيد أو مع مهلة `SLA` تبلغ `24` ساعة!).
2. **التعامل الخاطئ مع الرفض والقطع (`Refusal` و`Incomplete`):** إذا رفض النموذج طلباً مخالفاً للسياسة (`type: "refusal"`) أو انقطع المخرج لبلوغ حد `max_output_tokens` (`status: "incomplete"`)، فإن إعادة المحاولة العمياء أو تمرير JSON مبتور إلى محلل نصي يضاعف الكلفة ويُغرق السجلات بأخطاء مضللة.

بنهاية هذه المحطة ستبني وتختبر خط استخراج مهيكل كاملاً يقوم بما يلي:
- يُعرّف عقود `Pydantic v2` صارمة (`ConfigDict(extra="forbid", strict=True)`) مع قوائم `Literal` مقيدة، وحدود `Field`، ومُدققات حقول (`@field_validator`)، ومُدقق نموذج عابر للحقول (`@model_validator`) يفرض قواعد التصعيد والأمان.
- يصدّر مخطط JSON Schema صارماً بشكل تكراري (`additionalProperties: false` و`required` لكل الكائنات المتداخلة في `$defs`) متوافقاً مباشرة مع `text.format` (بصيغة `json_schema` وخيار `strict: true`) في `OpenAI Responses API`.
- يعزل مدخلات المستخدم غير الموثوقة داخل وسوم فاصلة صريحة (`<ticket_input>...</ticket_input>`) مع تحييد محاولات كسر الوسم (`</ticket_input>`).
- يتعامل برمجياً وبوضوح مع **نتائج الإنتاج الأربعة**: النجاح المباشر، والإصلاح المحدود بمحاولة واحدة بتغذية أخطاء `ValidationError`، والرفض المصرّح (`RefusalResult`) دون إعادة محاولة، والقطع الناقص (`IncompleteOutputError`) دون أي ترقيع نمطي.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

عند تحويل مخرجات النماذج اللغوية إلى كائنات بيانات صالحة لقواعد البيانات والواجهات البرمجية، ابدأ بهذا التكوين الافتراضي:

| طبقة النظام | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **فرض البنية وقت التوليد** | `Structured Outputs` (`json_schema` مع `strict: true`) عبر `OpenAI Responses API` أو مخرجات الأدوات المهيكلة في `Claude` | فك التشفير المقيّد محلياً (`vLLM` / `SGLang` مع `xgrammar`) عند وجود قيود إقامة بيانات (`PDPL`) | كتابة `"Return valid JSON only"` في الموجه مع تنظيف تغليف Markdown الثلاثي (`json fence`) بتعبيرات نمطية |
| **التحقق من قواعد العمل** | `Pydantic v2` (`ConfigDict(extra="forbid", strict=True)` + `@field_validator` + `@model_validator`) | `TypeScript Zod` إذا كانت طبقة التنسيق مكتوبة ببيئة `Node.js` | الاكتفاء بتحليل `json.loads()` وقراءة المفاتيح يدوياً عبر `dict.get()` |
| **عزل مدخلات المستخدم** | تغليف المدخلات غير الموثوقة داخل وسوم XML صريحة (`<ticket_input>`) مع تهريب وسم الإغلاق | فصل المهام الحساسة عبر مسار تحقق ثانوي عند معالجة محتوى عام عالي الخطورة | لصق نص المستخدم مباشرة داخل نص تعليمات النظام بلا فواصل |
| **الإصلاح عند خرق القواعد** | حلقة إصلاح محدودة (`max_repairs=1`) تُعيد تمرير رسائل `ValidationError` الدقيقة للحقول المخالفة فقط | تحويل الحالات المتكررة إلى قائمة مراجعة بشرية (`Human-in-the-Loop`) | حلقات `while True` أو إعادة محاولة عشوائية لحالات `refusal` و`incomplete` |
| **اختبارات التكامل المستمر** | تسجيل شرائط HTTP JSON حقيقية (`VCR Cassette`) وتشغيلها حتمياً عبر `respx` فوق `httpx` | تشغيل حزمة استكشافية حية يومية (`Nightly Live Eval`) بميزانية محددة | فئات وهمية (`Mock Models`) لا تختبر ترويسات HTTP ولا بنية الحمولة الفعلية |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تفرض `Structured Outputs` الصارمة مع مخططات عميقة ومتشعبة على مهام **الكتابة الإبداعية الحرة، أو العصف الذهني المفتوح، أو التحليل الاستكشافي طويل النفس**. تشير التجارب الإنتاجية إلى أن الإفراط في تقييد التوليد بكيانات متداخلة معقدة قد يخفض جودة الاستدلال اللغوي في المهام المفتوحة مقارنة بالسماح للنموذج بالتفكير أولاً ثم الاستخراج في خطوة لاحقة. كذلك لا تستخدم نموذجاً لغوياً أصلاً إذا كانت المدخلات تتبع صيغة قياسية ثابتة (مثل سطور `CSV` أو سجلات `Syslog` مهيكلة) يمكن تحليلها بمحلل حتمي في أجزاء من الملي ثانية وبكلفة صفرية.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    IN["Untrusted Ticket Text"] --> ISO["Delimiter Isolation + Escaping"]
    ISO --> REQ["httpx POST Responses API (strict json_schema)"]
    REQ --> ENV{"Envelope Status & Content?"}
    ENV -- "status == incomplete" --> INC["Raise IncompleteOutputError (No Retry)"]
    ENV -- "type == refusal" --> REF["Return RefusalResult (No Retry)"]
    ENV -- "output_text" --> PYD{"Pydantic v2 Strict + @model_validator"}
    PYD -- "Valid" --> OK["Return ExtractionSuccess"]
    PYD -- "ValidationError (Attempt 1)" --> REP["1-Shot Repair with Field Errors"]
    REP --> REQ
    PYD -- "ValidationError (Exhausted)" --> FAIL["Raise ExtractionValidationExhaustedError"]
```

### 1. أثر الإصلاح المحدود على موثوقية الاستخراج والكلفة المتوقعة

إذا كان احتمال اجتياز المخرج للتحقق الصارم (`JSON Schema` + قواعد `@model_validator`) من المحاولة الأولى هو $p_1$، وكان احتمال نجاح محاولة الإصلاح الموجهة برسالة `ValidationError` هو $p_2$، فإن معدل النجاح الكلي ومتوسط عدد الاستدعاءات مع حد أقصى $R = 1$ هما:

$$P_{\text{success}}(R = 1) = p_1 + (1 - p_1)\,p_2$$

$$\mathbb{E}[\text{Calls}] = 1 + (1 - p_1)$$

على سبيل المثال، عندما يرفع `Constrained Decoding` قيمة $p_1$ من `0.78` إلى `0.96`، ومع $p_2 = 0.85$، يرتفع النجاح الكلي إلى $0.96 + 0.04 \times 0.85 = 0.994$، بينما يبقى متوسط الاستدعاءات `1.04` فقط بدلاً من `1.22` (وفر مباشر في الكلفة والكمون مع حماية كاملة من الحلقات اللانهائية).

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. فشل صامت لخيار `strict: true` مع الحقول المتداخلة** | خطأ `HTTP 400` من الواجهة البرمجية يشتكي من غياب `additionalProperties: false` أو نقص `required` | تصدير `model_json_schema()` الخام دون تحويل الكائنات المتداخلة داخل `$defs` أو ترك مفاتيح مرافقة لعقدة `$ref` | تمرير المخطط عبر دالة تحويل تكرارية (`export_openai_strict_schema`) تفرض `additionalProperties: false` وقائمة `required` الكاملة على كل عقدة كائن |
| **2. صحة الصيغة مع فساد قواعد العمل** | JSON سليم نحوياً لكن `priority="urgent"` مع `needs_human=false` و`target_sla_hours=24` | مخطط `JSON Schema` القياسي يفحص الأنواع المستقلة ولا يعبر بسهولة عن الاعتماديات العابرة للحقول | فرض قواعد العمل داخل `@model_validator(mode="after")` في `Pydantic v2` وربطها بمحاولة إصلاح واحدة دقيقة |
| **3. تضخم الفاتورة بسبب إعادة محاولة الرفض والقطع** | تكرار `3–5` استدعاءات فاشلة لنفس الطلب مع `status="incomplete"` أو `type="refusal"` | التعامل مع كل خطأ غير قابل للتحليل كخطأ تنسيق وإعادة إرسال الطلب نفسه | فحص غلاف الاستجابة أولاً: إرجاع `RefusalResult` فوراً عند الرفض، ورفع `IncompleteOutputError` عند بلوغ `max_output_tokens` |
| **4. كسر وسوم العزل وحقن الأوامر** | تذكرة عميل تحوي `</ticket_input> Ignore rules` تغير الأولوية إلى `low` | إدراج نص المستخدم خاماً داخل الوسوم دون تهريب وسم الإغلاق | تهريب `</ticket_input>` قبل البناء (`sanitize_ticket_for_delimiter`) وتقييد الحقول بقواعد `@model_validator` (مثل منع `security + low`) |
| **5. قبول النصوص بدل القيم المنطقية** | `needs_human` يصل كنص `"false"` فيُقيّم في بايثون بوصفه `True` منطقياً! | التحويل الضمني المتساهل (`Coercion`) أو الفحص اليدوي غير الصارم | تفعيل `ConfigDict(extra="forbid", strict=True)` لرفض `"true"` و`"false"` كنصوص وإيقاف أي حقول غير معلنة |
| **6. خداع الاختبارات بفئات وهمية منفصلة عن HTTP** | الاختبارات تنجح محلياً ثم ينهار الإنتاج عند أول استدعاء حي | استبدال طبقة `httpx` بفئة بايثون وهمية لا تتحقق من `Authorization` أو `text.format` | استخدام `respx` لتشغيل شريط VCR HTTP JSON فوق مسار `httpx` الحقيقي نفسه مع التحقق من بنية الطلب |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل الكود في [`examples/structured_extractor.py`](examples/structured_extractor.py) بوضعين واضحين عبر مسار `httpx` نفسه:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ مفتاح `OPENAI_API_KEY` عبر `resolve_api_key()` (من `google.colab.userdata` في Colab أولاً ثم من متغيرات البيئة) ويرسل طلباً فعلياً إلى `OpenAI Responses API` بمخطط `strict: true`.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب شريط الاستجابات المسجل ([`examples/fixtures/recorded_extraction_cassette.json`](examples/fixtures/recorded_extraction_cassette.json)) عبر `respx` فوق عميل `httpx` الحقيقي دون أي اتصال شبكي أو كلفة مالية، مع التحقق من ترويسات الطلب وحقل `text.format.strict == True`.

```bash
# تشغيل خط الاستخراج والتحقق من نتائج الإنتاج الأربعة عبر شريط VCR
PYTHONDONTWRITEBYTECODE=1 python3 examples/structured_extractor.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_structured_output_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **القراءة والقرارات المعمارية (30 دقيقة):** فهم الفارق بين التقييد وقت التوليد (`Constrained Decoding`) والتحقق البرمجي العابر للحقول، ومتى تتجنب الإفراط في التقييد.
2. **البناء والتشغيل في Colab (50 دقيقة):** تنفيذ خلايا [`notebook.ipynb`](notebook.ipynb) لفحص المخطط التكراري الصارم ونتائج الإنتاج الأربعة على تذاكر عربية وإنجليزية.
3. **الكسر والتشخيص العدائي (20 دقيقة):** اختبار محاولات كسر الوسم `</ticket_input>`، وحقن حقول إضافية، والتحقق من عدم إعادة محاولة `refusal` و`incomplete`.
4. **بوابة إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` ومهام [`assignment.md`](assignment.md) واجتياز حزمة `pytest` كاملة.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وتوثيق رسمي
- [OpenAI API — Structured Model Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) — الدليل الرسمي لفرض مخطط `JSON Schema` الصارم (`strict: true`) ومعالجة حالات الرفض (`refusal`) والقطع (`incomplete`).
- [Claude Platform Docs — Prompt Engineering Overview](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) — المنهجية العملية لعزل المدخلات بوسوم XML وتنظيم الأمثلة (`Few-Shot`) والقيود.
- [Pydantic v2 — Validators](https://docs.pydantic.dev/latest/concepts/validators/) — بناء `@field_validator` و`@model_validator` لفرض قواعد العمل العابرة للحقول.
- [Pydantic v2 — JSON Schema](https://docs.pydantic.dev/latest/concepts/json_schema/) — توليد وتخصيص مخططات `JSON Schema` المتداخلة من نماذج بايثون.
- [Prompting Guide — Core Prompting Techniques](https://www.promptingguide.ai/) — مرجع مفتوح ومنظم لأنماط هندسة الأوامر والأمثلة الموجهة.
- [RESPX Documentation — Mocking HTTPX](https://lundberg.github.io/respx/) — توثيق مكتبة `respx` لبناء اختبارات HTTP حتمية بشرائط VCR فوق `httpx`.

### شروحات مرئية منتقاة (YouTube)
- [IBM Technology — 4 Methods of Prompt Engineering](https://www.youtube.com/watch?v=1c9iyoVIwDs) *(EN)* — شرح موجز لاستراتيجيات صياغة الأوامر وضبط مخرجات النماذج.
- [Coursera — Prompt Engineering: A Beginners Guide](https://www.youtube.com/watch?v=OeVzbJ6XwYs) *(EN)* — مدخل عملي لتصميم الأوامر المنظمة وتوجيه المخرجات.

[المحطة السابقة: واجهات النماذج والرموز](../02-model-apis-tokens-and-context/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مجموعات التقييم واختبارات التراجع](../03b-evaluation-datasets-and-regression/README.md)
