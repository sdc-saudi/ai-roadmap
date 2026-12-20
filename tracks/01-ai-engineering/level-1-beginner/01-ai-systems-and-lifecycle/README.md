[المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: واجهات النماذج والرموز](../02-model-apis-tokens-and-context/README.md)

# أنظمة الذكاء الاصطناعي ودورة حياتها الإنتاجية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/01-ai-systems-and-lifecycle/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **90 دقيقة** (`20 د` قراءة وقرارات معمارية + `25 د` بناء وتجربة في Colab + `15 د` كسر وتشخيص + `30 د` بوابة إثبات البناء `pytest`) |
| **المتطلبات السابقة** | أساسيات `Python` و`Git` وواجهات `HTTP` (`00-station-zero`) |
| **الحزم الفعلية** | `pydantic>=2.9`، `httpx>=0.27`، `respx>=0.21`، `pytest>=8.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ai_lifecycle_simulator.py`](examples/ai_lifecycle_simulator.py) · [`examples/fixtures/recorded_provider_cassette.json`](examples/fixtures/recorded_provider_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_lifecycle_checkpoint.py`](tests/test_lifecycle_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

استدعاء نموذج لغوي في سطرين من الكود يصنع عرضاً سريعاً (`Demo`)، لا نظام ذكاء اصطناعي صالحاً للإنتاج. في البيئات الواقعية (فرز تذاكر الدعم، وأتمتة الامتثال، ومساعدي المطورين)، ينهار الاستدعاء المباشر للنموذج عبر ثلاثة أعطال متكررة:

1. **تسرب الأسرار والبيانات الحساسة قبل الإرسال:** يلصق المستخدم مفتاح API (`sk-...`) أو رمز تفويض (`Bearer ...`) أو رقم هوية داخل التذكرة، فينقله التطبيق مباشرة إلى مزوّد خارجي بلا تنقيح، مما يشكل خرقاً أمنياً ومخالفة لنظام حماية البيانات الشخصية (`PDPL`).
2. **انحراف صامت في المخرجات بعد تعديل الموجه (`Silent Prompt Regression`):** يعدّل المهندس جملة في الموجه لتحسين حالة واحدة، فيتراجع تصنيف حوادث الانقطاع الحرجة (`503` أو `انقطاع`) من `critical` إلى `medium` دون أن يكتشف الفريق ذلك إلا بعد شكاوى العملاء.
3. **الارتباط الصلب بمزوّد واحد (`Vendor Lock-In`) وغياب الرصد:** استدعاء مخطط مزوّد واحد مباشرة داخل منطق الأعمال يمنع التبديل السريع عند تعطل المزوّد أو تغيّر التسعير، بينما يترك غياب سجلات `Telemetry` الفريق أعمى أمام تضخم التكلفة وتذبذب الكمون (`p95 Latency`).

بنهاية هذه المحطة ستبني وتختبر خط معالجة إنتاجياً بخمس طبقات مترابطة:
- **حراسة المدخلات (`InputGuard`):** تنظيف الفراغات، ورفض المدخلات الفارغة أو المتجاوزة للحد، وتنقيح الأسرار (`[REDACTED_SECRET]`) قبل مغادرة الطلب لخادمك.
- **مواصفة موجه مُعَنوَنة بالمحتوى (`PromptSpec`):** حفظ `prompt_id` و`prompt_version` وبصمة `sha256` الحتمية وربطها بكل سجل رصد.
- **محوّل مزوّد قابل للاستبدال (`LLMAdapter` عبر `httpx`):** دعم فعلي لكل من `OpenAI Responses API` (`POST /v1/responses`) و`Anthropic Messages API` (`POST /v1/messages`) مع تسجيلات HTTP مسجلة عبر `respx` للاختبارات الحتمية دون اتصال.
- **عقد مخرجات صارم (`Pydantic v2` مع `ConfigDict(extra="forbid")`):** رفض أي حقل دخيل أو قيمة أولوية خارج التعداد المعتمد قبل وصولها للنظام اللاحق.
- **سجلات الرصد وبوابة الاختبار الذهبي (`TelemetryRecord` + `GoldenCheckResult`):** حساب التكلفة الفعلية بالدولار (`USD`) ومقارنة `PROMPT_V1` مقابل `PROMPT_V2` قبل الإطلاق.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

إذا كنت تبني أول خدمة إنتاجية حول النماذج اللغوية اليوم، فابدأ بهذا التكوين الافتراضي بدلاً من تكديس أطر معقدة مبكراً:

| طبقة النظام | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **طبقة النقل (`HTTP`)** | عميل `httpx.Client` موحد خلف بروتوكول `LLMAdapter` يدعم `OpenAI Responses API` و`Anthropic Messages API` | حزمة `SDK` الرسمية أو بوابة `LiteLLM` / `OpenRouter` عند إدارة أكثر من `4` مزوّدين متزامنين | استدعاءات `requests` مبعثرة بلا مهلات (`timeout`) أو ربط منطق الأعمال مباشرة بنص استجابة مزوّد واحد |
| **العقود والتحقق** | `Pydantic v2` مع `ConfigDict(extra="forbid")` لكل طلب ومخرج وسجل رصد | `msgspec` عند الحاجة لسرعة تسلسل فائقة في بوابات عالية الكثافة | قواميس `dict[str, Any]` غير مفحوصة أو استخراج الحقول بتعبيرات نمطية هشة |
| **إصدارات الأوامر** | مواصفة `PromptSpec` محفوظة في `Git` مع بصمة `sha256` مرتبطة بسجل `Telemetry` | نظام إدارة أوامر مثل `Langfuse` عند تعدد فرق المحتوى غير البرمجية | تعديل نص الموجه داخل قاعدة بيانات مباشرة دون سجل إصدارات أو ربط بالاختبارات |
| **اختبارات التكامل المستمر (`CI`)** | تسجيلات HTTP فعلية (`VCR JSON Cassettes`) مركّبة عبر `respx` تمر عبر كود `httpx` الحقيقي | اختبار حي محدود على نموذج منخفض التكلفة في خط أنابيب ليلي (`Nightly CI`) | كتابة دالة `MockLLM` ترجع سلاسل ثابتة وتدّعي أنها تختبر طبقة الشبكة والمزوّد |
| **بوابة الجودة قبل الإطلاق** | مجموعة تحقق ذهبية (`20–50` حالة واقعية عربية وإنجليزية) تعمل حتمياً قبل الدمج | تقييم آلي بمساعدة نموذج محكّم (`LLM-as-a-Judge`) للمهام الإنشائية المفتوحة | الاكتفاء بتجربة يدوية لسؤالين قبل النشر (`Vibe Check`) |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستدعِ نموذجاً لغوياً أصلاً ولا تبنِ خط معالجة متعدد الطبقات إذا كانت المشكلة **حتمية بالكامل ويمكن حلها بقواعد برمجية واضحة أو تعبير نمطي أو استعلام SQL** (مثل التحقق من صيغة رقم ضريبي، أو توجيه تذاكر تحمل رمز خطأ معروف سلفاً مثل `ERR_503` في حقل مهيكل، أو تحويل عملات). إدخال نموذج لغوي في مسار حتمي يضيف كموناً (`300ms–2000ms`) وتكلفة متغيرة واحتمال هلوسة دون أي مكسب وظيفي. احتفظ بالنظام اللغوي حصراً للمدخلات البشرية غير المهيكلة والغامضة.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    REQ["SystemRequest (Pydantic strict)"] --> GUARD["1. InputGuard (Bounds + Secret Redaction)"]
    GUARD --> SPEC["2. PromptSpec (id + version + sha256)"]
    SPEC --> ADAPTER["3. LLMAdapter via httpx (OpenAI Responses / Anthropic Messages)"]
    ADAPTER --> CONTRACT["4. TicketClassification Validator (extra=forbid)"]
    CONTRACT --> TEL["5. TelemetryRecord (Latency + Tokens + USD Cost)"]
    TEL --> GATE["6. GoldenCheckResult (v1 vs v2 Rollout Gate)"]
```

### 1. حساب تكلفة الطلب بدقة الرموز (`Per-Request Token Cost`)

يُسعَّر كل استدعاء لمزوّد النموذج استناداً إلى رموز الإدخال ($T_{\text{in}}$) ورموز الإخراج ($T_{\text{out}}$) بوحدة لكل مليون رمز:

$$\text{Cost}_{\text{USD}} = \frac{T_{\text{in}} \cdot P_{\text{in}} + T_{\text{out}} \cdot P_{\text{out}}}{10^6}$$

على سبيل المثال، في `gpt-4.1-mini` (`$0.40` لكل مليون رمز إدخال و`$1.60` لكل مليون رمز إخراج)، يكلّف استدعاء فيه `168` رمز إدخال و`35` رمز إخراج تحديداً `$0.00012320`، بينما يكلّف الطلب المكافئ على `claude-sonnet-4-20250514` (`$3.00 / $15.00`) نحو `$0.00114600` (أي أعلى بحوالي `9.3×`). هذا الفرق يبرر وجود طبقة `TelemetryRecord` من اليوم الأول.

### 2. بوابة الانحدار الذهبي (`Golden Check Pass Rate`)

قبل ترقية أي موجه من `v1` إلى `v2`، نختبره على مجموعة حالات ذهبية ثابتة $N$ ونقيس نسبة المطابقة الصارمة:

$$\text{PassRate}(v) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\!\left[\hat{y}_i(v) = y_i^{\star}\right]$$

في خط الأنابيب المرفق، يحقق `PROMPT_V1` نسبة `50.0%` (`2/4`) لأنه يخطئ في تصعيد حوادث الانقطاع (`503` و`انقطاع`)، فتمنع البوابة ترقيته تلقائياً، بينما يحقق `PROMPT_V2` نسبة `100.0%` (`4/4`) عبر كل من `OpenAI` و`Anthropic`.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرب مفاتيح API إلى المزوّد الخارجي** | ظهور `sk-...` أو `Bearer ...` في سجلات التدقيق الأمني لطلبات `HTTP` الصادرة | تمرير نص التذكرة الخام مباشرة إلى النموذج دون مرحلة تنقيح | تطبيق `InputGuard.check_and_sanitize()` قبل `PromptSpec.render()` وتسجيل عداد `secrets_redacted` في `TelemetryRecord` |
| **2. تراجع صامت بعد تعديل الموجه** | انخفاض حاد في تصعيد حوادث `critical` دون أي خطأ برمجي (`HTTP 200`) | تعديل نص الموجه بلا بصمة إصدار (`sha256`) وبلا اختبار ذهبي في `CI` | ربط كل طلب بوسم `prompt_version` و`prompt_sha256` وفرض بوابة `run_golden_check()` قبل أي نشر |
| **3. حقول دخيلة تكسر المستهلك اللاحق** | ظهور مفاتيح غير متوقعة أو قيم أولوية مثل `"urgent_now"` تسبب تعطل قاعدة البيانات | تحليل JSON الخام دون عقد صارم يرفض القيم خارج التعداد | استخدام `Pydantic v2` مع `ConfigDict(extra="forbid")` وحقول `Literal[...]` ورفض المخرج برمز `validation_error` |
| **4. تعطل مزوّد واحد يشل الخدمة كاملة** | ارتفاع أخطاء `HTTP 503` في سجلات `provider_error` لمدة دقائق طويلة | ربط منطق الأعمال مباشرة بمخطط مزوّد واحد (`OpenAI` فقط مثلاً) | عزل الاستدعاء خلف بروتوكول `LLMAdapter` بحيث يمكن التحويل إلى `AnthropicMessagesAdapter` دون تعديل سطر في `AISystemLifecyclePipeline` |
| **5. اختبارات `CI` وهمية لا تكشف كسر `HTTP`** | الاختبارات تنجح محلياً لكن التطبيق يفشل فور إرساله أول طلب حقيقي بسبب ترويسة مفقودة | استبدال العميل بكائن `Mock` لا يمر أصلاً على كود التسلسل أو الترويسات | استخدام `httpx` الحقيقي مع تسجيلات `JSON VCR` عبر `respx` للتحقق من الترويسات (`Authorization`، `anthropic-version`) وبنية `JSON` |
| **6. تجاهل حالات الفشل في سجل الرصد** | لوحة المراقبة تظهر نسبة نجاح `100%` بينما يشتكي المستخدمون من أخطاء متكررة | تسجيل `TelemetryRecord` فقط في مسار النجاح وإهمال كتل `except` | التقاط كل فئة خطأ (`guard_rejected`، `validation_error`، `provider_error`) وتسجيلها مع `latency_ms` و`error_detail` |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل الكود المرفق بنمطين صريحين دون أي تضليل:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` أو `ANTHROPIC_API_KEY` عبر `resolve_api_key()` (من `google.colab.userdata` أولاً في Colab ثم متغيرات البيئة محلياً) ويرسل طلبات `httpx` حقيقية إلى `https://api.openai.com/v1/responses` أو `https://api.anthropic.com/v1/messages`.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب شريط استجابات HTTP مسجل صراحةً ([`examples/fixtures/recorded_provider_cassette.json`](examples/fixtures/recorded_provider_cassette.json)) عبر `respx` ليختبر نفس كود `httpx` والترويسات وتحليل JSON دون أي كلفة مالية أو اتصال شبكي.

```bash
# تشغيل خط دورة الحياة والمقارنة الذهبية بين v1 وv2 عبر VCR HTTP Cassette
PYTHONDONTWRITEBYTECODE=1 python3 examples/ai_lifecycle_simulator.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_lifecycle_checkpoint.py
```

### توزيع الوقت المقترح (90 دقيقة)

1. **القراءة والقرارات المعمارية (20 دقيقة):** استيعاب الطبقات الخمس، ومعادلة التكلفة، وقاعدة متى لا نستخدم النموذج اللغوي، وأنماط الأعطال الستة.
2. **البناء والتشغيل في Colab (25 دقيقة):** تنفيذ خلايا [`notebook.ipynb`](notebook.ipynb) لفحص طلبات `OpenAI Responses` و`Anthropic Messages` عبر `respx` ومقارنة `PROMPT_V1` مقابل `PROMPT_V2`.
3. **الكسر والتشخيص (15 دقيقة):** تمرير تذكرة تحوي سراً مسرباً، ومخرجاً يحمل حقلاً دخيلاً، واستجابة `HTTP 503`، والتحقق من تسجيلها جميعاً في `telemetry_log`.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحديات [`assignment.md`](assignment.md) وخلية `# TODO` في الدفتر واجتياز جميع اختبارات [`tests/test_lifecycle_checkpoint.py`](tests/test_lifecycle_checkpoint.py).

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — المرجع العملي الأهم لبناء تدفقات عمل بسيطة وقابلة للتحقق حول النماذج قبل التعقيد الوكيل.
- [OpenAI API — Production Best Practices](https://developers.openai.com/api/docs/guides/production-best-practices) — قائمة الممارسات الإنتاجية لإدارة الموثوقية والتكلفة والأمان والمراقبة.
- [HTTPX Documentation](https://www.python-httpx.org/) — التوثيق الرسمي لعميل HTTP الحديث في بايثون مع إدارة المهلات وتجمع الاتصالات.
- [Pydantic v2 — Models & Strict Validation](https://docs.pydantic.dev/latest/concepts/models/) — بناء العقود الصارمة (`ConfigDict(extra="forbid")`) للطلبات والمخرجات وسجلات الرصد.
- [RESPX — Mock HTTPX with VCR-Style Routes](https://lundberg.github.io/respx/) — اعتراض واختبار طلبات `httpx` حتمياً في التكامل المستمر دون تعطيل كود النقل الحقيقي.

### مراجع مرئية اختيارية (YouTube — خارج وقت المحطة)
- [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) *(EN — ساعة واحدة)* — مقدمة مفاهيمية واضحة لطبيعة النماذج اللغوية بوصفها نواة نظام برمجي أوسع.
- [Stanford Online — CS336: Language Modeling from Scratch](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN — سلسلة أكاديمية متقدمة للتوسع لاحقاً)* — تغوص في هندسة النماذج وكفاءة الاستدلال والأنظمة الإنتاجية.

[المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: واجهات النماذج والرموز](../02-model-apis-tokens-and-context/README.md)
