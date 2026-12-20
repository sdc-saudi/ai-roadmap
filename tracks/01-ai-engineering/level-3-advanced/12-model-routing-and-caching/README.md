[المحطة السابقة: هندسة السياق وأنماط السياق الطويل](../11b-context-engineering-and-long-context-patterns/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حقن الأوامر والتحكم بالوصول](../13-prompt-injection-and-access-control/README.md)

# توجيه النماذج والتخزين المؤقت الدلالي (`Model Routing & Semantic Caching`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/12-model-routing-and-caching/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` معمارية البوابة واقتصاديات التوجيه + `45 د` بناء وتجربة في Colab + `30 د` اختبار التصادمات وتسميم الكاش + `35 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | بوابة المزودين والتخزين المؤقت للموجه (`05b`)، وهندسة السياق وأنماط السياق الطويل (`11b`) |
| **الحزم الفعلية** | `qdrant-client`، `pydantic`، `numpy`، `tiktoken`، `httpx`، `respx`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/router_and_semantic_cache.py`](examples/router_and_semantic_cache.py) · [`examples/fixtures/recorded_routing_cassette.json`](examples/fixtures/recorded_routing_cassette.json) · [`assignment.md`](assignment.md) · [`tests/test_routing_and_caching_checkpoint.py`](tests/test_routing_and_caching_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

إرسال كل استعلام وارد إلى أغلى نموذج استدلالي (`Frontier Model`) يبدد `65%–85%` من الميزانية ويرفع الكمون بلا مبرر هندسي. لكن بناء بوابة توجيه وتخزين مؤقت ساذجة يفتح ثلاثة مخاطر إنتاجية جسيمة تفوق قيمة التوفير المالي:

1. **التصادمات الكاذبة عند عتبات تشابه متساهلة (`< 0.92`):** ضبط عتبة الكاش الدلالي عند `0.72` أو `0.82` أو حتى `0.85` يعيد إجابة `"كيف أحذف حسابي؟"` لمستخدم يسأل `"كيف أنشئ حساباً؟"` (تشابه جيب التمام بينهما `~0.865` بسبب اشتراكهما في محور الحساب). لذلك نفرض في هذه المحطة حداً أدنى صارماً لا يُكسر: **`similarity_threshold >= 0.92`** عبر `Pydantic v2` وطبقة `Qdrant` معاً.
2. **تسرب البيانات بين المستأجرين والصلاحيات (`Cross-Tenant / Cross-Role Leakage`):** مشاركة فهرس كاش واحد دون ترشيح إلزامي على مستوى `tenant_id` و`role` يسرّب إجابة مبنية على وثيقة مالية لمدير (`admin`) إلى موظف عادي (`member`) أو عميل في مؤسسة أخرى.
3. **تسميم الكاش (`Cache Poisoning`):** تخزين إجابة تحوي بيانات شخصية (`PII` مثل البريد أو الجوال السعودي أو رقم الهوية)، أو إجابة ممتنعة (`abstained=True`)، أو إجابة منخفضة الثقة (`< 0.80`)، أو بيانات لحظية (`الآن` / `اليوم`) يحوّل الكاش إلى مصدر دائم للأخطاء وانتهاكات نظام حماية البيانات الشخصية (`PDPL`).

بنهاية هذه المحطة ستبني وتختبر بوابة متكاملة `RoutedCachedGateway` تجمع بين ثلاث طبقات إنتاجية:
- **الطبقة الأولى (`Tier 1 Exact + Provider Prefix Cache`):** مفتاح `SHA-256` معزول بنطاق `tenant_id:role` مع حساب رموز `tiktoken` ومراقبة `cached_tokens` لدى المزود.
- **الطبقة الثانية (`Tier 2 Qdrant Semantic Cache >= 0.92`):** مخزن `QdrantClient(":memory:")` بمتجهات `numpy` مطبَّعة (`L2`)، وترشيح صارم على `tenant_id` و`role`، وصلاحية زمنية (`TTL`)، وحارس تسميم الكاش (`CachePoisoningGuard`).
- **موجّه التعاقب وجهد الاستدلال (`Cascade & Reasoning-Effort Router`):** يوجّه الاستعلامات البسيطة إلى المسار السريع (`gpt-4.1-mini` بجهد `low`)، ويجرّب المسار السريع أولاً للاستعلامات المتوسطة مع **تصعيد تلقائي (`Cascade Escalation`)** إلى `gpt-4.1` (`medium`) فقط عند فشل بوابة الثقة أو مخطط `Pydantic v2` الصارم، ويرسل المهام المعمارية المعقدة مباشرة إلى `o4-mini` (`high`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| الطبقة | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **الكاش الحرفي (`Tier 1`)** | `SHA-256(tenant_id:role:normalized_query)` في `Redis` أو ذاكرة محلية + `TTL` صريح | الاعتماد على `Provider Prompt Caching` وحده إذا كانت الاستعلامات فريدة دائماً | تخزين مفتاح الكاش بنص السؤال الخام دون `tenant_id` و`role` |
| **الكاش الدلالي (`Tier 2`)** | **`Qdrant`** بترشيح إلزامي (`tenant_id` + `role`) وعتبة صارمة **`>= 0.92`** | **`Redis Stack` (RediSearch Vector)** إذا كان فريقك يشغل Redis بالفعل لكاش الجلسات | ضبط العتبة تحت `0.92` (`0.72` / `0.82` / `0.85`) أو السماح بتخزين بيانات `PII` |
| **توجيه النماذج (`Router`)** | **التعاقب المشروط (`Cascade Routing`)**: محاولة `fast` (`gpt-4.1-mini`) ثم التصعيد إلى `frontier` عند انخفاض الثقة أو فشل المخطط | مصنّف خفيف مسبق (`RouteLLM` / `BERT Classifier`) عند حركة مرور ضخمة لتفادي زمن المحاولة المزدوجة | إرسال `100%` من الطلبات إلى نموذج `Frontier` أو استخدام قواعد طول النص فقط |
| **جهد الاستدلال (`Reasoning Effort`)** | `low` للاستعلامات الروتينية، و`medium` لتصعيد السياسات، و`high` للتصميم المعماري والتحليل متعدد الخطوات | تثبيت `low` مع `Structured Outputs` لمسارات زمن الاستجابة الفائق (`< 800ms`) | تفعيل `high` على أسئلة الدعم الشائعة مما يضاعف الكمون والفاتورة |
| **البوابة والمراقبة** | طبقة بوابة موحدة (`Cloudflare AI Gateway` أو بوابة Python داخلية) تسجل `cache_hit_rate` و`escalation_rate` و`savings_pct` | خدمة `FastAPI` داخلية مع `httpx` و`OpenTelemetry` عند وجود قيود إقامة بيانات (`PDPL`) | استدعاء المزودين مباشرة من الشيفرة الأمامية بلا ميزانيات ولا عزل كاش |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تفعّل **التخزين المؤقت الدلالي (`Semantic Cache`)** في الحالات التالية:
> 1. **الاستعلامات اللحظية والمتقلبة زمنياً:** أسعار الأسهم، وأسعار الصرف، وحالة الطلبات الحية، وتوقعات الطقس — يجب أن تتجاوز القراءة والكتابة (`bypassed_volatile`).
> 2. **الاستجابات المخصصة التي تحوي بيانات شخصية (`PII`) أو سياق مستخدم فريد:** لا يجوز تخزين إجابة تذكر بريداً أو جوالاً أو رقم هوية داخل كاش مشترك حتى داخل نفس المستأجر.
> 3. **المجالات الحرجة الحساسة للنفي والتفاصيل الدقيقة** (الجرعات الطبية، والفتاوى النظامية الدقيقة، وتحويلات مالية) حيث يمكن لتغيير كلمة واحدة أن يقلب الحكم مع بقاء التشابه الدلالي مرتفعاً؛ اكتفِ فيها بكاش البادئة لدى المزود (`Provider Prompt Caching`) وكاش التطابق التام فقط.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    REQ["Query + tenant_id + role"] --> VOL{"Volatile / Real-Time?"}
    VOL -- "Yes" --> ROUTE["Complexity & Cascade Router"]
    VOL -- "No" --> T1{"Tier 1: Exact SHA-256 Hit?"}
    T1 -- "Hit" --> OUTC["Cached Reply ($0, ~1.2ms)"]
    T1 -- "Miss" --> T2{"Tier 2: Qdrant Scoped Hit (sim >= 0.92)?"}
    T2 -- "Hit" --> OUTC
    T2 -- "Miss" --> ROUTE
    ROUTE -- "Simple" --> FAST["Fast Model (gpt-4.1-mini, low)"]
    ROUTE -- "Medium (Cascade)" --> TRYFAST["Try Fast -> Schema & Confidence Gate"]
    TRYFAST -- "Pass" --> GUARD["Cache-Poisoning Guard (PII / Abstain / Conf)"]
    TRYFAST -- "Fail -> Escalate" --> FRMED["Frontier (gpt-4.1, medium)"]
    ROUTE -- "Complex" --> FRHIGH["Frontier (o4-mini, high)"]
    FAST --> GUARD
    FRMED --> GUARD
    FRHIGH --> GUARD
    GUARD -- "Safe" --> STORE["Write Tier 1 + Qdrant (TTL)"]
    GUARD -- "Blocked" --> RETURN["Return Without Caching"]
```

### 1. قرار التطابق الدلالي الصارم (`>= 0.92`)

لأي متجهين مطبَّعين ($\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$) ضمن نفس النطاق المعزول (`tenant_id` و`role`) وضمن نافذة الصلاحية ($t < t_{\text{exp}}$):

$$\text{SemanticHit}(\mathbf{u}, \mathbf{v}) \iff \cos(\mathbf{u}, \mathbf{v}) = \mathbf{u}^\top \mathbf{v} \ge \tau, \qquad \tau \ge 0.92$$

أي قيمة $\tau < 0.92$ مرفوضة برمجياً في `GatewayConfig` و`TwoTierScopedCache` لمنع تصادم النوايا المتعاكسة (مثل `حذف الحساب` مقابل `إنشاء الحساب` عند $\cos \approx 0.865$).

### 2. التكلفة الممزوجة للبوابة (`Blended Cost`) ونسبة التوفير

بفرض نسبة إصابة الكاش الإجمالية $h = h_{\text{exact}} + h_{\text{semantic}}$، وتوزيع الطلبات الفائتة على المسار السريع ($p_{\text{fast}}$) ومسار التعاقب المصعَّد ($p_{\text{esc}}$ الذي يدفع محاولة السريع ثم الرائد) والمسار المعقد المباشر ($p_{\text{frontier}}$):

$$C_{\text{blended}} = (1 - h) \cdot \Big[ p_{\text{fast}} C_{\text{fast}} + p_{\text{esc}} (C_{\text{fast}} + C_{\text{frontier}}) + p_{\text{frontier}} C_{\text{frontier}} \Big]$$

$$\text{Cost Savings \%} = \left(1 - \frac{C_{\text{blended}}}{C_{\text{all-frontier}}}\right) \times 100\%$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تصادم نوايا متعاكسة في الكاش الدلالي** | مستخدم يسأل `"كيف أنشئ حساباً؟"` يتلقى خطوات حذف الحساب فوراً | ضبط عتبة تشابه منخفضة (`0.72` أو `0.82` أو `0.85`) | فرض حد أدنى غير قابل للكسر `similarity_threshold >= 0.92` في `GatewayConfig` واختبار أزواج النفي والتضاد آلياً |
| **2. تسرب كاش بين الصلاحيات أو المستأجرين** | مستخدم `member` أو مستأجر `tenant-b` يسترجع إجابة `admin` في `tenant-a` | غياب `Filter` إلزامي على الحقلين `tenant_id` و`role` في استعلام `Qdrant` | تضمين `tenant_id:role` في مفتاح `SHA-256` وفرض `FieldCondition` مزدوج في كل استعلام `Qdrant` |
| **3. تسميم الكاش بالبيانات الشخصية (`PII`)** | تكرار ظهور بريد إلكتروني أو جوال سعودي أو رقم هوية لعميل في ردود عملاء آخرين | تخزين مخرجات النموذج مباشرة في الكاش دون فحص تنظيمي | تشغيل `CachePoisoningGuard` قبل كل عملية كتابة لرفض البريد والجوال السعودي ورقم الهوية وبطاقات الدفع |
| **4. تخزين الامتناع أو الردود الضعيفة للأبد** | إجابة `"لا تتوفر معلومات"` تعود من الكاش حتى بعد تحديث قاعدة المعرفة | السماح بتخزين `abstained=True` أو `confidence < 0.80` أو غياب `TTL` | منع تخزين الامتناع والردود منخفضة الثقة وفرض `TTL` صارم على طبقتي الكاش |
| **5. إرجاع بيانات متقلبة قديمة** | السؤال `"ما سعر الصرف الآن؟"` يعود بقيمة قديمة من الكاش | مرور الاستعلامات اللحظية عبر طبقة قراءة الكاش | تفعيل كاشف الكلمات المتقلبة زمنياً لتجاوز القراءة والكتابة معاً (`bypassed_volatile`) |
| **6. تصعيد غير منضبط يرفع التكلفة والكمون** | نسبة `cascade_escalations` تتجاوز `60%` فتدفع الفاتورة سعر النموذجين معاً | إرسال المهام المعمارية المعقدة عبر المسار السريع أولاً بدلاً من التوجيه المباشر | توجيه المهام المعقدة مباشرة إلى `frontier` (`o4-mini`, `high`) وقصر التعاقب على المهام المتوسطة فقط |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل [`examples/router_and_semantic_cache.py`](examples/router_and_semantic_cache.py) بنمطين صريحين:
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` عبر `google.colab.userdata` أولاً ثم متغيرات البيئة، ويرسل طلبات `httpx` حقيقية إلى `POST /v1/responses` مع مخطط `StructuredAnswer` صارم (`strict: true`) ومعامل `reasoning.effort`.
- **الوضع المسجّل للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يعترض الطلبات عبر `respx.MockRouter` ويعيد استجابات مسجّلة في [`examples/fixtures/recorded_routing_cassette.json`](examples/fixtures/recorded_routing_cassette.json) مع تشغيل فعلي لمخزن `QdrantClient(":memory:")` وحسابات `tiktoken` و`numpy`.

```bash
# تشغيل البوابة ومقاييس التوفير محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/router_and_semantic_cache.py

# تشغيل بوابة اختبارات إثبات البناء (Proof-of-Build Checkpoint)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_routing_and_caching_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **معمارية البوابة واقتصاديات التوجيه (25 دقيقة):** استيعاب طبقتي الكاش، وحد العتبة الصارم `>= 0.92`، ومعادلة التكلفة الممزوجة.
2. **التطبيق العملي في Colab (45 دقيقة):** تشغيل خلايا [`notebook.ipynb`](notebook.ipynb) لمقارنة التطابق الحرفي والدلالي والتوجيه التعاقبي.
3. **اختبار التصادمات وتسميم الكاش (30 دقيقة):** إثبات رفض تصادم `"حذف الحساب"` مقابل `"إنشاء الحساب"`، وفحص عزل `Qdrant`، واختبار حارس `PII` والامتناع.
4. **بوابة إثبات البناء (35 دقيقة):** إنجاز تحديات [`assignment.md`](assignment.md) وإكمال خلية `# TODO` واجتياز حزمة `pytest` بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [OpenAI API Docs — Prompt Caching Guide](https://developers.openai.com/api/docs/guides/prompt-caching) — تقليل تكلفة وزمن معالجة البادئات المتكررة وتتبع `cached_tokens`.
- [OpenAI API Docs — Reasoning Models & Effort Controls](https://developers.openai.com/api/docs/guides/reasoning) — ضبط `reasoning.effort` (`low` / `medium` / `high`) والموازنة بين الكمون والدقة.
- [Redis Docs — Semantic Caching Use Case](https://redis.io/docs/latest/develop/use-cases/semantic-cache/) — تصميم التخزين المؤقت الدلالي وإدارة العتبة وزمن الصلاحية (`TTL`).
- [Qdrant Documentation — Payload Filtering Concepts](https://qdrant.tech/documentation/concepts/filtering/) — تطبيق ترشيح صارم بالبيانات الوصفية لعزل المستأجرين والصلاحيات داخل الكاش الدلالي.
- [Cloudflare Docs — AI Gateway](https://developers.cloudflare.com/ai-gateway/) — أنماط بوابة الذكاء الاصطناعي للتخزين المؤقت وتحديد المعدلات والتحويل الاحتياطي.
- [Ong et al. (arXiv:2406.18665) — RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665) — الورقة البحثية المرجعية لتوجيه النماذج ومفاضلة الجودة والتكلفة.

### شروحات مرئية مختارة (YouTube)
- [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) *(EN)* — *المفاضلة بين قدرات النماذج وزمن الاستجابة وتكلفتها التشغيلية.*
- [Stanford Online — CS336: Language Modeling from Scratch (18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN)* — *هندسة النماذج اللغوية وكفاءة الاستدلال والأنظمة الإنتاجية.*

[المحطة السابقة: هندسة السياق وأنماط السياق الطويل](../11b-context-engineering-and-long-context-patterns/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حقن الأوامر والتحكم بالوصول](../13-prompt-injection-and-access-control/README.md)
