[الوحدة السابقة: الذكاء الاصطناعي المسؤول والأمن](../06-responsible-ai-and-security/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: NumPy وPandas](../08-numpy-and-pandas/README.md)

# واجهات البرمجة وتنسيق JSON الموثوق (`HTTP` و`httpx` و`Pydantic v2`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/07-apis-and-json/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | إلزامية لمسارات التطبيق (`Applied Mandatory`: مسارات `01` و`05` و`08`) — دفتر Colab تفاعلي (`Colab Notebook`) |
| **الوقت الواقعي** | **105 دقيقة** (`25 د` عقود HTTP و`httpx` و`Pydantic v2` الصارم + `35 د` تشغيل الخادم المحلي وإعادة المحاولة مع `Retry-After` + `25 د` كسر وتشخيص وتحدي `# TODO` + `20 د` بوابة `pytest`) |
| **المتطلب السابق** | [الوحدة 02 — أساسيات بايثون](../02-python/README.md) و[الوحدة 06 — الذكاء الاصطناعي المسؤول والأمن](../06-responsible-ai-and-security/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rest_client_and_schema.py`](examples/rest_client_and_schema.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_apis_checkpoint.py`](tests/test_apis_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

كل تفاعل حديث مع نماذج الذكاء الاصطناعي وأنظمة الاسترجاع (`RAG`) وخوادم الأدوات (`MCP`) يمر عبر طلبات **HTTP/REST** وحمولات **JSON**. أغلب أعطال خدمات الذكاء الاصطناعي الإنتاجية لا تقع داخل النموذج نفسه، بل عند حدود الشبكة والبيانات: استدعاءات بلا مهلة زمنية (`timeout`) تجمد الخادم إلى الأبد، أو إعادة محاولة عشوائية على خطأ `401`/`422` تغرق المزود بطلبات فاشلة، أو تجاهل ترويسة `Retry-After` عند `429`، أو قبول قيمة منطقية `True` كرقم صحيح `1` بسبب فخ بايثون `isinstance(True, int) == True`، أو فساد النصوص العربية داخل السجلات عند نسيان `ensure_ascii=False`.

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- تشغيل خادم `http.server.HTTPServer` محلي معزول على منفذ ديناميكي (`127.0.0.1:0`) في [`examples/rest_client_and_schema.py`](examples/rest_client_and_schema.py) يحاكي `401` و`422` و`429` (مع ترويسة `Retry-After`) و`500` واستجابة عربية بترميز `UTF-8`.
- بناء عميل **`httpx.Client`** مرن بمهلة زمنية صريحة (`httpx.Timeout`) يفشل فوراً (`Fail-Fast`) على `401`/`422`، ويتعافى تلقائياً من `429` و`500` مع احترام `Retry-After` والتأخير الأُسّي المحدود (`Bounded Exponential Backoff`).
- فرض عقود مخرجات مهيكلة حديثة (`TriageResponse` و`TokenUsage` بدلاً من بنية `choices[0]` القديمة) عبر **`Pydantic v2`** بوضع صارم (`ConfigDict(strict=True, extra="forbid")`) يرفض فخ `bool` كرقم `int` ويرفض الحقول المجهولة الإضافية.
- اجتياز جميع اختبارات [`tests/test_apis_checkpoint.py`](tests/test_apis_checkpoint.py) بنسبة `100%`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

اختر عميل HTTP ومدقق العقود بما يتوافق مع متطلبات الخدمة وحجم الاعتماديات:

| الطبقة أو المهمة | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **عميل HTTP في بايثون** | **`httpx`** (`Client` و`AsyncClient` مع `httpx.Timeout` صريح ودعم `HTTP/2`) | استخدم **`urllib.request`** في سكربتات CI التمهيدية التي تشترط صفر اعتماديات خارجية | استدعاء `requests.post` أو `urlopen` دون تحديد `timeout=` أبداً |
| **التحقق من عقود JSON** | **`Pydantic v2`** مع **`ConfigDict(strict=True, extra="forbid")`** و`StrictInt`/`StrictStr` | استخدم فحصاً يدوياً خفيفاً (`validate_strict_int`) فقط في أدوات بلا مكتبات خارجية | الثقة العمياء بقاموس `resp.json()` أو فحص `isinstance(x, int)` دون استبعاد `bool` |
| **سياسة إعادة المحاولة (`Retries`)** | **الفشل الفوري على `4xx` غير `429`** + إعادة محدودة على `429/5xx` تحترم **`Retry-After`** مع تأخير أُسّي محدود | أضف `tenacity` وتشتيتاً عشوائياً (`Full Jitter`) عند وجود آلاف العملاء المتزامنين | إعادة المحاولة على `401` أو `422` أو كتابة حلقة `while True` بلا حد أقصى |
| **ترميز JSON العربي** | **`UTF-8` صريح + `json.dumps(..., ensure_ascii=False)`** مع ترويسة `charset=utf-8` | اترك `ensure_ascii=True` فقط عند التوافق القسري مع أنظمة طرف ثالث قديمة لا تدعم `UTF-8` | طباعة سجلات عربية مرمّزة مثل `\u0641\u0627...` تعيق التتبع والتدقيق |
| **تصميم استجابات AI** | **عقود مخرجات مهيكلة صريحة (`TriageResponse` + `TokenUsage` مع `cached_tokens`)** | حافظ على طبقة محوّل (`Adapter`) عند التعامل مع مزودين يختلف شكل استجابتهم | بناء كود التطبيق على مسارات متداخلة هشة مثل `data["choices"][0]["message"]` دون تحقق |

> **متى لا تستخدم `httpx` أو `Pydantic` أصلاً؟**
> لا تُثقل سكربت تهيئة صغير يعمل داخل بيئة محدودة بلا إنترنت ولا اعتماديات خارجية (مثل أداة فحص بيئة قبل تثبيت الحزم) بمكتبات `httpx` و`pydantic`؛ فالمكتبة القياسية `urllib.request` و`json` كافية هناك. وكذلك في خطوط معالجة ملفات JSONL ضخمة بملايين الصفوف (`> 1 GB`)، تجنّب إنشاء ملايين كائنات Python الكاملة عبر التحقق السطري المتكرر إذا كان `Polars` أو `DuckDB` أو `TypeAdapter.validate_json` الجماعي أسرع بعشرات المرات.

---

## تدفق الطلب والاستجابة المرن ومعادلة التأخير الأُسّي

```mermaid
sequenceDiagram
    participant C as "httpx.Client (Timeout + Retries)"
    participant S as "Local HTTPServer (/v1/triage)"
    participant P as "Pydantic v2 (strict=True, extra=forbid)"
    C->>S: POST /v1/triage (Wrong Token)
    S-->>C: 401 Unauthorized (Fail-Fast: 1 attempt, 0 retries)
    C->>S: POST /v1/triage (Valid Bearer + Arabic UTF-8 JSON)
    S-->>C: 429 Too Many Requests + Retry-After header
    C->>S: Retry #2 after Retry-After delay
    S-->>C: 500 Internal Server Error (Transient)
    C->>S: Retry #3 after Exponential Backoff
    S-->>C: 200 OK + UTF-8 JSON
    C->>P: TriageResponse.model_validate(data)
    P-->>C: Verified Strict TriageResponse
```

عند غياب ترويسة `Retry-After`، نحسب زمن الانتظار قبل المحاولة $k$ عبر التأخير الأُسّي المحدود بسقف $t_{\max}$ (ومع تشتيت عشوائي $\epsilon$ في الأنظمة الموزعة لمنع عاصفة الطلبات المتزامنة `Thundering Herd`):

$$t_k = \min\!\left(t_{\max},\; t_0 \cdot 2^{k-1}\right) + \epsilon, \qquad \epsilon \sim \mathcal{U}(0, j)$$

### مرجع سريع لأكواد حالة HTTP في أنظمة الذكاء الاصطناعي

| الرمز | التصنيف | هل نعيد المحاولة؟ | التصرف الهندسي الصحيح |
| :-: | :--- | :-: | :--- |
| `200 / 201` | نجاح | لا | مرّر الاستجابة فوراً إلى `Pydantic v2` (`model_validate`) قبل قراءة أي حقل |
| `400 / 422` | خطأ عقد/مدخلات | لا (فشل فوري) | أصلح بنية الطلب المرسل؛ إعادة المحاولة ستفشل بنفس الخطأ دائماً |
| `401 / 403` | مصادقة/صلاحيات | لا (فشل فوري) | راجع `Authorization: Bearer ...` وصلاحية المفتاح دون كشف قيمته في السجلات |
| `429` | تجاوز حد الطلبات | نعم (محدود) | احترم ترويسة `Retry-After` أولاً، ثم طبّق التأخير الأُسّي المحدود |
| `500 / 502 / 503` | عطل مؤقت في الخادم | نعم (محدود) | أعد المحاولة بعد تأخير أُسّي مع تسجيل `attempts` و`request_id` |

---

## أعطال واجهات البرمجة الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان المهلة الزمنية (`Timeout`)** | توقف العامل (`Worker`) عن استقبال أي طلبات جديدة دون استثناء | انتظار مقبس TCP معلق للأبد عند تعثر الخادم البعيد | اضبط `httpx.Timeout(5.0, connect=2.0)` صراحةً في كل عميل |
| **2. إعادة المحاولة على `401` و`422`** | تضاعف فواتير الفشل أو حظر عنوان IP الخاص بك | كتابة شرط إعادة محاولة أعمى على كل `status_code != 200` | افصل `FAIL_FAST_STATUS_CODES` عن `RETRYABLE_STATUS_CODES` بصراحة |
| **3. فخ `isinstance(True, int) == True`** | قبول `priority=True` أو `input_tokens=True` كأنه الرقم `1` صمتاً | في بايثون النوع `bool` يرث من `int` | استخدم `ConfigDict(strict=True)` في `Pydantic v2` أو افحص `isinstance(v, bool)` قبل `int` |
| **4. تجاهل الحقول الإضافية (`Silent Schema Drift`)** | تغيّر اسم حقل في واجهة المزود فتم تجاهله صمتاً بقيم افتراضية خاطئة | ترك `extra="ignore"` الافتراضي في نماذج التحقق | فعّل `extra="forbid"` في اختبارات العقود والخدمات الحساسة لكشف الانحراف مبكراً |
| **5. تشوه النصوص العربية في JSON** | ظهور سلاسل `\u0645\u0631\u062d\u0628` في السجلات أو الملفات المحفوظة | القيمة الافتراضية `ensure_ascii=True` في `json.dumps` | استخدم `json.dumps(obj, ensure_ascii=False)` وترميز `utf-8` الصريح |
| **6. تسرب المقابس والخيوط في الاختبارات** | تحذير `ResourceWarning` أو تعليق `pytest` بعد انتهاء الاختبارات | فتح `HTTPServer` أو `httpx.Client` دون `with` أو `shutdown()` | غلّف الخادم داخل `@contextmanager` (`running_mock_server`) والعميل داخل `with httpx.Client(...)` |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لتشغيل الخادم المحلي الحقيقي `HTTPServer`، واختبار عميل `httpx` عبر سيناريوهات `401` و`422` و`429` (`Retry-After`) و`500` و`200` العربي، ثم اختبار رفض `Pydantic v2` الصارم لفخ `bool` وللحقول الإضافية، وأخيراً إكمال تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل المثال المستقل وبوابة `pytest` من داخل مجلد الوحدة:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/rest_client_and_schema.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_apis_checkpoint.py
```

### توزيع الوقت المقترح (105 دقيقة)

1. **عقود HTTP و`httpx` و`Pydantic v2` (25 دقيقة):** استيعاب رموز الحالة، وترويسة `Retry-After`، ووضع `ConfigDict(strict=True, extra="forbid")`.
2. **التطبيق التفاعلي في الدفتر (35 دقيقة):** تشغيل الخادم المحلي وعميل `httpx` في [`notebook.ipynb`](notebook.ipynb) ومراقبة التعافي الحقيقي عبر `429` و`500` والذهاب والإياب للنص العربي.
3. **الكسر والتشخيص وإكمال تحدي `# TODO` (25 دقيقة):** اختبار فخ `bool`، والحقول الإضافية، وبناء نموذج التحقق الصارم لملخص الاستدعاءات في خلية `# TODO`.
4. **بوابة إثبات البناء (20 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_apis_checkpoint.py`](tests/test_apis_checkpoint.py) بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [MDN Web Docs — An Overview of HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Overview) — المرجع القياسي لفهم بنية طلبات واستجابات HTTP والترويسات والاتصال.
- [MDN Web Docs — HTTP Response Status Codes](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status) — الدليل الدقيق لمعاني أكواد الحالة (`401` و`422` و`429` و`500` و`503`) ومتى يُعاد الطلب.
- [HTTPX Official Quickstart (`httpx`)](https://www.python-httpx.org/quickstart/) — التوثيق الرسمي لعميل HTTP الحديث في بايثون مع `Client` و`Timeout` وترويسات الطلبات.
- [Pydantic v2 — Models & Validation](https://pydantic.dev/docs/validation/latest/concepts/models/) — بناء عقود البيانات والتحقق من مخرجات JSON المهيكلة في بايثون الحديثة.
- [Pydantic v2 — Strict Mode (`strict=True`)](https://pydantic.dev/docs/validation/latest/concepts/strict_mode/) — منع التحويل الضمني الخفي ورفض فخ `bool` كرقم `int` بدقة تامة.
- [JSON Schema — Getting Started Step-by-Step](https://json-schema.org/learn/getting-started-step-by-step) — قواعد توصيف عقود JSON والتحقق منها عبر الأنظمة.
- [Python Standard Library — `json` Module](https://docs.python.org/3/library/json.html) — تفاصيل `ensure_ascii=False` والتسلسل الآمن لنصوص `UTF-8`.

### شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN — مدخل تطبيقي شامل لواجهات REST APIs وطلبات HTTP وJSON)*.
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN — بناء واختبار واجهات برمجة حديثة بعقود Pydantic في بايثون)*.

[الوحدة السابقة: الذكاء الاصطناعي المسؤول والأمن](../06-responsible-ai-and-security/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: NumPy وPandas](../08-numpy-and-pandas/README.md)
