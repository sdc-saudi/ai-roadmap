[المحطة السابقة: إشارات لينكس وتغليف uv](../01-linux-signals-and-uv-packaging/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات الحاويات Docker](../04-docker-fundamentals/README.md)

# المحطة 03 — تقديم النماذج عبر REST وFastAPI وONNX Runtime (`REST Serving and FastAPI`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/03-rest-serving-and-fastapi/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المبتدئ (`Beginner`) |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` معمارية تقديم النماذج وفصل `/healthz` عن `/readyz` + `40 د` تدريب `scikit-learn` وتصدير `ONNX` والتحقق من التكافؤ العددي + `45 د` بناء خدمة `FastAPI` غير حاصرة مع `lifespan` و`Prometheus` + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 01 — إشارات لينكس وتغليف `uv`](../01-linux-signals-and-uv-packaging/README.md) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `scikit-learn>=1.6`، `onnxruntime>=1.20`، `skl2onnx>=1.18`، `prometheus-client>=0.21`، `httpx>=0.27`، `numpy>=1.26` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/onnx_serving_api.py`](examples/onnx_serving_api.py) · [`assignment.md`](assignment.md) · [`tests/test_onnx_serving_checkpoint.py`](tests/test_onnx_serving_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

نقل نموذج تعلّم آلة من دفتر تجارب إلى خدمة استدلال حية عبر `HTTP` ينكسر غالباً عند أول موجة طلبات متزامنة بسبب أربعة أخطاء متكررة في بيئات الإنتاج:

1. **تحميل أوزان `pickle` غير الآمنة أو التالفة دون تحقق تشفيري:** ملفات `pickle` تنفّذ شيفرة عشوائية عند فك التسلسل وتتأثر باختلاف نسخ `scikit-learn`، بينما يتيح تصدير النموذج إلى صيغة **`ONNX`** مع التحقق من بصمة **`SHA-256`** داخل دورة حياة `FastAPI` (`lifespan`) تشغيلاً محمولاً وآمناً.
2. **خلط فحص الجاهزية والنبض (`Liveness / Readiness`):** إرجاع `200 OK` من نقطة واحدة قبل تحميل الأوزان أو بعد تلف ملف النموذج يدفع موازن الأحمال (`Load Balancer`) لإرسال طلبات حقيقية إلى حاوية عاجزة، فينهار مسار `/v1/predict` بأخطاء `500`.
3. **حصر حلقة الأحداث غير المتزامنة (`Blocking the Async Event Loop`):** استدعاء استدلال `CPU` متزامن داخل دالة `async def` مباشرةً يجمد كل الطلبات الأخرى بما فيها `/healthz` و`/metrics`. التفويض الصريح عبر `asyncio.to_thread()` يبقي حلقة الأحداث سريعة الاستجابة.
4. **غياب الرصد المعياري (`Prometheus Metrics`) وعقود الإدخال الصارمة:** تمرير حقول إضافية غير معروفة أو قيم `NaN`/`Inf` أو دفعات فارغة يلوث التنبؤات ما لم يفرض `Pydantic v2` (`extra="forbid"`) رفضاً فورياً برمز `422 Unprocessable Entity` مع تسجيل العدادات وتوزيعات الكمون في `/metrics`.

الحل الإنتاجي المعتمد في [`examples/onnx_serving_api.py`](examples/onnx_serving_api.py) يبني خدمة الاستدلال المرجعية للمسار الثامن:

1. **تدريب حتمي وتصدير `ONNX` حقيقي:** تدريب `Pipeline` (`StandardScaler` + `LogisticRegression`) وتصديره عبر `skl2onnx.convert_sklearn` (`zipmap=False`) مع كتابة بيان `manifest.json` يحمل بصمة `SHA-256` وإثبات التكافؤ العددي بين `scikit-learn` و`ONNX Runtime` ضمن هامش `atol=1e-5`.
2. **دورة حياة `FastAPI lifespan` آمنة:** تتحقق من بصمة `SHA-256` قبل تحميل `onnxruntime.InferenceSession`، وتنفّذ تمريرة إحماء (`Warm-up Inference`) لإزالة طفرة الكمون الأولى، وتعزل فشل التحميل في `/readyz` (`503 Service Unavailable`) مع إبقاء `/healthz` (`200 OK`).
3. **استدلال دُفعي غير حاصر ورصد `Prometheus` معزول:** نقطة `POST /v1/predict` تشغّل الاستدلال عبر `asyncio.to_thread()` مع سجل `CollectorRegistry` معزول لكل تطبيق يعرض `/metrics` (`Counter` و`Histogram` و`Gauge`) دون أي تداخل بين الاختبارات المتوازية.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **صيغة أوزان النموذج الجدولي** | `ONNX` عبر `skl2onnx` + `onnxruntime` مع فحص `SHA-256` قبل التحميل | `safetensors` للنماذج العصبية و`PyTorch` عندما لا تتوفر عملية مكافئة في `ONNX` | نشر ملفات `pickle`/`joblib` خام مقترنة بنسخة مكتبة واحدة أو من مصدر غير موثق |
| **إطار تقديم واجهة الاستدلال** | `FastAPI` + `Pydantic v2` (`extra="forbid"`) + `lifespan` + `asyncio.to_thread` | `Triton Inference Server` أو `Ray Serve` عند الحاجة للتجميع الديناميكي على `GPU` | دالة `async def` تنفّذ استدلال `CPU` ثقيل مباشرةً على حلقة الأحداث الرئيسية |
| **نقاط الفحص التشغيلي** | فصل `/healthz` (نبض العملية) عن `/readyz` (جاهزية النموذج المصدّق ببصمة `SHA-256`) | إضافة `/startupz` للنماذج الضخمة التي يستغرق تحميلها أكثر من `60` ثانية | دمج الفحصين في نقطة واحدة ترجع `200` دائماً أو إغفال رمز `503` |
| **المقاييس والاختبار** | `prometheus-client` بسجل `CollectorRegistry` معزول + اختبارات `httpx.ASGITransport` | `OpenTelemetry Metrics` عند توحيد التتبع والمقاييس عبر منصة `OTLP` مركزية | الاعتماد على سجل `REGISTRY` العالمي الذي يسبب تضارب أسماء في الاختبارات المتوازية |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستخدم خادم `FastAPI` + `ONNX Runtime` أحادي العملية لتقديم نماذج لغوية ضخمة (`LLMs`) ذات توليد مستمر بالرموز (`Autoregressive Decoding`) حيث تتطلب الخدمة جدولة مستمرة (`Continuous Batching`) وإدارة ذاكرة `KV Cache` على بطاقات `GPU`؛ في تلك الحالة استخدم محركاً متخصصاً مثل **`vLLM`** أو **`SGLang`** أو **`TensorRT-LLM`**. كما لا تحتاج إلى واجهة `REST` حية إذا كانت تنبؤاتك تُحسب مرة واحدة يومياً على دفعات ضخمة (`Batch Scoring Pipeline`).

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    TR["1. sklearn Pipeline<br/>StandardScaler + LogisticRegression"] --> EXP["2. skl2onnx Export<br/>risk_classifier.onnx + manifest.json"]
    EXP --> PAR["3. Parity Gate<br/>max |p_sk - p_ort| <= 1e-5"]
    PAR --> LIFE["4. FastAPI lifespan<br/>SHA-256 Verify + Warm-up"]
    LIFE --> H["GET /healthz -> 200"]
    LIFE --> R["GET /readyz -> 200 or 503"]
    LIFE --> P["POST /v1/predict<br/>Pydantic v2 -> asyncio.to_thread -> ORT"]
    P --> M["GET /metrics<br/>Isolated CollectorRegistry"]
```

### المعادلات الحاكمة للتكافؤ العددي وزمن استجابة الاستدلال الدفعي

1. **شرط التكافؤ العددي بين `scikit-learn` و`ONNX Runtime` (`Numerical Parity Bound`):**
   لكل مصفوفة تقييم $X \in \mathbb{R}^{N \times d}$ بدقة `float32`، نتحقق قبل أي نشر أن الفارق الأقصى بين احتمالات التصنيف من `scikit-learn` واحتمالات `ONNX Runtime` لا يتجاوز العتبة التسامحية $\varepsilon = 10^{-5}$ مع تطابق كامل في التصنيفات النهائية:

$$\max_{1 \le i \le N,\; c \in \{0,1\}} \left|\, P_{\text{sklearn}}(y_i = c \mid x_i) - P_{\text{ORT}}(y_i = c \mid x_i) \,\right| \le \varepsilon$$

2. **الإنتاجية الكلية للخدمة مع الاستدلال الدُفعي (`Batched Serving Throughput`):**
   عند معالجة دفعة بحجم $B$ عينة بتكلفة استهلاك ثابتة للطلب $t_{\text{overhead}}$ وزمن استدلال خطي للعينة $t_{\text{sample}}$ داخل `onnxruntime`، تكون الإنتاجية المتوقعة لكل عامل (`Worker`):

$$\text{Throughput}(B) = \frac{B}{t_{\text{overhead}} + B \cdot t_{\text{sample}}}$$

   حيث يوزّع التجميع الدُفعي (`Batching`) تكلفة التسلسل والتفويض عبر `asyncio.to_thread` على $B$ عينة بدلاً من دفعها لكل عينة منفردة.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تجمد `/healthz` تحت الضغط** | إعادة تشغيل الحاوية من `Kubernetes` رغم أن النموذج يعمل | تنفيذ `session.run()` الثقيل مباشرة داخل `async def` وحصر حلقة الأحداث | تفويض استدلال `ONNX Runtime` إلى `asyncio.to_thread()` وتقييد خيوط الجلسة |
| **2. تحميل ملف أوزان تالف أو مقصوص** | خطأ غامض أثناء الطلب الأول أو تنبؤات عشوائية | غياب التحقق من بصمة `SHA-256` وغياب تمريرة الإحماء في `lifespan` | مقارنة بصمة `.onnx` مع `manifest.json` وتنفيذ إحماء فوري؛ عند الفشل إرجاع `503` في `/readyz` |
| **3. تسرّب قيم `NaN` أو حقول إضافية** | استجابة `500 Internal Server Error` أو سلوك غير متوقع | قبول قواميس غير مقيدة دون فحص `math.isfinite` أو `extra="forbid"` | فرض `ConfigDict(extra="forbid")` ومحقق `field_validator` يرد فوراً برمز `422` |
| **4. طفرة كمون أول طلب بعد الإقلاع** | أول طلب يستغرق `10x` من الزمن المعتاد (`Cold Start`) | تأجيل تهيئة مخطط `ONNX Runtime` حتى وصول أول مستخدم حقيقي | تنفيذ دفعة إحماء مصفوفة أصفار داخل `lifespan` قبل ضبط `app.state.ready = True` |
| **5. تضارب مقاييس `Prometheus` في الاختبارات** | `ValueError: Duplicated timeseries in CollectorRegistry` | استخدام السجل العام الافتراضي عند إنشاء عدة نسخ تطبيق في `pytest` | تمرير `CollectorRegistry()` جديد ومعزول لكل استدعاء `create_serving_app()` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/onnx_serving_api.py`](examples/onnx_serving_api.py) الدورة الإنتاجية الكاملة: تدريب `Pipeline` حتمي، تصدير `ONNX` عبر `skl2onnx`، التحقق من التكافؤ العددي مع `onnxruntime`، تشغيل `FastAPI` عبر `httpx.ASGITransport` لفحص `/healthz` و`/readyz` و`/v1/predict` و`/metrics`.

```bash
# تشغيل المسار الكامل (تدريب -> تصدير ONNX -> تكافؤ عددي -> اختبار FastAPI + Prometheus)
PYTHONDONTWRITEBYTECODE=1 python3 examples/onnx_serving_api.py

# تشغيل بوابة اختبارات إثبات البناء (14 اختباراً حتمياً عبر httpx.ASGITransport)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_onnx_serving_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **معمارية التقديم وفصل `/healthz` عن `/readyz` (30 دقيقة):** فهم دورة حياة `lifespan`، والتحقق من `SHA-256`، وتجنب حصر حلقة الأحداث.
2. **تدريب `scikit-learn` وتصدير `ONNX` وإثبات التكافؤ (40 دقيقة):** تشغيل الخلايا الأولى في [`notebook.ipynb`](notebook.ipynb) وقياس الفارق الأقصى `max_abs_diff`.
3. **تشغيل خدمة `FastAPI` ورصد `Prometheus` (45 دقيقة):** اختبار الحمولات الصالحة والباطلة (`422`) وحالة تلف البصمة (`503`) وفحص مخرجات `/metrics`.
4. **واجب إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز جميع `14` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [FastAPI Official Documentation — Lifespan Events](https://fastapi.tiangolo.com/advanced/events/) — الدليل الرسمي لتحميل النماذج وإحمائها وتنظيف الموارد بأمان داخل `lifespan`.
- [FastAPI Official Tutorial — Request Body & Pydantic Validation](https://fastapi.tiangolo.com/tutorial/body/) — بناء عقود بيانات صارمة وإرجاع رموز `422` تلقائياً.
- [ONNX Runtime — Python API Documentation](https://onnxruntime.ai/docs/api/python/api_summary.html) — المرجع الرسمي لإعداد `InferenceSession` وخيارات الخيوط وتنفيذ الاستدلال على `CPU`.
- [sklearn-onnx (`skl2onnx`) Documentation](https://onnx.ai/sklearn-onnx/) — تحويل نماذج وخطوط `scikit-learn` إلى صيغة `ONNX` قياسية مع تعطيل `zipmap`.
- [Prometheus Python Client Documentation](https://prometheus.github.io/client_python/) — تعريف `Counter` و`Histogram` و`Gauge` وعزل `CollectorRegistry` لتصدير `/metrics`.
- [MDN Web Docs — HTTP Response Status Codes](https://developer.mozilla.org/en-US/docs/Web/HTTP/Status) — المرجع المعياري لرموز `200` و`422` و`503` في واجهات الإنتاج.

### شروحات مرئية منتقاة (YouTube)
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN)* — بناء خدمات REST حديثة باستخدام `FastAPI` وعقود `Pydantic`.
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN)* — أساسيات تصميم واجهات REST ورموز استجابة HTTP.

[المحطة السابقة: إشارات لينكس وتغليف uv](../01-linux-signals-and-uv-packaging/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات الحاويات Docker](../04-docker-fundamentals/README.md)
