[المحطة السابقة: التكامل والتسليم المستمر والحاويات](../16-cicd-and-containers/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الحوكمة وتحسين التكلفة](../18-governance-and-cost-optimization/README.md)

# الاعتمادية واختبارات التحمل (`Reliability & Load Testing`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-4-professional/17-reliability-and-load-testing/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المحترف (`Professional`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` مؤشرات TTFT/TPOT وميزانيات الأخطاء + `45 د` بناء وتجربة مختبر SSE في Colab + `30 د` مقارنة Cache-Hit مقابل Cache-Busting وتنبيهات Google SRE + `35 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | الاحتمالات والإحصاء (`00-station-zero/13`) · التكامل والتسليم المستمر والحاويات (`16`) |
| **الحزم الفعلية** | `fastapi`، `pydantic`، `httpx`، `numpy`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/load_and_slo_tester.py`](examples/load_and_slo_tester.py) · [`examples/locustfile.reference.py`](examples/locustfile.reference.py) · [`assignment.md`](assignment.md) · [`tests/test_load_slo_checkpoint.py`](tests/test_load_slo_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

اختبار خدمة ذكاء اصطناعي بطلب واحد أو إرسال `100` نسخة متطابقة من السؤال نفسه يعطي أرقاماً خادعة تماماً؛ لأن الذاكرة المخبّأة (`Response Cache`) تُرجع الإجابة في أجزاء من المللي ثانية وتُخفي زمن التمهيد الفعلي (`TTFT`) وتباطؤ التوليد لكل رمز (`TPOT`) وتكلفة الاستدلال الحقيقية (`20x` أعلى عند فشل التخزين المخبّأ). كما أن قياس متوسط الكمون وحده يغطّي على معاناة أبطأ `5%` من المستخدمين، وأن إطلاق التنبيهات على نافذة زمنية مفردة يسبب إرهاق مناوبات الطوارئ (`Alert Fatigue`) بتكرار التنبيه حتى بعد تعافي النظام.

تبني هذه المحطة **منظومة اختبار تحمل حقيقية لبث `HTTP/SSE` وتقييم `SLO`** عبر أربع ركائز إنتاجية:
1. **خادم `FastAPI SSE` حقيقي وناقل بث تدريجي (`StreamingASGITransport`):** يُصدر استجابات `text/event-stream` رمزاً تلو الآخر عبر `StreamingResponse` مع حوسبة `NumPy` حقيقية لتمهيد المطالبة وتوليد الرموز (بصفر `asyncio.sleep` مصطنع). ويتجاوز ناقل `StreamingASGITransport` مشكلة التجميع الكامل للاستجابة في `httpx.ASGITransport` الافتراضي ليقيس **`TTFT`** و**`TPOT`** بدقة زمنية حقيقية محلياً مع دعم التوجيه الفوري لأي خادم `HTTP` حي عبر `LOAD_TEST_BASE_URL`.
2. **قياس مئينيات الذيل الدقيقة ومعدل الإنتاجية (`numpy.percentile`):** يحسب بدقة **`TTFT p50/p95/p99`**، و**`E2E p50/p95/p99`**، و**`TPOT (ms/tok)`**، و**`Throughput (tok/s)`**، و**`RPS`** ومعدل الأخطاء بما فيها أخطاء منتصف البث (`partial_stream_error`).
3. **قياس فجوة التخزين المخبّأ (`Cache-Hit` مقابل `Cache-Busting`):** يقارن عملياً بين حمل متطابق مضلّل (`cache_bust_ratio=0.0`) وحمل متنوّع واقعي (`cache_bust_ratio=1.0`) ليكشف تضخم `TTFT p95` ومضاعف التكلفة (`20x`).
4. **تنبيهات معدل حرق ميزانية الأخطاء متعددة النوافذ (`Google SRE Multi-Window Burn Rate`) + مرجع `Locust`:** يطبّق أزواج النوافذ القياسية (`1h/5m` عند `14.4x` -> `SEV1_PAGE`، و`6h/30m` عند `6.0x` -> `SEV2_TICKET`) لمنع تذبذب التنبيهات، مع توفير [`examples/locustfile.reference.py`](examples/locustfile.reference.py) الجاهز لاختبارات التحمل الموزّعة متعددة العمال.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| الطبقة | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مولّد الحمل لبث `SSE`** | **`Locust` (`Python`)** للفرق المبنية على بايثون أو **`k6` (`JavaScript/Go`)** لأحمال عالية التردد | أداة `httpx.AsyncClient` المخصّصة في بوابات `CI` السريعة واختبارات `ASGI` | قياس طلب واحد متسلسل أو إرسال نص ثابت مكرر يضرب الذاكرة المخبّأة بنسبة `100%` |
| **مؤشرات زمن التوليد (`SLIs`)** | تتبع **`TTFT p95`** + **`TPOT p95 (ms/tok)`** + **`Throughput (tok/s)`** + أخطاء منتصف البث | `E2E p95` وحده فقط في المسارات غير المتدفّقة (`Non-Streaming JSON`) | الاكتفاء بالمتوسط الحسابي (`Mean`) أو إهمال فحص انقطاع بث `SSE` بعد رمز `HTTP 200` |
| **التنبيه على `SLO`** | **تنبيهات `Google SRE` مزدوجة النوافذ (`1h/5m @ 14.4x` و`6h/30m @ 6.0x`)** | نافذة بطيئة إضافية (`3d/6h @ 1.0x`) لتتبع التدهور التدريجي بطيء الوتيرة | التنبيه على كل خطأ عابر أو الاعتماد على نافذة طويلة مفردة تبقى مشتعلة بعد التعافي |
| **حقن الأعطال (`Fault Injection`)** | اختبار مسارات **`429` و`503` و`partial_stream_error`** آلياً قبل الإطلاق | اختبارات `Chaos` مجدولة على بيئة `Staging` مطابقة للإنتاج | افتراض أن استجابة `HTTP 200` لبث `SSE` تعني بالضرورة اكتمال الإجابة دون خطأ داخلي |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تشغّل اختبارات تحمل موزّعة بمئات المستخدمين المتزامنين عبر `Locust` مباشرةً ضد واجهة مزوّد `LLM` مدفوعة في كل طلب دمج (`Pull Request`)؛ فذلك يستنزف الميزانية فوراً ويُغلق حصص `RPM/TPM` الخاصة بالبيئة الإنتاجية. نفّذ اختبارات العقد وبث `SSE` وحقن الأعطال في `CI` ضد خدمة محلية أو مسجّلة (`StreamingASGITransport`)، واحصر اختبارات التحمل الكاملة في بيئة `Staging` معزولة بميزانية زمنية ومالية محدّدة قبل الإطلاقات الكبرى.

---

## المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    GEN["Async SSE Load Harness<br/>(httpx + Semaphore)"] --> TR{"Target Mode"}
    TR -- "Offline CI" --> ASGI["StreamingASGITransport<br/>(Incremental Chunks)"]
    TR -- "Staging / Live" --> HTTP["Live HTTP Base URL<br/>(or Locust Workers)"]
    ASGI & HTTP --> SVC["FastAPI POST /v1/stream<br/>Cache Hit vs Bust + Faults"]
    SVC --> MET["numpy.percentile<br/>TTFT · TPOT · E2E · tok/s"]
    MET --> SRE{"Google SRE Burn Rate<br/>1h/5m >= 14.4x ?<br/>6h/30m >= 6.0x ?"}
    SRE -- "Fast Burn" --> SEV1["SEV1_PAGE"]
    SRE -- "Slow Burn" --> SEV2["SEV2_TICKET"]
    SRE -- "Within Budget" --> OK["OK / Release Approved"]
```

### 1. تعريف `TTFT` و`TPOT` لمسارات البث المتدفق (`SSE`)

للمعاملة التي تبدأ عند $t_0$ ويصل فيها أول رمز عند $t_1$ ويكتمل الرمز الأخير رقم $N$ ($N \ge 2$) عند $t_{\text{end}}$:

$$\text{TTFT} = t_1 - t_0, \qquad \text{TPOT} = \frac{t_{\text{end}} - t_1}{N - 1}, \qquad \text{Throughput} = \frac{\sum_{i} N_i}{T_{\text{wall}}}$$

### 2. ميزانية الأخطاء ومعدل الحرق متعدد النوافذ (`Google SRE Burn Rate`)

عند هدف مستوى خدمة $\text{SLO}$ (مثلاً $0.999$ أي توافرية `99.9%`)، تكون **ميزانية الأخطاء (`Error Budget`)** هي $B = 1 - \text{SLO}$. وبقياس معدل الأخطاء $e_w$ في نافذة زمنية $w$، يُعرّف **معدل الحرق (`Burn Rate`)** كما يلي:

$$\text{Burn Rate}_w = \frac{e_w}{1 - \text{SLO}}$$

وتتبقى من ميزانية `30` يوماً النسبة:

$$\text{Remaining Budget \%} = \max\!\left(0,\; \left(1 - \frac{e_{30d}}{1 - \text{SLO}}\right) \times 100\%\right)$$

- **`SEV1_PAGE`:** يُفعَّل فقط عند تحقق الشرطين معاً: $\text{BR}_{1\text{h}} \ge 14.4 \;\land\; \text{BR}_{5\text{m}} \ge 14.4$ (حرق `2%` من الميزانية الشهرية في ساعة واحدة).
- **`SEV2_TICKET`:** يُفعَّل فقط عند تحقق الشرطين معاً: $\text{BR}_{6\text{h}} \ge 6.0 \;\land\; \text{BR}_{30\text{m}} \ge 6.0$ (حرق `5%` من الميزانية الشهرية خلال `6` ساعات).

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تساوي `TTFT` و`E2E` في اختبارات `ASGI`** | تقارير `CI` تُظهر `TTFT == E2E` دائماً فتُخفي تباطؤ التوليد | تجميع `httpx.ASGITransport` الافتراضي لجسم الاستجابة كاملاً قبل إرجاعه | استخدام ناقل بث تدريجي (`StreamingASGITransport`) أو خادم `HTTP` حقيقي عند اختبار `SSE` |
| **2. نتائج أداء وهمية من الذاكرة المخبّأة** | اختبار التحمل يُظهر `p95 = 2ms` ثم ينهار النظام عند إطلاق المستخدمين | إرسال نفس المطالبة مراراً دون خلط استعلامات فريدة (`Cache-Busting`) | فرض نسبة واقعية من `cache_bust_ratio` ومقارنة ملفي `Cache-Hit` و`Cache-Busting` صراحةً |
| **3. إخفاء أخطاء منتصف بث `SSE`** | نسبة `HTTP 200` تبلغ `100%` بينما تصل للمستخدمين إجابات مقطوعة | فحص رمز الحالة الأولي فقط دون قراءة أحداث `data:` حتى حدث `done` | تحليل كل إطار `SSE` وعدّ أي حدث `error` أو استجابة بصفر رموز كفشل في `SLI` |
| **4. تذبذب التنبيهات بعد إصلاح العطل** | استمرار إطلاق نداءات `SEV1` لمدة `50` دقيقة بعد عودة الأخطاء إلى `0%` | الاعتماد على نافذة `1h` وحدها دون نافذة قصيرة مرافقة (`5m`) | اشتراط تجاوز عتبة الحرق في النافذتين الطويلة والقصيرة معاً (`1h/5m` و`6h/30m`) |
| **5. إغفال تدهور `TPOT` عند زيادة التوازي** | استقرار `TTFT` بينما يتضاعف وقت قراءة الإجابة الكاملة للمستخدم | مراقبة `TTFT` وحدها دون قياس `TPOT (ms/tok)` و`tok/s` تحت التوازي | إضافة حدود صريحة لكل من `TTFT p95` و`E2E p95` و`min_throughput_tok_per_sec` في `SLOConfig` |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

```bash
# تشغيل مختبر بث SSE ومقارنة Cache-Hit مقابل Cache-Busting وتنبيهات Google SRE
PYTHONDONTWRITEBYTECODE=1 python3 examples/load_and_slo_tester.py

# تشغيل بوابة اختبارات إثبات البناء (12 اختباراً إلزامياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_load_slo_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **مؤشرات `TTFT`/`TPOT` وميزانيات الأخطاء (25 دقيقة):** استيعاب رياضيات البث المتدفق ومعدل الحرق متعدد النوافذ.
2. **التطبيق العملي في Colab (45 دقيقة):** تشغيل خلايا [`notebook.ipynb`](notebook.ipynb) وفحص ناقل `StreamingASGITransport`.
3. **مقارنة التخزين المخبّأ وتنبيهات `Google SRE` و`Locust` (30 دقيقة):** قياس فجوة `Cache-Busting` ومراجعة [`examples/locustfile.reference.py`](examples/locustfile.reference.py).
4. **بوابة إثبات البناء (35 دقيقة):** إنجاز تحديات [`assignment.md`](assignment.md) وإكمال خلية `# TODO` واجتياز جميع اختبارات `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية ومعيارية أساسية
- [Google SRE Book — Service Level Objectives](https://sre.google/sre-book/service-level-objectives/) — المرجع التأسيسي لتعريف `SLI` و`SLO` و`SLA` وميزانيات الأخطاء.
- [Google SRE Workbook — Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/) — المرجع الهندسي الرسمي لتنبيهات معدل الحرق متعددة النوافذ (`1h/5m @ 14.4x` و`6h/30m @ 6.0x`).
- [Locust Documentation (Python Load Testing)](https://docs.locust.io/en/stable/) — التوثيق الرسمي لبناء اختبارات تحمل موزّعة بلغة بايثون.
- [MDN Web Docs — Using Server-Sent Events (SSE)](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events) — المواصفة القياسية لبروتوكول `text/event-stream` المستخدم في بث إجابات النماذج اللغوية.
- [FastAPI Official Docs — StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse) — تنفيذ استجابات البث المتدفق غير المتزامن في FastAPI.

### شروحات مرئية مختارة (YouTube)
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN)* — *تصميم خدمات FastAPI الإنتاجية وهيكلة نقاط النهاية غير المتزامنة.*
- [freeCodeCamp.org — Kubernetes Course for Beginners](https://www.youtube.com/watch?v=d6WC5n9G_sM) *(EN)* — *إدارة الاعتمادية والتوسع التلقائي للخدمات السحابية تحت الضغط.*

[المحطة السابقة: التكامل والتسليم المستمر والحاويات](../16-cicd-and-containers/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الحوكمة وتحسين التكلفة](../18-governance-and-cost-optimization/README.md)
