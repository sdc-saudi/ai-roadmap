[المحطة السابقة: حوكمة البيانات والخصوصية](../19-data-governance-and-privacy/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المحترف](../project-production-genai-service-safety-tests/README.md)

---

# المحطة 20 — `Production GenAI Application` | تطبيق ذكاء توليدي إنتاجي عبر `FastAPI` وفك ترميز مقيّد و`OpenTelemetry`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/20-production-genai-application/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` بحتمية كاملة دون اتصال عبر `torch` و`transformers` و`peft` و`fastapi` و`httpx` و`opentelemetry-sdk` و`pydantic` و`numpy` و`matplotlib` مع لوحة تشخيص `PNG` مدمجة) |
| **الوقت الواقعي** | **180 دقيقة** (`35 د` تصميم خدمة `FastAPI` وعقود `Pydantic v2` الصارمة ونقاط `healthz/readyz` + `50 د` بناء محرك `Qwen2ForCausalLM + PEFT LoRA` مع فك الترميز المقيّد بآلة حالات محدودة `FSM Logit Masking` بقناع $-\infty$ + `45 د` دمج منقّح `PDPL` وحارس الحقن وقاضي الالتزام العصبي `BertForSequenceClassification` + `50 د` تتبّع `OpenTelemetry GenAI` وميزانيات `SLO` وإكمال الدفتر والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 19 — حوكمة البيانات والخصوصية](../19-data-governance-and-privacy/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/production_genai_app.py`](examples/production_genai_app.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_production_service_checkpoint.py`](tests/test_production_service_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يفشل نقل النماذج اللغوية من دفاتر التجربة إلى بيئة الإنتاج عند أربع نقاط اختناق حقيقية: كسر بنية `JSON` أثناء التوليد عند ارتفاع الحمل، تسرّب البيانات الشخصية السعودية (`PDPL`) إلى سجلات التتبّع، غياب التحقّق العصبي المستقل من التزام المخرجات بالمصدر، وانعدام رؤية الكمون الحقيقي لكل مرحلة داخل خط الخدمة.

تجمع هذه المحطة الطبقات الأربع داخل خدمة **`FastAPI`** إنتاجية حقيقية تُختبر عبر **`httpx.AsyncClient(transport=httpx.ASGITransport(app=app))`** دون أي محاكاة صورية:

1. **بوابة الخصوصية وحارس الحقن (`PDPL + Injection Guard`):** تنقيح الهوية الوطنية والآيبان والجوال والبريد ومفاتيح الواجهات بعد تطبيع الأرقام العربية المشرقية، وحظر محاولات الحقن المباشر أو المموّه عبر `Base64` والمحارف الصفرية برمز `HTTP 403`.
2. **محرك `Qwen2ForCausalLM + PEFT LoRA` وفك الترميز المقيّد عبر `FSM`:** بدلاً من ترقيع مخرجات `JSON` بالتعابير النمطية بعد فشل التحليل، يُترجم مخطط `StructuredDecision` (`Pydantic v2`) إلى آلة حالات محدودة (`JSONPrefixTrieFSM`) تطبق قناع $-\infty$ فعلياً على لوجيتات النموذج في كل خطوة توليد لضمان صحة `JSON` بنسبة `100%` وحصر الاستشهاد في الوثائق المسترجعة فعلاً.
3. **قاضي الالتزام بالمصدر العصبي (`Offline BertForSequenceClassification NLI`):** يحسب احتمال الاستتباع الحقيقي $P(\text{entailed} \mid \text{evidence}, \text{output})$ ويفرض الامتناع الآمن إذا لم يبلغ حد الثقة المعتمد.
4. **التتبّع المعياري عبر `OpenTelemetry GenAI`:** يسجّل المقاطع الأب والفرعية في `InMemorySpanExporter` بالسمات الرسمية (`gen_ai.system` و`gen_ai.request.model` و`gen_ai.usage.input_tokens` و`gen_ai.usage.output_tokens` و`gen_ai.response.finish_reasons`) مع فحص آلي لخلوّ السمات من أي `PII`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **ضمان المخرجات المهيكلة (`Structured Output`)** | **فك الترميز المقيّد بالقواعد/الآلة المحدودة (`FSM / XGrammar / Outlines`) مع تحقق `Pydantic v2` صارم (`extra="forbid"`)** | استخدم إعادة المحاولة الموجّهة برسالة الخطأ فقط مع واجهات مغلقة لا تدعم التقييد النحوي | استخلاص `JSON` بتعابير نمطية هشة أو تقطيع النصوص بعد التوليد الحر |
| **واجهة الخدمة والاختبار الآلي (`Serving & ASGI Testing`)** | **`FastAPI` مع نقاط `/healthz` و`/readyz` منفصلة واختبار تكامل مباشر عبر `httpx.ASGITransport` داخل `pytest`** | انقل طبقة الاستدلال الثقيل إلى خادم `vLLM / SGLang` مستقل مع استبقاء `FastAPI` كبوابة سياسات وحراسة | دمج تهيئة النموذج داخل دالة الاستجابة أو اختبار الدوال معزولةً عن عقد `HTTP` |
| **المراقبة والتتبّع (`Observability`)** | **`OpenTelemetry SDK` وفق معايير `GenAI Semantic Conventions` وتصدير `OTLP` إلى `Langfuse / Arize Phoenix`** | استخدم `InMemorySpanExporter` داخل اختبارات الوحدة وبوابة `CI` فقط | كتابة نصوص الأوامر الخام داخل سمات المقاطع قبل تمريرها على منقّح `PDPL` |

> **متى لا تضيف حارس `NLI` عصبياً متزامناً داخل مسار الاستجابة الحرج؟**
> في المسارات التفاعلية فائقة الحساسية للكمون (`TTFT < 150 ms`) ذات النصوص الطويلة جداً، قد يرفع تشغيل مصنّف `NLI` كبير متزامناً زمن الذيل `p95`؛ عندها اعتمد نموذج `NLI` مقطّراً سريعاً مع تنفيذ متوازٍ أو فحصاً على مستوى الادعاءات المحورية مع بوابة امتناع فورية على الاسترجاع.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    REQ["HTTP POST /v1/generate<br/>Pydantic v2 Strict Schema"] --> S1["1. guardrail.input_pdpl_and_injection<br/>Saudi PII Redaction + NFKC/Base64 Guard"]
    S1 -- "Injection" --> B403["HTTP 403 Blocked"]
    S1 -- "Clean" --> S2["2. Bilingual Evidence Retrieval<br/>POL-01 · ENG-02 · RAG-03"]
    S2 --> S3["3. llm.fsm_constrained_decode<br/>Qwen2 + PEFT LoRA + -inf FSM Logit Mask"]
    S3 --> S4["4. guardrail.nli_groundedness<br/>BertForSequenceClassification Entailment Gate"]
    S4 --> RES["HTTP 200 JSON + OTel GenAI Spans"]
```

### 1. فك الترميز المقيّد بقناع اللوجيتات (`FSM Logit Masking`)

عند كل خطوة توليد $t$ وحالة آلة محدودة $s_t$ بمجموعة رموز مسموح بها $\mathcal{V}_{\text{valid}}(s_t) \subset \{0, \dots, V - 1\}$، نعرّف متجه القناع $m(s_t) \in \{0, -\infty\}^V$ ثم نحسب التوزيع المقيّد من لوجيتات نموذج `Qwen2ForCausalLM + LoRA`:

$$m_v(s_t) = \begin{cases} 0 & \text{if } v \in \mathcal{V}_{\text{valid}}(s_t) \\ -\infty & \text{otherwise} \end{cases}, \qquad P_{\text{FSM}}(y_t = v \mid y_{<t}, s_t) = \operatorname{softmax}\!\Bigl(z_{\theta}(y_{<t}) + m(s_t)\Bigr)_v$$

بذلك تصبح احتمالية أي رمز يكسر قواعد `JSON` أو يختلق معرّف وثيقة غير مسترجع مساويةً لصفر رياضي دقيق ($e^{-\infty} = 0$).

### 2. بوابة الالتزام بالمصدر وميزانية الكمون من مقاطع `OpenTelemetry`

$$P_{\text{NLI}}(\text{entailed} \mid e, \hat{y}) = \frac{\exp(\ell_1)}{\exp(\ell_0) + \exp(\ell_1)} \ge \tau_{\text{NLI}}, \qquad \text{SLO}_{\text{pass}} \iff \bigl(p_{95}(\Delta t_{\text{OTel}}) \le B_{\text{ms}}\bigr) \land \bigl(\text{PII}_{\text{spans}} = 0\bigr)$$

---

## 3. أعطال التطبيق الإنتاجي الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار محلّل `JSON` عند تغيّر صياغة النموذج** | أخطاء `JSONDecodeError` عشوائية في `2%–8%` من الطلبات | الاعتماد على توجيه نصي فقط ("أجب بصيغة JSON") دون قناع لوجيتات | فرض `JSONPrefixTrieFSM` وتطبيق قناع $-\infty$ قبل `argmax / sampling` في كل خطوة |
| **2. تسرّب بيانات `PDPL` إلى منصة المراقبة `OTel`** | ظهور أرقام هوية أو جوال داخل سمات المقاطع في `Jaeger / Phoenix` | تسجيل النص الخام في `span.set_attribute` قبل خطوة التنقيح | تسجيل عدّاد التنقيح فقط (`pdpl.pii_redacted_count`) والتحقق الآلي في `summarize_otel_slos()` |
| **3. خلط فحص الحياة `/healthz` بفحص الجاهزية `/readyz`** | إعادة تشغيل الحاوية باستمرار أثناء تحميل أوزان `PEFT` | ربط `Liveness Probe` بجاهزية النموذج بدلاً من `Readiness Probe` | فصل `/healthz` (عملية حية) عن `/readyz` (`engine.is_ready` ورمز `503` قبل الاكتمال) |
| **4. قبول إجابة صحيحة نحوياً لكنها غير مسندة للدليل** | اجتياز `Pydantic` مع هبوط دقة الوقائع أمام المستخدم | غياب بوابة `NLI` بعد فك الترميز المقيّد | تمرير المخرج على `OfflineNLIGroundnessJudge` وإرجاع امتناع آمن عند انخفاض $P_{\text{NLI}}$ |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) محلياً أو عبر **Open in Colab** لاستعراض **اللوحة التشخيصية المدمجة (`image/png`)**: تضييق قناع اللوجيتات `FSM` عبر خطوات التوليد، ونتائج بوابة الحراسة واحتمالات `NLI`، وتوزيع كمون المراحل الفعلي من مقاطع `OpenTelemetry`، ثم أكمل خلية تحدّي المتعلّم (`# TODO`).
2. شغّل الخدمة والاختبارات محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/production_genai_app.py --out /tmp/sdc_t04_s20.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_production_service_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية ومواصفات قياسية
- [FastAPI Official Documentation](https://fastapi.tiangolo.com/) — بناء واجهات `ASGI` إنتاجية مع عقود بيانات صارمة وتوثيق `OpenAPI` آلي.
- [OpenTelemetry — Semantic Conventions for Generative AI Systems (`gen_ai.*`)](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — المعيار الرسمي لسمات تتبّع النماذج اللغوية (`gen_ai.system` و`gen_ai.usage.*` و`gen_ai.response.finish_reasons`).
- [Willard & Louf (2023) — Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) — الأساس الرياضي لتحويل التعابير والمخططات إلى آلات حالات محدودة (`FSM`) لتقييد اللوجيتات بسرعة عالية.
- [Pydantic v2 Validation Documentation](https://docs.pydantic.dev/latest/) — فرض العقود الصارمة (`ConfigDict(extra="forbid")`) على مدخلات ومخرجات الخدمات الإنتاجية.
- [Google SRE Book — Service Level Objectives (SLOs)](https://sre.google/sre-book/service-level-objectives/) — المرجع الهندسي لضبط مؤشرات الكمون `p95` وميزانيات الأخطاء في الإنتاج.
- [OpenAI — Production Best Practices for LLM Applications](https://developers.openai.com/api/docs/guides/production-best-practices) — إرشادات الموثوقية والمراقبة والسلامة لتطبيقات الذكاء التوليدي الإنتاجية.

### شروحات فيديو مختارة (YouTube)
- [Siddharth Kharche — FastAPI for AI Explained: Build Production-Ready APIs for LLMs, RAG & AI Agents](https://www.youtube.com/watch?v=AYDMAmKrIpY) *(EN — تصميم خدمات `FastAPI` الإنتاجية مع `Pydantic` لخدمة النماذج اللغوية والأنظمة التوليدية)*.
- [OpenObservability Talks — OpenTelemetry for GenAI and the OpenLLMetry Project](https://www.youtube.com/watch?v=JnQXEMHh3aw) *(EN — شرح معمّق لتطبيق معايير `OpenTelemetry GenAI` وتتبّع استدعاءات النماذج اللغوية في الإنتاج)*.
- [Arize AI — How to Set Up LLM Tracing in Minutes with OpenTelemetry (Ep. 3)](https://www.youtube.com/watch?v=GRuItd_7raY) *(EN — إعداد مقاطع التتبّع ومراقبة مراحل خط الذكاء التوليدي عملياً باستخدام `OpenTelemetry`)*.
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN — هندسة النماذج اللغوية وكفاءة الاستدلال والأنظمة الإنتاجية الحديثة)*.

---

[المحطة السابقة: حوكمة البيانات والخصوصية](../19-data-governance-and-privacy/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المحترف](../project-production-genai-service-safety-tests/README.md)
