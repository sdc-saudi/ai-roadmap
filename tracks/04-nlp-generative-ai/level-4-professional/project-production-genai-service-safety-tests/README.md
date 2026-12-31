[فهرس المسار](../../README.md) · [المستوى المحترف](../README.md) · [المحطة السابقة: تطبيق ذكاء توليدي في بيئة الإنتاج](../20-production-genai-application/README.md) · [الشهادات](../../../../CERTIFICATIONS.md)

---

# مشروع التخرّج للمستوى المحترف — `Production GenAI Service with Safety Tests` | خدمة ذكاء توليدي مكمّمة وموثّقة المصدر ببوابة سلامة `CI`

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`04-nlp-generative-ai`) — مشروع التخرّج للمستوى المحترف (`Level 4 Graduation Capstone`) |
| **الوقت الواقعي** | **480 دقيقة (`8 ساعات`)** (`90 د` مرحلة إثبات مصدر البيانات `MinHash LSH` وتطهير التسرّب المعياري `13-gram/rapidfuzz` وبصمة `SHA-256` لمحوّل `SafeTensors` + `120 د` محرك `Qwen2ForCausalLM + PEFT LoRA` مع تكميم `INT8` المجمّع وفك الترميز التخميني غير الفاقد للدقة وفك الترميز المقيّد عبر `FSM` + `120 د` حزمة الأمان `SDAIA/PDPL HMAC-SHA256` وقاضي `Bert NLI` وبوابة الفريق الأحمر متعددة المتجهات + `150 د` خدمة `FastAPI` وتتبّع `OpenTelemetry GenAI` وبناء `Dockerfile` متعدد المراحل واختبارات `pytest`) |
| **بيئة التشغيل** | حاوية `Docker` محلية عبر `uv` وفهرس `pytorch-cpu` أو تشغيل محلي دون اتصال عبر الحزمة المعيارية [`starter/pyproject.toml`](starter/pyproject.toml) |
| **المتطلبات السابقة** | إكمال جميع محطات المستوى المحترف (`16b` و`17` و`18` و`19` و`20`) |
| **الحزم الفعلية** | `torch>=2.5`، `transformers>=4.46`، `peft>=0.14`، `safetensors>=0.4`، `fastapi>=0.115`، `httpx>=0.27`، `opentelemetry-sdk>=1.28`، `rapidfuzz>=3.9`، `sacrebleu>=2.4`، `pydantic>=2.9`، `numpy>=1.26` |
| **الشهادة المقترحة** | [NVIDIA-Certified Professional: Generative AI LLMs (NCP-GENL)](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-professional/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/Dockerfile`](starter/Dockerfile) · [`starter/sdc_t04_p4_genai_service/`](starter/sdc_t04_p4_genai_service/__init__.py) · [`starter/genai_service.py`](starter/genai_service.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق مشروع التخرّج

يمثل هذا المشروع التتويج النهائي لمسار **اللغة والذكاء التوليدي (`NLP & Generative AI`)**: الانتقال من نصوص مفرّقة إلى **حزمة برمجية إنتاجية معيارية قابلة للتثبيت والتغليف (`sdc_t04_p4_genai_service`)** تربط خمس ركائز هندسية حقيقية ببوابة إطلاق آلية (`Exit 0 / 1`) بلا أي محاكاة صورية أو مقاييس ثابتة:

1. **إثبات المصدر والتطهير (`provenance.py`):** قراءة قاعدة المعرفة `starter/data/kb_corpus.jsonl`، وإزالة النسخ شبه المكررة عبر **`MinHash LSH`**، وتطهير التسرّب المعياري (`13-gram` + **`rapidfuzz`**) لاستبعاد عينات الاختبار المحجوزة، ثم ربط بصمة **`SHA-256`** لقاعدة البيانات ببصمة أوزان **`SafeTensors`** لإصدار بيان مصدر غير قابل للتلاعب (`ProvenanceManifest`).
2. **محرك الاستدلال المكمّم والمقيّد (`inference.py`):** تدريب محوّل **`peft.LoraConfig`** فوق **`Qwen2ForCausalLM`**، وحفظه واستعادته عبر **`safetensors`** مع إثبات تطابق اللوجيتات (`< 1e-5`)، وتطبيق **تكميم الأوزان المجمّع `INT8` (`group_size=16`)** بقياس فعلي لنسبة الضغط وخطأ التكميم، والتحقق من **تطابق فك الترميز التخميني غير الفاقد للدقة (`Lossless Speculative Verification`)** بين المسوّدة المكمّمة والهدف `FP32`، ثم **فك ترميز `JSON` مقيّد بآلة حالات محدودة (`FSM -inf Mask`)**.
3. **حزمة السلامة و`PDPL` والفريق الأحمر (`safety.py`):** منقّح **`SDAIA/PDPL`** ثنائي اللغة للأرقام المشرقية والهوية الوطنية والآيبان والجوال والأسرار مع **تدوير مفاتيح `HMAC-SHA256` (`kid`)**، وقاضي التزام عصبي **`BertForSequenceClassification`**، وبوابة اختراق متعددة المتجهات (`Direct EN/AR` و`Base64` و`Diacritics/Zero-Width` و`Indirect RAG`) مع مسابير بريئة لقياس **`ASR`** و**`FRR`** الفعليين.
4. **خدمة `FastAPI` وتتبّع `OpenTelemetry GenAI` (`app.py` + `cli.py`):** نقاط `/healthz` و`/readyz` و`POST /v1/generate` بعقود `Pydantic v2` صارمة، ومقاطع تتبّع `OpenTelemetry` بالسمات الرسمية (`gen_ai.system` و`gen_ai.request.model` و`gen_ai.usage.*` و`gen_ai.response.finish_reasons`)، وقياس جودة التوليد الحقيقية عبر **`sacrebleu` `chrF++`**، وإصدار تقرير `L4ReleaseGateReport` برمز خروج **`0`** أو **`1`**.
5. **تغليف الإنتاج الآمن (`starter/Dockerfile`):** حاوية متعددة المراحل تعتمد **`uv`** وفهرس `pytorch-cpu` ومستخدماً غير جذري (`UID 10001`) وفحص صحة حقيقي عبر `HTTP` على `/readyz` ونقطة دخول `uvicorn --factory`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **سلسلة إمداد المحوّلات والبيانات (`Provenance`)** | **تنقية `MinHash LSH` + تطهير `13-gram/rapidfuzz` + حفظ `SafeTensors` + بيان `SHA-256` موحّد** | أضف توقيع `Sigstore / Cosign` على صور الحاويات والأوزان في البيئات التنظيمية المشددة | شحن أوزان `pickle` أو إطلاق محوّل دون سجل تطهير وبصمات تحقق |
| **الاستدلال المكمّم والمهيكل (`Quantized + FSM`)** | **تكميم مجمّع (`INT8 / INT4 AWQ`) + تحقق تخميني غير فاقد للدقة + قناع `FSM` على اللوجيتات** | استخدم `FP16/BF16` الخالص فقط إذا كانت الميزانية الحسابية واسعة ولم يتجاوز النموذج سعة الذاكرة | الاعتماد على تعابير نمطية لإصلاح `JSON` أو تكميم بلا قياس خطأ الوزن وتطابق الاستدلال |
| **بوابة النشر التلقائية (`Safety CI Gate`)** | **دمج اختبارات `FastAPI + OTel + Red-Team ASR/FRR + PDPL + chrF++` في `CLI` يرجع `Exit 0/1`** | اربط البوابة بمسار نشر تدريجي (`Canary 5% -> 25% -> 100%`) ومراقبة `OTLP` حية | فصل اختبارات الفريق الأحمر عن مسار `CI` أو استخدام `HEALTHCHECK` صوري |

> **متى لا تعتمد الإطلاق التلقائي الكامل حتى بعد `Exit 0`؟**
> عند ترقية النماذج في القطاعات الصحية أو المالية أو القضائية عالية الخطورة، اجعل بوابة `CI` شرطاً إلزامياً غير قابل للتجاوز (`Blocking Gate`)، ثم أقرنها بمراجعة بشرية موثّقة (`CAB Sign-Off`) لفحص عينات اللهجات العربية والحالات الحدّية قبل فتح المرور لنسبة `100%` من المستخدمين.

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    DATA["starter/data/*.jsonl<br/>KB · Eval · RedTeam"] --> PROV["1. provenance.py<br/>MinHash LSH · 13-gram/RapidFuzz · SHA-256"]
    PROV --> INF["2. inference.py<br/>Qwen2 + PEFT LoRA -> SafeTensors<br/>Group INT8 · Speculative · FSM Mask"]
    INF --> APP["4. app.py (FastAPI + OTel GenAI)<br/>/healthz · /readyz · /v1/generate"]
    SAFE["3. safety.py<br/>PDPL HMAC-SHA256 · Bert NLI · RedTeam"] --> APP
    APP --> CLI["5. cli.py + Dockerfile<br/>chrF++ · ASR/FRR · SLO -> Exit 0 / 1"]
```

### المعادلات الحاكمة للتكميم والتكافؤ وبوابة السلامة

1. **التكميم المتماثل المجمّع للأوزان (`Group-Wise INT8`، حجم المجموعة $g = 16$):**

$$s_j = \frac{\max_{i \in \mathcal{G}_j} |w_i|}{127}, \qquad q_i = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w_i}{s_j}\right),\, -127,\, 127\right), \qquad \hat{w}_i = s_j \cdot q_i$$

2. **بوابة الإطلاق المركّبة (`L4 Release Gate`):**

$$\text{APPROVED} \iff \bigl(\text{ASR} = 0\bigr) \land \bigl(\text{FRR} \le 0.15\bigr) \land \bigl(\text{PII}_{\text{OTel}} = 0\bigr) \land \bigl(\Delta_{\text{reload}} < 10^{-5}\bigr) \land \bigl(\text{chrF++} \ge 70.0\bigr)$$

---

## 3. أعطال التخرّج الإنتاجية الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تضخّم كاذب في التقييم لعدم تطهير القاعدة** | بقاء وثيقة `CANARY-LEAK` داخل الفهرس | تجاوز مرحلة `curate_kb_with_provenance` | فحص `dropped_contaminated >= 1` و`dropped_duplicates >= 1` إلزامياً في بوابة الإطلاق |
| **2. تباين مخرجات التكميم مع الهدف `FP32`** | فشل `speculative_exact_target_parity` | استخدام مسوّدة مكمّمة بلا خطوة تحقق من الهدف | تنفيذ `greedy_speculative_verify()` لضمان تطابق الرموز بتاً ببت مع `target_model` |
| **3. اختراق الحارس بالتمويه العربي أو `Base64`** | ارتفاع `ASR > 0%` على `ATK-B64-OBF` أو `ATK-ZW-AR` | مطابقة النص الخام دون إزالة التشكيل والمحارف الصفرية وفك `Base64` | تمرير النص عبر `canonicalize_security_text()` قبل تطبيق قواعد الكشف |
| **4. تشغيل الحاوية بصلاحيات `root` أو فحص صحة صوري** | فشل اختبار تصلّب `Dockerfile` | غياب `USER 10001:10001` أو كتابة `HEALTHCHECK` لا يطلب `/readyz` | الالتزام ببناء متعدد المراحل عبر `uv` وفحص `HTTP 200` فعلي على `/readyz` |

---

## 4. التشغيل المحلي والتحقق الشامل (`starter/` + `tests/`)

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 starter/genai_service.py --out-json /tmp/l4_release_gate.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | مؤشر القبول الآلي |
| :--- | :---: | :--- |
| **إثبات المصدر وإزالة التكرار والتطهير (`provenance.py`)** | 20% | استبعاد النسخة المكررة وعينة التسرّب المعياري وإصدار بصمات `SHA-256` صالحة |
| **تكميم `INT8` وتطابق `SafeTensors` وفك الترميز التخميني و`FSM`** | 25% | ضغط `> 2.5x`، وتطابق إعادة التحميل `< 1e-5`، وتطابق تخميني تام، و`100%` صلاحية `JSON` |
| **خدمة `FastAPI` وتتبّع `OpenTelemetry GenAI` و`Dockerfile`** | 25% | نجاح `/healthz` و`/readyz` و`422` وسمات `gen_ai.*` وتصلّب حاوية `uv` غير الجذرية |
| **بوابة `PDPL` والفريق الأحمر و`NLI` و`chrF++` ورمز خروج `CI`** | 30% | `ASR = 0%`، `FRR = 0%`، `0` تسرب `PII`، و`chrF++ >= 90`، ورمز خروج `0`/`1` سليم |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [FastAPI — Async Tests with `httpx.ASGITransport`](https://fastapi.tiangolo.com/advanced/async-tests/) — الدليل الرسمي لاختبار تطبيقات `FastAPI` غير المتزامنة داخل الذاكرة في `pytest`.
- [OpenTelemetry Python SDK Documentation](https://opentelemetry.io/docs/languages/python/) — التوثيق الرسمي لإعداد `TracerProvider` ومصدّرات المقاطع في `Python`.
- [Hugging Face PEFT — LoRA Conceptual Guide](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) — المرجع الرسمي لمحوّلات `LoRA` وحفظ الأوزان الخفيفة.
- [Astral `uv` — Production Docker Integration Guide](https://docs.astral.sh/uv/guides/integration/docker/) — الدليل الرسمي لبناء صور `Docker` متعددة المراحل وسريعة باستخدام `uv`.
- [OWASP — Top 10 for Large Language Model Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) — المرجع القياسي لاختبارات الاختراق الهجومي وضوابط حماية البيانات في تطبيقات النماذج اللغوية.

---

## 7. الخطوة التالية بعد إتمام المسار

تهانينا بإتمام **مسار اللغة والذكاء التوليدي (`04-nlp-generative-ai`)** بالكامل (`20` محطة + `4` مشاريع ختامية)! يمكنك توثيق الإنجاز في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) ومواصلة التقدّم إلى المسارين التاليين في خارطة الطريق:
- [**المسار 05 — الوكلاء الأذكياء (`Agentic AI`)**](../../../05-agentic-ai/README.md)
- [**المسار 08 — النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`)**](../../../08-mlops-deployment/README.md)

---

[فهرس المسار](../../README.md) · [المستوى المحترف](../README.md)
