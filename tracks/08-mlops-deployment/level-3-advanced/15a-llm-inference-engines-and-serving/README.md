[المحطة السابقة: أمن سلسلة إمداد الذكاء الاصطناعي والنماذج](../14b-ai-supply-chain-and-model-security/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: عمليات النماذج اللغوية ومراقبة الاستدلال](../15-llmops-and-inference-observability/README.md)

# المحطة 15a — محركات استدلال النماذج اللغوية وتقديمها (`vLLM` و`SGLang`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/15a-llm-inference-engines-and-serving/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتقدم (`Advanced`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + مختبر مخصص كتل `PagedAttention` والتخزين التلقائي للبادئات (`APC`)، ومجدول التجميع المستمر على مستوى الدورة، وحاسبة سعة `VRAM/KV-Cache`، واختبار بث `OpenAI SSE` متوافق مع `vLLM` |
| **الوقت الواقعي** | **165 دقيقة** (`25 د` معمارية استدلال النماذج اللغوية والفرق بين مرحلة التمهيد `Prefill` والتوليد `Decode` وتوصية أواخر 2026 + `45 د` مخصص `PagedAttention` وجداول الكتل الفيزيائية وبصمات `SHA-256` لإعادة استخدام البادئات `APC` + `35 د` مجدول التجميع المستمر `Continuous Batching` مقابل هدر التجميع الثابت + `30 د` معادلة سعة `VRAM/KV-Cache` عبر `MHA/GQA` و`BF16/FP8/INT4` وفصل التمهيد عن التوليد + `30 د` خادم `FastAPI` متوافق مع `OpenAI SSE` وقياس `TTFT/ITL` وواجب إثبات البناء `pytest`) |
| **المتطلبات السابقة** | [المحطة 14b — أمن سلسلة إمداد الذكاء الاصطناعي والنماذج](../14b-ai-supply-chain-and-model-security/README.md) |
| **الحزم الفعلية** | `fastapi>=0.115`، `pydantic>=2.9`، `httpx>=0.27`، `numpy>=1.26` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/llm_inference_engine.py`](examples/llm_inference_engine.py) · [`assignment.md`](assignment.md) · [`tests/test_llm_inference_checkpoint.py`](tests/test_llm_inference_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تقديم النماذج اللغوية الكبيرة (`LLMs`) في الإنتاج يختلف جذرياً عن تقديم نماذج التصنيف التقليدية؛ فكل طلب يمر بمرحلتين متناقضتين عتادياً: **مرحلة التمهيد (`Prefill`)** المحدودة بالقدرة الحسابية (`Compute-Bound`)، ثم **مرحلة التوليد الرمزي المتتابع (`Decode`)** المحدودة بعرض نطاق ذاكرة البطاقة (`Memory-Bandwidth-Bound`) والمتضخمة عبر ذاكرة **`KV-Cache`**. استخدام `FastAPI` فوق `transformers.generate()` مباشرةً يهدر أكثر من `60%–90%` من ذاكرة `GPU VRAM` بسبب الحجز المتجاور الثابت، ويجمّد البطاقة بانتظار أطول رد داخل الدفعة.

يبني [`examples/llm_inference_engine.py`](examples/llm_inference_engine.py) **أربع ركائز هندسية حقيقية** تكشف آلية عمل محركات الإنتاج الحديثة (`vLLM` و`SGLang`):

1. **مخصص كتل `PagedAttention` والتخزين التلقائي للبادئات (`PagedKVCacheAllocator`):** يدير تجمع كتل فيزيائية ثابتة الحجم (`block_size=16` رمزاً) مع جداول تحويل افتراضية-إلى-فيزيائية لكل تسلسل، ويطبّق **التخزين التلقائي للبادئات (`Automatic Prefix Caching — APC`)** عبر تجزئة متسلسلة `SHA-256` لمحتوى الكتل المكتملة، مما يثبت عملياً مشاركة الكتل الفيزيائية ذاتها بين الطلبات التي تتشارك موجه النظام (`System Prompt`) وتقليص التجزئة الداخلية بنسبة تتجاوز `95%` مقارنة بالحجز الثابت.
2. **مجدول التجميع المستمر على مستوى الدورة (`simulate_continuous_batching`):** يدمج خطوات التمهيد المجزأ (`Chunked Prefill`) وخطوات التوليد (`Decode`) في الدورة الواحدة ضمن ميزانية رموز قصوى (`max_num_batched_tokens`) ويُخلي خانة التسلسل فور انتهائه، مما يقيس كمياً التفوق في الاستغلال والإنتاجية على التجميع الثابت (`Static Batching`).
3. **حاسبة سعة ذاكرة البطاقة `VRAM` و`KV-Cache` (`plan_kv_cache_capacity`):** تطبّق المعادلة الفيزيائية الدقيقة عبر معماريات `MHA` مقابل `GQA/MQA` وصيغ الدقة `BF16` و`FP8` و`INT4` على بطاقات `H100 (80GB)` و`A100 (80GB)` و`L4 (24GB)` لحساب أقصى حجم دفعة متزامنة، مع محاكي قرارات **فصل التمهيد عن التوليد (`Disaggregated Prefill/Decode`)** و**التوليد التخميني (`Speculative Decoding`)**.
4. **مقياس بث `OpenAI SSE` متوافق مع `vLLM` (`create_vllm_compatible_app` & `benchmark_openai_sse_endpoint`):** يبني مسار `/v1/chat/completions` (`stream=True`) باستخدام `FastAPI` وناقل `StreamingASGITransport` تدريجي فوق `httpx.AsyncClient` (مع مفتاح `base_url` للتبديل الفوري نحو خادم `vLLM` أو `SGLang` حي على بطاقة `GPU`) لقياس **`TTFT`** و**`ITL/TPOT`** ومعدل توليد الرموز (`tok/s`) بساعة افتراضية حتمية دون أي `sleep`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **محرك استدلال `LLM` على `GPU`** | **`vLLM`** (بواجهة `OpenAI-Compatible` مع تفعيل `Chunked Prefill` و`Automatic Prefix Caching`) | **`SGLang`** عند الاعتماد المكثف على `RadixAttention` والوكلاء متعددي الدورات والمخرجات المهيكلة `JSON`؛ أو **`TensorRT-LLM`** لأقصى أداء على عتاد `NVIDIA` المخصص | تشغيل `Hugging Face transformers.generate()` خلف `FastAPI` لحركة مستخدمين متزامنة |
| **دقة الأوزان وذاكرة `KV-Cache`** | أوزان **`FP8`** + ذاكرة **`FP8 KV-Cache`** على بطاقات `Hopper/Ada` (`H100/L40S/L4`) | **`BF16`** عند توفر فائض `VRAM` وحساسية عالية للدقة؛ أو **`AWQ / INT4`** لتشغيل نماذج `32B` على بطاقات `24GB` | ترك أوزان `FP32` أو حجز `max_model_len` مبالغاً فيه يلتهم كامل تجمع كتل `KV` |
| **عزل زمن التوليد (`ITL`)** | تفعيل **`Chunked Prefill`** على نفس العقدة افتراضياً | **فصل التمهيد عن التوليد (`PD Disaggregation`)** عندما تتجاوز المدخلات `2K–8K+` رمزاً مع `SLO` صارم لزمن `ITL` ووصلة سريعة `InfiniBand/NVLink` | تشغيل `PD Disaggregation` على شبكة بطيئة حيث يصبح نقل `KV-Cache` أبطأ من التمهيد نفسه |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُشغّل خادم `vLLM` أو `SGLang` مخصصاً على بطاقة `GPU` محجوزة طوال الساعة (`24/7`) إذا كان حملك الإنتاجي لا يتجاوز بضع مئات من الاستدعاءات اليومية بلا قيود إقامة بيانات صارمة؛ في هذه الحالة تكون واجهات `Serverless API` المدارة أرخص بعشرة أضعاف وأقل عبئاً تشغيلياً. أما إذا تجاوز الاستهلاك المستمر عتبة كسر التعادل أو فرضت لوائح `PDPL` تشغيل النموذج داخل بنيتك السحابية الخاصة، فإن `vLLM/SGLang` يصبح الخيار الحتمي.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    REQ["OpenAI SSE Request<br/>/v1/chat/completions"] --> APC["1. SHA-256 Prefix Cache<br/>Block-Table Lookup"]
    APC --> SCH["2. Continuous Batching<br/>Chunked Prefill + Decode"]
    SCH --> KV["3. PagedAttention Pool<br/>16-Token Physical Blocks"]
    KV --> SSE["4. Incremental SSE Stream<br/>TTFT + ITL/TPOT + tok/s"]
```

### المعادلات الحاكمة لذاكرة `KV-Cache` وسعة البطاقة والتوليد التخميني

1. **معادلة حجم ذاكرة `KV-Cache` الدقيقة (بالبايتات):**
   حيث $L$ عدد الطبقات، و$H_{kv}$ عدد رؤوس المفاتيح والقيم (`KV Heads`)، و$d_h$ بُعد الرأس، و$S$ طول السياق، و$B$ حجم الدفعة المتزامنة، و$b$ حجم العنصر بالبايتات (`2` لصيغة `BF16` و`1` لصيغة `FP8`)، والمعامل `2` لتمثيل مصفوفتي `Key` و`Value`:

$$M_{\text{KV}} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot S \cdot B \cdot b$$

2. **أقصى حجم دفعة متزامنة على بطاقة `GPU` واحدة:**
   بعد خصم أوزان النموذج $M_{\text{weights}}$ وحاجز بيئة التشغيل $M_{\text{overhead}}$ من السعة المخصصة $U \cdot V_{\text{GPU}}$ (عادةً $U = 0.90$):

$$B_{\max} = \left\lfloor \frac{U \cdot V_{\text{GPU}} - M_{\text{weights}} - M_{\text{overhead}}}{2 \cdot L \cdot H_{kv} \cdot d_h \cdot S \cdot b} \right\rfloor$$

3. **تسريع التوليد التخميني (`Speculative Decoding Expected Speedup`):**
   عند اقتراح $\gamma$ رمزاً بواسطة نموذج مسوّدة تكلفته النسبية $c_{\text{draft}}$ بمعدل قبول $\alpha \in [0, 1)$:

$$\text{Speedup}(\alpha, \gamma, c_{\text{draft}}) = \frac{\frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}}{1 + \gamma \cdot c_{\text{draft}}}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نفاد ذاكرة البطاقة `CUDA OOM` تحت الذروة** | توقف عمليات الاستدلال أو إعادة تهيئة الحاوية فجأة | ضبط `max_model_len` أعلى من سعة تجمع كتل `KV` المتاحة بعد تحميل الأوزان | حساب `B_max` مسبقاً عبر `plan_kv_cache_capacity()` وخفض `gpu_memory_utilization` إلى `0.90` أو تفعيل `FP8 KV-Cache` |
| **2. تجمّد بث الرموز (`ITL Spikes`) عند وصول مستند طويل** | قفز زمن بين الرموز من `15ms` إلى `600ms+` | سيطرة عملية `Prefill` طويلة كاملة على البطاقة قبل استئناف خطوات `Decode` | تفعيل **`Chunked Prefill`** بحد `max_num_batched_tokens` متوازن، أو الانتقال إلى فصل التمهيد عن التوليد |
| **3. انخفاض معدل ضربات التخزين المؤقت للبادئات (`APC Hit Rate ~ 0%`)** | إعادة حساب موجه النظام الطويل مع كل طلب رغم تشابهه | إدراج طابع زمني متغير (`timestamp`) أو معرّف مستخدم في بداية `System Prompt` | تثبيت الأجزاء المشتركة في بداية التسلسل ووضع المتغيرات في نهايته لضمان تطابق بصمات `SHA-256` للكتل الأولى |
| **4. تدهور الإنتاجية رغم انخفاض استغلال `GPU`** | بقاء البطاقة شبه خاملة عند `30%` بينما الطابور يمتلئ | استخدام التجميع الثابت أو صغر `max_num_seqs` مما يفرض انتظار أطول رد | تفعيل التجميع المستمر على مستوى الدورة ومراجعة سقف `max_num_seqs` وفق `B_max` |
| **5. قياس `TTFT` مضلل في اختبارات التكامل** | تطابق `TTFT` مع الزمن الكلي `total_ms` في الاختبارات | استخدام ناقل `HTTP` يجمع جسم استجابة `SSE` كاملاً قبل إرجاع أول سطر | اعتماد ناقل تدفقي حقيقي (`StreamingASGITransport` محلياً و`httpx.stream` ضد `vLLM`) |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/llm_inference_engine.py`](examples/llm_inference_engine.py) الاختبارات الهندسية الأربعة بالكامل على `CPU` بلا أي فترات انتظار اصطناعية، مع إمكانية توجيه `benchmark_openai_sse_endpoint(..., base_url="http://localhost:8000")` مباشرةً إلى خادم `vLLM` حي على بطاقة `GPU`.

```bash
# 1. تشغيل مختبر محرك استدلال النماذج اللغوية محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/llm_inference_engine.py

# 2. تشغيل بوابة إثبات البناء (12 اختباراً حتمياً)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_llm_inference_checkpoint.py
```

### توزيع الوقت المقترح (165 دقيقة)

1. **معمارية `Prefill` مقابل `Decode` وتوصية أواخر 2026 (25 دقيقة):** استيعاب عنق الزجاجة بين الحساب وعرض نطاق الذاكرة.
2. **مخصص `PagedAttention` و`Automatic Prefix Caching` في [`notebook.ipynb`](notebook.ipynb) (45 دقيقة):** تتبع جداول الكتل الفيزيائية وبصمات `SHA-256` وحساب التوفير في التجزئة الداخلية.
3. **مجدول التجميع المستمر وحاسبة `VRAM/KV-Cache` (65 دقيقة):** مقارنة `Static` و`Continuous Batching` وحساب `B_max` عبر `H100` و`A100` و`L4` و`MHA/GQA`.
4. **مقياس بث `OpenAI SSE` وواجب إثبات البناء (30 دقيقة):** قياس `TTFT` و`ITL` وإكمال تحدي `# TODO` ومهام [`assignment.md`](assignment.md) واجتياز `12` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [vLLM Official Documentation](https://docs.vllm.ai/en/latest/) — المرجع الرسمي لتشغيل وضبط محرك `vLLM` في الإنتاج.
- [vLLM Design Docs — PagedAttention](https://docs.vllm.ai/en/latest/design/paged_attention/) — التصميم الداخلي لتقسيم ذاكرة `KV-Cache` إلى كتل غير متجاورة.
- [vLLM Features — Automatic Prefix Caching (APC)](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) — إعادة استخدام كتل البادئات المشتركة عبر تجزئة الكتل.
- [SGLang Official Documentation](https://docs.sglang.io/) — محرك الاستدلال السريع المعتمد على `RadixAttention` والمخرجات المهيكلة.
- [Kwon et al. (SOSP 2023) — Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — الورقة البحثية التأسيسية لمعمارية `vLLM` و`PagedAttention`.
- [Zhong et al. (OSDI 2024) — DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving](https://arxiv.org/abs/2401.08671) — الأساس المعماري لفصل عقد التمهيد عن عقد التوليد.

### شروحات مرئية منتقاة (YouTube)
- [Easy AI — How vLLM Works: KV Cache, PagedAttention and Continuous Batching Explained](https://www.youtube.com/watch?v=s9Wjz7v-z0g) *(EN)* — شرح مرئي متكامل لكيفية تنسيق `PagedAttention` مع التجميع المستمر.
- [NeuralCanvas — KV Cache & PagedAttention Explained | Why ChatGPT Is So Fast](https://www.youtube.com/watch?v=Rq8G89IcX84) *(EN)* — تحليل عملي لمشكلة تجزئة الذاكرة في `KV-Cache` ومضاعفة السعة المتزامنة.

[المحطة السابقة: أمن سلسلة إمداد الذكاء الاصطناعي والنماذج](../14b-ai-supply-chain-and-model-security/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: عمليات النماذج اللغوية ومراقبة الاستدلال](../15-llmops-and-inference-observability/README.md)
