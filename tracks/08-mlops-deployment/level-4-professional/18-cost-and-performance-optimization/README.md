[المحطة السابقة: الاعتمادية والتعافي من الكوارث](../17-reliability-and-disaster-recovery/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الحوكمة وبوابات الإطلاق الإنتاجي](../19-governance-and-release-gates/README.md)

# المحطة 18 — تحسين التكلفة والأداء (`Cost & Performance Optimization`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/18-cost-and-performance-optimization/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المحترف (`Professional`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + اختبار تكميم فعلي في `ONNX Runtime` (`FP32` مقابل `INT8` عبر `quantize_dynamic`)، ومحرك تحليل خط السقف (`Roofline`) لمرحلتي `Prefill` و`Decode`، ومخطط اقتصاديات الوحدات (`$/1M requests` و`$/1M tokens`) وحد باريتو (`Pareto Frontier`) |
| **الوقت الواقعي** | **150 دقيقة** (`25 د` حدود الفيزياء في استدلال `GPU` ونموذج `Roofline` وتوصية أواخر 2026 + `45 د` تدريب `MLPClassifier` وتصديره عبر `skl2onnx` وتطبيق `onnxruntime.quantization.quantize_dynamic` لقياس الحجم والكمون و`ROC-AUC` و`Brier` فعلياً + `40 د` نمذجة أساطيل `Spot + On-Demand` الهجينة وتخزين البادئات المؤقت (`Prefix Caching`) وحد باريتو + `40 د` واجب إثبات البناء `pytest` وتحدي `# TODO`) |
| **المتطلبات السابقة** | [المحطة 17 — الاعتمادية والتعافي من الكوارث](../17-reliability-and-disaster-recovery/README.md) |
| **الحزم الفعلية** | `scikit-learn>=1.6`، `onnxruntime>=1.20`، `skl2onnx>=1.18`، `numpy>=1.26`، `pydantic>=2.9` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/finops_inference_optimizer.py`](examples/finops_inference_optimizer.py) · [`assignment.md`](assignment.md) · [`tests/test_cost_perf_checkpoint.py`](tests/test_cost_perf_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تُهدر ميزانيات الحوسبة في الذكاء الاصطناعي الإنتاجي غالباً بسبب خرافات رياضية وتخمينات عتاد غير منضبطة: مثل مقارنة خوادم `GPU` بسعر الساعة الخام (`$/hr`) بدلاً من تكلفة الوحدة الحقيقية (`$/1M requests` و`$/1M tokens`)، أو تكميم نموذج عشوائياً دون التحقق من معايرة الاحتمالات (`Brier Score`) و`ROC-AUC`، أو افتراض أن النسخ الفورية (`Spot`) تبطئ سرعة استدلال البطاقة نفسها بدلاً من نمذجة أثرها الحقيقي كاحتياطي `On-Demand` وتكلفة إخلاء وتبديل آمن (`Graceful Drain & Warmup`).

يبني [`examples/finops_inference_optimizer.py`](examples/finops_inference_optimizer.py) **ثلاث ركائز قياس وهندسة مالية (`FinOps`) حقيقية** بلا أي صيغ مصطنعة:

1. **اختبار تكميم `ONNX Runtime` الفعلي (`FP32` مقابل `INT8`):** يدرّب شبكة `MLPClassifier(hidden_layer_sizes=(256, 128))` حقيقية عبر `scikit-learn` على بيانات مخاطر جدولية، ويصدّرها إلى `FP32 .onnx` عبر `skl2onnx`، ثم يطبّق التكميم الديناميكي الحقيقي **`onnxruntime.quantization.quantize_dynamic(QuantType.QUInt8)`** ويقيس على القرص والذاكرة: انخفاض الحجم الفعلي (`~72%`)، وزمن الاستدلال الفعلي (`p50`/`p95` عبر `InferenceSession`)، وفارق الجودة الحقيقي (`ROC-AUC` و`Brier Score` و`max_abs_prob_diff`).
2. **محرك تحليل خط السقف (`Roofline Model`) لمرحلتي `Prefill` و`Decode`:** يحسب الكثافة الحسابية $\text{OI} = \frac{\text{FLOPs}}{\text{Bytes}}$ مقارنةً بنقطة الانعطاف الفيزيائية للبطاقة (`Ridge Point`) لإثبات لماذا تكون مرحلة معالجة المدخلات (`Prefill`) **مقيدة بالحساب (`Compute-Bound`)** بينما تكون مرحلة توليد الرموز (`Decode`) **مقيدة بعرض نطاق الذاكرة (`Memory-Bandwidth-Bound`)** — وهو السبب الفيزيائي الحقيقي لمضاعفة سرعة التوليد عند الانتقال من `FP16` إلى `INT8/FP8`.
3. **اقتصاديات الوحدات لأساطيل `Spot` الهجينة وتخزين البادئات المؤقت (`Prefix Caching`) وحد باريتو:** ينمذج أسطولاً هجيناً (`On-Demand` أساسي محصّن + `Spot` مخفض مع احتساب كلفة الإخلاء وإعادة الإحماء دون المساس بسرعة البطاقة)، ويحسب أثر `Prefix Caching` على تقليص عمليات `Prefill`، ثم يستخرج **حد باريتو (`Pareto Frontier`)** بين `$/1M tokens` والكمون `p95` مع استبعاد الإعدادات المخالفة لسقف `VRAM` أو حد الجودة.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **صيغة ودقة الاستدلال** | **`ONNX Runtime INT8`** للنماذج الجدولية و`Transformers` الصغيرة، و**`FP8` / `AWQ-INT4`** للنماذج اللغوية مع بوابة فحص `ROC-AUC` و`Brier` | الإبقاء على `BF16/FP16` للنماذج الطبية أو المالية الحساسة لأدنى انحراف احتمالي (`Brier`) | التكميم العدواني (`INT4` بلا معايرة) واعتماد النسخة دون اختبار انحراف الاحتمالات على مجموعة ذهبية |
| **استراتيجية العتاد والتسعير** | أسطول هجين (**`30%–40%` `On-Demand` أساسي + `60%–70%` `Spot`** مع `Graceful Drain` ونقل تلقائي عند إشعار الإخلاء) | `Reserved / Savings Plans` لمدة سنة لحمل الأساس المستقر `24/7` مع `Spot` لموجات الذروة | تشغيل `100%` من الإنتاج الحي على `Spot` بلا احتياطي، أو تقييم العتاد بسعر الساعة الخام دون حساب `$/1M` |
| **تسريع المحادثات والوكلاء** | تفعيل **تخزين البادئات المؤقت (`KV Prefix Caching`)** + التجميع الدفعي المستمر (`Continuous Batching`) | ترحيل الطلبات غير التفاعلية إلى طابور دفعات (`Offline Batch API`) بتخفيض `~50%` | إعادة حساب `Prefill` لموجه النظام المشترك في كل طلب وتضخيم `batch_size` حتى ينهار كمون `p95` |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستثمر أسابيع في هندسة `INT4` مخصص وأساطيل `Spot` معقدة لخدمة لا يتجاوز إنفاقها السحابي بضع مئات من الدولارات شهرياً؛ ابدأ بالقياس الحقيقي لتكلفة المليون طلب (`$/1M`) وتحقق أولاً من أبسط رافعتين (تفعيل `Prefix Caching` واختيار بطاقة مناسبة لحجم الذاكرة `Right-Sizing`) قبل تعقيد البنية التشغيلية.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    MLP["sklearn MLPClassifier"] --> ONNX["skl2onnx Export<br/>FP32 .onnx"]
    ONNX --> QNT["onnxruntime quantize_dynamic<br/>INT8 .onnx (~72% smaller)"]
    QNT --> GATE["Quality & Latency Gate<br/>ROC-AUC · Brier · p95"]
    GPU["GPU Roofline Spec<br/>Peak TFLOPS & HBM BW"] --> RF["Prefill (Compute-Bound)<br/>vs Decode (BW-Bound)"]
    RF --> FIN["Hybrid Spot + Prefix Cache<br/>$/1M Requests & $/1M Tokens"]
    FIN --> PAR["Pareto Frontier<br/>(VRAM · SLO · Quality)"]
```

### المعادلات الحاكمة لنموذج خط السقف (`Roofline`) واقتصاديات الوحدات (`FinOps`)

1. **الكثافة الحسابية (`Operational Intensity`) ونقطة الانعطاف (`Ridge Point`):**
   تحدد النسبة بين العمليات الحسابية والبايتات المنقولة من ذاكرة `HBM` هل المرحلة مقيدة بالحساب أم بعرض نطاق الذاكرة:

$$\text{OI} = \frac{\text{FLOPs}}{\text{Bytes}}, \qquad \text{OI}_{\text{ridge}} = \frac{P_{\text{peak}}}{\text{BW}_{\text{HBM}}}, \qquad P_{\text{achieved}} = \min\!\left(P_{\text{peak}},\; \text{BW}_{\text{HBM}} \cdot \text{OI}\right)$$

2. **الفرق الفيزيائي بين `Prefill` و`Decode` لنموذج كثيف بعدد $N$ معامل و$b$ بايت لكل معامل وحجم دفعة $B$:**
   في مرحلة `Decode` يتطلب كل رمز مولّد قراءة كامل الأوزان $N b$ بالإضافة إلى ذاكرة `KV-Cache`، لذا يضاعف خفض $b$ من `2` بايت (`FP16`) إلى `1` بايت (`INT8/FP8`) سرعة خطوة التوليد تقريباً:

$$\text{OI}_{\text{prefill}} \approx \frac{2 N B S_{\text{eff}}}{N b + B S_{\text{eff}} c_{\text{kv}}} \gg \text{OI}_{\text{ridge}}, \qquad \text{OI}_{\text{decode}} \approx \frac{2 N B}{N b + B L_{\text{ctx}} c_{\text{kv}}} \ll \text{OI}_{\text{ridge}}$$

3. **تكلفة الأسطول الهجين (`On-Demand + Spot`) وتكلفة المليون رمز (`$/1M Tokens`):**
   تبقى إنتاجية كل بطاقة (`Throughput`) ثابتة فيزيائياً، بينما يُحتسب أثر مقاطعات `Spot` ضمن التكلفة الساعية الموزونة لاحتياطي الإخلاء والإحماء $\rho_{\text{reclaim}}$:

$$C_{\text{hr}}^{\text{eff}} = \alpha C_{\text{OD}} + (1 - \alpha)(1 - d_{\text{spot}}) C_{\text{OD}} + (1 - \alpha)\rho_{\text{reclaim}} C_{\text{OD}}, \qquad \text{Cost}_{1\text{M}} = \frac{C_{\text{hr}}^{\text{eff}}}{\text{TPS} \times 3600} \times 10^{6}$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تدهور صامت في المعايرة بعد التكميم (`Quantization Drift`)** | انخفاض حاد في أرباح قرارات التسعير أو كشف الاحتيال رغم ثبات الدقة التقريبية | فحص `Accuracy` فقط وإهمال `Brier Score` و`max_abs_prob_diff` بعد التكميم | ربط كل تصدير `INT8` ببوابة قياس `ROC-AUC` و`Brier Score` في `run_onnx_quantization_benchmark()` |
| **2. ترقية البطاقة إلى `TFLOPS` أعلى دون تسارع في `Decode`** | بقاء زمن الرمز `TPOT` بطيئاً رغم شراء بطاقة ذات قوة حسابية أعلى | المرحلة مقيدة بعرض نطاق `HBM` (`Memory-Bandwidth-Bound`) لا بقوة الحساب | مراجعة تحليل `Roofline` وخفض حجم الأوزان (`INT8/FP8`) أو رفع حجم الدفعة `Batch Size` |
| **3. انقطاع الخدمة عند سحب سحابي جماعي لنسخ `Spot`** | ارتفاع أخطاء `503` فجأة في ساعات الذروة السحابية | تشغيل `100%` من العقد على `Spot` بلا حصة `On-Demand` أساسية أو `Graceful Drain` | الحفاظ على `on_demand_base_fraction >= 0.30` وتفعيل نقل الطلبات قبل إغلاق العقدة |
| **4. انفجار ذاكرة البطاقة (`CUDA OOM`) عند تفعيل دفعات كبيرة** | انهيار الحاوية فور زيادة `batch_size` مع سياق طويل | حساب حجم الأوزان فقط وإغفال نمو ذاكرة `KV-Cache` الخطي مع `batch_size * seq_len` | إدخال فحص `vram_fits` في `find_pareto_frontier()` باحتساب الأوزان + `KV-Cache` + هامش `15%` |
| **5. فاتورة `Prefill` متضخمة في أنظمة الوكلاء و`RAG`** | استهلاك مفرط للحساب رغم تكرار نفس موجه النظام ومستندات السياق | غياب `KV Prefix Caching` مما يعيد حساب نفس الرموز الأولى آلاف المرات | تفعيل `Prefix Caching` وتثبيت بنية موجه النظام في بداية الطلب لرفع `prefix_cache_hit_ratio` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/finops_inference_optimizer.py`](examples/finops_inference_optimizer.py) تدريباً وتصديراً وتكميماً حقيقياً في `ONNX Runtime` (`FP32` مقابل `INT8`) داخل مسار مؤقت معزول، ثم يحسب تحليل `Roofline` لبطاقة `H100` في مرحلتي `Prefill` و`Decode`، ويستخرج حد باريتو (`Pareto Frontier`) لخمسة إعدادات إنتاجية.

```bash
# 1. تشغيل اختبار التكميم الفعلي في ONNX Runtime ومحرك Roofline FinOps
PYTHONDONTWRITEBYTECODE=1 python3 examples/finops_inference_optimizer.py

# 2. تشغيل بوابة إثبات البناء (8 اختبارات حتمية ومعزولة)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_cost_perf_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **فيزياء خط السقف (`Roofline`) وتوصية أواخر 2026 (25 دقيقة):** فهم الفرق بين `Compute-Bound` و`Memory-Bandwidth-Bound`.
2. **تجربة تكميم `ONNX Runtime` الفعلية في [`notebook.ipynb`](notebook.ipynb) (45 دقيقة):** قياس الحجم الفعلي وزمن `p50/p95` وفارق `ROC-AUC` و`Brier`.
3. **اقتصاديات أسطول `Spot` الهجين و`Prefix Caching` وحد باريتو (40 دقيقة):** حساب `$/1M requests` و`$/1M tokens` وفحص `vram_fits`.
4. **واجب إثبات البناء (40 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `8` اختبارات في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [ONNX Runtime Official Docs — Quantization (`quantize_dynamic`)](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) — التوثيق الرسمي لتكميم نماذج `ONNX` وقياس أثر الدقة والحجم والكمون.
- [sklearn-onnx (`skl2onnx`) Official Documentation](https://onnx.ai/sklearn-onnx/) — تحويل خطوط `scikit-learn` إلى صيغة `ONNX` القياسية.
- [NVIDIA Deep Learning Performance Guide — GPU Architecture & Roofline](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html) — الأساس الفيزيائي للحدود الحسابية وحدود عرض نطاق الذاكرة في بطاقات `GPU`.
- [FinOps Foundation — Cloud & AI Unit Economics](https://www.finops.org/) — منهجية ربط الأداء الهندسي بتكلفة الوحدة التشغيلية الحقيقية.
- [Google Cloud Architecture — MLOps Pipelines & Optimization](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) — تحسين الكلفة والكفاءة واستغلال الموارد في أنظمة الإنتاج.

### شروحات مرئية منتقاة (YouTube)
- [IBM Technology — What Is Quantization?](https://www.youtube.com/watch?v=mmns33BsBcY) *(EN)* — شرح واضح للتكميم وأثره على حجم الذاكرة وسرعة الاستدلال وجودة النموذج.
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN)* — تحليل `Roofline` وكفاءة العتاد وتقنيات تحسين استدلال النماذج اللغوية.

[المحطة السابقة: الاعتمادية والتعافي من الكوارث](../17-reliability-and-disaster-recovery/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: الحوكمة وبوابات الإطلاق الإنتاجي](../19-governance-and-release-gates/README.md)
