[⬅️ المحطة السابقة](../16-llm-system-architecture/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-benchmarking-and-red-teaming/README.md)

---

# المحطة 17 — `Inference efficiency and quantization` | كفاءة الاستدلال والتكميم (Quantization)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/17-inference-efficiency-and-quantization/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 16 — معمارية أنظمة النماذج اللغوية الكبيرة](../16-llm-system-architecture/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/kv_cache_and_quantization.py`](examples/kv_cache_and_quantization.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

أثناء توليد النص في النماذج اللغوية (`Autoregressive Decoding`)، لا يكون عنق الزجاجة غالباً في العمليات الحسابية فقط، بل في **عرض نطاق الذاكرة (`Memory Bandwidth`)** لنقل عشرات الجيجابايتات من الأوزان وتضخم **ذاكرة مفاتيح وقيم السياق (`KV-Cache`)** مع طول المحادثة وحجم الدفعة.
تفكّك هذه المحطة معادلة حساب ذاكرة `KV-Cache` (وتأثير `GQA` و`INT8 KV`)، وتطبّق خوارزمية **التكميم المتماثل بالمجموعات (`Group-Wise Quantization`: `INT8` و`INT4`)** مع قياس المقايضة بين خطأ التكميم (`MSE / SQNR`) وضغط الذاكرة وسرعة الاستدلال.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب البصمة الدقيقة لذاكرة **`KV-Cache`** بدلالة الطبقات، رؤوس الانتباه (`MHA` مقابل `GQA`)، طول السياق، وحجم الدفعة.
2. تطبيق **التكميم المتماثل بالمجموعات (`Group-Wise Symmetric Quantization`)** لدقتي `INT8` و`INT4`.
3. قياس جودة التكميم بمقاييس **`MSE`** ونسبة الإشارة إلى ضوضاء التكميم (**`SQNR dB`**).
4. تقدير سرعة التوليد (`Tokens/sec`) المقيدة بعرض نطاق الذاكرة عند ضغط الأوزان من `FP16` إلى `INT4`.

---

## 3. الشرح المفاهيمي والتقني المركز

### معادلة كفاءة الاستدلال: ضغط الأوزان + تقليص KV-Cache

```mermaid
flowchart LR
    MOD["Model Weights (FP16/FP32)"] --> QNT["Group-Wise Quantization<br/>(INT8 / INT4 + Group Scale)"]
    QNT --> BW["Smaller Footprint -> Higher Decode tok/s"]
    CTX["Long Context x Batch Size"] --> KV["KV-Cache Sizing<br/>2 * L * H_kv * D * S * B * bytes"]
    KV --> OPT["GQA + INT8 KV-Cache -> 8x Smaller Cache"]
```

### مقارنة FP16 مقابل INT8 مقابل INT4

| الدقة | حجم نموذج `7B` تقريباً | خطأ التكميم | الاستخدام الشائع |
| :--- | :---: | :---: | :--- |
| **`FP16`** | `~14 GB` | مرجعي (`0`) | التدريب أو الاستدلال عالي الدقة دون قيود ذاكرة |
| **`INT8`** | `~7.5 GB` | طفيف جداً (`SQNR > 40 dB`) | تسريع الإنتاج دون أي تراجع ملحوظ في الدقة |
| **`INT4 (Group)`** | `~4.0 GB` | مقبول مع المجموعات الصغيرة | تشغيل نماذج قوية على بطاقة GPU واحدة أو محلياً |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تكميم صف كامل بمقياس واحد (`Per-Tensor`) عند وجود قيمة شاذة (`Outlier`) | تتدمر دقة بقية الأوزان الصغيرة ويهبط ذكاء النموذج | استخدام **التكميم بالمجموعات (`Group-Wise`)** مثل `group_size=16/128` لعزل القيم الشاذة |
| حساب ذاكرة التشغيل من حجم الأوزان فقط وإهمال `KV-Cache` | ينهار الخادم بنفاد الذاكرة (`OOM`) عند وصول سياق طويل أو دفعة متزامنة | حساب `KV-Cache` لأقصى طول سياق و`batch_size` مستهدف قبل حجز الخادم |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Hugging Face — Quantization Overview (INT8 / NF4 / AWQ)](https://huggingface.co/docs/transformers/quantization/overview) — دليل عملي لتقنيات التكميم الحديثة ومقارنة الأداء والذاكرة.
- [vLLM Official Documentation](https://docs.vllm.ai/en/latest/) — تحسين كفاءة الاستدلال والتكميم وخفض تكلفة التوليد في الإنتاج.

### ب) مصادر إضافية مختارة
- [Hugging Face — Quantization Overview (INT8 / NF4 / AWQ)](https://huggingface.co/docs/transformers/quantization/overview) — دليل عملي لتقنيات التكميم الحديثة ومقارنة الأداء والذاكرة.
- [vLLM — PagedAttention & KV-Cache Optimization](https://docs.vllm.ai/en/latest/) — مرجع تحسين إدارة ذاكرة `KV-Cache` ورفع إنتاجية الاستدلال.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — What Is Quantization?](https://www.youtube.com/watch?v=mmns33BsBcY) *(EN)* — *ضغط النماذج اللغوية وتقليل استهلاك الذاكرة في الاستدلال.*
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN)* — *هندسة النماذج اللغوية والتدريب الموزع وكفاءة الاستدلال والأنظمة الإنتاجية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحسب المثال ذاكرة `KV-Cache` لمعماريات `MHA` مقابل `GQA` و`INT8`، ثم يطبّق تكميم `INT8` و`INT4` بالمجموعات مع مقارنة `MSE` و`SQNR` وضغط الذاكرة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/kv_cache_and_quantization.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — اختبار أثر وجود قيمة شاذة (Outlier) على حجم المجموعة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] معرفة كيفية انخفاض `KV-Cache` بمقدار `4×` عند الانتقال من `MHA` إلى `GQA`.
- [ ] تفسير العلاقة بين `group_size` وتكلفة تخزين معاملات `scale` مقابل دقة `SQNR`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/kv_cache_and_quantization.py`](examples/kv_cache_and_quantization.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../16-llm-system-architecture/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-benchmarking-and-red-teaming/README.md)
