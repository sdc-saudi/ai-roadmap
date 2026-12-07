[⬅️ المحطة السابقة](../../level-2-intermediate/10-generation-evaluation/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-advanced-rag-and-reranking/README.md)

---

# المحطة 11 — `Fine-tuning, PEFT and LoRA` | الضبط الدقيق وتقنيات PEFT و LoRA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/11-fine-tuning-peft-and-lora/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المتوسط — المحطات `06`–`10`](../../level-2-intermediate/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/lora_peft_simulator.py`](examples/lora_peft_simulator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

الضبط الدقيق الكامل (`Full Fine-Tuning`) لنموذج لغوي بحجم 7B أو 70B يتطلب حفظ الأوزان والتدرجات وحالات `Adam` لعشرات المليارات من المعاملات، مما يستنزف الذاكرة.
تحل تقنيات **الضبط الفعّال للمعاملات (`PEFT`)** وعلى رأسها **`LoRA (Low-Rank Adaptation)`** هذه العقبة بتجميد الأوزان الأصلية `W_0` وتدريب مصفوفتين منخفضتي الرتبة `A` و`B` فقط: `W_eff = W_0 + (alpha / r) * (B @ A)`، مع إمكانية دمجهما في الإنتاج دون أي زيادة في زمن الاستجابة (`Zero Latency Overhead`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم معادلة التفكيك منخفض الرتبة **`W_eff = W_0 + (alpha / r) * B @ A`** ودور كل من `rank r` و`alpha`.
2. حساب نسبة التوفير الهائلة في عدد المعاملات القابلة للتدريب مقارنة بالضبط الكامل.
3. تنفيذ تهيئة `LoRA` القياسية (`A` عشوائي، `B = 0`) وتحديث `A` و`B` مع إبقاء `W_0` مجمداً تماماً.
4. دمج مصفوفة المحوّل في الأوزان الأساسية (`Merge Weights`) والتحقق عددياً من تطابق المخرجات.

---

## 3. الشرح المفاهيمي والتقني المركز

### آلية عمل LoRA أثناء التدريب والدمج في الإنتاج

```mermaid
flowchart LR
    X["Input Vector x"] --> W0["Frozen Pretrained W_0 (d x d)"]
    X --> A["Trainable Down-Proj A (r x d)"]
    A --> B["Trainable Up-Proj B (d x r, init=0)"]
    B --> SC["Scale by alpha / r"]
    W0 --> ADD["Sum (+) -> Output"]
    SC --> ADD
    ADD -. "Deploy Merge" .-> ME["W_eff = W_0 + (alpha/r) * B @ A"]
```

### متى نلجأ إلى Fine-Tuning (LoRA) مقابل RAG؟

| الحاجة الهندسية | الخيار الأنسب | السبب العملي |
| :--- | :---: | :--- |
| معرفة محدثة تتغير يومياً (سياسات، أسعار) | **`RAG`** | تحديث فوري دون إعادة تدريب + استشهاد بالمصادر |
| تعلّم أسلوب إخراج خاص، لهجة عربية، أو مصطلحات قطاعية | **`LoRA / PEFT`** | يضبط سلوك النموذج وصياغته الداخلية بكفاءة عالية |
| كلاهما معاً (أسلوب صارم + وثائق محدثة) | **`LoRA + RAG`** | محوّل خفيف للمهمة مع استرجاع موثق للوقائع |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| استخدام `Fine-Tuning` لحقن حقائق متغيرة بدلاً من `RAG` | يظل النموذج يهلوس ولا يمكن حذف معلومة خاطئة بسرعة | حصر `LoRA` في الأسلوب والتنسيق والمهارة، و`RAG` في المعرفة |
| رفع `rank r` إلى قيم ضخمة دون حاجة (`r=256`) | تضخم ملف المحوّل وتزايد حفظ البيانات (`Overfitting`) | البدء برتب صغيرة (`r=8` أو `16`) ومراقبة خسارة التحقق |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — التعمق في ضبط النماذج اللغوية الكبيرة وتقييم السلامة والالتزام بالمصادر.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تطبيقات الذكاء التوليدي المتقدمة: الضبط الدقيق، الوسائط المتعددة، والسلامة.

### ب) مصادر إضافية مختارة
- [Hugging Face — PEFT Conceptual Guide: LoRA](https://huggingface.co/docs/peft/conceptual_guides/lora) — الشرح الرسمي لمحوّلات LoRA وQLoRA ومعاملات `r` و`alpha`.
- [Hu et al. — LoRA: Low-Rank Adaptation of LLMs](https://arxiv.org/abs/2106.09685) — الورقة البحثية الأصلية لتقنية الضبط منخفض الرتبة.


### ج) شروحات فيديو مختارة (YouTube)
- [Coursesteach — LoRA Fine-Tuning Explained for LLMs](https://www.youtube.com/watch?v=weBjuvpvY7A) *(EN)* — *شرح مفصل لتقنية LoRA وتقليل كلفة الضبط الدقيق.*
- [Standarity — What is LoRA (Low-Rank Adaptation)?](https://www.youtube.com/watch?v=ppeT2V7n6r0) *(EN)* — *مفهوم التكييف منخفض الرتبة وتطبيقاته على النماذج اللغوية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال طبقة `LoRALinearLayer` كاملة بالرياضيات المصفوفية من الصفر: تجميد `W_0`، تدريب `A` و`B`، حساب نسبة التوفير، ودمج الأوزان `W_eff`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/lora_peft_simulator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — مقارنة رتب LoRA المختلفة وحساب ذاكرة QLoRA (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] إدراك سبب تهيئة المصفوفة `B` بالأصفار عند بداية التدريب (`ΔW = 0`).
- [ ] التحقق من تطابق ناتج `W_eff @ x` مع ناتج المسار المتوازي `W_0 @ x + (alpha/r) * B @ A @ x`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/lora_peft_simulator.py`](examples/lora_peft_simulator.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-2-intermediate/10-generation-evaluation/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-advanced-rag-and-reranking/README.md)
