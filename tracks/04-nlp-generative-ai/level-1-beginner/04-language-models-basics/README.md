[⬅️ المحطة السابقة](../03-nlp-tasks-and-metrics/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-prompting-and-model-usage/README.md)

---

# المحطة 04 — `Language models basics` | أساسيات النماذج اللغوية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/04-language-models-basics/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 03 — مهام معالجة اللغة ومقاييس تقييمها](../03-nlp-tasks-and-metrics/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ngram_lm_sampling.py`](examples/ngram_lm_sampling.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في جوهرها، تقوم جميع النماذج اللغوية — من نماذج **`N-gram`** الكلاسيكية إلى **`Transformers` و`LLMs`** الحديثة — بمهمة أساسية واحدة: حساب التوزيع الاحتمالي للرمز التالي `P(w_t | w_<t)`.
فهم كيف يُدرّب النموذج على السياق، ولماذا نحتاج التنعيم (`Smoothing`) لتفادي الاحتمالات الصفرية، وكيف تتحكم معاملات التوليد (**`Temperature`**، **`Top-k`**، **`Top-p`**) في التوازن بين الدقة والتنوع الإبداعي يفسّر سلوك أي نموذج لغوي حديث.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء نموذج لغوي احتمالي **`Bigram Language Model`** مع تنعيم لابلاس (`Add-k Smoothing`).
2. اختبار **`Perplexity`** على جمل داخل النطاق التدريبي مقابل جمل خارجه.
3. تنفيذ وتطبيق معاملات التوليد: **`Greedy`**، **`Temperature`**، **`Top-k`**، و**`Top-p (Nucleus)`**.
4. ضبط معاملات الفكّ (`Decoding Parameters`) بما يلائم المهام الصارمة (`JSON / Code`) مقابل المهام الإبداعية.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار التنبؤ بالرمز التالي واختيار الإخراج

```mermaid
flowchart LR
    CTX["Previous Context Tokens"] --> DIST["Model Next-Token Probabilities"]
    DIST --> TEMP["Temperature Scaling (logits / T)"]
    TEMP --> FILT["Filter: Top-K or Top-P Nucleus"]
    FILT --> SAMP["Greedy argmax / Weighted Sampling"]
    SAMP --> NEXT["Next Token (repeat until EOS)"]
```

### متى تضبط معاملات التوليد في الإنتاج؟

| المعامل | تأثير القيم المنخفضة | تأثير القيم المرتفعة | الاستخدام الأمثل |
| :--- | :--- | :--- | :--- |
| **`Temperature`** | إجابات حتمية متماسكة (`0.0–0.3`) | تنوع وإبداع أعلى مع مخاطرة الهلوسة (`> 0.9`) | `0.0–0.2` للكود و`RAG` |
| **`Top-k`** | يحصر الاختيار في أعلى `k` رمزاً فقط | يسمح برموز ذات احتمال أضعف | منع ذيل التوزيع الضعيف |
| **`Top-p` (Nucleus)** | يختار أصغر مجموعة تراكم احتمالها `>= p` | يتكيّف تلقائياً مع ثقة النموذج في كل خطوة | `0.85–0.95` للمحادثة العامة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| ترك `Temperature = 1.0` في مهام استخراج JSON أو تصنيف | يتغير تنسيق المخرجات بين طلب وآخر وتزيد الأخطاء | ضبط `temperature <= 0.2` في المهام المهيكلة |
| تجاهل التنعيم (`Smoothing`) في النماذج الإحصائية | أي ثنائي كلمات غير مرئي يجعل احتمال الجملة `0` و`Perplexity = ∞` | إضافة `alpha > 0` أو استخدام التراجع للسياق الأقصر (`Backoff`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — التأسيس الشامل لمعالجة اللغات الطبيعية من المتجهات والاحتمالات إلى المحولات.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — سلسلة عملية لبناء تطبيقات الذكاء التوليدي وهندسة الأوامر ونشر النماذج.

### ب) مصادر إضافية مختارة
- [Hugging Face — How to Generate Text (Greedy, Top-k, Top-p)](https://huggingface.co/blog/how-to-generate) — شرح مرئي ورياضي لاستراتيجيات التوليد وفك التشفير.
- [Andrej Karpathy — makemore (Bigram to Transformer LM)](https://github.com/karpathy/makemore) — تطبيق تدريجي لبناء النماذج اللغوية من `Bigram` إلى `Transformer`.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Building makemore (Language Modeling)](https://www.youtube.com/watch?v=PaCmpygFfXo) *(EN)* — *بناء النماذج اللغوية الإحصائية والعصبية وتوليد النصوص.*
- [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) *(EN)* — *تطور النماذج اللغوية من التنبؤ بالكلمة إلى المحادثة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني المثال نموذج `SmoothedBigramLM` على نصوص عربية وإنجليزية، ويقارن `Perplexity` وتوليد النصوص عبر `Greedy` و`Temperature` و`Top-k` و`Top-p`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/ngram_lm_sampling.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة عقوبة التكرار (Repetition Penalty) وبذرة التوليد (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] معرفة أثر تغيير `Temperature` على حدة التوزيع الاحتمالي.
- [ ] التمييز بين القصّ الثابت (`Top-k`) والقصّ الديناميكي (`Top-p`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/ngram_lm_sampling.py`](examples/ngram_lm_sampling.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../03-nlp-tasks-and-metrics/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-prompting-and-model-usage/README.md)
