[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المبتدئ](../README.md) · [المحطة التالية ➡️](../02-text-representations-and-embeddings/README.md)

---

# المحطة 01 — `Text normalization and tokenization` | تطبيع النصوص وتقطيعها (Tokenization)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/01-text-normalization-and-tokenization/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | `Python + ML basics` ([محطة صفر](../../../../00-station-zero/README.md)) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/arabic_bpe_tokenizer.py`](examples/arabic_bpe_tokenizer.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

النص الخام القادم من المستخدمين مليء بالتشكيل (`َ ُ ِ ّ`)، وتطويل الحروف (`ـــــ`)، واختلاف أشكال الألف (`أ إ آ ا`)، والأرقام الشرقية (`٢٠٢٦`)، وعلامات الترقيم المختلطة.
قبل أي نموذج لغوي أو محرك بحث، تحوّل مرحلة **التطبيع (`Normalization`)** و**التقطيع الفرعي (`Subword Tokenization` مثل `BPE`)** هذا النص الفوضوي إلى رموز قياسية مضغوطة تحافظ على الكلمات النادرة دون تضخم القاموس.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق التطبيع المعياري للنصوص العربية باستخدام `unicodedata` وإزالة التشكيل والتطويل وتوحيد الهمزات والأرقام.
2. فهم الفرق العملي بين التقطيع على مستوى الكلمة (`Word`) والحرف (`Char`) والوحدات الفرعية (`Subword BPE`).
3. بناء مُقطّع **Byte-Pair Encoding (`BPE`)** من الصفر يدرب أزواج الدمج (`Merges`) وينفّذ `encode` و`decode`.
4. قياس معامل خصوبة الرموز (`Tokens per Word`) ومقارنة كفاءة التقطيع بين العربية والإنجليزية.

---

## 3. الشرح المفاهيمي والتقني المركز

### خط أنابيب التطبيع والتقطيع (Normalization & BPE Pipeline)

```mermaid
flowchart LR
    RAW["Raw Text (Arabic + English)"] --> NFKC["NFKC + Strip Tashkeel/Tatweel"]
    NFKC --> UNI["Unify Alef (أ إ آ -> ا), Yeh (ى -> ي), Digits"]
    UNI --> BPE["BPE Subword Merging (word-end /w boundaries)"]
    BPE --> IDS["Subword Tokens Ready for Embeddings/LM"]
```

### لماذا يهم التقطيع الفرعي (`BPE`) في العربية؟
- **ثراء التصريف واللواصق:** الكلمة العربية الواحدة قد تجمع سابقة ولاحقة وجذراً (`وبمعالجتها`)، لذا يكتفي التقطيع بالكلمات بقاموس هائل، بينما يفكّك `BPE` اللواصق مع إبقاء الجذر سليماً.
- **تكلفة الرموز (`Tokens`) في النماذج اللغوية الكبيرة (`LLMs`):** كلما زادت الرموز غير المدمجة لنص عربي، زادت فاتورة الاستدعاء وتقلصت نافذة السياق الفعلي.

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| إهمال توحيد `أ/إ/آ` وإزالة التشكيل قبل البحث | يعامل النظام `الإسلام` و`الاسلام` ككلمتين مختلفتين تماماً | تطبيق دالة `normalize_arabic()` موحدة في الفهرسة والاستعلام معاً |
| استخدام `split()` فقط كمقطّع لنموذج لغوي | أي كلمة جديدة أو خطأ إملائي يتحول إلى `<UNK>` | استخدام تقطيع فرعي (`BPE` / `WordPiece`) يتراجع للحروف عند الحاجة |
| طيّ التاء المربوطة `ة -> ه` في مهام التصحيح اللغوي | يفسد دقة التدقيق الإملائي أو التوليد العربي الفصيح | جعل `fold_teh_marbuta` خياراً مفعّلاً للبحث فقط ومعطلاً في التوليد |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — التأسيس الشامل لمعالجة اللغات الطبيعية من المتجهات والاحتمالات إلى المحولات.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — سلسلة عملية لبناء تطبيقات الذكاء التوليدي وهندسة الأوامر ونشر النماذج.

### ب) مصادر إضافية مختارة
- [Hugging Face NLP Course — Tokenizers & BPE](https://huggingface.co/learn/nlp-course/chapter2/4) — شرح تفصيلي لأنواع التقطيع الفرعي (`BPE`، `WordPiece`، `Unigram`).
- [Jurafsky & Martin — Speech and Language Processing (SLP3)](https://web.stanford.edu/~jurafsky/slp3/) — المرجع الأكاديمي القياسي في تطبيع النصوص وخوارزمية BPE.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Let's Build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) *(EN)* — *بناء مقطّع النصوص BPE من الصفر ومعالجة تعقيدات اللغات.*
- [Prof. Ryan Ahmed — Hugging Face Tutorial for Beginners](https://www.youtube.com/watch?v=3xLTD5wSBEs) *(EN)* — *تجهيز النصوص والمقطّعات عملياً عبر أدوات NLP الحديثة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال مطبّع نصوص ثنائي اللغة (عربي/إنجليزي) مع خوارزمية `BytePairEncoder` كاملة للتدريب والترميز وفك الترميز دون أي مكتبات خارجية.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/arabic_bpe_tokenizer.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — مقارنة ميزانيات الدمج وتنظيف التغريدات العربية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] معرفة أثر إزالة التشكيل وتوحيد الألف والياء على تقليص القاموس.
- [ ] تتبع كيفية اختيار `BPE` لأكثر زوج رموز تكراراً في كل خطوة دمج.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/arabic_bpe_tokenizer.py`](examples/arabic_bpe_tokenizer.py) وإتمام [`assignment.md`](assignment.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المبتدئ](../README.md) · [المحطة التالية ➡️](../02-text-representations-and-embeddings/README.md)
