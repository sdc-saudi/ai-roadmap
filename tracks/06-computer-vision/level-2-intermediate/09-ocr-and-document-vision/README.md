[⬅️ المحطة السابقة](../08-tracking-and-video-pipelines/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-transfer-learning-for-vision/README.md)

---

# المحطة 09 — `OCR and document vision` | التعرف الضوئي على النصوص ورؤية المستندات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/09-ocr-and-document-vision/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 08 — التتبع وخطوط معالجة الفيديو](../08-tracking-and-video-pipelines/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/document_ocr_parser.py`](examples/document_ocr_parser.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تعتمد أتمتة الفواتير والنماذج الحكومية والأرشفة الرقمية على **رؤية المستندات والتعرف الضوئي على النصوص (`OCR & Document Vision`)**.  
لا يقتصر نظام المستندات العملي على قراءة الحروف مفردة، بل يجمع أربع خطوات مترابطة: **التحويل الثنائي التكيفي لفصل الحبر عن الورق**، **تقطيع الأسطر والحروف بالإسقاط الأفقي والرأسي**، **التعرف على الرموز**، وأخيراً **التحقق المنطقي والحسابي من الحقول المستخرجة** (`Subtotal + Tax == Total`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تحويل صورة مستند رمادية ذات ضوضاء مسح ضوئي إلى قناع حبر ثنائي نظيف (`Ink Mask`).
2. تقطيع الأسطر النصية عبر **الإسقاط الأفقي (`Horizontal Projection Profile`)** ثم فصل الحروف عبر **الإسقاط الرأسي (`Vertical Projection Profile`)**.
3. تصنيف الرموز المقطّعة بمطابقة قوالب `5×3` لاستخلاص النصوص بدقة.
4. تحليل الأسطر إلى حقول مهيكلة والتحقق الحسابي من صحة مجموع الفاتورة.

---

## 3. الشرح المفاهيمي والتقني المركز

### خط التعرف الضوئي على الفواتير والمستندات

```mermaid
flowchart LR
    DOC["Noisy Grayscale Receipt"] --> BIN["Binarize Ink Mask<br/>(1=Ink, 0=Paper)"]
    BIN --> HPROJ["Horizontal Projection<br/>Line Segmentation"]
    HPROJ --> VPROJ["Vertical Projection<br/>Character Boxes"]
    VPROJ --> MATCH["Glyph Matcher -> Text Lines"]
    MATCH --> PARSE["Field Parser & Math Check<br/>SUB + TAX == TOT"]
```

- **فائدة الإسقاطين الأفقي والرأسي:** جمع عدد بكسلات الحبر في كل صف يحدد فواصل الأسطر الصفرية فوراً، وبالمثل جمعها في كل عمود داخل السطر يعزل كل حرف مستقل دون الحاجة لكاشف عميق ثقيل في الوثائق المنسقة.
- **قوة قواعد التحقق الحسابي:** حتى أخطاء `OCR` الطفيفة (مثل الخلط بين `5` و`S` أو `8` و`3`) تُكتشف تلقائياً عند اختبار معادلة الفاتورة `SUB + TAX == TOT`.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في استخراج البيانات | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تمرير مستند مائل (`Skewed`) مباشرة للتقطيع بالإسقاط | تداخل الأسطر معاً في الإسقاط الأفقي وفشل فصلها | تصحيح الميل (`Deskewing`) قبل الإسقاط أو استخدام كواشف أسطر هندسية |
| استخدام عتبة ثنائية ثابتة مع وجود ظل على نصف الورقة | اختفاء النص في المنطقة المظللة أو تحولها لبقع سوداء | تطبيق عتبة تكيفية محلية (`Adaptive Thresholding`) لكل منطقة |
| اعتماد مخرجات التعرف الضوئي (`OCR`) الخام في المحاسبة دون فحص اتساق | تسجيل مبالغ خاطئة بصمت في قواعد البيانات | ربط المخرجات بمدقق صيغ ومعادلات تحقق حسابي تلقائية |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — معالجة الصور النصية وتحويل مخرجات الرؤية إلى بيانات مهيكلة.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — قراءة التسلسلات من الصور والربط بين الشبكات الالتفافية والتسلسلية.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — تجهيز مدخلات الصور متغيرة العرض وبناء مصنفات الرموز.

### ب) مصادر إضافية مختارة
- [Tesseract OCR Documentation](https://tesseract-ocr.github.io/tessdoc/) — المرجع المفتوح الأشهر لمراحل التحليل التخطيطي والتعرف الضوئي على النصوص.
- [Mindee — DocTR Document Vision Guide](https://mindee.github.io/doctr/) — معماريات الرؤية الحديثة لكشف النصوص وقراءتها من المستندات.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — OpenCV Course with Python](https://www.youtube.com/watch?v=oXlwWbU8l2o) *(EN)* — *تجهيز صور المستندات وتقطيع السطور والمحارف قبل القراءة.*
- [Umar Jamil — Coding a Vision-Language Model from Scratch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN)* — *رؤية المستندات الحديثة باستخدام نماذج الرؤية واللغة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينشئ التطبيق صورة فاتورة رقمية تحتوي `3` أسطر (`SUB:45.00`، `TAX:6.75`، `TOT:51.75`) مع ضوضاء مسح ضوئي، ثم يفصل الأسطر والحروف بالإسقاطين الأفقي والرأسي ويستعيد القيم الرقمية ويتحقق من المعادلة الحسابية آلياً.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/document_ocr_parser.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — التعرف الضوئي على النصوص ورؤية المستندات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم آلية عمل الإسقاط الأفقي والرأسي في تقطيع المستندات النظيفة.
- [ ] إدراك دور التحقق الحسابي كطبقة أمان بعد استخراج الحقول النصية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/document_ocr_parser.py`](examples/document_ocr_parser.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../08-tracking-and-video-pipelines/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-transfer-learning-for-vision/README.md)
