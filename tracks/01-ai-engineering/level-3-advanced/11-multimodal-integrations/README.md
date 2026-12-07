[⬅️ المحطة السابقة](../10-advanced-retrieval-and-reranking/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-model-routing-and-caching/README.md)

---

# المحطة 11 — `Multimodal integrations` | التكامل متعدد الوسائط

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/11-multimodal-integrations/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 10 — الاسترجاع المتقدم](../10-advanced-retrieval-and-reranking/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/multimodal_payload_router.py`](examples/multimodal_payload_router.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

بيانات المؤسسات لا تقتصر على النصوص؛ بل تشمل فواتير مصورة، رسوماً بيانية، ملفات `PDF` فيها جداول، وملفات صوتية.  
يتطلب **التكامل متعدد الوسائط (`Multimodal Engineering`)** التحقق الصارم من صيغة الملف الفعلية عبر البايتات السحرية (`Magic Bytes`) وليس الامتداد فقط، وفرض حدود الحجم والتكلفة، واختيار المسار المناسب: تمرير الصورة مباشرة لنموذج الرؤية (`Vision LLM`) أم استخلاص النص والجدول (`OCR / Table Parser`) قبل الفهرسة في `RAG`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فحص الملفات الثنائية بالبايتات السحرية (`PNG`، و`JPEG`، و`PDF`) لمنع انتحال الامتدادات (`MIME Spoofing`).
2. فرض سياسات الحجم الأقصى (`Max Bytes`) ودقة الصورة قبل التشفير إلى `Base64 Data URI`.
3. توجيه كل نوع ملف إلى خط المعالجة الأنسب (مسار `Vision` للصور والرسوم مقابل `Text/Table Extractor` للمستندات النصية).
4. توحيد المخرجات من الصور والمستندات في سجل موحّد قابل للفهرسة في مخزن المتجهات.

---

## 3. الشرح المفاهيمي والتقني المركز

### موجه المعالجة متعدد الوسائط (Multimodal Ingestion Router)

```mermaid
flowchart LR
    F["Uploaded Bytes + Filename"] --> MAGIC{"1. Check Magic Bytes & Size"}
    MAGIC -- "Invalid / Oversized" --> REJ["Reject Safely (415 / 413)"]
    MAGIC -- "PNG / JPEG" --> V["2a. Vision Payload (Base64 + Caption)"]
    MAGIC -- "PDF / Document" --> DOC["2b. Text + Table Extractor"]
    V --> UNI["Unified Multimodal Index Document"]
    DOC --> UNI
```

### مقارنة مسارات استخراج البيانات

| نوع المحتوى | المسار الأنسب | لماذا؟ |
| :--- | :--- | :--- |
| لقطة شاشة لواجهة أو فاتورة مصورة | `Vision Model` | يفهم التخطيط المكاني والرموز البصرية والأختام |
| ملف `PDF` رقمي من 40 صفحة | `Text + Table Parser` | أرخص بكثير من إرسال 40 صورة للنموذج وأدق في الجداول |
| تسجيل صوتي لمكالمة دعم | `Speech-to-Text (STT)` ← `Text RAG` | يحول الصوت لنص قابل للبحث والاستشهاد الزمني |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| الوثوق بامتداد الملف `.png` من اسم الملف فقط | ثغرة أمنية أو تعطل عند تمرير ملف تنفيذي أو نصي مزيّف | فحص `Magic Bytes` الفعلية (`\x89PNG\r\n\x1a\n`، و`\xff\xd8\xff`، و`%PDF-`) |
| إرسال صور بدقة `4K` خام دون ضغط أو حد أقصى | تضخم استهلاك الرموز (`Tokens`) وتأخر الاستجابة | فرض حد حجم وضبط دقة الصور (`resize / detail="low"`) عند الكفاية |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Microsoft — Generative AI for Beginners (18 videos)](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — دروس نماذج الرؤية والوسائط المتعددة.
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — تغذية السياق المنظم عبر واجهات النماذج.

### ب) مصادر إضافية مختارة
- [OpenAI — Vision & Multimodal Images Guide](https://platform.openai.com/docs/guides/images) — شرح أنماط `detail` وتكلفة الصور وحمولات Base64.
- [MDN — MIME Types & Magic Numbers Reference](https://developer.mozilla.org/en-US/docs/Web/HTTP/Basics_of_HTTP/MIME_types) — مرجع أنواع الملفات والتحقق منها.


### ج) شروحات فيديو مختارة (YouTube)
- [Umar Jamil — Coding a Vision-Language Model from Scratch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN)* — *معمارية النماذج متعددة الوسائط ودمج النص مع الصورة.*
- [Andrej Karpathy — Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) *(EN)* — *قدرات المعالجة متعددة الوسائط في الأنظمة الحديثة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني المثال مدقق `Magic Bytes` لملفات `PNG`، و`JPEG`، و`PDF`، وموجّه وسائط متعددة يولد حمولة `Base64 Data URI` آمنة للصور، ويستخلص بيانات موحدة من مستندات PDF، ويرفض الملفات المزيّفة أو المتجاوزة للحجم.

1. التشغيل التفاعلي على Colab عبر **`Open in Colab`**.
2. التشغيل المحلي:
   ```bash
   python3 examples/multimodal_payload_router.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة دعم `image/webp` في `sniff_magic_mime()` وتوليد بصمة `sha256` (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التحقق من الملفات عبر `Magic Bytes` وحدود الحجم قبل تمريرها للنماذج.
- [ ] التمييز بين الحالات التي تحتاج `Vision Model` مقابل استخراج النصوص والجداول.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/multimodal_payload_router.py`](examples/multimodal_payload_router.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../10-advanced-retrieval-and-reranking/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-model-routing-and-caching/README.md)
