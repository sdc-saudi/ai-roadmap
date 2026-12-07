[⬅️ المحطة السابقة](../13-hallucination-and-groundedness-tests/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../15-safety-and-bias-assessment/README.md)

---

# المحطة 14 — `Multimodal generation overview` | مدخل إلى التوليد متعدد الوسائط

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/14-multimodal-generation-overview/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 13 — اختبارات الهلوسة والالتزام بالمصدر](../13-hallucination-and-groundedness-tests/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/multimodal_payload_fusion.py`](examples/multimodal_payload_fusion.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تجاوزت النماذج التوليدية الحديثة حدود النص الصرف لتصبح **متعددة الوسائط (`Multimodal LLMs`)** تعالج النصوص والصور والملفات الصوتية في طلب واحد (مثل قراءة فاتورة مصورة وربطها بتفريغ مكالمة عميل).
يتطلب بناء هذا التكامل بأمان وكفاءة في الإنتاج التحقق من هوية الملفات بالبايتات السحرية (`Magic Bytes`) وليس الامتداد فقط، وتقدير **ميزانية رموز الرؤية (`Vision Tile Tokens`)** والصوت، ودمجها في حزمة موحدة محكومة بسقف نافذة السياق.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التحقق الأمني من ملفات الصور عبر **`Magic Bytes`** (`PNG`، `JPEG`) لمنع رفع ملفات مموهة.
2. حساب تكلفة الرموز للصور عالية الدقة (`Tiled High-Detail`) مقابل منخفضة الدقة (`Low-Detail = 85 tokens`).
3. دمج ثلاثة مسارات مدخلات (`Text + Image + Audio Transcript`) في حزمة طلب مهيكلة موحدة (`Multimodal Payload`).
4. فرض سقف ميزانية السياق (`max_context_tokens`) قبل إرسال الحزمة لواجهة النموذج.

---

## 3. الشرح المفاهيمي والتقني المركز

### خط بناء ودمج الحزمة متعددة الوسائط (Multimodal Fusion)

```mermaid
flowchart LR
    T["Text Instruction"] --> BUD["Token Budget Estimator"]
    I["Image Bytes + Resolution"] --> MAG["Magic Bytes Check<br/>(PNG / JPEG)"] --> TIL["Vision Tiling<br/>(85 + 170 * tiles)"] --> BUD
    A["Audio Clip + Transcript"] --> AUD["Audio Token Estimate"] --> BUD
    BUD --> GATE{"Total <= Context Limit?"}
    GATE -- "Yes" --> PAY["Unified Multimodal Payload"]
    GATE -- "No" --> ERR["Reject / Downscale to low detail"]
```

### حساب تكلفة الرموز في الصور (`low` مقابل `high`)

| وضع الرؤية | متى نستخدمه؟ | تكلفة الرموز |
| :--- | :--- | :---: |
| **`detail="low"`** | تصنيف سريع لصورة، فحص محتوى عام | `85` رمزاً ثابتاً |
| **`detail="high"`** | قراءة نصوص صغيرة في فواتير أو لقطات شاشة | `85 + 170 × عدد البلاطات (512×512)` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الاعتماد على امتداد `.png` دون فحص البايتات الأولى | قبول ملفات تنفيذية أو نصية مموهة تتسبب بأعطال أو ثغرات | فحص `PNG_MAGIC` و`JPEG_MAGIC` عند بوابة الاستقبال |
| إرسال صور ضخمة `4K` بوضع `detail="high"` دون قياس | استنزاف سريع لميزانية الرموز وتجاوز حد السياق | التبديل إلى `low` للمهام البسيطة أو تقليص الأبعاد قبل التشفير |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — التعمق في ضبط النماذج اللغوية الكبيرة وتقييم السلامة والالتزام بالمصادر.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تطبيقات الذكاء التوليدي المتقدمة: الضبط الدقيق، الوسائط المتعددة، والسلامة.

### ب) مصادر إضافية مختارة
- [OpenAI — Vision & Multimodal Prompting Guide](https://platform.openai.com/docs/guides/vision) — شرح طريقة تقسيم الصور إلى بلاطات وحساب رموز الرؤية.
- [Hugging Face — Image-Text-to-Text Pipelines](https://huggingface.co/docs/transformers/tasks/image_text_to_text) — بناء خطوط التوليد متعددة الوسائط بالمحولات.


### ج) شروحات فيديو مختارة (YouTube)
- [Umar Jamil — Coding a Vision-Language Model from Scratch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN)* — *تعلّم بناء وتفسير النماذج متعددة الوسائط.*
- [3Blue1Brown — Attention in Transformers Step-by-Step (Ch. 6)](https://www.youtube.com/watch?v=eMlx5fFNoYc) *(EN)* — *كيف يربط الانتباه المشترك بين التمثيلات المختلفة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني المثال حزمة متعددة الوسائط تدمج توجيهاً نصياً، وصورة محققة بالبايتات السحرية، وتفريغاً صوتياً، مع مقارنة رموز `detail='high'` مقابل `'low'`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/multimodal_payload_fusion.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة التحقق من تناقض الوسائط وضغط الصور عند تجاوز السقف (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] معرفة كيفية حساب عدد البلاطات (`512x512`) في الصور عالية الدقة.
- [ ] التأكد من رفض أي بايتات مزيفة لا تبدأ بتوقيع `PNG` أو `JPEG`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/multimodal_payload_fusion.py`](examples/multimodal_payload_fusion.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../13-hallucination-and-groundedness-tests/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../15-safety-and-bias-assessment/README.md)
