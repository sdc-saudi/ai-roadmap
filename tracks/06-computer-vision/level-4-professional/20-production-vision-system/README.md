[⬅️ المحطة السابقة](../19-privacy-and-vision-safety/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-real-time-vision-application/README.md)

---

# المحطة 20 — `Production vision system` | نظام رؤية حاسوبية جاهز للإنتاج

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/20-production-vision-system/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 19 — الخصوصية وسلامة أنظمة الرؤية](../19-privacy-and-vision-safety/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/production_vision_system.py`](examples/production_vision_system.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

يجمع **نظام الرؤية الحاسوبية الجاهز للإنتاج (`Production Vision System`)** كل المهارات التي تغطيها المستويات الأربعة في بنية متكاملة: من قراءة الإطارات وتحويلها إلى إضاءة رمادية، ثم **كشف الأجسام و`NMS`**، و**تتبع المسارات عبر الزمن**، مروراً **بطمس مناطق الخصوصية (`PDPL Redaction`)**، وانتهاءً بمراقبة **`p95` و`FPS`** وبوابة اعتماد الإطلاق!

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. دمج مراحل الرؤية الخمس (`Preprocess → Detect+NMS → IoU Track → PII Redact → SLO Telemetry`) في فئة خدمة واحدة متماسكة.
2. ضمان ثبات `Track ID` عبر تسلسل الإطارات دون تبديلات زائفة.
3. فرض **طمس مناطق الخصوصية (`Edge Pixelation`)** إلزامياً قبل صدور أي مخرج، والتحقق من هبوط تباينها إلى الصفر.
4. إصدار تقرير جاهزية إنتاجية (`release_summary`) يربط السلامة والزمن بقرار الإطلاق (`APPROVED` مقابل `BLOCKED`).

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية نظام الرؤية الإنتاجي الشامل

```mermaid
flowchart LR
    IN["RGB Video Frame"] --> PRE["BT.601 Luminance Preprocess"]
    PRE --> DET["Sliding Detector + Greedy NMS"]
    DET --> TRK["Constant-Velocity IoU Tracker"]
    IN --> RED["Mandatory Edge PII Pixelation"]
    TRK --> GATE["SLO (p95 <= 33.3ms) + Privacy Gate"]
    RED --> GATE
    GATE --> REL["APPROVED Telemetry Output"]
```

- **مبدأ المسارين المتوازيين (Analytics vs Redacted Media):** تعمل التحليلات والكشف على الإطار في الرام، بينما يُمحى أي وجه أو لوحة من نسخة التصدير/التسجيل قبل مغادرة الذاكرة المؤقتة.
- **بوابة الجاهزية المزدوجة:** لا ينال النظام حالة `APPROVED` إلا إذا تحققت سلامة الخصوصية (`max_pii_contrast <= 35`) مع تحقيق معيار الوقت الحقيقي (`p95 <= 33.33 ms`) معاً.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| فصل فحص الخصوصية كخطوة يدوية خارج خط الاستدلال | احتمال تسرب إطارات غير مطموسة عند تحديث الشفرة | دمج الطمس والتحقق منه كشرط إلزامي داخل `ProductionVisionSystem` |
| قبول النظام اعتماداً على دقة الكشف فقط مع إهمال `p95` | تراكم الإطارات وتوقف الخدمة أثناء ساعات الذروة | ربط قرار `release_summary` بقيود `SLO` الفعلية في كل اختبار |
| ربط مكونات المعالجة دون اختبارات تكامل شاملة من الإطار للتقرير | تعطل التكامل عند تغيير صيغة الصناديق بين الكاشف والمتتبع | تشغيل اختبار مسار كامل (`End-to-End Integration Check`) على تسلسل متعدد الإطارات |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — تغليف نماذج الرؤية ونشرها ضمن تطبيقات قابلة للاستخدام.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — هيكلة أنظمة الرؤية الإنتاجية ومراقبة جودتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — تحسين مسار الاستدلال الكامل واختبار المكونات.

### ب) مصادر إضافية مختارة
- [Google — Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) — الدليل الهندسي لبناء ومراقبة أنظمة الذكاء الاصطناعي الإنتاجية.
- [ONNX Runtime — Python Deployment Guide](https://onnxruntime.ai/docs/get-started/with-python.html) — تشغيل نماذج الرؤية بكفاءة عالية عبر المنصات الإنتاجية.


### ج) شروحات فيديو مختارة (YouTube)
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *تصميم منظومة رؤية متكاملة تجمع الدقة والسرعة والسلامة.*
- [Rahul Sahay — AI System Design & MLOps to AWS Kubernetes](https://www.youtube.com/watch?v=fThQvOqz1RI) *(EN)* — *ربط خط الرؤية الحاسوبية بمؤشرات المراقبة والتشغيل الإنتاجي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يشغّل التطبيق فئة `ProductionVisionSystem` على `6` إطارات فيديو `RGB` تضم مركبة متحركة ومنطقة وجه حساسة، وينفذ المعالجة الأولية والكشف و`NMS` والتتبع والطمس الإلزامي ومراقبة `p95` ليصدر قرار `"APPROVED"` بتباين خصوصية `0`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/production_vision_system.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة حالة فشل وتصدير سجل `JSONL` للنظام الإنتاجي (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] استيعاب تكامل خط الإنتاج: `Preprocess -> Detect+NMS -> Track -> Redact -> SLO Gate`.
- [ ] التحقق من رفض البوابة للنظام فور الإخلال بأحد شرطي الخصوصية أو الكمون.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/production_vision_system.py`](examples/production_vision_system.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الانتقال لتتويج المسار الكامل عبر [مشروع المستوى المحترف](../project-real-time-vision-application/README.md).

---

[⬅️ المحطة السابقة](../19-privacy-and-vision-safety/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-real-time-vision-application/README.md)
