[⬅️ المحطة السابقة](../18-video-pipeline-deployment/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-production-vision-system/README.md)

---

# المحطة 19 — `Privacy and vision safety` | الخصوصية وسلامة أنظمة الرؤية

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الصيغة** | ورقة عمل ودراسة حالة (`Case Study Worksheet`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تدقيق خصوصية + ورقة قرار) |
| **المتطلب السابق** | [المحطة 18 — نشر خطوط معالجة الفيديو](../18-video-pipeline-deployment/README.md) |
| **ملف التطبيق** | [`worksheet.md`](worksheet.md) · [`examples/vision_privacy_auditor.py`](examples/vision_privacy_auditor.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تلتقط أنظمة الرؤية في المتاجر والمصانع والمدن الذكية وجوه المارة ولوحات المركبات تلقائياً؛ وهي **بيانات شخصية وحيوية حساسة (`Biometric & PII Data`)** تخضع لضوابط نظام حماية البيانات الشخصية السعودي (**`PDPL`**) ومعايير السلامة الهندسية.  
لا يكفي تأمين خادم قاعدة البيانات؛ بل يجب فرض **الخصوصية بالتصميم (`Privacy-by-Design`) عند الحافة الطرفية (`Edge Redaction`)**: طمس الوجوه واللوحات طمساً غير عكوس قبل تصدير الإطار، حظر تخزين المتجهات الحيوية غير المصرح بها، والالتزام بسياسة عدم حفظ اللقطات الخام.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تحديد مخاطر الخصوصية في تدفقات الرؤية (`Faces`، `License Plates`، `Biometric Embeddings`، `Raw Retention`).
2. تطبيق **طمس البكسلة غير العكوس (`Irreversible Block Pixelation`)** على مناطق البيانات الحساسة (`PII`) مباشرة بعد الكشف.
3. برمجة **بوابة تدقيق خصوصية وسلامة آلية (`Privacy Release Gate`)** تفحص تباين المناطق الحساسة، مدة الاحتفاظ، وحفظ البصمات الحيوية.
4. تحليل دراسة حالة تشغيلية وإصدار قرار حوكمة موثق (`BLOCKED` مقابل `APPROVED`) وفق ضوابط `PDPL`.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية الخصوصية بالتصميم قبل تصدير اللقطات

```mermaid
flowchart LR
    RAW["Raw Camera Frame<br/>(Faces & Plates)"] --> DET["Detect PII Boxes<br/>(Face · Plate)"]
    DET --> PIX["Irreversible Edge Pixelation<br/>(Block Average)"]
    PIX --> GATE{"PDPL Privacy Gate<br/>Contrast <= 35 · TTL=0h · No Vectors?"}
    GATE -- "No" --> BLK["BLOCKED: Compliance Violation"]
    GATE -- "Yes" --> EXP["APPROVED: Export Anonymized Analytics"]
```

- **لماذا نطمس عند الطرفية (`Edge`) لا في السحابة؟** لأن إرسال الفيديو الخام عبر الشبكة يوسع سطح الهجوم ويجعل التسريب أو الاعتراض ممكناً؛ أما الطمس قبل الخروج من الجهاز الطرفي فيضمن عدم مغادرة أي ملمح شخصي للموقع.
- **طمس غير عكوس مقابل التشفير الخفيف:** تقنيات التمويه الضعيفة قد تترك تباين العيون واللوحة مقروءاً أو قابلاً للاسترجاع؛ لذا يقيس المدقق تباين السطوع المتبقي (`Contrast Range <= 35`) بعد الطمس للتحقق من استحالة القراءة.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره القانوني والأمني | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تخزين لقطات الكاميرا الخام `72` ساعة للتدقيق لاحقاً دون طمس | مخالفة صريحة لمبدأ تقليل البيانات وحفظ `PII` غير مبرر | تفعيل `Edge Pixelation` الفوري وحذف الإطار الخام من الرام (`0h Retention`) |
| حفظ متجهات الوجوه (`Face Embeddings`) رغم عدم الحاجة للتعرف على الهوية | تُعد المتجهات الحيوية بيانات حساسة يعاقب على تسربها | استخدام عدّاد كائنات مجهول (`Anonymous Track ID`) مع تعطيل حفظ المتجهات |
| طمس الصندوق بحجم `block_size=2` صغير جداً | بقاء ملامح الوجه وأرقام اللوحة قابلة للتمييز بالعين أو بمرشح حدة | استخدام `block_size >= 8` والتحقق من هبوط تباين المنطقة أسفل العتبة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [NIST — Face Recognition Vendor Test (FRVT) & Privacy Guidance](https://www.nist.gov/programs-projects/face-recognition-vendor-test-frvt) — المرجع التقني لمعايير سلامة وخصوصية أنظمة الرؤية والقياسات الحيوية.
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — ضوابط الخصوصية وإخفاء الوجوه والبيانات البصرية الحساسة وفق PDPL.

### ب) مصادر إضافية مختارة
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية (سدايا)](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — المرجع الوطني الرسمي للذكاء الاصطناعي والحوكمة في المملكة العربية السعودية.
- [NIST — Face Recognition Vendor Test (FRVT) & Privacy Guidance](https://www.nist.gov/programs-projects/face-recognition-vendor-test-frvt) — المرجع التقني لمعايير سلامة وخصوصية أنظمة الرؤية والقياسات الحيوية.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — *أمن بروتوكول MCP وعزل الصلاحيات وحماية الوكلاء الإنتاجيين.*
- [Stanford Online — CS231n: Deep Learning for Computer Vision (2025، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *مقرر ستانفورد المتكامل في الرؤية الحاسوبية وكشف الكائنات ومحولات الرؤية.*

---

## 5. التطبيق العملي (`worksheet.md` + `examples/`)

1. استعرض دراسة الحالة التنفيذية في [`worksheet.md`](worksheet.md) واستكمل جدول تشخيص الانتهاكات وقرار الإطلاق.
2. شغّل مدقق الخصوصية والسلامة البصرية لفحص اللقطة الخام غير المطموسة مقابل اللقطة المحمية بطمس البكسلة:
   ```bash
   python3 examples/vision_privacy_auditor.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص الشارة التعريفية والتحقق من قوة البكسلة (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين حفظ الإطار الخام في السحابة وبين الطمس غير العكوس على الطرفية.
- [ ] التحقق من سياسات `PDPL` الخاصة بتقليل البيانات ومنع حفظ المتجهات الحيوية دون مسوغ.
- [ ] استكمال [`worksheet.md`](worksheet.md) وتشغيل [`examples/vision_privacy_auditor.py`](examples/vision_privacy_auditor.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../18-video-pipeline-deployment/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../20-production-vision-system/README.md)
