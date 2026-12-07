[⬅️ المحطة السابقة](../02-tool-function-calling/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-state-and-context-management/README.md)

---

# المحطة 03 — `APIs and JSON schemas` | واجهات البرمجة ومخططات JSON للأدوات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-1-beginner/03-apis-and-json-schemas/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 02 — استدعاء الأدوات والدوال](../02-tool-function-calling/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/api_schema_validator.py`](examples/api_schema_validator.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عندما يتصل الوكيل بواجهات برمجية خارجية (`REST APIs`)، لا يكفي فحص الأنواع البدائية؛ بل نحتاج إلى **عقد JSON Schema صارم** يحدد القيم المسموحة (`enum`) والحدود الرقمية (`minimum/maximum`) ومنع الحقول الإضافية (`additionalProperties: false`).
وبما أن الوكلاء قد يعيدون المحاولة عند انقطاع الشبكة، يصبح **مفتاح عدم التكرار (`Idempotency-Key`)** شرطاً أساسياً لمنع إنشاء تذاكر أو مدفوعات مكررة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. كتابة وتطبيق مدقق `JSON Schema` يدعم `required`، `enum`، `minLength`، `minimum/maximum`، و`additionalProperties`.
2. نمذجة عقود REST API بأسلوب OpenAPI لأدوات الوكيل.
3. تطبيق دلالة `Idempotency-Key` في طلبات `POST` لمنع التكرار عند إعادة المحاولة.
4. التمييز الدقيق بين رموز استجابة HTTP (`200`، `201`، `400`، `404`، `409`) عند تصميم ردود الأداة للوكيل.

---

## 3. الشرح المفاهيمي والتقني المركز

### تدفق التحقق من المخطط وحماية عدم التكرار في REST API

```mermaid
flowchart LR
    A["Agent POST /tickets"] --> H{"Idempotency-Key موجود؟"}
    H -- "لا" --> E400["400 Bad Request"]
    H -- "نعم" --> S{"JSON Schema صالح؟"}
    S -- "لا" --> E400B["400 + تفاصيل الحقول"]
    S -- "نعم" --> I{"المفتاح مسجل مسبقاً؟"}
    I -- "نعم + نفس المحتوى" --> R201["إرجاع النتيجة المحفوظة (بدون تكرار)"]
    I -- "نعم + محتوى مختلف" --> E409["409 Conflict"]
    I -- "لا" --> NEW["201 Created + حفظ السجل"]
```

### خريطة قيود JSON Schema ورموز استجابة واجهة البرمجة (`API`)

| القيد / الحالة | الوظيفة في العقد | ماذا يستفيد الوكيل؟ |
| :--- | :--- | :--- |
| `additionalProperties: false` | يرفض أي حقل غير معرف في العقد | يمنع تمرير معاملات متخيلة بصمت |
| `enum` و`minimum/maximum` | يحصر القيم ضمن النطاق الصحيح | رسالة خطأ محددة توضح للوكيل القيم المقبولة |
| `Idempotency-Key` (`201` / `409`) | يربط الطلب ببصمة الحمولة | إعادة المحاولة آمنة دون مضاعفة السجلات |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| السماح للوكيل بإرسال `POST` بدون `Idempotency-Key` | إعادة المحاولة عند بطء الشبكة تنشئ تذكرتين أو تحول مبلغاً مرتين | إلزام كل أداة كتابة بمفتاح عدم تكرار مرتبط بمعرف المهمة |
| إرجاع `500` غامض عند خطأ في الإدخال بدل `400` مفصل | يعجز الوكيل عن تصحيح المعاملات ويكرر نفس الخطأ | إرجاع `400` مع مسار كل حقل مخالف داخل `details` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — ربط الوكلاء بواجهات البرمجة الخارجية وتوثيق العقود المهيكلة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تصميم مخططات الإدخال والإخراج لضمان موثوقية استدعاء واجهات البرمجة (`APIs`).

### ب) مصادر إضافية مختارة
- [Understanding JSON Schema](https://json-schema.org/understanding-json-schema/) — المرجع الكامل لقواعد التحقق من البنية والأنواع والنطاقات.
- [OpenAI Platform — Structured Outputs](https://platform.openai.com/docs/guides/structured-outputs) — كيفية فرض المخططات الصارمة على مخرجات النماذج.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN)* — *فهم عقود واجهات البرمجة وبنية طلبات JSON.*
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN)* — *تصميم مخططات التحقق الصارمة للمدخلات والمخرجات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحتوي المثال على مدقق JSON Schema متكامل ومحاكٍ لواجهة `MockSupportRESTAPI` يتعامل مع الإدخال السليم وإعادة المحاولة الآمنة وتعارض الحمولة (`409`) والأخطاء التفصيلية (`400`).

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/api_schema_validator.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — توسيع عقد التذكرة ليشمل حقل البريد والتحقق من التوافق وعدم التكرار (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التحقق من المخطط قبل تنفيذ أي استدعاء HTTP.
- [ ] حماية عمليات الإنشاء بمفتاح `Idempotency-Key` وكشف التعارض (`409`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/api_schema_validator.py`](examples/api_schema_validator.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../02-tool-function-calling/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../04-state-and-context-management/README.md)
