[⬅️ الوحدة السابقة](../06-responsible-ai-and-security/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../08-numpy-and-pandas/README.md)

---

# الوحدة 07 — `APIs & JSON` | واجهات البرمجة وتنسيق JSON

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/07-apis-and-json/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المجموعة** | إلزامية لمسارات التطبيق (`Applied Mandatory`: مسارات `01`، `05`، `08`) |
| **الصيغة** | دفتر Colab تفاعلي (`Colab Notebook`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [الوحدة 02 — أساسيات بايثون](../02-python/README.md) و[الوحدة 06 — الأمان](../06-responsible-ai-and-security/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) + [`examples/rest_client_and_schema.py`](examples/rest_client_and_schema.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في هندسة الذكاء الاصطناعي والوكلاء الأذكياء (`Agentic AI`) ونشر النماذج (`MLOps`)، يتم كل تفاعل مع نموذج لغوي أو خدمة استرجاع أو أداة خارجية عبر **REST API** وحمولات **JSON**.  
يساعد إتقان بنية طلب HTTP، وأكواد الحالة (`401` و`422` و`429` و`503`)، والتحقق من صحة بنية JSON (`Schema Validation`)، وإعادة المحاولة المحدودة (`Exponential Backoff`) على منع تعطل التطبيقات عند الضغط أو عند تغيّر استجابة النموذج.

---

## 2. الأهداف العملية لهذه الوحدة

بنهاية هذه الوحدة تكون الحصيلة العملية:

1. قراءة وتكوين طلب REST API كامل (`Method`، `URL`، `Headers`، `JSON Body`، `Timeout`).
2. تفسير رموز حالة HTTP الأساسية ومعالجة أخطاء المصادقة (`401`) وتجاوز الحد (`429`).
3. تحويل البيانات العربية والإنجليزية من وإلى `JSON` بأمان (`ensure_ascii=False`) والتحقق من صحة البنية (`Schema Validation`).
4. تطبيق دالة عميل موثوقة تستخدم **مهلة زمنية (`Timeout`)** وإعادة محاولة ذكية محدودة (`Bounded Retries`).

---

## 3. الشرح المفاهيمي والتقني المركز

### أ) تشريح طلب واستجابة REST API

```mermaid
sequenceDiagram
    participant C as "Python Client"
    participant S as "AI / FastAPI Service"
    C->>S: POST /v1/classify + Authorization Bearer + JSON Body
    alt Invalid Token
        S-->>C: 401 Unauthorized + Error JSON
    else Rate Limited
        S-->>C: 429 Too Many Requests (Retry with Backoff)
    else Valid Request
        S-->>C: 200 OK + Validated JSON Response
    end
```

### ب) أهم رموز حالة HTTP في تطبيقات AI

| الرمز | المعنى | التصرف الهندسي الصحيح |
| :-: | :--- | :--- |
| `200 / 201` | نجاح الطلب / تم الإنشاء | مرّر النتيجة إلى مدقق البنية (Schema) قبل استخدامها |
| `400 / 422` | خطأ في المدخلات أو صيغة الحقول | لا تُعد المحاولة؛ أصلح بنية حمولة JSON المرسلة |
| `401 / 403` | مفتاح API مفقود/خاطئ أو صلاحية غير كافية | راجع الترويسة `Authorization: Bearer ...` والأسرار |
| `429` | تجاوز حد الطلبات (`Rate Limit`) | انتظر بزيادة أُسّية (`Exponential Backoff`) مع حد أقصى للمحاولات |
| `500 / 503` | عطل مؤقت في الخادم | أعد المحاولة بعد مهلة قصيرة مع تسجيل التنبيه |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الخطير في الإنتاج | الحل الصحيح |
| :--- | :--- | :--- |
| استدعاء `urlopen` أو `requests.post` بدون `timeout=` | يتجمد التطبيق إلى ما لا نهاية إذا علّق الخادم | ضع `timeout=10` دائماً في كل طلب شبكة |
| الثقة العمياء بأن استجابة النموذج تطابق البنية المتوقعة (Schema) | ينهار البرنامج بخطأ `KeyError` أو `TypeError` | افحص المفاتيح والأنواع (`validate_schema`) قبل استخدام البيانات |
| نسيان `ensure_ascii=False` مع النصوص العربية | تتحول النصوص إلى `\u0627\u0644...` غير المقروءة | استخدم `json.dumps(obj, ensure_ascii=False)` عند الحفظ والعرض |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [FastAPI Official Tutorial](https://fastapi.tiangolo.com/tutorial/) — الدليل الرسمي لبناء واجهات REST APIs حديثة وموثّقة تلقائياً بلغة Python.
- [Pydantic v2 — Validation & JSON Schemas](https://pydantic.dev/docs/validation/latest/get-started/) — التوثيق الرسمي للتحقق الصارم من عقود JSON وهياكل البيانات في Python.

### ب) مصادر إضافية مختارة
- [MDN Web Docs — An overview of HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP/Overview) — شرح واضح ودقيق لبروتوكول HTTP وترويساته وأكواد الحالة.
- [JSON Schema — Getting Started](https://json-schema.org/learn/getting-started-step-by-step) — كيفية وصف قواعد الحقول والأنواع في ملفات JSON.
- [Python `urllib.request` & `json` Docs](https://docs.python.org/3/library/json.html) — المرجع القياسي للتعامل مع JSON وطلبات الشبكة في بايثون.



### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN)* — *فهم واجهات البرمجة وطلبات HTTP وتنسيق البيانات بصيغة JSON.*
- [Corey Schafer — Python FastAPI Tutorial (Full Course)](https://www.youtube.com/watch?v=iukOehU5aF4) *(EN)* — *بناء واختبار واجهات برمجة حديثة بلغة Python.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يطلق هذا التطبيق **خادم HTTP محلي تجريبي مؤقت** يعمل محلياً داخل الخلفية على منفذ ديناميكي آمن (`port=0`) دون حاجة لاتصال خارجي أو مفاتيح مدفوعة، ويوفّر نقطتي نهاية (`/health` و`/v1/classify`) لمحاكاة `401` و`429` ثم يغلق الخادم بنظافة تامة.

شغّل الدفتر عبر **`Open in Colab`** أو جرّب السكربت محلياً:

```bash
python3 examples/rest_client_and_schema.py
```

---

## 6. الواجب الخفيف (`assignment.md`)

اكتب مدقق JSON Schema صارماً ودالة إعادة محاولة محدودة في 25 دقيقة عبر:
- 📄 **[افتح ملف الواجب الخفيف هنا (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين أخطاء العميل (`400/401/422/429`) وأخطاء الخادم (`500/503`).
- [ ] تضمين `timeout` في جميع طلبات HTTP وفحص بنية كل استجابة JSON قبل استخدامها.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/rest_client_and_schema.py`](examples/rest_client_and_schema.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ الوحدة السابقة](../06-responsible-ai-and-security/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../08-numpy-and-pandas/README.md)
