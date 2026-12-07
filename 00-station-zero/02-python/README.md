[⬅️ الوحدة السابقة](../01-development-environments/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../03-git-and-github/README.md)

---

# الوحدة 02 — `Python` | أساسيات لغة بايثون الحديثة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/00-station-zero/02-python/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المجموعة** | إلزامية لجميع المسارات (`Mandatory`) |
| **الصيغة** | دفتر Colab تفاعلي (`Colab Notebook`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [الوحدة 01 — بيئات التطوير](../01-development-environments/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) + [`examples/typed_pipeline.py`](examples/typed_pipeline.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

لغة **Python** هي اللغة المشتركة لكل مسارات الذكاء الاصطناعي، لكن كتابة كود يعمل لمرة واحدة داخل Notebook تختلف كثيراً عن كتابة كود هندسي منظم يُقرأ ويُختبر ويُنشر في الإنتاج.  
إتقان **Functions**، و**Type Hints** (`list[str]`، `X | None`)، و**`dataclasses`**، و**Comprehensions & Generators** هو الفارق الحقيقي الذي يجعل أدوات مثل `FastAPI` و`Pydantic` و`PyTorch` طبيعية وسلسة منذ اليوم الأول.

---

## 2. الأهداف العملية لهذه الوحدة

بنهاية هذه الوحدة تكون الحصيلة العملية:

1. كتابة دوال نظيفة وصغيرة تستخدم **Type Hints** الحديثة (`Python 3.10+`) وتوثيق Docstrings واضح.
2. تمثيل السجلات والبيانات المهيكلة باستخدام `@dataclass` بدلاً من القواميس العشوائية (`dict`).
3. معالجة مجموعات البيانات بكفاءة باستخدام **List/Dict Comprehensions** و**Generators** (`yield`) لتقليل استهلاك الذاكرة.
4. تجنّب الأخطاء الخفية الشهيرة في بايثون، وأهمها خطأ القيم الافتراضية القابلة للتعديل (`Mutable Default Arguments`).

---

## 3. الشرح المفاهيمي والتقني المركز

### أ) بايثون الهندسية في لمحة

```mermaid
flowchart LR
    RAW["بيانات خام (list / dict)"] --> CLEAN["تنظيف باستخدام Generator & Typing"]
    CLEAN --> MODEL["تمثيل منظم بـ @dataclass"]
    MODEL --> STATS["ملخص ومخرجات موثوقة"]
```

- **Type Hints (`str`، `int`، `list[str]`، `float | None`):** لا تبطئ التشغيل، لكنها تكشف الأخطاء قبل تشغيل الكود عبر المحرر (IDE) وتوثّق توقعات كل دالة.
- **`@dataclass`:** تعرّف شكل البيانات بدقة وتولد `__init__` و`__repr__` تلقائياً، وهي بوابة ممتازة لفهم `Pydantic` لاحقاً.
- **Generators (`yield`):** تعالج ملفات أو سجلات ضخمة عنصراً بعنصر دون تحميل القائمة كلها في الذاكرة.

### ب) مقارنة سريعة: متى نستخدم List vs Generator؟

| الأداة | الصياغة | استهلاك الذاكرة | متى تختارها؟ |
| :--- | :--- | :--- | :--- |
| **List Comprehension** | `[x.strip() for x in rows]` | تخزّن كل النتائج في RAM | عند الحاجة لإعادة الاستخدام أو معرفة `len()` |
| **Generator Expression** | `(x.strip() for x in rows)` | ثابت $O(1)$ تقريباً | عند معالجة آلاف الأسطر أو التدفق (`Streaming`) |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الخفي | الحل الهندسي الصحيح |
| :--- | :--- | :--- |
| `def add_item(x, items=[])` | تتشارك جميع الاستدعاءات نفس القائمة في الذاكرة! | استخدم `items: list[str] \| None = None` ثم `items = items or []` |
| استخدام `except Exception: pass` | يخفي الأخطاء الحقيقية ويجعل تتبع الأعطال مستحيلاً | التقط الاستثناء المحدد وسجّله أو أعد إطلاقه بوضوح |
| تكديس كل المنطق في دالة واحدة من 80 سطراً | يصعب اختبارها وإعادة استخدامها | قسّم إلى دوال صغيرة بمسؤولية واحدة (`Single Responsibility`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المرجع الأساسي
- [Python Official Tutorial](https://docs.python.org/3/tutorial/) — راجع الفصول `4` و`5` و`6` (الدوال، هياكل البيانات، والوحدات والحزم).

### ب) مصادر إضافية مختارة
- [Python `typing` Official Documentation](https://docs.python.org/3/library/typing.html) — الدليل الرسمي لتلميحات الأنواع (Type Hints) والأنواع الحديثة.
- [Python `dataclasses` Documentation](https://docs.python.org/3/library/dataclasses.html) — كيفية بناء هياكل بيانات واضحة وقابلة للصيانة.
- [PEP 8 — Style Guide for Python Code](https://peps.python.org/pep-0008/) — قواعد تنسيق كود بايثون القياسية في المشاريع الاحترافية.


### ج) شروحات فيديو مختارة (YouTube)
- [Elzero Web School — Mastering Python (سلسلة كاملة)](https://www.youtube.com/playlist?list=PLDoPjvoNmBAyE_gei5d18qkfIe-Z8mocs) *(عربي)* — *سلسلة عربية شاملة لتعلّم أساسيات وهياكل لغة بايثون.*
- [Codezilla — مقدمة شاملة في البرمجة ولغة بايثون](https://www.youtube.com/watch?v=XhQsG1YRvOg) *(عربي)* — *مدخل تطبيقي مبسط لمفاهيم البرمجة بلغة بايثون.*
- [Programming with Mosh — Python Full Course for Beginners](https://www.youtube.com/watch?v=_uQrJ0TkZlc) *(EN)* — *دورة متكاملة لبناء الأساس البرمجي بلغة Python.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح الدفتر التفاعلي مباشرة عبر زر **`Open in Colab`** في أعلى الصفحة لتجربة الأمثلة التفاعلية وحل التمرين المصغر.
2. اطلع على المثال المستقل [`examples/typed_pipeline.py`](examples/typed_pipeline.py) وشغّله محلياً:

```bash
python3 examples/typed_pipeline.py
```

---

## 6. الواجب الخفيف (`assignment.md`)

ثبّت مهاراتك البرمجية في 25 دقيقة عبر:
- 📄 **[افتح ملف الواجب الخفيف هنا (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] كتابة دوال بايثون باستخدام Type Hints كاملة ودقيقة.
- [ ] فهم خطورة `items=[]` كمعامل افتراضي ومعالجتها باستخدام `None`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/typed_pipeline.py`](examples/typed_pipeline.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ الوحدة السابقة](../01-development-environments/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../03-git-and-github/README.md)
