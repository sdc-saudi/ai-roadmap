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

## 1. نبذة ولماذا يهمك هذا الموضوع؟

لغة **Python** هي اللغة المشتركة لكل مسارات الذكاء الاصطناعي، لكن كتابة كود يعمل لمرة واحدة داخل Notebook تختلف كثيراً عن كتابة كود هندسي منظم يُقرأ ويُختبر ويُنشر في الإنتاج.  
إتقانك لـ **Functions**، و**Type Hints** (`list[str]`, `X | None`)، و**`dataclasses`**، و**Comprehensions & Generators** هو الفارق الحقيقي الذي يجعل أدوات مثل `FastAPI` و`Pydantic` و`PyTorch` طبيعية وسهلة بالنسبة لك منذ اليوم الأول.

---

## 2. أهداف التعلم (Learning Objectives)

بنهاية هذه الوحدة ستكون قادراً على:

1. كتابة دوال نظيفة وصغيرة تستخدم **Type Hints** الحديثة (`Python 3.10+`) وتوثيق Docstrings واضح.
2. تمثيل السجلات والبيانات المهيكلة باستخدام `@dataclass` بدلاً من القواميس العشوائية (`dict`).
3. معالجة مجموعات البيانات بكفاءة باستخدام **List/Dict Comprehensions** و**Generators** (`yield`) لتقليل استهلاك الذاكرة.
4. تجنّب الأخطاء الخفية الشهيرة في بايثون، وأهمها خطأ القيم الافتراضية القابلة للتعديل (`Mutable Default Arguments`).

---

## 3. الشرح المفاهيمي والتقني المركز

### أ) بايثون الهندسية في لمحة

```mermaid
flowchart LR
    RAW["بيانات خام (list / dict)"] --> CLEAN["تنظيف بـ Generator & Typing"]
    CLEAN --> MODEL["تمثيل منظم بـ @dataclass"]
    MODEL --> STATS["ملخص ومخرجات موثوقة"]
```

- **Type Hints (`str`, `int`, `list[str]`, `float | None`):** لا تبطئ التشغيل، لكنها تكشف الأخطاء قبل تشغيل الكود عبر المحرر (IDE) وتوثّق توقعات كل دالة.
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

### أ) المرجع المعتمد في خريطة SDC (PDF)
- [Python Official Tutorial](https://docs.python.org/3/tutorial/) — راجع الفصول `4` و`5` و`6` (الدوال، هياكل البيانات، والوحدات والحزم).

### ب) مصادر مركزة خاصة بهذه الوحدة
- [Python `typing` Official Documentation](https://docs.python.org/3/library/typing.html) — الدليل الرسمي لـ Type Hints والأنواع الحديثة.
- [Python `dataclasses` Documentation](https://docs.python.org/3/library/dataclasses.html) — كيفية بناء هياكل بيانات واضحة وقابلة للصيانة.
- [PEP 8 — Style Guide for Python Code](https://peps.python.org/pep-0008/) — قواعد تنسيق كود بايثون القياسية في المشاريع الاحترافية.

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

- [ ] أكتب دوال بايثون بـ Type Hints كاملة ودقيقة.
- [ ] أفهم سبب خطورة `items=[]` كمعامل افتراضي وكيف أصلحه بـ `None`.
- [ ] شغّلت [`notebook.ipynb`](notebook.ipynb) و[`examples/typed_pipeline.py`](examples/typed_pipeline.py) وأتممت [`assignment.md`](assignment.md).

---

[⬅️ الوحدة السابقة](../01-development-environments/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../03-git-and-github/README.md)
