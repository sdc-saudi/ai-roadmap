[🏠 الرئيسية](../../README.md) · [🧭 محطة صفر](../README.md) · [الوحدة التالية ➡️](../02-python/README.md)

---

# الوحدة 01 — `Development environments` | بيئات التطوير

| البند | التفاصيل |
| :--- | :--- |
| **المجموعة** | إلزامية لجميع المسارات (`Mandatory`) |
| **الصيغة** | معمل تطبيقي (`Hands-on Lab`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + إعداد عملي + واجب خفيف) |
| **المتطلب السابق** | حاسوب يعمل بنظام Linux / macOS / Windows (WSL2) أو Google Colab |
| **ملفات التطبيق** | مجلد [`examples/`](examples/) ([`check_env.py`](examples/check_env.py) · [`setup_project.sh`](examples/setup_project.sh) · [`sample.env.example`](examples/sample.env.example)) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

أكبر مضيعة لوقت المبتدئ (والمطور أحياناً) ليست كتابة خوارزمية الذكاء الاصطناعي، بل عبارة: **«الكود يعمل على جهازي لكنه يتعطل على جهاز آخر!»**.  
عندما تُثبّت كل المكتبات في بايثون النظام العام (`Global Python`)، تتضارب إصدارات `numpy` و`pydantic` و`torch` بين المشاريع خلال أسابيع قليلة. يساعد إتقان بيئات التطوير المعزولة (`venv` و`uv`) وأساسيات الطرفية (`Linux CLI`) على منع تضارب الاعتماديات، ويجعل تشغيل أي مستودع من GitHub أمراً روتينياً يستغرق دقيقة واحدة.

---

## 2. الأهداف العملية لهذه الوحدة

بنهاية هذه الوحدة تكون الحصيلة العملية:

1. استخدام أهم أوامر الطرفية (`Linux CLI`) للتنقل وإنشاء الملفات وفحص المسارات بثقة.
2. إنشاء وتفعيل بيئة افتراضية معزولة لكل مشروع عبر `python3 -m venv` أو `uv`.
3. تثبيت الحزم وتجميد إصداراتها في `requirements.txt` دون إفساد بيئة النظام.
4. التمييز الدقيق بين العمل المحلي (`VS Code` + `venv`) والعمل السحابي (`Google Colab`)، وحفظ الأسرار في `.env` بأمان.

---

## 3. الشرح المفاهيمي والتقني المركز

### أ) أوامر الطرفية الأساسية (Linux CLI Survival Kit)

| الأمر | الوظيفة | مثال سريع |
| :--- | :--- | :--- |
| `pwd` | عرض المسار الحالي (`Print Working Directory`) | `pwd` |
| `ls -la` | عرض الملفات بما فيها المخفية مثل `.env` و`.git` | `ls -la` |
| `cd` | الانتقال إلى مجلد آخر | `cd ~/Dev/my-project` |
| `mkdir -p` | إنشاء مجلد (والمجلدات الأب إن لم توجد) | `mkdir -p data/raw` |
| `which python3` | التأكد من مسار مفسر بايثون النشط حالياً | `which python3` |
| `cat` / `head` | عرض محتوى ملف سريعاً | `head -n 20 README.md` |

### ب) مقارنة أدوات إدارة البيئات والحزم

| الأداة | متى تستخدمها؟ | الميزة الأساسية |
| :--- | :--- | :--- |
| **`venv` + `pip`** | المشاريع القياسية والعمل السريع دون تثبيت أدوات إضافية | مدمجة داخل Python 3 افتراضياً |
| **`uv`** | المشاريع الحديثة، التجارب السريعة، وتثبيت حزم AI الكبيرة | أسرع بعشرات المرات من `pip` ويدير نسخ بايثون أيضاً |
| **`conda` / `mamba`** | مشاريع تحتاج مكتبات غير بايثونية (مثل `CUDA` و`FFmpeg`) | يدير اعتماديات النظام ومكتبات C/C++ إلى جانب Python |
| **`Google Colab`** | التجارب السريعة أو عند الحاجة إلى `T4 GPU` مجاني | بيئة سحابية جاهزة لا تحتاج إعداداً محلياً |

### ج) دورة إعداد أي مشروع جديد في 4 أوامر

```mermaid
flowchart LR
    A["1. python3 -m venv .venv"] --> B["2. source .venv/bin/activate"]
    B --> C["3. pip install -r requirements.txt"]
    C --> D["4. python3 scripts/verify.py"]
```

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في العمل | كيف تتجنبه؟ |
| :--- | :--- | :--- |
| نسيان تفعيل البيئة قبل `pip install` | تثبّت الحزم في بايثون النظام وتنكسر مشاريع أخرى | تحقق دائماً عبر `which python` أو `check_env.py` |
| رفع مجلد `.venv/` أو ملف `.env` إلى GitHub | تضخم حجم المستودع أو تسريب مفاتيح API خاصة | أضف `.venv/` و`.env` إلى `.gitignore` وقدّم `.env.example` فقط |
| كتابة `pip freeze` دون عزل البيئة | يمتلئ `requirements.txt` بعشرات الحزم غير المرتبطة بالمشروع | ثبّت داخل `.venv` نظيفة واكتب الاعتماديات الأساسية بوضوح |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [uv — Modern Python Environment & Package Manager](https://docs.astral.sh/uv/) — التوثيق الرسمي لأداة uv لإدارة بيئات Python والاعتماديات بسرعة وحتمية.
- [Python Official Tutorial — Virtual Environments](https://docs.python.org/3/tutorial/venv.html) — المرجع الرسمي لإنشاء وعزل البيئات الافتراضية في Python.

### ب) مصادر إضافية مختارة
- [Python `venv` Official Documentation](https://docs.python.org/3/library/venv.html) — المرجع الرسمي لإنشاء وتفعيل البيئات الافتراضية على Linux وmacOS وWindows.
- [MIT — The Missing Semester (Shell Tools & Scripting)](https://missing.csail.mit.edu/2020/shell-tools/) — شرح عملي ممتاز لأساسيات الطرفية وبيئات التطوير.



### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Introduction to Linux (Full Course)](https://www.youtube.com/watch?v=sWbUDq4S6Y8) *(EN)* — *مدخل شامل لبيئات التشغيل وسطر الأوامر والطرفية.*
- [Elzero Web School — Mastering Python (سلسلة كاملة)](https://www.youtube.com/playlist?list=PLDoPjvoNmBAyE_gei5d18qkfIe-Z8mocs) *(عربي)* — *تهيئة محرر الأكواد وتثبيت بيئة بايثون خطوة بخطوة.*

---

## 5. التطبيق العملي (`examples/`)

استعرض الملفات الجاهزة داخل مجلد [`examples/`](examples/) وشغّل سكربت التشخيص:

- [`examples/check_env.py`](examples/check_env.py) — سكربت بلغة Python الخالصة يفحص إصدار بايثون، هل تعمل داخل `venv` أم بايثون النظام، وجود ملف `.env` خطأً، وحالة المكتبات الأساسية.
- [`examples/setup_project.sh`](examples/setup_project.sh) — سكربت مرجعي لتهيئة بيئة مشروع نظيفة خطوة بخطوة.
- [`examples/sample.env.example`](examples/sample.env.example) — نموذج آمن لمتغيرات البيئة يُرفع على GitHub بدلاً من `.env`.

```bash
python3 examples/check_env.py
```

---

## 6. الواجب الخفيف (`assignment.md`)

طبّق إنشاء بيئة معزولة بيدك في 20 دقيقة عبر:
- 📄 **[افتح ملف الواجب الخفيف هنا (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم الفرق بين بايثون النظام والبيئة المعزولة `.venv`.
- [ ] تشغيل `examples/check_env.py` ومعرفة دلالة `sys.prefix != sys.base_prefix`.
- [ ] إتمام خطوات التحقق في [`assignment.md`](assignment.md) دون حفظ أي أسرار أو مجلدات بيئة داخل Git.

---

[🏠 الرئيسية](../../README.md) · [🧭 محطة صفر](../README.md) · [الوحدة التالية ➡️](../02-python/README.md)
