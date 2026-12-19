[الوحدة السابقة: Git وGitHub](../03-git-and-github/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: أساسيات الذكاء الاصطناعي](../05-ai-fundamentals/README.md)

# التوثيق الهندسي وقابلية إعادة الإنتاج وبطاقات النماذج (`Diátaxis` و`ADR` و`Model Card`)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | إلزامية لجميع المسارات (`Mandatory`) — معمل عملي (`Hands-on Lab`) |
| **الوقت الواقعي** | **75 دقيقة** (`20 د` إطار Diátaxis وADR وModel Card + `20 د` فحص الأمثلة والمدقق الآلي + `15 د` كسر وتشخيص + `20 د` بوابة `pytest`) |
| **المتطلب السابق** | [الوحدة 03 — التحكم بالإصدارات Git وGitHub](../03-git-and-github/README.md) |
| **ملفات العمل** | [`examples/reproducibility_check.py`](examples/reproducibility_check.py) · [`examples/sample_design_note.md`](examples/sample_design_note.md) · [`examples/sample_model_card.md`](examples/sample_model_card.md) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_docs_checkpoint.py`](tests/test_docs_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في هندسة الذكاء الاصطناعي، النموذج غير القابل لإعادة التشغيل أو غير الموثق قراراته يعد مخاطرة تشغيلية لا إنجازاً هندسياً. بعد أسابيع قليلة من إطلاق النظام، يتعذر على الفريق الإجابة عن أربعة أسئلة حاسمة: **ما الأوامر الدقيقة وقيمة التهيئة العشوائية (`random_state=42`) التي أعطت هذه النتائج؟ ولماذا اختير هذا النموذج بدلاً من البدائل؟ وأين يفشل النظام؟ وما التزامات الخصوصية والتحيز (مثل نظام حماية البيانات الشخصية السعودي PDPL)؟**

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- تنظيم التوثيق التقني وفق مصفوفة **Diátaxis** وقواعد **Google Technical Writing** لتجنب الخلط بين الشرح المفاهيمي وأوامر التشغيل.
- كتابة ملف `README.md` قابل لإعادة الإنتاج يغطي أربع ركائز إلزامية: الإعداد (`Setup`)، وتثبيت الإصدارات (`Pinning / Lockfile`)، وأمر إعادة التشغيل (`Reproduction Command`)، والمخرجات المتوقعة مع ثابت التهيئة العشوائية (`Expected Output & Seed`).
- صياغة مذكرة قرار معماري موجزة (`ADR / Design Note`) تقارن بديلين على الأقل وتوثّق المقايضات، على غرار [`examples/sample_design_note.md`](examples/sample_design_note.md).
- إعداد **بطاقة نموذج / نظام ذكاء اصطناعي (`AI Model Card / System Card`)** بمعيار أواخر 2026 تغطي الاستخدام المقصود، والقيود وخارج النطاق، ومصدر بيانات التدريب والتقييم، والمقاييس الكمية، ومخاطر الأمان والتحيز و`PDPL`، والإصدارات — على غرار [`examples/sample_model_card.md`](examples/sample_model_card.md).
- التحقق من جاهزية أي مجلد مشروع عبر المدقق الصارم [`examples/reproducibility_check.py`](examples/reproducibility_check.py) واجتياز [`tests/test_docs_checkpoint.py`](tests/test_docs_checkpoint.py).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

اعتمد **حزمة التوثيق الهندسي الرباعية** في كل مستودع ذكاء اصطناعي ينتقل من التجربة إلى المراجعة أو الإنتاج، مع تطبيق تصنيف **Diátaxis** لفصل أغراض الكتابة:

| نوع الوثيقة | الغرض الهندسي (وفق Diátaxis) | ما يجب أن تحتويه بالحد الأدنى | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **`README.md` التشغيلي** | دليل عملي (`How-to`) + مرجع سريع | الإعداد، وقفل الاعتماديات (`uv.lock`/`pyproject.toml`)، وأمر تشغيل منسوخ حرفياً، والمخرجات المتوقعة مع `seed=42` | عبارة «شغّل `main.py`» بلا أوامر تثبيت ولا مخرجات متوقعة |
| **`DESIGN_NOTE.md` (`ADR`)** | شرح القرار (`Explanation`) | السياق والقيود، ومقارنة بديلين على الأقل، والقرار النهائي، والمقايضات وقابلية إعادة الإنتاج | سرد إنشائي يصف الكود سطراً بسطر دون شرح *لماذا* رُفضت البدائل |
| **`MODEL_CARD.md` / `SYSTEM_CARD.md`** | مرجع الحوكمة (`Reference`) | الإصدار، والاستخدام المقصود، وخارج النطاق والقيود، ومصدر البيانات، ومقاييس كمية رقمية، ومخاطر التحيز والخصوصية (`PDPL`) | كتابة عبارات دعائية («دقة عالية جداً») بلا أرقام ولا تقييم شرائح ولا حدود أمان |
| **دليل تعليمي (`Tutorial`)** | تعلّم موجه خطوة بخطوة | خطوات متسلسلة من الصفر تضمن نجاح المبتدئ بأول نتيجة ملموسة | خلط تفاصيل التصميم المتقدمة والمرجع الكامل داخل أول تجربة تشغيل |

> **متى لا تكتب `ADR` أو `Model Card` مطوّلاً؟**
> لا تكتب بطاقة نموذج كاملة ولا مذكرة تصميم رسمية لسكربت تحليل استكشافي مؤقت أو تجربة محلية قصيرة لن تُسلَّم لفريق ولن تخدم مستخدمين نهائيين؛ يكفي حينها `README.md` من `15` سطراً يوثّق أمر التشغيل وتاريخ البيانات. أما بمجرد اتخاذ قرار معماري مكلف التراجع، أو نشر نموذج/نظام ذكاء اصطناعي يؤثر في مستخدمين أو بيانات حقيقية، يصبح كل من `ADR` و`Model Card` شرطاً هندسياً إلزامياً قبل الدمج.

---

## تدفق التحقق الآلي من التوثيق وقابلية إعادة الإنتاج

```mermaid
flowchart LR
    PROJ["Project Repository"] --> RM["validate_readme_reproducibility()<br/>Setup + Pinning + Run Cmd + Seed"]
    PROJ --> DEP["Explicit Manifest Check<br/>pyproject.toml / uv.lock + .gitignore"]
    PROJ --> ADR["validate_adr()<br/>Metadata + Context + >=2 Options + Decision"]
    PROJ --> MC["validate_model_card()<br/>Use + Limits + Provenance + Metrics + PDPL + Version"]
    RM & DEP & ADR & MC --> GATE["audit_project() Score >= 80 & README PASS"]
```

---

## أعطال التوثيق الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الواقعي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. فحص سطحي ينخدع بملفات فارغة** | أداة فحص تعطي `+10` لمجرد وجود أي ملف `notes.md` فارغ | استخدام بحث عشوائي مثل `any(dir.glob("*.md"))` بدلاً من التحقق الهيكلي الصريح | اشتراط ملفات صريحة (`README.md` و`DESIGN_NOTE.md` و`MODEL_CARD.md`) وفحص أقسامها ومحتواها فعلياً |
| **2. توثيق متقادم لا يعمل عند النسخ** | أول أمر في `README.md` يفشل بخطأ `FileNotFoundError` أو `ModuleNotFoundError` | كتابة الأوامر من الذاكرة دون اختبارها في بيئة نظيفة أو في CI | اختبار أوامر `README.md` داخل بيئة معزولة جديدة قبل كل إصدار |
| **3. نتائج تقييم غير قابلة للتكرار** | اختلاف `Macro-F1` بين تشغيلك وتشغيل المراجع بمقدار `4%` | عدم توثيق إصدار الحزم (`uv.lock`) أو إهمال تثبيت ثابت التهيئة العشوائية (`random_state=42`) | توثيق ملف القفل وإصدار البيانات وثابت التهيئة العشوائية في `README.md` و`MODEL_CARD.md` |
| **4. تكرار النقاش المعماري كل ربع سنة** | مهندس جديد يقترح استبدال النموذج المحلي بواجهة API خارجية نوقشت ورُفضت سابقاً | غياب سجل قرارات (`ADR`) يوثّق قيود الكمون والكلفة وإقامة البيانات (`PDPL`) | حفظ `DESIGN_NOTE.md` مختصر من صفحة واحدة داخل المستودع يربط القرار بالأرقام |
| **5. إساءة استخدام النموذج خارج نطاقه** | فريق آخر يدمج مصنف التذاكر في مسار قانوني أو طبي حساس | غياب قسم صريح لحدود الاستخدام (`Out-of-Scope & Limitations`) وتفاوت الأداء بين اللغات | إلزام كل إصدار ببطاقة `MODEL_CARD.md` توضح خارج النطاق وفجوة الأداء بين العربية والإنجليزية |

---

## التطبيق العملي (`examples/`)

- [`examples/sample_design_note.md`](examples/sample_design_note.md): مذكرة قرار معماري (`ADR`) كاملة تقارن بين القواعد النصية، والتضمينات المحلية، والنماذج اللغوية الخارجية مع أرقام الكمون والدقة وقيود `PDPL`.
- [`examples/sample_model_card.md`](examples/sample_model_card.md): بطاقة نموذج ذكاء اصطناعي بمعيار أواخر 2026 تشمل الهوية والإصدار، والاستخدام المقصود، وخارج النطاق، ومصدر البيانات، والمقاييس الكمية حسب اللغة، ومخاطر الخصوصية (`PDPL`) والتحيز.
- [`examples/reproducibility_check.py`](examples/reproducibility_check.py): مدقق برمجي صارم من `100` نقطة يتحقق من الملفات الصريحة وأقسام `README` و`ADR` و`Model Card` دون قبول ملفات `.md` عشوائية.

شغّل التحقق الذاتي على النماذج المرفقة ثم افحص بوابة `pytest`:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/reproducibility_check.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_docs_checkpoint.py
```

### توزيع الوقت المقترح (75 دقيقة)

1. **إطار التوثيق الهندسي (20 دقيقة):** استيعاب مصفوفة Diátaxis، ومبادئ Google Technical Writing، وبنية `ADR` و`Model Card`.
2. **فحص الأمثلة المرجعية (20 دقيقة):** قراءة [`examples/sample_design_note.md`](examples/sample_design_note.md) و[`examples/sample_model_card.md`](examples/sample_model_card.md) وتشغيل [`examples/reproducibility_check.py`](examples/reproducibility_check.py).
3. **التجربة والكسر (15 دقيقة):** إنشاء مجلد مؤقت يحوي `notes.md` فارغاً للتأكد من حصوله على `0/100`، ثم استكمال ملفات المشروع للوصول إلى `100/100`.
4. **بوابة إثبات البناء (20 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_docs_checkpoint.py`](tests/test_docs_checkpoint.py) بالكامل.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Google Technical Writing Courses](https://developers.google.com/tech-writing) — دورة Google المفتوحة للكتابة التقنية الدقيقة والواضحة للمهندسين.
- [Diátaxis — Technical Documentation Framework](https://diataxis.fr/) — الإطار المرجعي لتقسيم التوثيق إلى دروس، وأدلة تنفيذ، ومرجع، وشرح.
- [Architecture Decision Records (ADRs)](https://adr.github.io/) — المرجع العملي لقوالب وممارسات توثيق القرارات المعمارية.
- [Hugging Face — Model Cards Guide](https://huggingface.co/docs/hub/en/model-cards) — التوثيق القياسي لإعداد بطاقات نماذج الذكاء الاصطناعي والقيود والبيانات والمقاييس.
- [Make a README](https://www.makeareadme.com/) — دليل عملي مختصر لبناء ملفات `README.md` قابلة للتنفيذ.

### شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Git and GitHub for Beginners](https://www.youtube.com/watch?v=RGOj5yH7evk) *(EN — راجع جزء تنظيم ملفات المستودع و`README.md`)*.
- [Elzero Web School — Learn Git and GitHub — سلسلة Git وGitHub الكاملة (20 درساً)](https://www.youtube.com/playlist?list=PLDoPjvoNmBAw4eOj58MZPakHjaO3frVMF) *(عربي — تنظيم المستودعات والتوثيق التعاوني على GitHub)*.

[الوحدة السابقة: Git وGitHub](../03-git-and-github/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: أساسيات الذكاء الاصطناعي](../05-ai-fundamentals/README.md)
