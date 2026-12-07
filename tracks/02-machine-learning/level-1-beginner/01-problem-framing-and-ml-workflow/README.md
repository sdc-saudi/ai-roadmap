[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المبتدئ](../README.md) · [المحطة التالية ➡️](../02-dataset-splits-and-leakage/README.md)

---

# المحطة 01 — `Problem framing & ML workflow` | صياغة المشكلة وسير عمل تعلّم الآلة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-1-beginner/01-problem-framing-and-ml-workflow/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | `Python + data handling` ([محطة صفر](../../../../00-station-zero/README.md)) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/ml_workflow_framing.py`](examples/ml_workflow_framing.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

أغلب إخفاقات مشاريع تعلّم الآلة لا تبدأ في خوارزمية التدريب، بل في **صياغة المشكلة نفسها**؛ إذ يُبنى نموذج معقد لمسألة يمكن حلها بقاعدة برمجية بسيطة، أو تُجمع خصائص غير متاحة لحظة التنبؤ الفعلية.

تؤسس هذه المحطة لانضباط هندسي واضح: تحويل هدف الأعمال إلى هدف تنبؤي محدد (`Target & Prediction Point`)، واختبار قاعدة استدلالية بسيطة (`Heuristic Baseline`) قبل الاستثمار في النماذج المعقدة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تحديد متى يُفضَّل الحل البرمجي الحتمي ومتى يكون تعلّم الآلة هو الخيار الأنسب.
2. ربط هدف الأعمال بنوع المهمة (`Classification / Regression / Ranking`) ومقياس التقييم غير المتصل والمتصل.
3. تثبيت **نقطة التنبؤ (`Prediction Point`)** لمنع تسلل أعمدة ما بعد الحدث إلى قائمة الخصائص.
4. بناء وقياس خط أساس استدلالي بسيط (`Heuristic Baseline`) كشرط سابق لتدريب أي نموذج.

---

## 3. الشرح المفاهيمي والتقني المركز

### خريطة صياغة المشكلة قبل التدريب

```mermaid
flowchart LR
    B["هدف الأعمال (Business KPI)"] --> Q{"هل القواعد الثابتة تكفي؟"}
    Q -- "نعم" --> RULE["قاعدة حتمية بسيطة (No ML)"]
    Q -- "لا" --> SPEC["تحديد Target + Prediction Point"]
    SPEC --> BASE["بناء Heuristic Baseline"]
    BASE --> ML["تدريب نموذج ML ومقارنته بالأساس"]
```

### جدول قرار صياغة المهمة (`Problem Spec Matrix`)

| نوع القرار المطلوب | نوع المهمة | مثال واقعي | خط الأساس المبدئي |
| :--- | :--- | :--- | :--- |
| هل سيتأخر الطلب عن `45` دقيقة؟ | `Binary Classification` | خطر تأخر التوصيل | قاعدة مسافة > `16km` في الذروة |
| كم عدد الطلبات المتوقعة غداً؟ | `Regression` | تقدير الطلب اليومي | متوسط الأسبوع الماضي |
| أي المنتجات أعرضها أولاً للعميل؟ | `Ranking` | ترتيب نتائج البحث | الأكثر مبيعاً في الفئة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| البدء بتدريب خوارزميات معقدة قبل تعريف المقياس والأساس | ضياع أسابيع في تحسين نموذج قد يكون أضعف من قاعدة بسيطة | إلزام كل مشروع بمواصفة `ProblemSpec` وخط أساس استدلالي قبل التدريب |
| إدخال أعمدة تظهر بعد لحظة القرار (مثل قيمة التعويض أو زمن الوصول الفعلي) | دقة وهمية أثناء التدريب وفشل كامل فور النشر | فحص كل ميزة مقابل `prediction_point` وحظر أعمدة ما بعد النتيجة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [Google Machine Learning Crash Course — Problem Framing](https://developers.google.com/machine-learning/crash-course) — مبادئ صياغة مسائل تعلّم الآلة واختيار الخصائص وخطوط الأساس.
- [scikit-learn User Guide — Supervised Learning](https://scikit-learn.org/stable/supervised_learning.html) — خريطة مفصلة لطرق التعلّم الخاضع للإشراف ومتى نستخدم كل فئة.


### ج) شروحات فيديو مختارة (YouTube)
- [Hesham Asem — ما هو الذكاء الاصطناعي (الدورة الكاملة)](https://www.youtube.com/watch?v=knk-OkojGkk) *(عربي)* — *تمهيد عربي لصياغة مسائل الذكاء الاصطناعي ومقارنتها بالبرمجة الثابتة.*
- [freeCodeCamp.org — Machine Learning for Everybody](https://www.youtube.com/watch?v=i_LwzRVP7bg) *(EN)* — *خريطة شاملة لسير عمل تعلّم الآلة من البيانات إلى النموذج.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال مدقق صياغة المشكلة (`validate_problem_spec`) لكشف خصائص ما بعد النتيجة آلياً، ثم يقارن بين قاعدة استدلالية بسيطة ونموذج ترجيح خطي على بيانات محاكاة لتأخر التوصيل.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/ml_workflow_framing.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص خصائص المستقبل وتحسين خط الأساس (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين هدف الأعمال (`Business KPI`) وهدف النموذج (`ML Target & Metric`).
- [ ] التأكد من خلو `candidate_features` من أي معلومة لا تتوفر عند `prediction_point`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/ml_workflow_framing.py`](examples/ml_workflow_framing.py) وإتمام [`assignment.md`](assignment.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المبتدئ](../README.md) · [المحطة التالية ➡️](../02-dataset-splits-and-leakage/README.md)
