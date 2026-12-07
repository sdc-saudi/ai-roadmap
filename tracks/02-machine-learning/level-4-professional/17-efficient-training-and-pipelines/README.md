[⬅️ المحطة السابقة](../16-experiment-tracking-and-reproducibility/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-model-governance-and-audit/README.md)

---

# المحطة 17 — `Efficient training and pipelines` | التدريب الفعّال وخطوط المعالجة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-4-professional/17-efficient-training-and-pipelines/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 16 — تتبع التجارب وقابلية التكرار](../16-experiment-tracking-and-reproducibility/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/modular_ml_pipeline.py`](examples/modular_ml_pipeline.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

من أكبر مصادر الأعطال الخفية في الإنتاج **اختلاف التحضير بين التدريب والتشغيل (`Train/Serving Skew`)**؛ كأن يُدرَّب النموذج على وسيط وتقييس معيّنين ثم يُكتب كود مختلف داخل واجهة الخدمة!

توحّد هذه المحطة المعالجة والنموذج داخل خط أنابيب واحد قابل للتسلسل (`to_json / from_json`)، مع تسريع التدريب عبر **`Mini-Batch SGD`** وتلاشي معدل التعلّم والتوقف المبكر (`Early Stopping`) ومراقبة زمن الاستدلال `p95`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء `ModularMLPipeline` يدمج التعويض والتقييس والتدريب في حزمة موحدة قابلة للتسلسل (`JSON`).
2. التحقق الكمي من تلاشي الانحراف بين التدريب والخدمة (`Train/Serving Max Skew == 0.0`).
3. تسريع التقارب باستخدام **`Mini-Batch SGD`** مع تناقص معدل التعلّم (`LR Decay`).
4. تطبيق **التوقف المبكر (`Early Stopping`)** على خسارة التحقق وقياس زمن الاستجابة `p95` للطلب المفرد.

---

## 3. الشرح المفاهيمي والتقني المركز

### حزمة خط المعالجة الموحد لمنع `Train/Serving Skew`

```mermaid
flowchart LR
    TR["Train Raw"] --> FIT["fit(): Imputer + Scaler + Mini-Batch SGD + Early Stop"]
    FIT --> JSON["to_json() (حفظ الأوزان وإحصاءات التحضير معاً)"]
    JSON --> SERVE["from_json() في بيئة الإنتاج"]
    SERVE --> INF["predict_proba() بنفس التحويلات بالضبط (Skew = 0.0)"]
```

### التحسين الفعّال للتدريب والاستدلال

| الآلية | الفائدة العملية | نقطة الانتباه |
| :--- | :--- | :--- |
| `Mini-Batch SGD` | تحديثات أسرع للذاكرة والمعالج على البيانات الكبيرة | خلط الفهارس (`shuffle`) في كل حقبة لتفادي التحيز الدوري |
| `Early Stopping` | إيقاف التدريب فور توقف تحسن خسارة التحقق | حفظ أفضل أوزان شوهدت (`best_state`) لا أوزان آخر حقبة |
| `Pipeline Serialization` | ضمان تطابق معالجة الإنتاج مع التدريب حرفياً | اختبار مقارنة المخرجات قبل وبعد `from_json` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| حفظ أوزان النموذج فقط دون حفظ معاملات `Imputer` و`Scaler` | يستقبل النموذج في الإنتاج قيماً غير معالجة وينهار أداؤه بصمت | تسلسل كامل خط المعالجة (`Pipeline`) (المعالجة + النموذج) في ملف واحد |
| الاكتفاء بإيقاف الحلقة عند `Early Stopping` دون استرجاع `best_state` | ينتهي التدريب بعد `patience` حقب من التدهور فتُحفظ النسخة المتدهورة! | الاحتفاظ بنسخة من أفضل أوزان تحققت عند `best_val_loss` واستعادتها |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [scikit-learn — Pipelines and Composite Estimators](https://scikit-learn.org/stable/modules/compose.html) — تصميم خطوط المعالجة المركبة لحماية التدريب والإنتاج.
- [Google — Rules of Machine Learning (Rules 32–37: Train-Serving Skew)](https://developers.google.com/machine-learning/guides/rules-of-ml) — القواعد العملية لتفادي اختلاف المعالجة بين التدريب والاستدلال.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — XGBoost Part 1: Regression](https://www.youtube.com/watch?v=OtD8wVaFm6E) *(EN)* — *تصميم خوارزميات وخيارات تدريب سريعة وموفرة للحوسبة.*
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *بناء خطوط معالجة وتدريب معيارية منسّقة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ السكربت `ModularMLPipeline` مع `Mini-Batch SGD` وتوقف مبكر وتسلسل `JSON`، ثم يقارن مخرجات الكائن الأصلي مع الكائن المعاد تحميله ويفحص زمن `p95`.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/modular_ml_pipeline.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — مقارنة حجم الدفعة (Batch Size) وتفعيل الاستدلال بالدفعات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم كيفية قضاء التسلسل الموحد على `Train/Serving Skew`.
- [ ] استعادة `best_state` في `Early Stopping` بدلاً من أوزان آخر حقبة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/modular_ml_pipeline.py`](examples/modular_ml_pipeline.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../16-experiment-tracking-and-reproducibility/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-model-governance-and-audit/README.md)
