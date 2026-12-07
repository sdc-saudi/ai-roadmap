[⬅️ المحطة السابقة](../../level-3-advanced/15-robustness-and-fairness/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-efficient-training-and-pipelines/README.md)

---

# المحطة 16 — `Experiment tracking and reproducibility` | تتبع التجارب وقابلية التكرار

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-4-professional/16-experiment-tracking-and-reproducibility/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 15 — المتانة والعدالة في النماذج](../../level-3-advanced/15-robustness-and-fairness/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/experiment_tracker.py`](examples/experiment_tracker.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

من أسوأ المشكلات في مشاريع تعلّم الآلة العبارة الشهيرة: *'النموذج حقق دقة أعلى الأسبوع الماضي لكني لا أتذكر أي معاملات أو نسخة بيانات استخدمتها!'*.

ترسّخ هذه المحطة **الهندسة القابلة للتكرار (`Reproducibility`)**: تثبيت البذرة العشوائية (`Deterministic Seed`)، توليد بصمة `SHA-256` للبيانات والإعدادات، وحفظ سجل تجارب مهيكل بصيغة **`JSONL`** يمكّن من إعادة تشغيل أي تجربة لاحقاً بتطابق بتّي كامل (`Bit-Exact Replay`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حساب بصمة **`SHA-256`** قياسية لمجموعات البيانات وإعدادات التدريب لضمان سلامة المرجع.
2. بناء متتبع تجارب خفيف (`JSONLExperimentTracker`) يوثق `run_id` و`seed` و`params` و`metrics` والزمن.
3. استرجاع أفضل تجربة آلياً وإعادة تشغيلها مع التحقق من التطابق التام للتوقعات (`Bit-Exact`).
4. تجنّب مصادر عدم الحتمية الخفية مثل الاعتماد على `random` العام أو ترتيب مجموعات `set` غير المرتّبة.

---

## 3. الشرح المفاهيمي والتقني المركز

### سلسلة التكرار الحتمي وتتبع التجارب

```mermaid
flowchart LR
    DATA["Dataset + Seed + Params"] --> HASH["SHA-256 Fingerprints"]
    HASH --> RUN["Train & Eval (Isolated random.Random(seed))"]
    RUN --> LOG["Append JSONL Run Manifest"]
    LOG --> REPLAY["Replay Best Run -> Verify Bit-Exact Probs"]
```

### مكونات سجل التجربة الموثوق (`Run Manifest`)

| الحقل | وظيفته في التدقيق والهندسة | المثال |
| :--- | :--- | :--- |
| `dataset_sha256` | إثبات تدريب النماذج المتنافسة على نفس النسخة بالضبط | `9c81f4a207...` |
| `config_sha256` | بصمة موحدة للبذرة وكافة المعاملات الفائقة | `3b7e11d02c...` |
| `metrics & duration_ms` | تمكين المقارنة الكمية للسرعة والجودة عبر الزمن | `val_acc: 0.9167` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الاعتماد على `random.seed()` العالمي المشترك أو التكرار فوق `set` في بايثون | تتغير نتائج التدريب بمجرد استدعاء دالة أخرى أو إعادة تشغيل الجلسة | استخدام كائن `random.Random(seed)` معزول وترتيب أي مجموعات بدالة `sorted()` |
| تعديل بيانات التدريب على نفس الاسم دون تسجيل بصمة `SHA-256` | تُقارن نتائج نماذج درّبت فعلياً على بيانات مختلفة دون علم الفريق | حساب بصمة `SHA-256` قبل بدء التدريب وربطها بكل سجل تجربة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [MLflow Documentation — Tracking Concepts](https://mlflow.org/docs/latest/tracking.html) — المفاهيم القياسية لتتبع التجارب والنماذج والوسائط في الصناعة.
- [scikit-learn — Controlling Randomness](https://scikit-learn.org/stable/common_pitfalls.html#randomness) — ممارسات تثبيت البذرة العشوائية وتجنب تباين التجارب.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *تتبع التجارب والمعاملات والنتائج لضمان قابلية التكرار.*
- [IBM Technology — What is MLOps?](https://www.youtube.com/watch?v=OejCJL2EC3k) *(EN)* — *ممارسات توثيق الإصدارات وتكرار التدريب في الإنتاج.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ السكربت `JSONLExperimentTracker` لحفظ بصمات البيانات والإعدادات والنتائج عبر `3` تجارب، ثم يعيد تشغيل أفضل تجربة ويتأكد برمجياً من تطابق التوقعات حرفياً.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/experiment_tracker.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — استعلام التجارب عبر بوابة جودة وإضافة حقل code_version (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] عزل العشوائية عبر `random.Random(seed)` وترتيب البيانات بشكل حتمي.
- [ ] ربط كل تجربة ببصمة البيانات `dataset_sha256` وإعادة تشغيلها بدقة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/experiment_tracker.py`](examples/experiment_tracker.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-3-advanced/15-robustness-and-fairness/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../17-efficient-training-and-pipelines/README.md)
