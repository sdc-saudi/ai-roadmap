[⬅️ المحطة السابقة](../19-safety-and-model-cards/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-optimize-document-scalable-dl-pipeline/README.md)

---

# المحطة 20 — `Reproducible research project` | مشروع بحثي قابل لإعادة الإنتاج

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/20-reproducible-research-project/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 19 — السلامة وبطاقات النماذج](../19-safety-and-model-cards/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/reproducible_ablation_harness.py`](examples/reproducible_ablation_harness.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

النتائج التي تتغير في كل مرة يُعاد فيها تشغيل الكود أو تعتمد على بذرة عشوائية واحدة محظوظة (`Lucky Seed`) لا تُعد علماً هندسياً موثوقاً!  
ترسّخ هذه المحطة معايير **البحث التطبيقي القابل لإعادة الإنتاج (`Reproducible DL Research`)**: تثبيت البذور العشوائية بالكامل، بصمة الإعدادات (`Config Hashing`)، إجراء **دراسات الاستبعاد (`Ablation Studies`)** عبر بذور متعددة (`3–5 Seeds`)، ونشر النتائج بصيغة `Mean ± Std` وفواصل الثقة بدلاً من رقم يتيم.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. ضمان الحتمية الرقمية (`Determinism`) عبر تثبيت البذور العشوائية والتحقق من تطابق المخرجات بين تشغيلين مستقلين.
2. توليد بصمة إعدادات (`SHA-256 Config Hash`) لربط كل تجربة بمعاملاتها الدقيقة دون لبس.
3. تصميم تجربة استبعاد (`Ablation Study`) تعزل أثر مكون واحد (مثل `Residual` أو `Dropout`) مع تثبيت بقية المتغيرات.
4. إصدار ملخص إحصائي رصين يضم المتوسط والانحراف المعياري وفاصل الثقة `95% CI` عبر `5` بذور.

---

## 3. الشرح المفاهيمي والتقني المركز

### منهجية التجارب البحثية الحتمية ودراسات الاستبعاد

```mermaid
flowchart LR
    CFG["ExperimentConfig + SHA-256 Hash"] --> SEEDS["Multi-Seed Runner (5 Fixed Seeds)"]
    SEEDS --> DET{"Bitwise Determinism<br/>Run A == Run B?"}
    DET -- "No" --> FIX["Fix Non-Deterministic RNG / Ops"]
    DET -- "Yes" --> STAT["Compute Mean ± Std & 95% CI"]
    STAT --> ABL["Compare Baseline vs +Ablation Lift"]
```

- **تجنب فخ استبدال عدة متغيرات معاً:** في دراسة الاستبعاد (`Ablation`)، غيّر عاملاً واحداً فقط مقارنة بخط الأساس (`Baseline`)؛ لأن تغيير المعمارية ومعدل التعلّم وحجم الدفعة دفعة واحدة يجعل من المستحيل نسبة التحسن لأي عامل.
- **دلالة فاصل الثقة (`95% CI`):** إذا تداخل فاصل ثقة التجربة الجديدة مع خط الأساس وكان الفارق صغيراً، فلا يمكن الجزم بتفوق التعديل إحصائياً حتى مع ارتفاع المتوسط الطفيف.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| نشر نتيجة تشغيل ببذرة واحدة (`seed=42`) واعتبار تحسن `0.5%` إنجازاً حاسماً | قد يكون الفارق مجرد ضوضاء تهيئة عشوائية تختفي عند بذرة أخرى | تشغيل `5` بذور على الأقل وإعلان `Mean ± Std` وفحص تداخل فواصل الثقة |
| إغفال حفظ بصمة الإعدادات والكود مع النتائج | تعذّر إعادة توليد الأرقام المنشورة عند اكتشاف اختلاف طفيف في المعاملات لاحقاً | توليد `config_hash` وتصدير بيان التجربة (`Manifest JSON`) تلقائياً مع كل تشغيل |
| تغيير متغيرين مترابطين أثناء تجربة الاستبعاد | استنتاجات مضللة حول السبب الحقيقي لتحسن الدقة | عزل متغير واحد في كل صف من جدول الاستبعاد |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [PyTorch Documentation — Reproducibility Notes](https://pytorch.org/docs/stable/notes/randomness.html) — المرجع الرسمي لضبط البذور والخوارزميات الحتمية في `PyTorch` و`CUDA`.
- [Papers With Code — ML Reproducibility Checklist](https://paperswithcode.com/rc2022) — قائمة المراجعة المعتمدة لتوثيق التجارب والنماذج ونتائج البذور المتعددة.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Let's Build GPT from Scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) *(EN)* — *بناء تجارب نظيفة وقابلة للتكرار من البداية حتى التحقق.*
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — *تثبيت البذور العشوائية وتوثيق مقارنات التجارب.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال منصة تجارب حتمية تحسب `config_hash`، وتتحقق من التطابق الكامل بين تشغيلين مستقلين، ثم تقارن خط الأساس مع إضافة الوصلة المتبقية عبر `5` بذور وتطبع `Mean ± Std` مع `95% CI`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/reproducible_ablation_harness.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — مشروع بحثي قابل لإعادة الإنتاج (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التحقق من شرط إعادة الإنتاج الحرفي (`rep_a == rep_b`) لنفس الإعدادات والبذور.
- [ ] فهم الفرق بين `std` (تشتت البذور) و`95% CI` لمتوسط التجربة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/reproducible_ablation_harness.py`](examples/reproducible_ablation_harness.py) وإتمام [`assignment.md`](assignment.md).
- [ ] الانتقال لتتويج المسار في [مشروع المستوى المحترف](../project-optimize-document-scalable-dl-pipeline/README.md).

---

[⬅️ المحطة السابقة](../19-safety-and-model-cards/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [مشروع المستوى ➡️](../project-optimize-document-scalable-dl-pipeline/README.md)
