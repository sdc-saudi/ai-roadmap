# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | تعلّم التمثيلات والتعلّم التبايني (`InfoNCE` و`SigLIP`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء مشفّر تبايني في `PyTorch` مع رأس إسقاط مُطبّع بمعيار `L2`، وإثبات التناظر الدقيق لخسارة **`Symmetric InfoNCE`** (`< 1e-6`) ومقارنتها بخسارة **`SigLIP`**، وكشف انهيار التمثيل عبر **الرتبة الفعالة (`SVD Effective Rank`)**، وإثبات تفوق **`Frozen Linear Probe`** على المشفّر العشوائي في البيانات شحيحة التسميات، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_contrastive_learning_checkpoint.py`](tests/test_contrastive_learning_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التناظر الدقيق لخسارة `Symmetric InfoNCE`** | `sym_diff < 1e-6` و`oneway_asym > 0.10` | تطابق $\mathcal{L}_{\text{sym}}(Z_1, Z_2)$ مع $\mathcal{L}_{\text{sym}}(Z_2, Z_1)$ وإثبات عدم تناظر الصيغة أحادية الاتجاه |
| **تقارب `InfoNCE` و`SigLIP`** | هبوط `InfoNCE >= 30%` و`SigLIP >= 75%` | تدريب فعلي لمشفّرين مستقلين على نظائر معزّزة بضوضاء تشويش حقيقية |
| **تدقيق انهيار التمثيل (`SVD Effective Rank`)** | المنهار: `erank < 1.5` و`std < 0.01`؛ الصحي: `erank >= 4.5` و`std > 0.15` | تمييز كمي قاطع بين مشفّر `Naive-MSE` منهار ومشفّري `InfoNCE` و`SigLIP` |
| **تفوق `Frozen Linear Probe`** | `InfoNCE >= 90%` و`SigLIP >= 85%` بفارق `> +45%` عن العشوائي | جودة التمثيل المتعلّم دون إشراف عند شح التسميات (`4` عينات فقط لكل فئة) |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (منحنيات الخسارة + طيف `SVD` + دقة `Linear Probe`) |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة `InfoNCE` و`SigLIP` والانهيار التمثيلي (10 دقائق)
افحص [`examples/contrastive_infonce.py`](examples/contrastive_infonce.py) وأجب عملياً عما يلي:
1. لماذا يعتمد `SigLIP` على تهيئة الانحياز بقيمة سالبة (مثل `b = -6.0`) لتفادي طغيان الأزواج السلبية؟
2. لماذا نفصل رأس الإسقاط `projector` بعد انتهاء التدريب التبايني ونطبّق المسبار الخطي على مخرج `backbone` فقط؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `alignment_and_uniformity_metrics(z1, z2)`:
1. طبّع الموترين `z1` و`z2` عبر `F.normalize(..., p=2, dim=-1)`.
2. احسب **المحاذاة (`Alignment`)**: $\frac{1}{B}\sum_{i=1}^B \|u_i - v_i\|_2^2$ (الأصغر أفضل لتقارب الأزواج الموجبة).
3. احسب **الانتظام (`Uniformity`)**: $\log \left(\frac{1}{\binom{B}{2}}\sum_{i < j} e^{-2\|u_i - u_j\|_2^2}\right)$ وتحقّق من أن التضمين الموزع يمتلك قيمة `uniformity` أقل (أكثر سالبية) من التضمين المنهار.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/contrastive_infonce.py --out /tmp/sdc_t03_s12.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_contrastive_learning_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التمييز الرياضي والتنفيذي بين `Symmetric InfoNCE` و`SigLIP` وموقع `DINOv2` و`I-JEPA` في عام `2026`.
- [ ] تشخيص انهيار التمثيل عبر `SVD Effective Rank` والانحراف المعياري للأبعاد.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_contrastive_learning_checkpoint.py`](tests/test_contrastive_learning_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 13 — التدريب الموزع والدقة المختلطة**](../13-distributed-and-mixed-precision-training/README.md).

[العودة إلى صفحة المحطة](README.md)
