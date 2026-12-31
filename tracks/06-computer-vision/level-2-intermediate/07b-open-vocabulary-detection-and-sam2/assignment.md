# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الكشف مفتوح المفردات وتجزئة `SAM 2`

> **المدة المقترحة:** 40 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تدريب مرمّز رؤية ونص محلي (`CLIP InfoNCE` مقابل `SigLIP`) والتوطين الصفري لتراكيب غير مرئية عبر `batched_nms`، وبناء مفكك أقنعة موجه بالأوامر البصرية (`3` أقنعة + `IoU` متنبأ به)، وتنفيذ متتبع ذاكرة متدفقة بنمط `SAM 2` يصمد أمام الاحتجاب، ثم اجتياز بوابة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_open_vocab_sam2_checkpoint.py`](tests/test_open_vocab_sam2_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **محاذاة `CLIP` و`SigLIP` والتعميم الصفري** | `seen >= 0.85` و`unseen >= 0.50` وتوطين جديد `IoU >= 0.65` | تدريب محلي بلا تنزيلات وتوطين تراكيب غير مرئية عبر `batched_nms` |
| **مفكك الأقنعة الموجه بالأوامر البصرية** | `3` أقنعة + `target_iou >= 0.75` + `leakage <= 0.10` | التبديل النظيف بين الكائن `A` والكائن `B` عند تغيير إشارات النقطة والصندوق |
| **انتشار ذاكرة `SAM 2` المتدفقة** | `SAM2 mean_IoU >= 0.70` و`post_occlusion >= 0.65` وتفوّق `+0.30` | الصمود عبر `8` إطارات وتجاوز احتجاب الإطار `4` مقابل انهيار النسخ الثابت |
| **تصدير الشبكة التشخيصية `--out`** | خروج `0` + توقيع `PNG` صالح دون أي اتصال شبكي | توليد اللوحة الثلاثية نظيفاً ببيئة `HF_HUB_OFFLINE=1` |

---

## المهام التطبيقية المطلوبة (40 دقيقة)

### المهمة 1 — تحليل `SigLIP` وبنك ذاكرة `SAM 2` (15 دقيقة)
افحص [`examples/open_vocab_and_sam2.py`](examples/open_vocab_and_sam2.py) وأجب عملياً:
1. لماذا تحتاج خسارة `SigLIP` الثنائية إلى انحياز سالب ابتدائي ($b_0 < 0$) بخلاف `CLIP InfoNCE`، وكيف يمنع ذلك انهيار المتجهات تحت طغيان الأزواج السالبة؟
2. لماذا يُحتفَظ دائماً بالإطار المرجعي `0` داخل بنك الذاكرة المتدفق (`[mem_bank[0], *recent]`) بدلاً من إزاحته مثل بقية الإطارات؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (20 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `update_sam2_memory_bank(bank, frame_entry, max_prob, mask_area, capacity=3, conf_thresh=0.75, min_area=120.0)`:
1. إذا كانت الثقة `max_prob < conf_thresh` أو المساحة `mask_area < min_area` (إشارة احتجاب)، ارفض الإدراج وأرجع `(bank, False)` دون تعديل الذاكرة.
2. خلاف ذلك، أضف `frame_entry` إلى البنك.
3. إذا تجاوز الطول `capacity`، احتفظ دائماً بالإطار المرجعي `bank[0]` مع أحدث `capacity - 1` إدخالاً وأرجع `(trimmed_bank, True)`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ دون اتصال شبكي:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/open_vocab_and_sam2.py --out /tmp/sdc_t06_s07b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_open_vocab_sam2_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] فهم الفرق الرياضي والتشغيلي بين `CLIP InfoNCE` و`SigLIP Pairwise Sigmoid`.
- [ ] استيعاب دور الأوامر البصرية المتعددة وبنك الذاكرة المتدفق الواعي بالاحتجاب في `SAM 2`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_open_vocab_sam2_checkpoint.py`](tests/test_open_vocab_sam2_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 08 — التتبع وخطوط معالجة الفيديو**](../08-tracking-and-video-pipelines/README.md).

[العودة إلى صفحة المحطة](README.md)
