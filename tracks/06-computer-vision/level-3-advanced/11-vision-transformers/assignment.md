# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | محولات الرؤية (`ViT`) و`MAE` و`PatchCore`

> **المدة المقترحة:** 45 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من تناظر الانتباه متعدد الرؤوس في `ViTModel` غير المتصل، وتدريب المشفّر التلقائي المقنّع `MAE` بنسبة إخفاء `75%`، وبناء خوارزمية ضغط بنك الذاكرة `k-Center Coreset` لنظام `PatchCore` من الصور السليمة فقط، واجتياز `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_vit_mae_patchcore_checkpoint.py`](tests/test_vit_mae_patchcore_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **انتباه `ViTModel` وتناظر الموضع** | `attention_shape == [1, 4, 37, 37]` و`diff_no_pos < 1e-4` و`diff_with_pos > 1e-2` | برهان حياد الانتباه للتبديل بلا تضمين موضع وتفعيل التمييز المكاني عند وجوده |
| **تقارب إعادة بناء `MAE` بقناع `75%`** | `visible == 9` و`masked == 27` وخفض `MSE >= 55%` | فاعلية المشفّر غير المتماثل في تعلم البنية الدورية من صور غير موسومة |
| **كشف وتحديد عيوب `PatchCore`** | `image_auroc >= 0.95` و`pixel_auroc >= 0.92` و`pixel_iou >= 0.45` و`pixel_pro >= 0.70` | دقة كشف الشذوذ الصناعي وتحديده مكانياً من عينات سليمة فقط |
| **تصدير الشبكة التشخيصية `--out`** | خروج `0` + توقيع `PNG` صالح في `< 4` ثوانٍ وبصفر تحذيرات | توليد اللوحة الثلاثية نظيفاً ببيئة `HF_HUB_OFFLINE=1` |

---

## المهام التطبيقية المطلوبة (45 دقيقة)

### المهمة 1 — تحليل أثر قناع `MAE` ومعايرة عتبة `PatchCore` (10 دقائق)
افحص [`examples/vit_patch_attention.py`](examples/vit_patch_attention.py) وأجب عملياً:
1. لماذا يُحسب خطأ `MAE` حصراً على الرقع السبع والعشرين (`27` رقعة) المخفية ولا يُحسب على الرقع التسع (`9`) المرئية التي رآها المشفّر؟
2. لماذا استندت دالة `run_patchcore_anomaly_detection` إلى المئيني `0.999` من خرائط التدريب السليمة (`normal_cal_maps`) بدلاً من اختيار عتبة تعظّم `IoU` مباشرة على صور الاختبار المعيبة؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (25 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `select_greedy_coreset_and_score(train_bank, test_patches, coreset_ratio=0.15, seed=42)`:
1. ابدأ باختيار نقطة بذرة عشوائية واحدة من `train_bank` عبر `np.random.default_rng(seed)` واحسب مصفوفة أقل مسافة إقليدية لكل نقطة في `train_bank` نحو النقاط المختارة.
2. كرّر اختيار أبعد نقطة غير مغطاة (`argmax(min_dists)`) مع تحديث `min_dists = np.minimum(min_dists, new_dists)` حتى تبلغ `target_k = max(8, int(round(len(train_bank) * coreset_ratio)))`.
3. احسب لكل رقعة في `test_patches` المسافة الإقليدية إلى أقرب جار في اللب المختار وأعد `(coreset_bank, patch_scores, float(patch_scores.max()))`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ وبصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/vit_patch_attention.py --out /tmp/sdc_t06_s11.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_vit_mae_patchcore_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] فهم العلاقة بين عدد الرقع وتضمين الموضع وتكلفة الانتباه متعدد الرؤوس في `ViT`.
- [ ] استيعاب آلية التدريب الذاتي غير المتماثل في `MAE` وكشف الشذوذ بدون عينات معيبة في `PatchCore`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_vit_mae_patchcore_checkpoint.py`](tests/test_vit_mae_patchcore_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 12 — تقدير وضعية الجسم والتعرف على الأفعال**](../12-pose-estimation-and-action-recognition/README.md).

[العودة إلى صفحة المحطة](README.md)
