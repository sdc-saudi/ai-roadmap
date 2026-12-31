# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الرؤية ثلاثية الأبعاد و`StereoSGBM` و`SILog`

> **المدة المقترحة:** 45 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات دقة التثليث ثلاثي الأبعاد المقاوم للشواذ عبر `RANSAC`، واستعادة العمق المتري الكثيف عبر `cv2.StereoSGBM_create`، والتحقق من ثبات خسارة `SILog` أمام تغيير المقياس وتدريب شبكة عمق أحادي بطبقات `GroupNorm` واجتياز `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_3d_vision_depth_checkpoint.py`](tests/test_3d_vision_depth_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **الهندسة فوق القطبية والتثليث عبر `RANSAC`** | `recall >= 0.90` و`reject >= 0.85` و`rot_err < 1.5°` و`reproj < 0.5px` و`med_3D < 0.08m` | عزل الشواذ واستعادة الوضعية وإعادة بناء سحابة ثلاثية الأبعاد بدقة تحت-بكسل |
| **التفاوت الكثيف `StereoSGBM` والعمق المتري** | `coverage >= 0.70` و`AbsRel < 0.12` و`delta1 >= 0.85` | صحة القسمة على `16.0` والتحويل الدقيق $Z = fB/d$ على زوج مجسّم مصحّح |
| **ثبات مقياس `SILog` وشبكة العمق الأحادي** | `scale_inv_diff < 1e-5` و`AbsRel < 0.15` و`delta1 >= 0.85` | البرهان العددي لثبات `SILog` وتقارب شبكة `GroupNorm` على مشاهد اختبار غير مرئية |
| **تصدير الشبكة التشخيصية `--out`** | خروج `0` + توقيع `PNG` صالح في `< 4` ثوانٍ وبصفر تحذيرات | توليد اللوحة الثلاثية نظيفاً ببيئة `HF_HUB_OFFLINE=1` |

---

## المهام التطبيقية المطلوبة (45 دقيقة)

### المهمة 1 — تحليل أثر التشوه والانفجار التربيعي لخطأ العمق (10 دقائق)
افحص [`examples/pinhole_stereo_depth.py`](examples/pinhole_stereo_depth.py) وأجب عملياً:
1. لماذا يتزايد خطأ العمق المجسّم $\Delta Z$ تربيعياً مع المسافة $Z^2 / (f \cdot B)$ عند وجود خطأ تفاوت ثابت بمقدار نصف بكسل $\Delta d = 0.5\,\text{px}$؟
2. كيف يتغير سلوك خسارة `SILog` عندما تخفض المعامل $\lambda$ من `1.0` (ثبات مقياس كامل) إلى `0.85` أثناء تدريب شبكة عمق أحادي؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (25 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_silog_and_median_aligned_metrics(pred_depth, gt_depth, lam=1.0)`:
1. احسب فرق اللوغاريتم `d = torch.log(pred_depth.clamp_min(1e-4)) - torch.log(gt_depth.clamp_min(1e-4))` ثم طبّق معادلة إيجن `mean(d^2) - lam * (mean(d))^2`.
2. طبّق المواءمة المتوسطية لكل صورة `aligned = pred_depth * (median(gt_depth) / median(pred_depth))` ثم احسب `abs_rel` و`delta1` (`max(aligned/gt, gt/aligned) < 1.25`).
3. أعد قاموساً يحتوي على `{"silog": ..., "abs_rel": ..., "delta1": ...}` وتحقق من تساوي قيمة `silog` قبل وبعد ضرب `pred_depth` في `4.5`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ وبصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/pinhole_stereo_depth.py --out /tmp/sdc_t06_s13.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_3d_vision_depth_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] استيعاب دور إزالة تشوه العدسة و`RANSAC` في دقة المصفوفة الأساسية والتثليث ثلاثي الأبعاد.
- [ ] التمييز الواضح بين حالات استخدام السحب النقطية و`Depth Anything V2` و`NeRF` و`3DGS`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_3d_vision_depth_checkpoint.py`](tests/test_3d_vision_depth_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 14 — نماذج الرؤية واللغة متعددة الوسائط (`VLMs`)**](../14-multimodal-vision-language-models/README.md).

[العودة إلى صفحة المحطة](README.md)
