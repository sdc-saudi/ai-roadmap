# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | مراقبة الانجراف والهجمات الخصامية وتدقيق التحيز

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من رصد تدهور الكاميرا (`Laplacian` و`PSI` و`Wasserstein`)، وقياس انهيار المصنّف القياسي تحت رقعة خصامية `12×12` مولّدة عبر `PyTorch PGD` واستعادته بالدفاع المحصّن، وإكمال تحدي المتعلّم `# TODO` لمراقب الانجراف، واجتياز بوابة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_robustness_bias_checkpoint.py`](tests/test_robustness_bias_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مراقب الانجراف البصري** | `clean_val` بلا إنذار، و`defocus` `< 0.35`، و`low_light PSI > 0.30` | كشف فقدان التركز وتبدّل الإضاءة وضباب العدسة دون إنذارات كاذبة |
| **الرقعة الخصامية `12×12` والدفاع** | هبوط القياسي `>= 25%`، وتعافي المحصّن `>= 0.84` (+`20%`) | إثبات فاعلية هجوم `PGD` الفيزيائي وفاعلية التحصين مع `Median+JPEG` |
| **بوابة تفاوت الشرائح الخمس** | القياسي `DISPARITY_ALERT`، والمحصّن `PASS` (`worst >= 0.82` و`gap <= 0.14`) | كشف تحيز الإضاءة والتباين وإغلاق فجوة `Accuracy` و`FPR` |
| **تصدير الشبكة التشخيصية `--out`** | خروج `0` + توقيع `PNG` صالح في `< 4` ثوانٍ وبصفر تحذيرات | توليد اللوحة الثلاثية نظيفاً وحتمياً |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تشخيص أثر التطبيع لكل صورة على الشرائح الضعيفة (8 دقائق)
افحص [`examples/vision_robustness_bias_audit.py`](examples/vision_robustness_bias_audit.py) وأجب عملياً:
1. لماذا انهار النموذج القياسي على شريحتي `low_light` و`low_contrast` رغم تحقيقه دقة `>= 90%` على شريحة `daylight_clean`؟
2. كيف تساعد مسافة `Wasserstein` ومؤشر `PSI` مع تباين لابلاس على التمييز بين **فقدان التركز** و**انخفاض الإضاءة** قبل استدعاء النموذج؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `evaluate_camera_stream_drift(ref_images, live_images, blur_ratio_thresh=0.45, psi_thresh=0.20)`:
1. احسب متوسط تباين لابلاس `cv2.Laplacian(gray, cv2.CV_64F).var()` لصور المرجع وصور البث الحي، ثم استخرج نسبة التركز `focus_ratio = live_lap / ref_lap`.
2. احسب مؤشر استقرار السكان `PSI` عبر `16` شريحة سطوع بين مصفوفتي السطوع الرمادي للطرفين، ومسافة `scipy.stats.wasserstein_distance` على قناة السطوع المطبّعة `[0, 1]`.
3. أعد قاموساً يحتوي `focus_ratio` و`psi` و`wasserstein` وعلم الإنذار المنطقي `alert = (focus_ratio < blur_ratio_thresh) or (psi > psi_thresh)`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (7 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ وبصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/vision_robustness_bias_audit.py --out /tmp/sdc_t06_s15.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_robustness_bias_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] حساب تباين لابلاس ومؤشر `PSI` ومسافة `Wasserstein` لرصد تدهور الكاميرا آلياً.
- [ ] فهم آلية توليد الرقعة الخصامية الموضعية عبر `PyTorch autograd PGD` وجمع التحصين التدريبي مع `Median+JPEG`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_robustness_bias_checkpoint.py`](tests/test_robustness_bias_checkpoint.py) بنسبة `100%`، ثم تتويج المستوى بإنجاز [**مشروع المستوى المتقدم**](../project-vision-language-or-pose-analysis/README.md).

[العودة إلى صفحة المحطة](README.md)
