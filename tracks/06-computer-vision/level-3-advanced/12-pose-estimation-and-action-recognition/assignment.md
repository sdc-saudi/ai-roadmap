# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التدفق البصري وتقدير الوضعية والأفعال

> **المدة المقترحة:** 45 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من دقة التدفق البصري (`Farneback` و`PyrLK`)، وتدريب شبكة خرائط حرارية غاوسية بطبقات `GroupNorm` لبلوغ `PCK@0.15 >= 0.85` و`OKS >= 0.80`، وتنفيذ مصنّف `(2+1)D` مع المعاينة الموجهة بالحركة وتدقيق تسرب تقسيم الفيديو والمخزن الحلقي محدود الذاكرة واجتياز `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_pose_action_checkpoint.py`](tests/test_pose_action_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التدفق البصري `Farneback` و`PyrLK`** | `dir_cosine >= 0.75` و`EPE <= 2.5px` ونسبة طاقة `>= 2.5x` | توافق متجهات التدفق البصري المحسوبة مع الإزاحة الحركية الحقيقية للأطراف |
| **تقدير الوضعية بالخرائط الحرارية الغاوسية** | `PCK@0.15 >= 0.85` و`OKS >= 0.80` وخطأ `<= 4.0px` | تعلم شبكة `GroupNorm` استخلاص المفاصل من البكسلات دون أي إحداثيات مكتوبة يدوياً |
| **مصنّف `(2+1)D` وتسرب الفيديو والمخزن الحلقي** | تفوق طاقة الحركة `+0.15` ودقة `>= 0.85` وفجوة تسرب `> 0.15` وتوفير ذاكرة `>= 15x` | جدوى المعاينة الموجهة بالحركة وكشف تسرب نفس الفيديو وثبات ذاكرة `deque(maxlen=W)` |
| **تصدير الشبكة التشخيصية `--out`** | خروج `0` + توقيع `PNG` صالح في `< 4` ثوانٍ وبصفر تحذيرات | توليد اللوحة الثلاثية نظيفاً ببيئة `HF_HUB_OFFLINE=1` |

---

## المهام التطبيقية المطلوبة (45 دقيقة)

### المهمة 1 — تحليل فخ تسرب الفيديو والتمييز بين `PCK` و`OKS` (10 دقائق)
افحص [`examples/pose_angles_and_actions.py`](examples/pose_angles_and_actions.py) وأجب عملياً:
1. لماذا حقّق التقسيم العشوائي للإطارات دقة تحقق عالية تتجاوز `0.90` ثم انهار الأداء عند التقسيم المجموع بمعرّف الفيديو (`grouped_video_val_acc`)؟
2. كيف يعالج مقياس `COCO OKS` اختلاف صعوبة تحديد مفصل الورك مقارنة بمفصل المعصم والعين عبر معاملات $\kappa_i$؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (25 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `motion_guided_topk_and_oks(frame_energies, k_frames, pred_kpts, gt_kpts, scale_px=24.0)`:
1. انتقِ أفضل `k_frames` إطارات وفق أعلى قيم في `frame_energies` مع الحفاظ على ترتيبها الزمني التصاعدي (`np.sort(np.argsort(frame_energies)[-k_frames:])`).
2. احسب المسافات الإقليدية لكل مفصل بين `pred_kpts` و`gt_kpts` ثم طبّق معادلة `COCO OKS` باستخدام `s12_mod.OKS_SIGMAS` ومعامل `kappa = 2.0 * OKS_SIGMAS`.
3. أعد قاموساً يحتوي على `{"selected_indices": ..., "captured_energy_ratio": ..., "mean_oks": ...}`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ وبصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/pose_angles_and_actions.py --out /tmp/sdc_t06_s12.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_pose_action_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] استيعاب معادلة ثبات السطوع والفرق التطبيقي بين `Farneback` الكثيف و`PyrLK` المتفرق.
- [ ] فهم تفوق الخرائط الحرارية الغاوسية على الانحدار المباشر وضرورة التقسيم المجموع بالفيديو والمخزن الحلقي محدود الذاكرة.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_pose_action_checkpoint.py`](tests/test_pose_action_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 13 — مدخل إلى الرؤية ثلاثية الأبعاد وتقدير العمق**](../13-3d-vision-and-depth-overview/README.md).

[العودة إلى صفحة المحطة](README.md)
