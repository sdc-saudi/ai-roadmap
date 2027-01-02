# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | نماذج الرؤية واللغة (`VLMs`) والانتشار الكامن (`ControlNet`)

> **المدة المقترحة:** 45 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات تفوّق التقطيع الديناميكي وضغط `PixelShuffle 4×` داخل `Qwen2ForCausalLM` غير المتصل، وفحص تأريض `[0..1000]` وتدقيق هلوسة `POPE`، وإكمال تحدي المتعلّم لتوجيه `CFG` وفك تشفير الصناديق المطبّعة، والتحقق من تهيئة `Canny ControlNet` الصفرية عبر `pytest`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_vlm_diffusion_controlnet_checkpoint.py`](tests/test_vlm_diffusion_controlnet_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التقطيع الديناميكي و`PixelShuffle 4×`** | `tiled_psnr > squash_psnr + 4.0 dB` و`192 -> 48` رمزاً | الحفاظ على الطاقة عالية التردد مع تقليص الرموز `4×` قبل `Qwen2ForCausalLM` |
| **تأريض `[0..1000]` وتدقيق هلوسة `POPE`** | `box_iou >= 0.85` و`hallucination_rate <= 0.18` و`POPE F1 >= 0.85` | دقة فك تشفير الإحداثيات وكبح انحياز الإجابة بنعم (`Yes-Bias`) |
| **مسح `CFG` وتهيئة `Canny ControlNet`** | `step0_diff < 1e-6` وخفض خسارة `>= 40%` ومحاذاة حواف `+0.05` فوق الأساس | برهان الاضطراب الصفري عند الخطوة `0` ثم المحاذاة المكانية مع حواف `cv2.Canny` |
| **تصدير الشبكة التشخيصية `--out`** | خروج `0` + توقيع `PNG` صالح في `< 4` ثوانٍ وبصفر تحذيرات | توليد اللوحة الثلاثية نظيفاً ببيئة `HF_HUB_OFFLINE=1` |

---

## المهام التطبيقية المطلوبة (45 دقيقة)

### المهمة 1 — تحليل فخ التقطيع وفك التشفير المربّع (10 دقائق)
افحص [`examples/clip_zero_shot_vlm.py`](examples/clip_zero_shot_vlm.py) وأجب عملياً:
1. لماذا انخفض مقياس `box_iou` بأكثر من `0.30` عندما فُك تشفير صناديق `[0..1000]` بافتراض عرض مربّع (`H×H`) بدلاً من أبعاد المشهد الحقيقية (`W×H`)؟
2. كيف حقق النموذج المتحيز لإجابة `"Yes"` استدعاءً عالياً في `POPE` مع فشل ذريع في معدل الهلوسة (`Hallucination Rate`)؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (25 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `apply_cfg_and_decode_box(eps_uncond, eps_cond, guidance_scale, norm_box, width, height)`:
1. احسب الضوضاء الموجهة بمعادلة `CFG`: `eps_cfg = eps_uncond + guidance_scale * (eps_cond - eps_uncond)` وتحقق من عودة `eps_cond` بدقة عند `guidance_scale == 1.0`.
2. قيّد إحداثيات `norm_box = (nx1, ny1, nx2, ny2)` داخل `[0, 1000]` وحوّلها إلى إحداثيات بكسل حقيقية `(x1, y1, x2, y2)` باستخدام `width` للمحور الأفقي و`height` للمحور الرأسي.
3. احسب معيار `L2` للمتجه الموجه وأعد `(eps_cfg, pixel_box, l2_norm)`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات في أقل من `4` ثوانٍ وبصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/clip_zero_shot_vlm.py --out /tmp/sdc_t06_s14.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_vlm_diffusion_controlnet_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] استيعاب دور التقطيع الديناميكي و`PixelShuffle` في الحفاظ على التفاصيل الدقيقة وتقليص كلفة `VLM`.
- [ ] التمييز العملي بين `Recall` و`Yes-Ratio` ومعدل الهلوسة في معيار `POPE`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_vlm_diffusion_controlnet_checkpoint.py`](tests/test_vlm_diffusion_controlnet_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 15 — المتانة وتحيز مجموعات البيانات البصرية**](../15-robustness-and-dataset-bias/README.md).

[العودة إلى صفحة المحطة](README.md)
