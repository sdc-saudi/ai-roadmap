# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التدريب على نطاق واسع (`Checkpointing` و`FSDP2 / 3D Parallel` و`Scaling Laws`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Level 4: Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات التطابق التام لتدرجات `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` (`< 1e-5`)، وحساب خطط الذاكرة بالغيغابايت الثنائي (`2^30`) لنموذجي `7B` و`70B` أمام `H100/B200`، وتقييم كفاءة `Ring AllReduce` على وصلات `NVLink` الحديثة، وإثبات توفير `Iso-Loss TCO` عبر الإفراط المدروس في التدريب، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_training_at_scale_checkpoint.py`](tests/test_training_at_scale_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تطابق تدرجات `Activation Checkpointing`** | `max_grad_abs_diff < 1e-5` + خفض ذاكرة `> 20x` عند `L=80` | صحة `use_reentrant=False` ومقايضة `~1.333x` حوسبة مقابل ذاكرة $O(1)$ |
| **التوازي ثلاثي الأبعاد بوحدة `GiB`** | تناقص صارم `DDP > ZeRO-1 > ZeRO-2 > FSDP2` + فقاعة `1F1B = 3/19` | الدقة الثنائية ($2^{30}$) والتحقق أمام `H100 (80 GiB)` و`B200 (192 GiB)` |
| **كفاءة وصلات `NVLink` الحديثة** | `B200 >= 85%` و`H100 >= 75%` مقابل هبوط `100GbE` دون `15%` | أثر عرض النطاق البيني على `Ring AllReduce` وتفادي عنق الزجاجة في الشبكة البطيئة |
| **قوانين التوسع (`Iso-Loss TCO`)** | توفير `>= 35%` من التكلفة الإجمالية (`6ND + 2ND_inf`) عند `D/N > 20` | التفريق العملي بين الأمثل للتدريب (`Chinchilla`) والأمثل للخدمة (`Over-Training`) |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (`Checkpointing` + `70B VRAM` + `TCO`) |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة `Checkpointing` و`3D Parallelism` و`TCO` (10 دقائق)
افحص [`examples/scale_allreduce_chinchilla.py`](examples/scale_allreduce_chinchilla.py) وأجب عملياً عما يلي:
1. لماذا لا تكفي بطاقة `H100 (80 GiB)` لتدريب نموذج `7B` بأسلوب `DDP (ZeRO-0)` رغم أن أوزان النموذج في `BF16` لا تتجاوز `~13 GiB`؟
2. كيف يتغير موضع الحد الأدنى في منحنى `Iso-Loss TCO` إذا ارتفع حجم الاستدلال المتوقع من `1T` رمز إلى `50T` رمز؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `evaluate_cluster_plan(params_b, num_gpus, compute_ms, unidirectional_gb_s)`:
1. احسب ذاكرة كل بطاقة بوحدة `GiB` الثنائية ($2^{30}$ بايت) في `FSDP2` (`16 * params_b * 1e9 / (num_gpus * 2^30)`).
2. احسب زمن `Ring AllReduce` لتدرجات `BF16` بوحدة الملي ثانية، ثم احسب كفاءة التوسع $\eta = T_{\text{compute}} / (T_{\text{compute}} + T_{\text{comm}})$.
3. أعد قاموساً يحوي `state_gib_per_gpu` و`allreduce_ms` و`scaling_efficiency` و`fits_h100_80gib` وتأكد من تفوق `H100 NVLink` على شبكة `100GbE` البطيئة.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/scale_allreduce_chinchilla.py --out /tmp/sdc_t03_s18.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_training_at_scale_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التحقق من تطابق تدرجات `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`.
- [ ] مقارنة خطط الذاكرة الثنائية `GiB` بين `DDP` و`FSDP2` و`3D Parallelism` وكفاءة `NVLink` مقابل الشبكة البطيئة.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_training_at_scale_checkpoint.py`](tests/test_training_at_scale_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 19: السلامة وبطاقات النماذج**](../19-safety-and-model-cards/README.md).

[العودة إلى صفحة المحطة](README.md)
