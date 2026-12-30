# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | آلية الانتباه والمحولات (`Transformers`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء كتلة `Mini-GPT` حديثة (`Pre-Norm nn.RMSNorm` + `RoPE` + `GQA` عبر `einops` + `SwiGLU` + `SDPA`) وإثبات الثبات النسبي لتقنية `RoPE`، ومطابقة `GQA` اليدوية مع `F.scaled_dot_product_attention` (`< 1e-5`)، وتطابق فك التشفير التزايدي عبر `KV-Cache` (`< 1e-5`)، وانعدام التسرب المستقبلي (`0.0`)، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_attention_transformers_checkpoint.py`](tests/test_attention_transformers_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **ثبات `RoPE` النسبي والمعياري** | `rel_diff < 1e-5` و`norm_diff < 1e-5` | إثبات اعتماد $q_m^\top k_n$ على الإزاحة النسبية $m - n$ فقط دون تغيير طول المتجه |
| **تطابق `GQA` اليدوية مع `SDPA`** | `causal_diff < 1e-5` و`padded_diff < 1e-5` | صحة الإسقاطات $(W_Q, W_K, W_V, W_O)$ وتقسيم الرؤوس عبر `einops` والقناع السببي وقناع الحشو |
| **تطابق `KV-Cache` ونسبة `GQA`** | `parity_diff < 1e-5` ونسبة الذاكرة $= H_{kv}/H_q$ | مطابقة التوليد التزايدي رمزاً برمز مع التمرير الكامل وتقليص ذاكرة `KV-Cache` |
| **التدريب الفعلي ومنع استراق المستقبل** | هبوط الخسارة `>= 75%` ودقة `>= 90%` وأثر مستقبلي `== 0.0` | تعلّم فعلي عبر `AdamW` و`CrossEntropyLoss` مع عزل سببي صارم للمواضع $j > i$ |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (خريطة الانتباه + نمو $O(S^2)$ و`GQA` + منحنى الخسارة) |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة `RoPE` و`GQA` و`KV-Cache` (10 دقائق)
افحص [`examples/multihead_attention_transformer.py`](examples/multihead_attention_transformer.py) وأجب عملياً عما يلي:
1. لماذا يجب تمرير `start_pos=t` إلى `apply_rope` أثناء فك التشفير التزايدي عبر `KV-Cache` بدلاً من تدوير كل رمز جديد عند الموضع `0`؟
2. كيف يختصر `GroupedQueryAttention` حجم ذاكرة `KV-Cache` بمقدار $H_q / H_{kv}$ دون تقليل عدد رؤوس الاستعلام $H_q$؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_causal_attention_and_entropy(q, k)`:
1. احسب مصفوفة الدرجات المقيسة `scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])`.
2. طبّق القناع السببي العلوي (`torch.triu(..., diagonal=1)`) بملء المواضع المستقبلية بقيمة `-inf` قبل `torch.softmax(scores, dim=-1)`.
3. احسب إنتروبيا شانون لكل صف $H_i = -\sum_j w_{ij} \log(w_{ij} + 10^{-12})$ وتأكّد من تصفير الأوزان المستقبلية (`< 1e-8`) وارتفاع الإنتروبيا مع التحجيم مقارنةً بغياب التحجيم.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/multihead_attention_transformer.py --out /tmp/sdc_t03_s09.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_attention_transformers_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] بناء `GroupedQueryAttention` مع `einops` و`RoPE` وإثبات مطابقة `F.scaled_dot_product_attention` بدقة `< 1e-5`.
- [ ] التحقق من تطابق `KV-Cache` التزايدي وتفسير الفرق بين تعقيد مصفوفة الانتباه $O(S^2)$ وتوفير الذاكرة في `GQA`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_attention_transformers_checkpoint.py`](tests/test_attention_transformers_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 10 — نقل التعلّم**](../10-transfer-learning/README.md).

[العودة إلى صفحة المحطة](README.md)
