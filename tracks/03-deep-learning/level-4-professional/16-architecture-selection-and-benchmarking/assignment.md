# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | اختيار المعمارية والقياس المعياري (`MoE` و`Roofline` و`torch.profiler`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المحترف (`Level 4: Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تدريب `SparseMoEFFN` وإثبات علاج انهيار الخبراء عبر خسارة موازنة الحمل، والتحقق من معادلة ذاكرة التفعيلات شاملة $B \cdot H \cdot S^2$ و`SwiGLU`، وتصنيف عوامل `Roofline`، وتشخيص انقطاعات `torch._dynamo.explain` وإزالتها عبر `torch.where(...)`، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_arch_profiling_checkpoint.py`](tests/test_arch_profiling_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **موازنة حمل `Sparse MoE`** | إنتروبيا متوازنة `>= 0.90` + معاملات نشطة `< 50%` + دقة `>= 85%` | علاج انهيار الخبراء عبر $\mathcal{L}_{\text{aux}}$ مقارنة بالتوجيه غير المنتظم |
| **ذاكرة التفعيلات الدقيقة** | تضاعف `16x` بين `S=512` و`S=2048` + تناسب `4x` بين `H=8` و`H=32` | صحة إدراج عدد الرؤوس $H$ وتفعيلات `SwiGLU` الوسيطة |
| **تحليل `H100 Roofline`** | تصنيف `RMSNorm/SiLU/Decode` بوصفها `memory-bound` و`Prefill GEMM` بوصفها `compute-bound` | دقة حساب الكثافة الحسابية $\text{OI}$ مقابل نقطة الحافة (`~295 FLOP/Byte`) |
| **تحليل `torch.profiler` و`Dynamo`** | `broken_graph_break_count >= 1` و`clean_graph_break_count == 0` مع تطابق `< 1e-6` | رصد انقطاع `.item()` وإزالته بعملية `torch.where(...)` دون أي تغيير رقمي |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (`MoE` + `Roofline` + `Profiler`) |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة `SparseMoEFFN` و`Roofline` (8 دقائق)
افحص [`examples/arch_pareto_benchmark.py`](examples/arch_pareto_benchmark.py) وأجب عملياً عما يلي:
1. لماذا يساوي الحد الأدنى للمقدار $E \sum_{e=1}^{E} f_e P_e$ القيمة `1.0` تحديداً عند التوزيع المتساوي التام؟
2. لماذا يظل توليد الرموز المتسلسل (`Decode GEMV` عند `B=1`) مقيّداً بعرض نطاق الذاكرة على بطاقة `H100` رغم ضخامة قدرتها الحسابية؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (12 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `classify_gemm_roofline(m, k, n, elem_bytes, peak_tflops, hbm_bw_gb_s)`:
1. احسب العمليات `flops = 2 * m * k * n` والبايتات المنقولة `mem_bytes = (m * k + k * n + m * n) * elem_bytes`.
2. احسب الكثافة الحسابية `oi = flops / mem_bytes` ونقطة الحافة `ridge = (peak_tflops * 1e12) / (hbm_bw_gb_s * 1e9)`.
3. أعد قاموساً يحدد `regime` (`compute-bound` أو `memory-bound`) و`attainable_tflops` وتأكد من انعكاس التصنيف عند رفع حجم الدفعة `m` من `1` إلى `2048`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/arch_pareto_benchmark.py --out /tmp/sdc_t03_s16.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_arch_profiling_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] تشغيل تدريب `SparseMoEFFN` وملاحظة الفرق الكمي بين انهيار الخبراء والتوزيع المتوازن.
- [ ] التحقق من أثر `H` و`S^2` في ذاكرة التفعيلات ونتائج `torch._dynamo.explain`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_arch_profiling_checkpoint.py`](tests/test_arch_profiling_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 17: الاستدلال الفعّال وضغط النماذج**](../17-efficient-inference-and-compression/README.md).

[العودة إلى صفحة المحطة](README.md)
