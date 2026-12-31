# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | مشروع بحثي قابل لإعادة الإنتاج (`Determinism` و`5-Seed Ablations` و`Student-t`)

> **المدة المقترحة:** 45 دقيقة · **المستوى:** المحترف (`Level 4: Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق من الحتمية الحرفية في `PyTorch` (`diff == 0.0`)، وتنفيذ دراسة استبعاد حقيقية عبر `5` بذور لعزل أثر `Pre-Norm Residual + RMSNorm` وجدول `Cosine Warmup`، وحساب فواصل ثقة `Student-t` الدقيقة (`t = 2.7764` مقابل خطأ `z = 1.96` بنسبة `29.4%`) والاختبار المزدوج `ttest_rel` و`Cohen's d_z`، وتصدير بيان `JSON` والرسوم التشخيصية، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_reproducible_ablation_checkpoint.py`](tests/test_reproducible_ablation_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التطابق الحرفي (`Bitwise Determinism`)** | `repeat_acc_diff == 0.0` و`repeat_logit_max_diff == 0.0` | فاعلية `torch.use_deterministic_algorithms(True)` وتثبيت البذور بالكامل |
| **دقة `Student-t` مقابل خطأ `z = 1.96`** | `t_critical_95 == 2.7764` (`df=4`) ونسبة تقليص `29.41%` | تصحيح خطأ `z = 1.96` للعينات الصغيرة واستخدام `scipy.stats.t.ppf` |
| **الاستبعاد المعماري الحقيقي (`5` بذور)** | تفوق `+PreNorm RMSNorm` إحصائياً (`p < 0.05` و`cohens_dz > 1.0`) | أثر حقيقي من تدريب `PyTorch` لا أرقام محاكاة عشوائية |
| **الاختبار المزدوج وبيان التجربة (`JSON`)** | تطابق `scipy.stats.ttest_rel` وبصمة `SHA-256` فريدة لكل تكوين | قابلية التدقيق الكامل وتكرار التجارب البحثية |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (`5-Seed Strip` + `t vs z` + `Learning Curves`) |

---

## المهام التطبيقية المطلوبة (45 دقيقة)

### المهمة 1 — تحليل نتائج الاستبعاد الحقيقية في `PyTorch` (15 دقيقة)
افحص [`examples/reproducible_ablation_harness.py`](examples/reproducible_ablation_harness.py) وأجب عملياً عما يلي:
1. لماذا يتفوق النموذج المزوّد بوصلات `Pre-Norm Residual + nn.RMSNorm` بوضوح على الشبكة العميقة المسطّحة ذات `12` طبقة رغم تطابق عدد المعاملات تقريباً والبذور الخمس نفسها؟
2. ما مقدار الخطأ في عرض فاصل الثقة عند استبدال `t_{0.975, 4}` بالقيمة التقريبية `z = 1.96`؟ ولماذا تتسع هذه الفجوة أكثر إذا انخفض عدد البذور إلى `n = 3`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (20 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_paired_ablation_stats(scores_baseline, scores_candidate)`:
1. احسب متجه الفروق المزدوجة `diffs = candidate - baseline` ومتوسطه وانحرافه المعياري (`ddof=1`).
2. احسب القيمة الحرجة الدقيقة `t_crit = scipy.stats.t.ppf(0.975, df=n-1)` ونصف عرض فاصل الثقة المزدوج `halfwidth = t_crit * std_diff / sqrt(n)`.
3. استدعِ `scipy.stats.ttest_rel(candidate, baseline, alternative="two-sided")` واحسب حجم الأثر `cohens_dz = mean_diff / std_diff` وأعد قاموساً منظماً بالنتائج.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` و`--manifest-json` (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/reproducible_ablation_harness.py --out /tmp/sdc_t03_s20.png --manifest-json /tmp/sdc_t03_s20_manifest.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_reproducible_ablation_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] التحقق من التطابق الحرفي (`diff == 0.0`) بين تشغيلين مستقلين في `PyTorch`.
- [ ] التحقق من تفوّق استبعاد `Pre-Norm Residual + RMSNorm` و`Cosine Warmup` عبر `Paired Student-t` و`Cohen's d_z`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_reproducible_ablation_checkpoint.py`](tests/test_reproducible_ablation_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**مشروع المستوى المحترف**](../project-optimize-document-scalable-dl-pipeline/README.md).

[العودة إلى صفحة المحطة 20](README.md)
