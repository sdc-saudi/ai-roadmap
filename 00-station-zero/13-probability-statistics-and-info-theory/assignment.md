# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الاحتمالات والإحصاء ونظرية المعلومات

> **المدة المقترحة:** 35 دقيقة · **المجموعة:** الأساس الرياضي للذكاء الاصطناعي (`Mathematical Foundations for AI`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تطبيق مبرهنة بايز ومقارنة `MLE` و`MAP`، وملاءمة توزيع `Gamma` لذيل الاستجابة `p50/p95/p99` مقابل الطبيعي، ومقارنة فترات ثقة `Student-t` و`Bootstrap` عبر `SciPy`، والتحقق من متطابقات `Entropy`/`Cross-Entropy`/`KL` وخسارة التوكن التالي، واجتياز حزمة `pytest` آلياً.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_prob_stats_checkpoint.py`](tests/test_prob_stats_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مبرهنة بايز والمعدل الأساسي** | دقة `1e-12` وكشف `< 0.20` عند شيوع `1%` | صحة `bayes_posterior_update()` ورفض المدخلات خارج `[0, 1]` |
| **تقليص `MAP` وتقاربه مع `MLE`** | `0.5 < MAP < 1.0` عند `2/2` وفرق `< 0.005` عند `n = 1000` | منع `Beta-Binomial MAP` لفرط التخصيص على العينات الصغيرة وتقاربه مع `MLE` عند الكثرة |
| **ذيل الاستجابة: `Gamma` مقابل `Normal`** | خطأ `Gamma p99` أقل من `Normal p99` + كتلة سالبة للطبيعي | إثبات تفوق `scipy.stats.gamma(floc=0)` في تمثيل ذيل الاستجابة الموجبة |
| **فترات الثقة (`Student-t` و`Bootstrap`)** | عرض `Student-t` أكبر من `Normal z-CI` + حتمية `Bootstrap` | تحقق `compare_confidence_intervals()` من توسيع فترة `Student-t` عند صغر العينة وتطابق النتائج عند تثبيت قيمة التهيئة العشوائية (`seed`) |
| **متطابقات نظرية المعلومات و`Perplexity`** | $D_{\text{KL}} \ge 0$، عدم تماثل `KL`، و$H(P,Q) = H(P) + D_{\text{KL}}$ | التحقق من `scipy.special.rel_entr` وثبات `logsumexp` عند إزاحة `logits + 1000` |
| **التصدير الصامت `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | تنفيذ `examples/prob_info_lab.py --out <tmp_path>` بواجهة `Agg` وعدم ترك أي PNG عند التشغيل الافتراضي |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — تحليل ذيل الاستجابة ومغالطة المعدل الأساسي (10 دقائق)
افحص [`examples/prob_info_lab.py`](examples/prob_info_lab.py) وتأكد من فهمك العملي لما يلي:
1. لماذا نحصل على احتمال بعدي لا يتجاوز `16.1%` رغم أن حساسية الكاشف `95%` ومعدل الإنذار الكاذب `5%` عندما يكون معدل الحدث الحقيقي `1%`؟
2. لماذا نمرر `floc=0.0` عند استدعاء `stats.gamma.fit(arr, floc=0.0)` على أزمنة استجابة API؟
3. كيف يحمي `special.logsumexp(logits)` حساب خسارة التوكن التالي من فيضان الفاصلة العائمة؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `rlhf_kl_regularized_objective(policy_logits, ref_logits, token_rewards, beta=0.1)`:
1. حوّل `policy_logits` و`ref_logits` إلى توزيعين احتماليين مستقرين عددياً عبر `scipy.special.logsumexp`.
2. احسب المكافأة المتوقعة $\mathbb{E}_{x \sim \pi}[r(x)] = \sum_i \pi_i r_i$ وتباعد $D_{\text{KL}}(\pi \,\|\, \pi_{\text{ref}})$ بالوحدة الطبيعية (`nats`).
3. أرجع قاموساً يضم `expected_reward` و`kl_nats` والهدف المُنظَّم `objective = expected_reward - beta * kl_nats`.
4. تأكد من اختفاء رسالة `[Learner TODO Pending]` ونجاح تحققات `assert` داخل الخلية.

### المهمة 3 — اختبار خيار `--out` وتشغيل بوابة `pytest` الآلية (10 دقائق)
نفّذ الأمرين التاليين من داخل مجلد الوحدة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/prob_info_lab.py --out /tmp/sdc_prob.png
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_prob_stats_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال إلى المسارات التخصصية

- [ ] فهم الفرق العملي بين `Gamma` و`Normal` في تخطيط `p95/p99`، وبين `MLE` و`MAP` عند ندرة البيانات.
- [ ] القدرة على اختيار وحساب `Student-t CI` و`Bootstrap CI` في `SciPy`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb).
- [ ] اجتياز جميع اختبارات [`tests/test_prob_stats_checkpoint.py`](tests/test_prob_stats_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة الوحدة](README.md)
