# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | أنظمة التوصية

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Level 3: Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء محرّك توصية من مرحلتين على سجل تفاعلات ضمنية متناثر (`250 × 120`، `~5,678` حدثاً) بحجز زمني صارم لكل مستخدم، ومقارنة `Popularity` و`Sparse Item-CF` و`Implicit ALS` و`Stage-2 LGBMRanker` على `Recall@10` و`NDCG@10` وتغطية الفهرس وتحيّز الشعبية ومعالجة البداية الباردة، واجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_recommender_checkpoint.py`](tests/test_recommender_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **سجل ضمني متناثر وحجز زمني صارم** | `250 × 120` + `>= 4,500` حدث + تناثر `>= 70%` + `0` تسرّب زمني أو عناصر مرئية | إلغاء البيانات المصغّرة التافهة وضمان الترتيب الزمني وحجب عناصر التدريب |
| **المرحلة الأولى (`Sparse Item-CF` و`Implicit ALS`)** | تفوّق كليهما على الشعبية بمقدار `+0.10` على الأقل في `NDCG@10` | فاعلية الاسترجاع الشخصي المتناثر وتفكيك المصفوفات الضمني الموزون |
| **قفزة المرحلة الثانية (`LGBMRanker`)** | رفع `NDCG@10` و`Recall@10` بمقدار `+0.05` على الأقل فوق كل مسترجع مرحلة أولى (دون تشبّع `1.0`) | إثبات فائدة التعلّم للترتيب `LambdaRank` عند دمج خصائص المستخدم والعنصر |
| **التغطية وتحيّز الشعبية والبداية الباردة** | توسعة `Coverage` بمقدار `+40%` وخفض `ARP` + قوائم صالحة لعدد `12` مستخدماً بارداً وظهور `>= 4` عناصر باردة | كسر احتكار الشعبية ومعالجة المستخدمين والعناصر الجدد دون سقوط |
| **الرسوم التشخيصية `--out` ونظافة المجلد** | ملف PNG صالح (`\x89PNG`) + `0` ملفات متروكة | رسم المقارنات الثلاث دون تلويث مجلد المحطة |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — فحص عزل المرحلتين ومعالجة البداية الباردة (10 دقائق)
افحص [`examples/recommender_cf_mf.py`](examples/recommender_cf_mf.py) وتأكد من فهمك العملي لما يلي:
1. لماذا ننشئ تقسيماً زمنياً داخلياً داخل `train_df` فقط لتوليد ميزات تدريب `LGBMRanker` بدلاً من تدريبه على `train_df` الكامل؟
2. كيف يخفض `Implicit ALS` مؤشر `Exposure Gini` من `~0.87` في الشعبية إلى `~0.40` مع رفع `Catalog Coverage` إلى `> 90%`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `compute_ndcg_and_popularity_bias(recs, test_map, item_pop_counts, n_items, k=10)`:
1. احسب `NDCG@K` المتوسط عبر جميع المستخدمين ذوي العناصر المحجوزة في `test_map`.
2. احسب `catalog_coverage` (نسبة العناصر الفريدة الموصى بها من إجمالي `n_items`) و`avg_rec_popularity` (`ARP`).
3. أرجع قاموساً يضم `ndcg_at_k` و`catalog_coverage` و`avg_rec_popularity`.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/recommender_cf_mf.py --out /tmp/sdc_t02_s12.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_recommender_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] بناء خط توصية من مرحلتين (`Sparse Item-CF` + `Implicit ALS` ثم `LGBMRanker`) دون تسرّب زمني.
- [ ] قياس `Recall@10` و`NDCG@10` إلى جانب `Catalog Coverage` و`ARP` و`Gini` ومعالجة البداية الباردة.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_recommender_checkpoint.py`](tests/test_recommender_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 13 — كشف الشذوذ**](../13-anomaly-detection/README.md).

[العودة إلى صفحة المحطة](README.md)
