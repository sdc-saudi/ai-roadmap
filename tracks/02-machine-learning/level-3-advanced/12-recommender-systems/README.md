[المحطة السابقة: السلاسل الزمنية والتنبؤ](../11-time-series-and-forecasting/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: كشف الشذوذ](../13-anomaly-detection/README.md)

---

# المحطة 12 — `Recommender systems` | أنظمة التوصية

[![Open In Colab](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/12-recommender-systems/notebook.ipynb)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/12-recommender-systems/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` اشتقاق `Implicit ALS` الموزون بالثقة و`NDCG@K` وتدرّج `LambdaRank` وقياس تحيّز الشعبية + `55 د` مختبر محرّك التوصية ذي المرحلتين على سجل ضمني متناثر `250 × 120` مع `Sparse Item-CF` و`Implicit ALS` و`LGBMRanker` ومعالجة البداية الباردة + `40 د` تحدي المتعلّم `# TODO` لبناء `NDCG@K` وتغطية الفهرس وجيني + `35 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 11 — السلاسل الزمنية والتنبؤ](../11-time-series-and-forecasting/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/recommender_cf_mf.py`](examples/recommender_cf_mf.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_recommender_checkpoint.py`](tests/test_recommender_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تعتمد أنظمة التوصية الصناعية الحقيقية على **التغذية الراجعة الضمنية المتناثرة (`Sparse Implicit Feedback`)** مثل النقرات والمشاهدات والإكمالات الزمنية، وليس على مصفوفات تقييم صغيرة مكتملة بتجمّعات مصطنعة. كما لا يمكن تشغيل نموذج ترتيب ثقيل غني بالميزات على ملايين العناصر في كل طلب؛ لذا تعتمد الصناعة **معمارية المرحلتين (`Two-Stage Retrieval + Reranking`)**: مرحلة أولى سريعة تسترجع أفضل $M$ مرشح (`Candidate Retrieval`) ومرحلة ثانية تتعلم ترتيبهم بدقة (`Learning-to-Rank`) اعتماداً على خصائص المستخدم والعنصر والسياق.

تبني هذه المحطة خط التوصية الإنتاجي الكامل على سجل تفاعلات ضمنية متناثر وواقعي (`250` مستخدماً × `120` عنصراً، `~5,678` تفاعلاً مؤرخاً بانحياز شعبية `Zipf` وخصائص فئة وسعر وجودة وحداثة، مع حجز **`12` مستخدماً بارداً و`8` عناصر جديدة باردة**)، مقسّماً بصرامة عبر **حجز زمني لكل مستخدم (`Per-User Temporal Holdout`)** لا عشوائياً، وتثبت عملياً ما يلي:
- **المرحلة الأولى (`Stage-1 Candidate Retrieval`):** مقارنة ثلاث طرق استرجاع: خط أساس **الشعبية (`Popularity`)** مقابل **التصفية التعاونية للعناصر بالتشابه الجيبي المتناثر (`Item-Item Cosine CF` عبر `scipy.sparse`)** مقابل **تفكيك المصفوفات الضمني بالمربعات الصغرى المتناوبة (`Implicit ALS`)**.
- **المرحلة الثانية (`Stage-2 Learning-to-Rank Reranker`):** تدريب **`lightgbm.LGBMRanker(objective="lambdarank", n_jobs=1, verbose=-1)`** على تقسيم زمني داخلي خالٍ من التسرّب يجمع درجات `Item-CF` و`ALS` والشعبية مع نشاط المستخدم ومطابقة الفئة وفجوة السعر وجودة العنصر وحداثته، وإثبات قفزة حقيقية في **`NDCG@10`** (`~0.56` مقابل `~0.39` في المرحلة الأولى و`~0.21` للشعبية).
- **معالجة البداية الباردة (`Cold-Start Fallback`):** خطة احتياطية صريحة بالمحتوى والفئة والجودة والشعبية للمستخدمين الجدد (`0` تفاعلات تدريب) مع ضمان ظهور العناصر الجديدة الباردة (`Cold Items`) ضمن التوصيات.
- **مقاييس الترتيب وتحيّز الشعبية (`Metrics & Bias Audit`):** قياس **`Recall@10`** و**`NDCG@10`** إلى جانب **تغطية الفهرس (`Catalog Coverage`)** و**تحيّز الشعبية (`ARP` ومؤشر `Gini`)** لإثبات أن النماذج المخصّصة توسّع التغطية وتكسر احتكار العناصر الأكثر شعبية.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **المرحلة الأولى (`Candidate Retrieval`)** | **استرجاع هجين: `Sparse Item-CF` + `Implicit ALS` (أو `Two-Tower ANN` في الملايين)** | اكتفِ بنموذج `Sparse Item-CF` وحده في الفهارس المتوسطة (`< 50K` عنصر) لسهولة تفسيره وتحديثه اللحظي | استخدام `SVD` للتقييمات الصريحة على تفاعلات ضمنية دون أوزان ثقة $c_{ui}$ |
| **المرحلة الثانية (`Reranking`)** | **`LightGBM LGBMRanker` (`objective="lambdarank"`) فوق أفضل `30 – 200` مرشح** | انتقل إلى نماذج عميقة (`DLRM` / `DCN v2`) عند توفر عشرات ملايين التفاعلات السياقية اللحظية | تدريب المرتّب على نفس بيانات اختبار المرحلة الأولى (`Ranking Leakage`) |
| **تقسيم التقييم (`Validation Split`)** | **حجز زمني لكل مستخدم (`Per-User Temporal Holdout`) مع حجب العناصر المرئية** | استخدم قطعاً زمنياً عالمياً (`Global Timestamp Cutoff`) عند وجود أحداث موسمية متزامنة | التقسيم العشوائي لتفاعلات المستخدم (يسرّب اهتمامات المستقبل للماضي) أو إبقاء عناصر التدريب في `Top-K` |
| **البداية الباردة وتحيّز الشعبية** | **رجوع هجين بالمحتوى والفئة والجودة + مراقبة `Catalog Coverage` و`Gini`** | أضف استكشافاً خفيفاً (`Epsilon-Greedy` / `Thompson Sampling`) لاكتشاف العناصر الجديدة سريعاً | إهمال المستخدمين والعناصر الجديدة أو التوصية بأشهر `10` عناصر للجميع (`Gini > 0.85`) |

> **متى لا تحتاج إلى محرك توصية من مرحلتين؟**
> لا تبنِ معمارية مرحلتين (`Retrieval + LGBMRanker`) إذا كان الفهرس صغيراً جداً (`< 200` عنصر ثابت) أو كان عدد التفاعلات اليومية ضئيلاً لا يكفي لتدريب مرتّب `LambdaRank` دون إفراط في الملاءمة؛ في هذه الحالة يكفي خط أساس نظيف بالترتيب المعتمد على الشعبية المنعّمة وقواعد مطابقة الفئة مع `Sparse Item-CF` خفيف، وتؤجَّل المرحلة الثانية حتى يثبت سجل التفاعلات وجود إشارات سياقية وفردية تبرّر التعقيد الإضافي.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    LOG["سجل تفاعلات ضمنية متناثر (250 × 120، ~5.7K حدث)"] --> TSPLIT["حجز زمني صارم لكل مستخدم (Temporal Holdout)"]
    TSPLIT --> S1["المرحلة 1 (استرجاع Top-35): Popularity · Sparse Item-CF · Implicit ALS"]
    S1 --> S2["المرحلة 2 (ترتيب Top-10): LightGBM LGBMRanker (LambdaRank + Metadata)"]
    TSPLIT --> CS["خطة البداية الباردة (12 مستخدم بارد + 8 عناصر جديدة)"]
    S2 --> EVAL["Recall@10 · NDCG@10 · Catalog Coverage · ARP & Gini"]
    CS --> EVAL
```

### 1. دالة هدف تفكيك المصفوفات الضمني (`Implicit ALS` — *Hu, Koren & Volinsky 2008*)

في التغذية الضمنية لا يعني غياب التفاعل أن المستخدم يكره العنصر، بل يعني انخفاض الثقة فقط. نعرّف التفضيل الثنائي $p_{ui} = \mathbb{I}(r_{ui} > 0)$ ووزن الثقة $c_{ui} = 1 + \alpha\, r_{ui}$، ونقلّل الدالة المنتظمة عبر التناوب المغلق (`Alternating Least Squares`):

$$\min_{X,\, Y} \sum_{u,i} c_{ui}\left(p_{ui} - x_u^\top y_i\right)^2 + \lambda\left(\sum_{u}\|x_u\|_2^2 + \sum_{i}\|y_i\|_2^2\right)$$

فيعطي تحديث كل مستخدم حلاً خطياً مغلقاً: $x_u = \left(Y^\top C^u Y + \lambda I\right)^{-1} Y^\top C^u p(u)$.

### 2. جودة الترتيب (`NDCG@K`) وتدرّج `LambdaRank` الزوجي

يكافئ **`NDCG@K`** ظهور العناصر الصحيحة في المراتب الأولى بخصم لوغاريتمي:

$$\text{DCG}@K = \sum_{j=1}^{K} \frac{\text{rel}_j}{\log_2(j + 1)}, \qquad \text{NDCG}@K = \frac{\text{DCG}@K}{\text{IDCG}@K}$$

ولأن `NDCG@K` غير قابل للاشتقاق مباشرة، يضرب **`LambdaRank`** (داخل `LGBMRanker`) تدرّج المقارنة الزوجية في مقدار تغيّر `NDCG` عند تبديل مرتبة العنصرين $i$ و$j$:

$$\lambda_{ij} = \frac{-\sigma}{1 + \exp\bigl(\sigma (s_i - s_j)\bigr)} \left|\Delta \text{NDCG}_{ij}\right|$$

### 3. تغطية الفهرس وتحيّز الشعبية (`Catalog Coverage` و`ARP` و`Gini`)

إلى جانب `Recall@K` و`NDCG@K` نقيس **تغطية الفهرس** (نسبة العناصر الفريدة التي ظهرت في قوائم `Top-K`) و**متوسط شعبية التوصيات (`ARP`)** و**مؤشر تركّز جيني (`Exposure Gini`)** على عدد مرات ظهور كل عنصر، حيث يعني ارتفاع `Gini` نحو `1.0` تضخيم تحيّز الشعبية وحرمان الذيل الطويل من الظهور.

---

## 3. أعطال أنظمة التوصية الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب زمني أو عدم حجب العناصر المرئية** | `Recall@10` و`NDCG@10` مرتفعان بشكل غير واقعي (`> 0.90`) | تقسيم عشوائي أو السماح بإعادة ترشيح عناصر التدريب | فرض `Per-User Temporal Holdout` والتحقق من `seen_mask_violations == 0` |
| **2. تسرّب تدريب المرحلة الثانية (`Stage-2 Leakage`)** | يتفوّق المرتّب على الورق فقط ثم يفشل على المستخدمين الجدد | تدريب `LGBMRanker` على نفس التفاعلات التي بُنيت منها درجات `ALS/CF` | استخدام تقسيم زمني داخلي داخل `train` لتوليد ميزات المرحلة الأولى منفصلة عن تسميات الثانية |
| **3. حلقة تضخيم الشعبية (`Popularity Feedback Loop`)** | تغطية فهرس `< 25%` ومؤشر `Gini > 0.85` رغم قبول أولي للنقر | غياب المراقبة على `ARP` و`Coverage` عند ضبط الأوزان | تتبّع `Catalog Coverage` و`ARP` و`Gini` كبوابة قبول أساسية مع `NDCG@K` |
| **4. سقوط النظام عند البداية الباردة (`Cold Start`)** | قوائم فارغة أو عشوائية للمستخدمين والمنتجات الجديدة | الاعتماد الحصري على معرفات التصفية التعاونية دون خصائص المحتوى | تفعيل مسار رجوع بالمحتوى والفئة والجودة وتخصيص فتحة اكتشاف للعناصر الجديدة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الرسوم التشخيصية المدمجة (`image/png`)** التي تقارن `Recall@10` و`NDCG@10` ومقايضة التغطية ضد `Gini` وأهمية ميزات `LGBMRanker`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/recommender_cf_mf.py --out /tmp/sdc_t02_s12.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_recommender_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Google for Developers — Recommendation Systems Overview & Candidate Generation](https://developers.google.com/machine-learning/recommendation/overview/candidate-generation) — الدليل المعماري العملي لأنظمة التوصية ذات المرحلتين (الاسترجاع ثم الترتيب).
- [LightGBM Official Reference — LGBMRanker (`lambdarank`)](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html) — التوثيق الرسمي لمرتّب `LambdaRank` وبناء مجموعات الاستعلام `group`.
- [Dive into Deep Learning — Recommender Systems Introduction](https://d2l.ai/chapter_recommender-systems/recsys-intro.html) — فصل مفتوح المصدر يغطي التغذية الراجعة الضمنية وتفكيك المصفوفات ومقاييس الترتيب.
- [SciPy Documentation — Sparse Matrices (`scipy.sparse`)](https://docs.scipy.org/doc/scipy/reference/sparse.html) — المرجع الرسمي لتمثيل مصفوفات التفاعل المتناثرة وحساب التشابه المتجهي.

### شروحات فيديو مختارة (YouTube)
- [DigitalSreeni — Recommendation Systems: A Deep Dive into Collaborative Filtering](https://www.youtube.com/watch?v=EdDj06vxjnw) *(EN — شرح منهجي وتطبيقي للتصفية التعاونية القائمة على العناصر وتشابهها)*.
- [Binod Suman Academy — Matrix Factorization in Recommendation Systems](https://www.youtube.com/watch?v=JJnIR_S6dg0) *(EN — تفصيل عملي لفكرة العوامل الكامنة وتفكيك المصفوفات في أنظمة التوصية)*.

---

[المحطة السابقة: السلاسل الزمنية والتنبؤ](../11-time-series-and-forecasting/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: كشف الشذوذ](../13-anomaly-detection/README.md)
