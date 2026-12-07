[⬅️ المحطة السابقة](../11-time-series-and-forecasting/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-anomaly-detection/README.md)

---

# المحطة 12 — `Recommender systems` | أنظمة التوصية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/02-machine-learning/level-3-advanced/12-recommender-systems/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | تعلّم الآلة (`Machine Learning`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 11 — السلاسل الزمنية والتنبؤ](../11-time-series-and-forecasting/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/recommender_cf_mf.py`](examples/recommender_cf_mf.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تحوّل أنظمة التوصية (`Recommender Systems`) قوائم المحتوى الضخمة إلى اختيارات شخصية دقيقة، سواء في الدورات التعليمية أو المتاجر أو المقالات. ولا يكفي هنا قياس خطأ التقييم (`RMSE`)؛ لأن المستخدم يرى أول `K` توصيات فقط!

تشرح هذه المحطة **تفكيك المصفوفات بالنزول العشوائي (`Matrix Factorization SGD`)**، ومقارنته بخط أساس الشعبية عبر تقسيم حجز لكل مستخدم (`Per-User Holdout`) ومقاييس الترتيب **`Recall@K`** و**`NDCG@K`** والتغطية (`Catalog Coverage`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تقسيم تفاعلات المستخدمين عبر **`Per-User Holdout Split`** لتجنب حرمان المستخدم من الاختبار أو تسرب سياقه.
2. بناء نموذج **`MatrixFactorizationSGD`** (`μ + b_u + b_i + P_u · Q_i`) مع تنظيم `L2`.
3. حساب مقاييس الترتيب **`Recall@K`** و**`NDCG@K`** والتغطية (`Coverage`) بدلاً من الاكتفاء بمقياس `RMSE`.
4. مواجهة مشكلة البداية الباردة (`Cold Start`) بدمج انحياز الشعبية المنعّم والمحتوى.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية التوصية والتقييم المرتّب

```mermaid
flowchart LR
    INT["مصفوفة التفاعلات (Users × Items)"] --> HOLD["Per-User Holdout Split"]
    HOLD --> POP["خط أساس الشعبية (Popularity)"]
    HOLD --> MF["Matrix Factorization (b_u + b_i + P·Q)"]
    POP --> RANK["استبعاد العناصر المرئية وترتيب Top-K"]
    MF --> RANK
    RANK --> MET["Recall@5 · NDCG@5 · Catalog Coverage"]
```

### مقاييس التقييم في أنظمة التوصية

| المقياس | ماذا يقيس؟ | لماذا لا يكفي `RMSE` وحده؟ |
| :--- | :--- | :--- |
| `Recall@K` | نسبة العناصر المفضلة المحجوزة التي ظهرت ضمن أعلى `K` | يهم المستخدم وجود ما يحبه في الشاشة الأولى لا دقة تقييم النجوم فقط |
| `NDCG@K` | يفضّل ظهور العناصر الصحيحة في المراتب `1, 2` قبل `5` | الترتيب الأعلى يتلقى معظم نقرات المستخدمين |
| `Catalog Coverage` | نسبة العناصر الفريدة المقترحة من إجمالي الفهرس | يمنع حصر التوصيات في أشهر `5` عناصر فقط (`Popularity Bias`) |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تقييم التوصية على عناصر سبق للمستخدم تقييمها في التدريب | يعيد النظام ما شاهده المستخدم بالفعل وتظهر نتائج وهمية | استبعاد `train[user]` من قائمة المرشحين قبل ترتيب `Top-K` |
| ترشيح عناصر ذات `1` تقييم إيجابي كأعلى شعبية | يتفوق عنصر يتيم بتقييم `5/5` على عنصر موثوق بمئات التقييمات | استخدام متوسط بايزي منعّم (`(sum + m * prior) / (count + m)`) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning Specialization — Andrew Ng (3 courses)](https://www.deeplearning.ai/specializations/machine-learning) — السلسلة التأسيسية لتعلّم الآلة الخاضع للإشراف وغير الخاضع للإشراف وضبط النماذج.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — دروس عملية تطبيقية حول مفاهيم تعلّم الآلة التقليدية وخطوط المعالجة.

### ب) مصادر إضافية مختارة
- [Google ML Crash Course — Recommendation Systems](https://developers.google.com/machine-learning/recommendation) — دليل عملي للتصفية التعاونية وتضمينات المصفوفات والتقييم.
- [Mining of Massive Datasets — Recommendation Systems](http://www.mmds.org/) — الفصل المرجعي حول التصفية التعاونية وتفكيك المصفوفات UV-Decomposition.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Cosine Similarity, Clearly Explained](https://www.youtube.com/watch?v=e9U0QAFbfLI) *(EN)* — *حساب تشابه العناصر والمستخدمين باستخدام التشابه الجيبي.*
- [freeCodeCamp.org — Machine Learning for Everybody](https://www.youtube.com/watch?v=i_LwzRVP7bg) *(EN)* — *مبادئ بناء أنظمة التوصية والتصفية التعاونية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يبني السكربت نظام توصية عبر `MatrixFactorizationSGD` ويقارنه بخط أساس الشعبية على `Recall@5` و`NDCG@5` و`Coverage` و`RMSE`.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/recommender_cf_mf.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة تصفية تعاونية قائمة على تشابه العناصر (Item-CF) ومقارنتها (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم الفرق بين دقة التقييم (`RMSE`) وجودة الترتيب (`Recall@K`، و`NDCG@K`).
- [ ] تطبيق التقسيم على مستوى كل مستخدم وحجب عناصر التدريب عند الترتيب.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/recommender_cf_mf.py`](examples/recommender_cf_mf.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../11-time-series-and-forecasting/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-anomaly-detection/README.md)
