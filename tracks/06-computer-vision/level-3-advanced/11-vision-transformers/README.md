[المحطة السابقة: نقل التعلّم في الرؤية الحاسوبية](../../level-2-intermediate/10-transfer-learning-for-vision/README.md) · [مشروع المستوى المتوسط](../../level-2-intermediate/project-object-detection-tracking-prototype/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تقدير وضعية الجسم والتعرف على الأفعال](../12-pose-estimation-and-action-recognition/README.md)

---

# المحطة 11 — `Vision Transformers` | محولات الرؤية (`ViT`) والتعلّم الذاتي (`MAE` و`PatchCore`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/11-vision-transformers/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة وتشغيل غير متصل بالكامل `HF_HUB_OFFLINE=1`) |
| **الوقت الواقعي** | **180 دقيقة** (`35 د` تحليل الانتباه متعدد الرؤوس في `ViT` والمشفّر غير المتماثل في `MAE` وبنك الذاكرة في `PatchCore` + `75 د` مختبر `ViTModel` وإعادة بناء `MAE` بنسبة قناع `75%` وكشف الشذوذ الصناعي عبر `PatchCore` + `45 د` تحدي المتعلّم `# TODO` لبناء خوارزمية اختيار اللب الجشع `k-Center Coreset` + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [مشروع المستوى المتوسط — نموذج أولي لكشف الأجسام وتتبعها](../../level-2-intermediate/project-object-detection-tracking-prototype/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vit_patch_attention.py`](examples/vit_patch_attention.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_vit_mae_patchcore_checkpoint.py`](tests/test_vit_mae_patchcore_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

في خطوط الفحص الصناعي الحديثة (فحص الألواح الإلكترونية والمنسوجات والسبائك المعدنية) يواجه المهندس قيدين حاسمين: أولاً ندرة أو انعدام العينات المعيبة الموسومة عند إطلاق خط إنتاج جديد (`Zero-Defect Training Regime`)، وثانياً الحاجة إلى سياق بصري شامل يربط البنية الدورية للسطح عبر الصورة كاملة بدلاً من الاكتفاء بحقول استقبال ضيقة! هنا تتفوق ثلاث ركائز متكاملة في الرؤية الحاسوبية المعاصرة:
1. **محول الرؤية متعدد الرؤوس (`ViT` عبر `transformers.ViTConfig` و`ViTModel` دون اتصال):** يقطّع الصورة إلى رقع مكانية ويطبّق الانتباه الذاتي الشامل منذ الطبقة الأولى؛ ومع ذلك فإن غياب تضمين الموضع (`Positional Embeddings`) يجعل المحوّل محايداً تماماً لتبديل مواقع الرقع (`Permutation Equivariant`).
2. **المشفّر التلقائي المقنّع غير المتماثل (`MAE` بنسبة قناع `0.75`):** يدرّب مشفّر `ViT` ذاتياً بلا أي وسوم عبر إخفاء `75%` من رقع الصورة وتمرير نسبة `25%` المرئية فقط للمشفّر الثقيل ثم إعادة بناء البكسلات المخفية عبر مفكّك خفيف ورمز قناع متعلّم `[MASK]`.
3. **ميزات الرقع متعددة المقاييس (`DINO`/`PatchCore`) وبنك الذاكرة المضغوط (`k-Center Coreset`):** استخلاص تمثيلات رقع مكانية من **الصور السليمة فقط** (`0` عينة معيبة في التدريب!)، ثم ضغط بنك الذاكرة باختيار اللب الجشع `Greedy k-Center Coreset`، وقياس مسافة أقرب جار لكل رقعة في صور الاختبار لإنتاج **خرائط حرارية للعيوب بدقة البكسل** وتقييم **`Image AUROC`** و**`Pixel IoU`** و**`PRO`**.

### مصفوفة القرار الهندسي (أواخر 2026): اختيار المعمارية البصرية والتعلّم الذاتي

| سيناريو الإنتاج البصري | الخيار المعماري الموصى به (2026) | السبب الهندسي الحاسم | متى تتجنبه؟ |
| :--- | :--- | :--- | :--- |
| **كشف عيوب صناعية ببيانات سليمة فقط** | **`DINOv2` / `MAE` Patch Features + `PatchCore` Coreset kNN** | لا يحتاج أي صور معيبة للتدريب ويعطي تحديداً مكانياً دقيقاً (`AUROC` و`PRO`) بزمن استدلال منخفض | عند وجود تباينات إضاءة وزوايا كاميرا غير مضبوطة إطلاقاً دون محاذاة |
| **تعلّم ذاتي واسع النطاق من صور غير موسومة** | **`MAE` (`mask_ratio = 0.75`) للضبط اللاحق أو `DINOv2` للميزات المجمدة** | `MAE` أسرع `3x–4x` في التدريب المسبق بتمرير `25%` فقط من الرقع؛ بينما `DINOv2` يولّد ميزات خطية متفوقة جاهزة للتجزئة والبحث | تدريب `ViT` من الصفر بإشراف كامل على أقل من `50` ألف صورة دون تقطير أو تعلّم ذاتي |
| **استدلال عالي الدقة على أجهزة طرفية محدودة** | **شبكات هرمية (`ConvNeXt-V2` أو `Swin` أو `FastViT`)** | تتجنب التعقيد التربيعي $O(N^2)$ للانتباه الشامل عند دقات `>= 1024px` | عندما يكون السياق بعيد المدى عبر كامل المشهد شرطاً جوهرياً للتشخيص |

> **لماذا `mask_ratio = 0.75` في `MAE` مقارنة بنسبة `0.15` في `BERT`؟**
> تحمل الصور تكراراً مكانياً هائلاً بين البكسلات المتجاورة؛ فإخفاء `15%` فقط من الرقع يسمح للنموذج بحل المسألة بالاستيفاء المحلي السطحي دون فهم البنية الكلية للسطح أو الجسم! رفع القناع إلى `75%` يكسر هذا الاختصار ويُجبر المشفّر على تعلّم تمثيل دلالي وهندسي حقيقي، كما يقلّص ذاكرة وزمن المشفّر بأكثر من ثلاثة أضعاف.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    IMG["صورة صناعية 48x48"] --> PAT["تقطيع رقع 8x8 مع تضمين موضع ثنائي الأبعاد"]
    PAT --> MAE["تعلّم ذاتي MAE بنسبة قناع 75% ومشفّر غير متماثل"]
    MAE --> FEAT["استخلاص ميزات رقع متعددة المقاييس من الصور السليمة فقط"]
    FEAT --> CORE["ضغط بنك الذاكرة باختيار اللب الجشع k-Center Coreset"]
    CORE --> MAP["مسافة أقرب جار kNN لإنتاج خريطة الشذوذ وقياس AUROC وIoU وPRO"]
```

### 1. خسارة إعادة البناء المقنّعة في `MAE`

تحسب خسارة المشفّر التلقائي المقنّع متوسط الخطأ التربيعي حصراً على مجموعة الرقع المخفية $\mathcal{M}$ (حيث $|\mathcal{M}| = 0.75\,N$) لضمان تركيز التدرجات على الاستنتاج البنيوي وليس نسخ الرقع المرئية:

$$\mathcal{L}_{\text{MAE}} = \frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \| \hat{x}_i - x_i \|_2^2$$

### 2. درجة الشذوذ المكانية في `PatchCore` واختيار اللب الجشع (`Coreset`)

بعد بناء بنك الذاكرة المضغوط $\mathcal{M}_{\text{coreset}}$ من ميزات الرقع السليمة فقط عبر تقليص أسوأ مسافة تغطية ($\arg\max_u \min_{m \in \mathcal{M}} \|f_u - m\|_2$)، تُحسب درجة الشذوذ لكل رقعة اختبار $f_p$ ثم الدرجة الكلية للصورة:

$$s_p = \min_{m \in \mathcal{M}_{\text{coreset}}} \| f_p - m \|_2, \qquad s = \max_{p} \min_{m \in \mathcal{M}_{\text{coreset}}} \| f_p - m \|_2$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار التمييز المكاني في `ViT`** | تغيّر ترتيب رقع الصورة لا يغيّر ميزات الرقع (`perm_diff ~ 0`) | نسيان إضافة `position_embeddings` أو تصفيرها خطأً قبل طبقات الانتباه | التحقق الآلي من `permutation_diff_with_pos > 1e-2` مع استيفاء ثنائي عند تغيير الدقة |
| **2. تسرّب بيانات العيوب إلى معايرة العتبة** | `Pixel IoU` مبالغ فيه مختبرياً مع إنذارات كاذبة عالية في المصنع | ضبط عتبة التجزئة على صور الاختبار المعيبة بدلاً من ذيل التوزيع السليم | معايرة عتبة البكسل حصراً من المئيني الأعلى (`q=0.999`) لخرائط التدريب السليمة فقط |
| **3. تضخم زمن استدلال `PatchCore` بالذاكرة** | تجاوز زمن الفحص `200ms` لكل صورة مع نمو مجموعة التدريب | البحث الخطي في كامل مئات الآلاف من الرقع السليمة دون ضغط | تطبيق ضغط `Greedy k-Center Coreset` بنسبة `10%–15%` مع فهرسة `FAISS`/`Annoy` |
| **4. هالة ضبابية واسعة تضعف `Pixel IoU`** | `Image AUROC = 1.0` بينما `Pixel IoU < 0.30` حول الشروخ الدقيقة | الاعتماد على شبكة رقع خشنة جداً (`6×6`) وتنعيم غاوسي مفرط حول الحواف | دمج ميزات متعددة المقاييس بدقة مكانية أعلى (`12×12`) وتقليص تنعيم الحواف |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: إعادة بناء `MAE` عند إخفاء `75%` من الرقع، وخريطة انتباه رمز `[CLS]` متعدد الرؤوس من `ViTModel` غير المتصل مع برهان التناظر المكاني، وخريطة حرارة عيوب `PatchCore` مع منحنى `ROC` المدمج، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة (بوضع غير متصل بالكامل):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/vit_patch_attention.py --out /tmp/sdc_t06_s11.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_vit_mae_patchcore_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Dosovitskiy et al. — An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (`ViT`)](https://arxiv.org/abs/2010.11929) — الورقة المؤسسة لمحولات الرؤية وتقطيع الصور إلى رقع مع الانتباه الذاتي متعدد الرؤوس.
- [He et al. — Masked Autoencoders Are Scalable Vision Learners (`MAE`)](https://arxiv.org/abs/2111.06377) — التصميم غير المتماثل للتعلّم الذاتي عبر إخفاء `75%` من الرقع وإعادة بنائها.
- [Oquab et al. — DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) — المرجع الحديث لاستخلاص ميزات رقع بصرية عامة عالية الدقة دون إشراف.
- [Roth et al. — Towards Total Recall in Industrial Anomaly Detection (`PatchCore`)](https://arxiv.org/abs/2106.08265) — خوارزمية بنك الذاكرة المضغوط عبر `k-Center Coreset` لكشف العيوب الصناعية من الصور السليمة فقط.
- [Hugging Face Transformers — Vision Transformer (`ViT`) Documentation](https://huggingface.co/docs/transformers/model_doc/vit) — التوثيق الرسمي لتهيئة `ViTConfig` و`ViTModel` واستخراج أوزان الانتباه.
- [Hugging Face `timm` — PyTorch Image Models Documentation](https://huggingface.co/docs/timm/index) — المكتبة المرجعية لتشغيل وضبط محولات الرؤية الحديثة في `PyTorch`.

### شروحات فيديو مختارة (YouTube)
- [Yannic Kilcher — An Image is Worth 16x16 Words: Vision Transformer (`ViT`) Paper Explained](https://www.youtube.com/watch?v=TrdevFK_am4) *(EN — شرح معماري تفصيلي لتقطيع الرقع وتضمين الموضع والانتباه الذاتي في ViT)*.
- [AI Coffee Break with Letitia — Masked Autoencoders (`MAE`) Are Scalable Vision Learners Explained](https://www.youtube.com/watch?v=Dp6iICL2dVI) *(EN — شرح مرئي ومتحرك لسبب نجاح قناع 75% والمشفّر غير المتماثل في MAE)*.
- [CodeEmporium — DINO Self-Supervised Vision Transformers Explained](https://www.youtube.com/watch?v=1rRdxGnegWQ) *(EN — تفصيل آلية التقطير الذاتي بدون وسوم وبروز خرائط الانتباه الدلالية في DINO)*.

---

[المحطة السابقة: نقل التعلّم في الرؤية الحاسوبية](../../level-2-intermediate/10-transfer-learning-for-vision/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تقدير وضعية الجسم والتعرف على الأفعال](../12-pose-estimation-and-action-recognition/README.md)
