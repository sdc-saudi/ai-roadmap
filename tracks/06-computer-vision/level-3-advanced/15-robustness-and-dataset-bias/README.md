[المحطة السابقة: نماذج الرؤية واللغة متعددة الوسائط (VLMs)](../14-multimodal-vision-language-models/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى المتقدم](../project-vision-language-or-pose-analysis/README.md) · [المحطة التالية: الاستدلال الطرفي والتحسين](../../level-4-professional/16-edge-inference-and-optimization/README.md)

---

# المحطة 15 — `Robustness and dataset bias` | مراقبة الانجراف البصري والهجمات الخصامية الفيزيائية وتدقيق التحيز

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/15-robustness-and-dataset-bias/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة وتشغيل غير متصل بالكامل) |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` معادلات تباين لابلاس ومؤشر `PSI` ومسافة `Wasserstein` وهجوم الرقعة الخصامية `PGD` ومقاييس التفاوت عبر الشرائح + `50 د` مختبر مراقبة تدهور الكاميرا وتحسين رقعة خصامية `12×12` عبر `torch.autograd` وتحصين شبكة `GroupNorm CNN` وبوابة تفاوت الشرائح + `30 د` تحدي المتعلّم `# TODO` لبناء كاشف انحراف التركز والإضاءة `PSI` + `15 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 14 — نماذج الرؤية واللغة متعددة الوسائط (`VLMs`)](../14-multimodal-vision-language-models/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vision_robustness_bias_audit.py`](examples/vision_robustness_bias_audit.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_robustness_bias_checkpoint.py`](tests/test_robustness_bias_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تفشل أنظمة الرؤية الحاسوبية في الميدان لثلاثة أسباب إنتاجية صامتة لا يكشفها أبداً رقم الدقة الإجمالي (`Overall Accuracy`) على مجموعة اختبار نظيفة:
1. **تدهور مستشعر الكاميرا والانجراف البصري (`Visual Drift & Sensor Degradation`):** فقدان التركز (`Defocus Blur`)، وتبدّل التعريض والإضاءة الليلية (`Low-Light Shift`)، وضباب العدسة أو الاحتجاب الجزئي (`Lens Fog & Occlusion`). يكشفها المختبر آلياً قبل وصولها للقرار عبر أربعة مؤشرات كمية حقيقية: **تباين لابلاس (`cv2.Laplacian(...).var()`)**، و**مؤشر استقرار السكان `PSI` لتوزيع السطوع**، و**مسافة فاسرشتاين (`scipy.stats.wasserstein_distance`)** لقناة الإضاءة `HSV`، و**انجراف تمثيلات الطبقة قبل الأخيرة في شبكة `GroupNorm CNN`**.
2. **الرقعة الخصامية الفيزيائية (`Physical Adversarial Patch` عبر `PyTorch autograd PGD`):** بدلاً من إضافة ضوضاء خفية على كامل الصورة، يستطيع المهاجم إلصاق رقعة صغيرة (`12×12` بكسل أي `6.25%` فقط من مساحة إطار `48×48`) مُحسَّنة بالهبوط بالتدرج المسقط (`PGD`) لتدمير دقة مصنّف قياسي من `> 92%` إلى أقل من `65%`! ونبرهن عملياً كيف يستعيد **التدريب المحصّن بالرقع الخصامية + مرشح الوسيط المكاني وضغط `JPEG` (`Median + JPEG Squeeze`)** دقة متينة تتجاوز `85%`.
3. **تدقيق تفاوت الشرائح (`Subgroup Accuracy, TPR & FPR Disparity Gate`):** قياس دقة كل شريحة تشغيلية (`daylight_clean` و`low_light` و`low_contrast` و`sensor_noise` و`partial_occlusion`) مع **`Worst-Group Accuracy`** و**`Macro TPR`** و**`Macro FPR`**، وفرض بوابة إطلاق صارمة ترفض النموذج القياسي (`DISPARITY_ALERT`) وتجيز النموذج المحصّن بالتطبيع لكل صورة والتكثير (`PASS`).

### مصفوفة القرار الهندسي (أواخر 2026): خطوط دفاع المتانة ومراقبة التحيز البصري

| تهديد الإنتاج البصري | خط الدفاع الموصى به (2026) | المقياس الكمي الحاكم | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **انحراف التركز وتبدل الإضاءة وضباب العدسة** | **مراقب انجراف ما قبل الاستدلال (`Laplacian Var` + `PSI` + `Wasserstein` + `Embedding Shift`)** | تباين لابلاس `< 0.45×` أو `PSI > 0.20` يطلق إنذار صيانة كاميرا | إرسال إطارات مشوشة أو مظلمة بصمت إلى قرارات حرجة دون إنذار |
| **الهجمات الخصامية الفيزيائية (`Physical Patch`)** | **التدريب الخصامي بالرقع + التنعيم المكاني `Median/JPEG Squeeze` أو `PatchGuard`** | فجوة هبوط الدقة تحت رقعة `PGD` وتكلفة الكمون على العينة النظيفة | الاعتماد على مرشح `JPEG` وحده دون تدريب محصّن بالرقع والتشوهات |
| **تفاوت الأداء بين بيئات الكاميرات والشرائح** | **التطبيع لكل صورة + التكثير الفوتومتري + بوابة `Worst-Group Accuracy` و`FPR Gap`** | `Worst-Group Acc >= 0.82` و`Acc Gap <= 0.14` و`FPR Gap <= 0.08` | الاكتفاء بالمتوسط العام `Overall Accuracy` الذي يُخفي انهيار شريحة الإضاءة الخافتة |

> **لماذا لا يكفي مرشح الوسيط (`Median Blur`) وحده ضد هجوم الرقعة الخصامية `12×12`؟**
> مرشح الوسيط وضغط `JPEG` يضعفان الترددات الدقيقة عالية التباين التي تعتمد عليها الرقعة الخصامية، لكن الرقعة لا تزال تحتل مساحة متصلة تحجب جزءاً من البنية وتستغل أوزان الشبكة غير المحصّنة؛ لذلك يحقق الجمع بين **التحصين أثناء التدريب (`Patch Inoculation + Per-Image Normalization`)** و**التنظيف قبل الاستدلال (`Median + JPEG Squeeze`)** أعلى استعادة متينة دون تدمير الدقة النظيفة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    CAM["تدفق الكاميرا 48x48 RGB"] --> DRIFT["مراقب الانجراف: Laplacian Var وPSI وWasserstein وتمثيلات CNN"]
    CAM --> PGD["هجوم رقعة فيزيائية 12x12 عبر PyTorch autograd PGD"]
    PGD --> DEF["الدفاع: شبكة GroupNorm محصّنة + Median وJPEG Squeeze"]
    DEF --> BIAS["بوابة تفاوت الشرائح: Worst-Group Acc وTPR وFPR Gap"]
```

### 1. مؤشر استقرار السكان (`PSI`) وتباين لابلاس للتركز

لقياس انجراف توزيع الإضاءة بين المرجع $p_i$ والبث الحي $q_i$ عبر $B=16$ شريحة سطوع، وقياس حدة التركز بتباين مشغل لابلاس $\nabla^2 I$:

$$\text{PSI}(p, q) = \sum_{i=1}^{B} (q_i - p_i)\,\ln\!\left(\frac{q_i}{p_i}\right), \qquad \text{Focus}(I) = \operatorname{Var}\!\left(\nabla^2 I_{\text{gray}}\right)$$

### 2. تحديث الرقعة الخصامية الموضعية (`PGD`) وفجوة التفاوت عبر الشرائح

تُحدَّث الرقعة الموضعية $P$ فقط داخل القناع المكاني $M \in \{0,1\}^{H\times W}$ لتعظيم خسارة الإنتروبيا المتقاطعة مع الإسقاط إلى $[0, 1]$، بينما تُقاس فجوة التحيز بين أفضل وأسوأ شريحة $g \in \mathcal{G}$:

$$P^{(k+1)} = \Pi_{[0,1]}\!\left(P^{(k)} + \alpha \cdot \operatorname{sign}\!\left(\nabla_P \mathcal{L}_{\text{CE}}\bigl(f_\theta((1 - M)\odot x + M \odot P^{(k)}),\, y\bigr)\right)\right)$$

$$\Delta_{\text{Acc}} = \max_{g \in \mathcal{G}} \text{Acc}_g - \min_{g \in \mathcal{G}} \text{Acc}_g, \qquad \Delta_{\text{FPR}} = \max_{g \in \mathcal{G}} \text{FPR}_g - \min_{g \in \mathcal{G}} \text{FPR}_g$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تدهور صامت في الميدان بسبب غبار أو انزياح عدسة الكاميرا** | هبوط مفاجئ في دقة القرار دون تغيّر في شيفرة النموذج | غياب مراقبة تباين لابلاس ومؤشر `PSI` قبل تمرير الإطار للشبكة | إدراج حارس بصري يرفض أو ينبّه عند `focus_ratio < 0.45` أو `PSI > 0.20` |
| **2. اختطاف تصنيف الكاميرا بملصق صغير (`12×12`)** | انخفاض الدقة بأكثر من `30%` عند ظهور رقعة عالية التباين في زاوية الإطار | حساسية فائقة للتدرجات المحلية في شبكات مدربة على صور نظيفة فقط | تدريب محصّن بحقن الرقع مع تصفية `Median + JPEG Squeeze` قبل الاستدلال |
| **3. انحياز خفي ضد الكاميرات منخفضة الإضاءة أو التباين** | `Overall Acc > 75%` بينما تنهار شريحة `low_light` تحت `60%` | الاعتماد على قيم السطوع المطلقة دون تطبيع لكل صورة أو تكثير ضوئي | تطبيق تطبيع محلي لكل صورة (`Per-Image Z-Norm`) وفرض بوابة `Worst-Group Acc` |
| **4. تذبذب التقييم عبر معالجات CPU مختلفة** | تغيّر نتائج الدقة بين تشغيل وآخر عند صغر حجم الدفعة | استخدام `BatchNorm2d` مع دفعات صغيرة وحساب إحصاءات تشغيلية غير مستقرة | استبدال `BatchNorm2d` بطبقات `GroupNorm` مع `CosineAnnealingLR` وتثبيت البذور |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: لوحة مراقبة الانجراف البصري (`Laplacian Focus` و`Illumination PSI`)، وصورة الرقعة الخصامية `12×12` المولدة عبر `PyTorch PGD` مع منحنى استعادة الدفاع، ومخطط تفاوت دقة الشرائح بين النموذج القياسي (`DISPARITY_ALERT`) والمحصّن (`PASS`)، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/vision_robustness_bias_audit.py --out /tmp/sdc_t06_s15.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_robustness_bias_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Hendrycks & Dietterich — Benchmarking Neural Network Robustness to Common Corruptions (`ImageNet-C`)](https://arxiv.org/abs/1903.12261) — المعيار البحثي القياسي لتشوهات التمويه والإضاءة والضوضاء والطقس في الرؤية الحاسوبية.
- [Madry et al. — Towards Deep Learning Models Resistant to Adversarial Attacks (`PGD`)](https://arxiv.org/abs/1706.06083) — الأساس الرياضي للهبوط بالتدرج المسقط (`PGD`) والتدريب الخصامي.
- [Brown et al. — Adversarial Patch](https://arxiv.org/abs/1712.09665) — الورقة المؤسسة للهجمات الفيزيائية بالرقع الموضعية على مصنّفات الرؤية.
- [Buolamwini & Gebru — Gender Shades: Intersectional Accuracy Disparities](https://proceedings.mlr.press/v81/buolamwini18a.html) — الدراسة المرجعية لتدقيق فجوات الدقة ومعدلات الخطأ عبر الشرائح في أنظمة الرؤية.
- [PyTorch Official Tutorials — Adversarial Example Generation](https://pytorch.org/tutorials/beginner/fgsm_tutorial.html) — التطبيق العملي الرسمي لحساب التدرجات على البكسلات عبر `torch.autograd`.
- [SciPy Official Docs — `scipy.stats.wasserstein_distance`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html) — المرجع الرسمي لحساب مسافة فاسرشتاين لرصد انجراف التوزيعات البصرية.

### شروحات فيديو مختارة (YouTube)
- [Stanford University School of Engineering — Lecture 16: Adversarial Examples and Adversarial Training](https://www.youtube.com/watch?v=CIfsB_EYsVI) *(EN — محاضرة أكاديمية متكاملة حول الهجمات الخصامية والتدريب الخصامي في شبكات الرؤية)*.
- [A Data Odyssey — Definitions of Fairness in Machine Learning: Equal Opportunity, Equalized Odds & Disparate Impact](https://www.youtube.com/watch?v=c2_ezuAnCrA) *(EN — تفصيل عملي لمقاييس التفاوت و`TPR`/`FPR` عبر الشرائح)*.
- [Stanford Online — CS231n: Deep Learning for Computer Vision (2025، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN — سلسلة ستانفورد للرؤية الحاسوبية وتقييم متانة النماذج وإخفاقاتها الميدانية)*.

---

[المحطة السابقة: نماذج الرؤية واللغة متعددة الوسائط (VLMs)](../14-multimodal-vision-language-models/README.md) · [المستوى المتقدم](../README.md) · [مشروع المستوى المتقدم](../project-vision-language-or-pose-analysis/README.md) · [المحطة التالية: الاستدلال الطرفي والتحسين](../../level-4-professional/16-edge-inference-and-optimization/README.md)
