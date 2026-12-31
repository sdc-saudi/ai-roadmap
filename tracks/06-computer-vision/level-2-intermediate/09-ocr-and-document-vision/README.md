[المحطة السابقة: التتبع وخطوط معالجة الفيديو](../08-tracking-and-video-pipelines/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نقل التعلّم في الرؤية الحاسوبية](../10-transfer-learning-for-vision/README.md)

---

# المحطة 09 — `OCR and document vision` | التعرف الضوئي على النصوص ورؤية المستندات

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/09-ocr-and-document-vision/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة وتشغيل محلي حتمي بالكامل) |
| **الوقت الواقعي** | **180 دقيقة** (`35 د` هندسة تصحيح المنظور وتفسير فشل الإسقاط الرأسي على الخط العربي المتصل واشتقاق `CTC` + `75 د` مختبر الفاتورة الضريبية ثنائية اللغة `ZATCA` وتصحيح `warpPerspective` وشبكة `Conv+BiGRU+CTCLoss` وتطبيع `CER`/`WER` عبر `rapidfuzz` وبوابة `Pydantic v2` + `45 د` تحدي المتعلّم `# TODO` لبناء مدقق اتساق الفاتورة الضريبية وتطبيع الأرقام الشرقية + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 08 — التتبع وخطوط معالجة الفيديو](../08-tracking-and-video-pipelines/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/document_ocr_parser.py`](examples/document_ocr_parser.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_ocr_document_vision_checkpoint.py`](tests/test_ocr_document_vision_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تنتشر في الشروحات المبسطة مغالطة هندسية قاتلة عند التعامل مع الوثائق العربية: الادعاء بأن **الإسقاط الرأسي للحبر (`Vertical Projection Profile`)** يعزل كل حرف في السطر النصي! هذه الحيلة تعمل فقط على الحروف اللاتينية المنفصلة ذات التباعد الثابت؛ أما **الخط العربي بطبيعته متصل (`Cursive Connected Script`)** تتشابك فيه الحروف على خط الأساس (`فاتورة` و`ضريبية` و`مبسطة`) وتتراكب نقاطه وتشكيلاته عمودياً، فيدمج الإسقاط الرأسي الكلمة أو المقطع المتصل كاملاً في كتلة واحدة ويفشل تقطيع الحروف فشلاً ذريعاً!

تبني هذه المحطة خط رؤية مستندات إنتاجياً ثنائي اللغة (عربي/إنجليزي) لفواتير هيئة الزكاة والضريبة والجمارك (**`ZATCA E-Invoice`** بضريبة القيمة المضافة `15%`) باستخدام **`cv2`** و**`Pillow`** و**`torch`** و**`rapidfuzz`** و**`pydantic` (`v2`)** و**`numpy`** و**`matplotlib`**:
- **تصحيح التشوه المنظوري وتقسيم مناطق التخطيط (`cv2.getPerspectiveTransform` + `warpPerspective`):** التقاط حدود الفاتورة الملتقطة بزاوية مائلة فوق مكتب داكن عبر `findContours` و`approxPolyDP` وترتيب الزوايا الأربع لإسقاطها بدقة خطأ `< 3.5 px`، ثم تقسيمها مورفولوجياً إلى مناطق الترويسة (`header`) وبنود الجدول ورمز الاستجابة (`line_items`) والإجماليات الضريبية (`totals`).
- **الإثبات الكمي لفشل تقطيع الحروف الرأسي على العربية مقابل آلية `CTC` (`Conv+BiGRU+CTCLoss`):** إثبات نجاح الإسقاط الرأسي في عزل رموز `INV-2026-0842` اللاتينية وفشله بأكثر من `40%` في فصل حروف `فاتورة ضريبية مبسطة` (`17` حرفاً)، ثم تدريب شبكة تسلسلية (`CRNN`: التفاف ثنائي الأبعاد يليه `BiGRU` وخسارة `torch.nn.CTCLoss`) تقرأ السطر كاملاً دون أي صناديق حروف مع تفكيك الطي الجشع للرمز الفارغ (`CTC Blank Collapse`).
- **تطبيع `CER` و`WER` عبر `rapidfuzz` وبوابة الاستخلاص المهيكل (`Pydantic v2 ZATCA Gate`):** قياس مسافة ليفنشتاين قبل التطبيع الإملائي العربي وبعده (إزالة التشكيل وتوحيد الألف والهاء/التاء المربوطة والأرقام المشرقية `٠-٩`)، ومقارنة هشاشة `OCR + Regex` ضد الاستخلاص المهيكل المدعوم بمدقق حسابي صارم يرفض تلقائياً أي هلوسة أو خلط رقمي يخرق معادلة الضريبة `15%`!

### مصفوفة القرار الهندسي (أواخر 2026): معماريات فهم المستندات (`Document AI`)

| المعمارية | أفضل حالات الاستخدام | الدقة على الجداول ثنائية اللغة | الكمون والكلفة وملاحظات الإنتاج |
| :--- | :--- | :---: | :--- |
| **مسار مزدوج: نموذج رؤية ولغة مهيكل (`Qwen2.5-VL` / `Gemini`) + بوابة `Pydantic v2`** | **الافتراضي الأول (2026)** للفواتير المتنوعة والعقود والنماذج العربية/الإنجليزية غير الموحدة | **عالية جداً** (يفهم التخطيط ثنائي الاتجاه `RTL/LTR` مباشرة) | `250–900 ms` لكل صفحة؛ **يُلزم دائماً** ببوابة تحقق حسابي حتمية لمنع هلوسة الأرقام |
| **كاشف تخطيط + محرك `CRNN/SVTR` (`PaddleOCR` / `Surya` / `DocTR`)** | استخراج نصوص كثيفة عالية السرعة (`> 50` صفحة/ثانية) لقوالب شبه ثابتة على الحافة أو `CPU` | متوسطة (تحتاج محلل جداول منفصل لربط الخانات) | `< 35 ms` لكل صفحة؛ منخفض الكلفة لكنه حساس لانحراف الأعمدة والتعابير النمطية |
| **تقطيع كلاسيكي بالإسقاط (`Projection Slicing`) + مطابقة قوالب** | عدادات صناعية رقمية من `7` قطع ذات إضاءة وموضع ثابتين تماماً | **تفشل تماماً** على الخط العربي المتصل والجداول الحرة | `< 2 ms`؛ لا تستخدمها أبداً على نصوص طبيعية أو مستندات ممسوحة ضوئياً |

> **متى لا تستخدم نموذج رؤية ولغة (`VLM`) وحده دون بوابة تدقيق حسابي، ومتى لا نحتاجه أصلاً؟**
> لا تدخل مخرجات أي `VLM` أو محرك `OCR` مباشرة إلى نظام محاسبي أو ضريبي دون مخطط `Pydantic` يفحص الرقم الضريبي المكون من `15` خانة وتطابق `Subtotal × 0.15 == VAT`؛ وإذا كانت مدخلاتك ملفات `PDF` رقمية أصلية تحتوي طبقة نصية نظيفة أو ترميز `ZATCA XML/TLV` مدمجاً في رمز `QR`، فاستخرج البيانات البرمجية مباشرة ولا تهدر موارد `GPU` على تحويلها إلى صور!

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    CAM["صورة فاتورة ZATCA مائلة"] --> HOMO["تصحيح المنظور في cv2<br/>getPerspectiveTransform ثم warpPerspective"]
    HOMO --> LAY["تقسيم مناطق التخطيط<br/>الترويسة والبنود والإجماليات"]
    LAY --> CRNN["مميز الأسطر التسلسلي<br/>Conv2d ثم BiGRU ثم تفكيك CTC"]
    LAY --> VLM["استخلاص مهيكل ثنائي اللغة"]
    CRNN --> GATE["بوابة Pydantic v2 الضريبية<br/>فحص الرقم الضريبي ومعادلة 15% VAT"]
    VLM --> GATE
```

### 1. تحويل الهوموغرافيا المنظوري (`Projective Homography`)

لإسقاط زوايا الوثيقة الأربع المكتشفة $(x_i, y_i)$ في صورة الكاميرا إلى مستطيل الفاتورة المعياري $(x'_i, y'_i)$ نحل مصفوفة الإسقاط $H \in \mathbb{R}^{3 \times 3}$ ذات ثماني درجات حرية من أربعة أزواج نقاط غير متسامتة:

$$\begin{bmatrix} w_i x'_i \\ w_i y'_i \\ w_i \end{bmatrix} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & 1 \end{bmatrix} \begin{bmatrix} x_i \\ y_i \\ 1 \end{bmatrix}$$

### 2. الاحتمال الهامشي في `CTC` ومقاييس خطأ الحروف والكلمات (`CER` و`WER`)

تتجاوز طبقة **التصنيف الزمني الاتصالي (`CTC` — Graves et al. 2006)** الحاجة إلى تقطيع الحروف المتصلة عبر جمع احتمالات كل المسارات الزمنية $\pi \in \mathcal{B}^{-1}(y)$ التي تؤول إلى النص الهدف $y$ بعد دمج التكرارات المتجاورة وحذف الرمز الفارغ $\epsilon$ (`<blank>`):

$$P(y \mid \mathbf{X}) = \sum_{\pi \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T} p_t(\pi_t \mid \mathbf{X}), \qquad \mathcal{L}_{\text{CTC}} = -\log P(y \mid \mathbf{X})$$

ونقيس جودة النص المستخرج بدلالة مسافة التحرير لليفنشتاين (`Insertions` $I$ و`Deletions` $D$ و`Substitutions` $S$) على مستوى الحروف (`CER`) والكلمات (`WER`):

$$\text{CER} = \frac{S_c + D_c + I_c}{N_c}, \qquad \text{WER} = \frac{S_w + D_w + I_w}{N_w}$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار تقطيع الكلمات العربية المتصلة** | خروج مقاطع مشوهة أو اندماج `3–6` حروف في رمز واحد | الاعتماد على الإسقاط الرأسي للأعمدة لعزل الحروف مفردة | الانتقال إلى تمييز السطر الكامل عبر `CRNN + CTC` أو نماذج الرؤية واللغة للمستندات |
| **2. تضخم `CER` العربي رغم صحة القراءة الدلالية** | ظهور `CER > 25%` بسبب التشكيل أو فرق `أ/ا` و`١٣٨٠/1380` | مقارنة السلاسل الخام دون تطبيع يونيكود والكتابات العربية والأرقام المشرقية | تطبيق `normalize_arabic_for_ocr_eval` (`NFKC` وحذف الحركات وتوحيد الألف والأرقام) قبل التقييم |
| **3. دمج رقمين متماثلين متجاورين مثل `1200` إلى `120`** | ضياع الأصفار أو الحروف المكررة في مخرجات مفكك التسلسل | حذف الرمز الفارغ `<blank>` قبل طي الرموز المتطابقة المتتالية في `CTC` | تطبيق طي التكرارات المتتالية أولاً ثم حذف `<blank>` تماماً كما يفرضه المؤثر $\mathcal{B}(\pi)$ |
| **4. تمرير فاتورة بمجموع خاطئ إلى النظام المالي** | قبول `TOTAL = 1880.00` بدلاً من `1380.00` بصمت عند خلط `3` و`8` | الاكتفاء بتعابير `Regex` الشكلية دون التحقق من المعادلة المحاسبية | فرض مخطط `Pydantic v2` يتحقق آلياً من `sum(items) == subtotal` و`subtotal * 0.15 == vat` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: الفاتورة الملتقطة بزاوية منظورية مائلة بجانب الفاتورة المصححة هندسياً مع صناديق مناطق التخطيط الثلاث، والمقارنة البصرية المباشرة لنجاح التقطيع الرأسي على الكود اللاتيني مقابل فشله على السطر العربي المتصل، ومخطط مقارنة `CER` الخام والمطبّع وخسارة `CTC` ودقة بوابة `ZATCA Pydantic v2`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/document_ocr_parser.py --out /tmp/sdc_t06_s09.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_ocr_document_vision_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Shi et al. — An End-to-End Trainable Neural Network for Image-Based Sequence Recognition (`CRNN`)](https://arxiv.org/abs/1507.05717) — المعمارية القياسية التي تدمج ميزات الالتفاف ثنائي الأبعاد مع الشبكات التكرارية ثنائية الاتجاه وفك تشفير `CTC`.
- [Graves et al. — Connectionist Temporal Classification (`CTC` ICML Paper)](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — الورقة التأسيسية لتدريب نماذج التسلسل دون محاذاة مسبقة على مستوى الحرف.
- [PyTorch Official Docs — `torch.nn.CTCLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html) — التوثيق الرسمي لحساب خسارة `CTC` ومتطلبات أبعاد الموترات `(T, N, C)`.
- [OpenCV Official Tutorial — Geometric Transformations (`getPerspectiveTransform` & `warpPerspective`)](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_geometric_transformations/py_geometric_transformations.markdown) — شرح عملي لتصحيح المنظور والتحويلات الهندسية في `OpenCV`.
- [RapidFuzz Official Repository (`rapidfuzz/RapidFuzz`)](https://github.com/rapidfuzz/RapidFuzz) — محرك حساب مسافة التحرير لليفنشتاين عالي الأداء لمقاييس `CER` و`WER`.
- [ZATCA Official Portal — E-Invoicing (`Fatoora`) Standards](https://zatca.gov.sa/en/E-Invoicing/Pages/default.aspx) — المتطلبات الرسمية للفوترة الإلكترونية السعودية وحقول ضريبة القيمة المضافة.

### شروحات فيديو مختارة (YouTube)
- [DataMListic — Connectionist Temporal Classification (CTC) Explained](https://www.youtube.com/watch?v=jDPl1QJGLpE) *(EN — شرح رياضي وبصري واضح لآلية عمل CTC وطي الرمز الفارغ دون تقطيع الحروف)*.
- [Core Concept Learning — Document AI and OCR Explained: How AI Reads Invoices and Forms](https://www.youtube.com/watch?v=jzGmQ5IIwaI) *(EN — تحليل معماري لانتقال أنظمة قراءة الفواتير من OCR التقليدي إلى نماذج الرؤية واللغة المهيكلة)*.
- [Umar Jamil — Coding a Vision-Language Model from Scratch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN — بناء نموذج رؤية ولغة متكامل في PyTorch لفهم الصور والمستندات)*.

---

[المحطة السابقة: التتبع وخطوط معالجة الفيديو](../08-tracking-and-video-pipelines/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نقل التعلّم في الرؤية الحاسوبية](../10-transfer-learning-for-vision/README.md)
