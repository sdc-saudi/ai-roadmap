[المحطة السابقة: مشروع المستوى المبتدئ](../../level-1-beginner/project-train-compare-basic-neural-nets/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: معماريات الشبكات الالتفافية](../07-cnn-architectures/README.md)

---

# المحطة 06 — `Regularization and normalization` | التنظيم والتطبيع (Regularization & Normalization)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/06-regularization-and-normalization/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` معادلات `BatchNorm` و`LayerNorm` و`RMSNorm` ويعقوبي المسار المتبقي + `45 د` مختبر انتشار الإشارة بعمق `12` طبقة ومطابقة `RMSNorm` ومآزق `BatchNorm1d` + `35 د` تجربة `Dropout + AdamW` وتحدي `# TODO` + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [مشروع المستوى المبتدئ — تدريب ومقارنة شبكات عصبية أساسية](../../level-1-beginner/project-train-compare-basic-neural-nets/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/reg_and_norm_lab.py`](examples/reg_and_norm_lab.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_reg_norm_checkpoint.py`](tests/test_reg_norm_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

عند تعميق الشبكات العصبية إلى عشرات الطبقات، ينهار تدفق التدرجات سريعاً في الشبكات المسطحة غير المطبّعة (`Unnormalized Plain MLP`)، بينما تفرض خيارات التطبيع التقليدية مثل `BatchNorm1d` اقتراناً خفياً بين عينات الدفعة الواحدة ينفجر في الإنتاج عند الاستدلال المفرد أو الدفعات غير المتجانسة أو التسلسلات متغيرة الطول. وفي المقابل، فإن تطبيق `Weight Decay` على معاملات التطبيع والانحياز يفسد المقياس المتعلم للطبقة، وتجاهل `Dropout` يفتح الباب لحفظ الميزات الضوضائية.

يبني هذا المختبر الحقيقي باستخدام `PyTorch` أربعة إثباتات هندسية قابلة للقياس:
- **انتشار الإشارة والتدرج عبر شبكة بعمق `12` طبقة (`DeepSignalNet`):** مقارنة كمية بين شبكة `Plain` غير مطبّعة (انهيار حاد لمعيار التدرج نحو الطبقة الأولى) وبين كتلة `Post-Norm Residual` وكتلة **`Pre-Norm Residual (nn.RMSNorm)`** التي تحافظ على اتزان معايير التدرج عبر جميع الطبقات.
- **اشتقاق `RMSNorm` يدوياً ومطابقته مع `torch.nn.RMSNorm`:** تنفيذ `ManualRMSNorm` والتحقق من تطابق المخرجات وتدرجات `dx` و`dgamma` بهامش خطأ `< 1e-6`.
- **المقارنة التجريبية لمآزق `nn.BatchNorm1d` مقابل `nn.RMSNorm` و`nn.LayerNorm`:** إثبات عملي لثلاثة أعطال حقيقية: (1) انهيار `BatchNorm1d` بخطأ `ValueError` عند `batch_size=1` في وضع `.train()`، (2) انزياح حاد بين `.train()` و`.eval()` واقتران عبر العينات على الدفعات غير المتجانسة (`Non-IID`)، (3) **تسرّب إحصاءات رموز الحشو `<PAD>`** إلى الرموز الحقيقية عند تغيّر طول الحشو، بينما يبقى `RMSNorm` و`LayerNorm` مستقلين تماماً عن الدفعة (`diff < 1e-6`).
- **تجربة التعميم (`Dropout` + `AdamW` مع اضمحلال وزن مفصول):** استثناء معاملات التطبيع والانحياز من `weight_decay` وإثبات خفض خسارة التحقق وفجوة التعميم ومعيار الأوزان على بيانات جدولية ضوضائية.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **المحولات والشبكات الحديثة العميقة** | **`Pre-Norm + nn.RMSNorm`** | استخدم `nn.LayerNorm` عند الحاجة الصريحة لتوسيط المتوسط (طرح $\mu$) في مهام حساسة للإزاحة | وضع التطبيع في مسار `Post-Norm` عميق دون تسخين دقيق لمعدل التعلّم |
| **الشبكات الالتفافية (`CNN`) بدفعات صغيرة** | **`nn.GroupNorm`** (مستقل عن حجم الدفعة) | استخدم `nn.BatchNorm2d` فقط مع دفعات كبيرة متجانسة (`batch_size >= 32`) أو `SyncBatchNorm` الموزّع | تشغيل `BatchNorm` على دفعات بحجم `1` إلى `4` في الكشف أو التجزئة |
| **التسلسلات متغيرة الطول والنصوص** | **`nn.RMSNorm` أو `nn.LayerNorm` على بُعد الميزات `D`** | لا بديل يعتمد على إحصاءات الدفعة هنا | تمرير تسلسلات محشوة برموز `<PAD>` إلى `BatchNorm1d` مما يلوّث التطبيع |
| **التنظيم وتقليل فرط التخصيص** | **`AdamW` مفصول (للأوزان ثنائية البعد فأكثر فقط) + `Dropout`** | خفّض `Dropout` إلى `0.0` في التدريب المسبق الضخم (`Pretraining`) ذي البيانات الهائلة | تطبيق `weight_decay` على أوزان `gamma` و`bias` أو ترك `Dropout` مفعلاً وقت التقييم |

> **متى لا تستخدم `BatchNorm`؟**
> 1. **عندما يكون حجم الدفعة صغيراً جداً (`<= 4`) أو `batch_size = 1` في التدريب:** تتشوّه تقديرات التباين أو يرفع `PyTorch` خطأ `ValueError` مباشرة.
> 2. **في التسلسلات متغيرة الطول والنصوص والصوت:** يدمج `BatchNorm1d` إحصاءات مواقع `<PAD>` مع الرموز الحقيقية فيغيّر تمثيل الجملة نفسها لمجرد تغيّر طول أطول جملة في الدفعة.
> 3. **في التعلّم التعزيزي أو البيانات غير المستقلة (`Non-IID` / `Streaming`):** تنهار الإحصاءات الجارية (`running_mean` و`running_var`) وتتسع الفجوة بين وضع `.train()` ووضع `.eval()`.
> 4. **في المحولات (`Transformers`) ونماذج التوليد الحديثة:** يتفوق `Pre-Norm + RMSNorm` في الاستقرار الحسابي والسرعة (بدون حساب المتوسط) مع استقلالية تامة لكل رمز وعينة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    X["Input x_l"] --> PRE["Pre-Norm: RMSNorm(x_l)"]
    PRE --> F["Sub-layer F_l (Linear + GELU)"]
    X -- "Identity Highway (+ I Jacobian)" --> ADD["x_{l+1} = x_l + F_l(RMSNorm(x_l))"]
    F --> ADD
    ADD --> COMP{"Contrast"}
    COMP -- "Plain MLP" --> COL["Product of Jacobians -> Collapse"]
    COMP -- "Post-Norm" --> ATT["Norm on Trunk -> Early Layer Imbalance"]
```

### 1. مقارنة صيغ `BatchNorm` و`LayerNorm` و`RMSNorm`

يطبع **`BatchNorm`** كل قناة $j$ عبر عينات الدفعة $\mathcal{B}$ (مما يربط كل عينة بباقي عينات الدفعة):

$$\text{BN}(x)_{b,j} = \gamma_j \, \frac{x_{b,j} - \mu_{\mathcal{B},j}}{\sqrt{\sigma_{\mathcal{B},j}^2 + \epsilon}} + \beta_j$$

بينما يطبّع **`LayerNorm`** كل عينة مستقلة عبر بُعد الميزات $d$:

$$\text{LN}(x)_i = \gamma_i \, \frac{x_i - \mu_x}{\sqrt{\sigma_x^2 + \epsilon}} + \beta_i, \quad \mu_x = \frac{1}{d}\sum_{k=1}^{d} x_k, \quad \sigma_x^2 = \frac{1}{d}\sum_{k=1}^{d}(x_k - \mu_x)^2$$

ويبسّط **`RMSNorm`** العملية بإزالة طرح المتوسط والانحياز $\beta$ والاكتفاء بتثبيت جذر متوسط المربعات (`Root Mean Square`) فقط:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma$$

### 2. يعقوبي الكتلة المتبقية `Pre-Norm` (`Residual Jacobian`)

في كتلة **`Pre-Norm Residual`** يبقى المسار الرئيسي $x_l \to x_{l+1}$ هوية نقية دون أي تطبيع يعترض الطريق السريع للتدرج:

$$x_{l+1} = x_l + F_l\!\left(\text{RMSNorm}(x_l)\right) \implies \frac{\partial x_{l+1}}{\partial x_l} = I + \frac{\partial F_l\!\left(\text{RMSNorm}(x_l)\right)}{\partial x_l}$$

بفضل حد الهوية $I$ داخل مصفوفة يعقوبي كل طبقة، يصل التدرج من دالة الخسارة إلى الطبقة الأولى مباشرة دون تضاؤل أسي، خلافاً للشبكة المسطحة التي تضرب $L$ مصفوفات متتالية أو `Post-Norm` الذي يمرّر المسار المتبقي نفسه عبر طبقة تطبيع في كل خطوة.

---

## 3. أعطال التطبيع والتنظيم الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تمرير دفعة بحجم `1` إلى `BatchNorm1d.train()`** | استثناء فوري `ValueError: Expected more than 1 value per channel` | استحالة حساب تباين الدفعة من عينة وحيدة | التحول إلى `nn.RMSNorm` أو `nn.LayerNorm` أو `nn.GroupNorm` أو ضبط `drop_last=True` في التدريب |
| **2. تسرّب إحصاءات `<PAD>` في التسلسلات** | تغيّر تمثيلات الرموز الحقيقية عند تغيّر طول الدفعة | استخدام `BatchNorm1d` على `(B, D, T)` فتدخل أصفار الحشو في $\mu_{\mathcal{B}}$ و$\sigma_{\mathcal{B}}^2$ | استخدام `nn.RMSNorm` أو `nn.LayerNorm` على البُعد الأخير `D` فقط |
| **3. تدهور الدقة عند التبديل من `.train()` إلى `.eval()`** | قفزة مفاجئة في خسارة التحقق رغم تحسن التدريب | انزياح `Non-IID` بين إحصاءات الدفعة والمتوسطات الجارية في `BatchNorm` | استبدال `BatchNorm` بطبقة `RMSNorm/GroupNorm` أو خلط الدفعات جيداً وضبط `momentum` |
| **4. تطبيق `Weight Decay` على معاملات التطبيع** | تباطؤ التقارب وانكماش أوزان `gamma` نحو الصفر | تمرير `model.parameters()` ككتلة واحدة إلى `AdamW` | فصل مجموعات المعاملات وتطبيق `weight_decay=0.0` على المعاملات أحادية البعد (`ndim < 2`) |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** أعلى الصفحة) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: ملف معايير التدرج عبر `12` طبقة (`Plain` مقابل `Post-Norm` مقابل `Pre-Norm RMSNorm`)، وحساسية `BatchNorm1d` للانزياح وتسرّب `<PAD>` مقارنة بثبات `RMSNorm` و`LayerNorm`، ومنحنى `Dropout + AdamW`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/reg_and_norm_lab.py --out /tmp/sdc_t03_s06.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_reg_norm_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch Documentation — torch.nn.RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html) — التوثيق الرسمي لطبقة `RMSNorm` ومعاملاتها الحسابية في `PyTorch 2.x`.
- [PyTorch Documentation — torch.nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) — التوثيق الرسمي لتطبيع الطبقة واستقلاليته التامة عن حجم الدفعة.
- [PyTorch Documentation — torch.nn.BatchNorm1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html) — تفاصيل المتوسطات الجارية وسلوك التدريب مقابل التقييم في `BatchNorm1d`.
- [Zhang & Sennrich — Root Mean Square Layer Normalization (RMSNorm)](https://arxiv.org/abs/1910.07467) — الورقة البحثية المقدمة لطبقة `RMSNorm` وإثبات كفاءتها الحسابية وثباتها.
- [Xiong et al. — On Layer Normalization in the Transformer Architecture (Pre-LN vs Post-LN)](https://arxiv.org/abs/2002.04745) — التحليل النظري والتجريبي لتفوق `Pre-Norm` على `Post-Norm` في استقرار التدرجات عبر العمق.
- [Ioffe & Szegedy — Batch Normalization](https://arxiv.org/abs/1502.03167) — الورقة التأسيسية لتطبيع الدفعات.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — Regularization: Ridge (L2) Regression](https://www.youtube.com/watch?v=Q81RR3yKn30) *(EN — الحدس الإحصائي لتنظيم الأوزان وتقليل فرط التخصيص وتحسين التعميم)*.
- [freeCodeCamp.org — PyTorch for Deep Learning (Full Course)](https://www.youtube.com/watch?v=V_xro1bcAuA) *(EN — تطبيق طبقات التطبيع والتنظيم داخل نماذج `PyTorch`)*.

---

[المحطة السابقة: مشروع المستوى المبتدئ](../../level-1-beginner/project-train-compare-basic-neural-nets/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: معماريات الشبكات الالتفافية](../07-cnn-architectures/README.md)
