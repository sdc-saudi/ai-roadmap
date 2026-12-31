[المحطة السابقة: المعماريات التوليدية](../11-generative-architectures/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التدريب الموزع والدقة المختلطة](../13-distributed-and-mixed-precision-training/README.md)

---

# المحطة 12 — `Representation and Contrastive Learning` | تعلّم التمثيلات والتعلّم التبايني (`InfoNCE` و`SigLIP`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/12-representation-and-contrastive-learning/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` معادلات `InfoNCE` المتناظرة و`SigLIP` والرتبة الفعالة عبر `SVD` + `50 د` بناء `ContrastiveEncoder` وتدريب `InfoNCE` و`SigLIP` وتدقيق الانهيار التمثيلي + `45 د` تجميد المُشفّر وبناء `Linear Probe` وإتمام `# TODO` + `35 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 11 — المعماريات التوليدية](../11-generative-architectures/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/contrastive_infonce.py`](examples/contrastive_infonce.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_contrastive_learning_checkpoint.py`](tests/test_contrastive_learning_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يُمكّن **تعلّم التمثيلات الذاتي الإشراف والتعلّم التبايني (`Self-Supervised & Contrastive Representation Learning`)** الشبكات العميقة من استخلاص فضاءات متجهية غنية دون تسميات يدوية باهظة عبر فرض ثبات التمثيل أمام التحويلات السطحية والتشويش (`View Invariance`) مع إبعاد العينات المختلفة على سطح كرة الوحدة. في مشهد عام `2026`، تجاوزت الممارسة الإنتاجية الصيغة الكلاسيكية لنموذج `CLIP` ذات التطبيع العالمي (`Global Batch Softmax`) نحو **خسارة `SigLIP` الزوجية (`Sigmoid Pairwise Loss`)** التي تفك الارتباط بحجم الدفعة العالمية لتسهيل التدريب الموزع، بينما تهيمن معماريات غير تباينية مثل **`DINOv2`** (التقطير الذاتي بدون عينات سلبية مع تنظيم `KoLeo`) و**`I-JEPA`** (التنبؤ بالتمثيلات الكامنة للمناطق المقنّعة) على تعلّم التمثيلات البصرية الذاتية.

ينفّذ هذا المختبر في `PyTorch` ثلاثة إثباتات عملية حقيقية على بيانات إشارات متعددة العناقيد مشوّشة بأبعاد تشويش عالية التباين:
- **خسارة `InfoNCE / NT-Xent` المتناظرة الحقيقية مقابل `SigLIP`:** إثبات التناظر الدقيق $\mathcal{L}_{\text{sym}}(Z_1, Z_2) = \mathcal{L}_{\text{sym}}(Z_2, Z_1)$ بدقة `< 1e-6` (وإظهار عدم تناظر الصيغة أحادية الاتجاه)، مع تدريب مشفّرين فعليين عبر `InfoNCE` و`SigLIP` (بمقياس `t` وانحياز `b` قابلين للتعلّم).
- **تدقيق انهيار التمثيل (`Representation Collapse Audit`):** حساب **الرتبة الفعالة للتضمين عبر `SVD`** ($\operatorname{erank}(Z) = \exp(H(\tilde{\sigma}))$) والانحراف المعياري لكل بُعد، ومقارنة مشفّر `Naive-MSE` منهار (`erank ~ 1.1` و`std < 0.001`) بمشفّري `InfoNCE` و`SigLIP` الصحيَّين (`erank >= 5.0` و`std > 0.18`).
- **مسبار خطي مُجمّد (`Frozen Linear Probe`) مقابل المشفّر العشوائي والضبط الكامل:** تجميد المُشفّر الأساسي الذاتي الإشراف (`requires_grad=False`) وتدريب طبقة خطية وحيدة على `4` عينات موسومة فقط لكل فئة، لإثبات تفوق `InfoNCE` و`SigLIP` (`>= 85–99%`) بفارق حاسم على المشفّر العشوائي المجمّد (`~21%`) وعلى المشفّر المنهار (`~31%`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **محاذاة الصور والنصوص أو الوسائط المتعددة على دفعات ضخمة** | **`SigLIP` (خسارة سيغمويد زوجية مع تهيئة انحياز سالب قوي مثل $b_0 \in [-10, -6]$)** | استخدم **`Symmetric InfoNCE`** على دفعات متوسطة ومنضبطة حيث تتوافر أزواج سلبية عالية التنوع | استخدام `InfoNCE` أحادي الاتجاه مع افتراض تناظره أو نسيان تطبيع `L2` |
| **تعلّم تمثيلات بصرية ذاتية الإشراف (`Vision SSL`)** | **`DINOv2` (تقطير ذاتي + `KoLeo`) أو `I-JEPA` (تنبؤ كامن بدون عينات سلبية)** | استخدم `SimCLR / InfoNCE` فقط كخط أساس تعليمي أو عند محدودية البنية التحتية | الاعتماد على `MSE` إيجابي فقط دون عينات سلبية أو `Stop-Gradient` (انهيار فوري) |
| **التكيّف مع بيانات لاحقة شحيحة التسميات (`Few-Shot`)** | **تجميد المُشفّر الأساسي (`Frozen Backbone`) + `Linear Probe` على مخرج المُشفّر الأساسي (بعد إسقاط رأس الإسقاط)** | افتح أوزان الشبكة للضبط الدقيق الكامل (`Full Fine-Tuning`) عند توفر آلاف التسميات المتنوعة | تدريب مسبار فوق مخرج رأس الإسقاط `Projector` بدلاً من مخرج المُشفّر الأساسي `Backbone` |

> **متى يضر التعلّم التبايني (`Negative-Pair False Negatives / Small Batch`)؟**
> 1. **السلبية الكاذبة (`False Negatives`):** عندما يحتوي المجال على عدد محدود من الفئات أو الكثير من العينات المتشابهة دلالياً، فإن اعتبار كل عينات الدفعة الأخرى «سلبية» يدفع عينات من الفئة نفسها بعيداً عن بعضها ويكسر العناقيد الدلالية.
> 2. **الدفعات الصغيرة جداً (`Small Batch Sizes`) في `InfoNCE`:** تقلل تنوع العينات السلبية الصعبة فتسمح للمشفّر بحل مهمة التمييز بحيل سطحية دون تعلّم تمثيل عام، وهنا تتفوق البدائل غير التباينية (`DINOv2 / I-JEPA`) أو `SigLIP` المعدّل.
> 3. **التحويلات المدمرة للدلالة (`Semantic-Breaking Augmentations`):** إذا غيّرت عملية توليد النظائر المعنى الحقيقي للعينة (مثل قلب رقم `6` ليصبح `9` أو تشويه ميزات طبية حاسمة)، فسيتعلم المشفّر تجاهل الإشارة المطلوبة نفسها.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    X["Raw Input x"] --> V1["Augmentation 1 -> v1"]
    X --> V2["Augmentation 2 -> v2"]
    V1 --> B1["Shared Backbone h1 = f(v1)"]
    V2 --> B2["Shared Backbone h2 = f(v2)"]
    B1 --> P1["Projector + L2 Norm -> u"]
    B2 --> P2["Projector + L2 Norm -> v"]
    P1 --> LOSS["Symmetric InfoNCE / SigLIP<br/>+ SVD Effective Rank Audit"]
    P2 --> LOSS
    B1 -. "Freeze Backbone<br/>Discard Projector" .-> LP["Linear Probe<br/>Scarce Downstream Labels"]
```

### 1. خسارة `InfoNCE / NT-Xent` المتناظرة الحقيقية

بعد تطبيع مخرجات رأس الإسقاط إلى كرة الوحدة ($u_i = \frac{z_{1,i}}{\|z_{1,i}\|_2}$ و$v_j = \frac{z_{2,j}}{\|z_{2,j}\|_2}$)، تُعرّف الخسارة أحادية الاتجاه $\mathcal{L}_{1 \to 2}$ بعامل الحرارة $\tau > 0$ ثم تُناظر صراحةً في الاتجاهين لضمان $\mathcal{L}_{\text{sym}}(Z_1, Z_2) = \mathcal{L}_{\text{sym}}(Z_2, Z_1)$:

$$\mathcal{L}_{1 \to 2} = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{\exp\!\left(u_i^\top v_i / \tau\right)}{\sum_{j=1}^{B} \exp\!\left(u_i^\top v_j / \tau\right)}, \qquad \mathcal{L}_{\text{sym}} = \frac{1}{2}\!\left(\mathcal{L}_{1 \to 2} + \mathcal{L}_{2 \to 1}\right)$$

### 2. خسارة سيغمويد الزوجية (`SigLIP`) لفك الاقتران بالدفعة العالمية

تستبدل `SigLIP` دالة `Softmax` عبر كامل الدفعة بتصنيف ثنائي مستقل لكل زوج $(i, j)$ باستخدام علامة $z_{ij} = +1$ للأزواج المتطابقة ($i = j$) و$z_{ij} = -1$ للأزواج السلبية ($i \neq j$) مع مقياس درجة حرارة متعلّم $t = e^{\log t}$ وانحياز سالب $b$:

$$\mathcal{L}_{\text{SigLIP}} = -\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B} \log \sigma\!\left(z_{ij}\left(t \cdot u_i^\top v_j + b\right)\right) = \frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B}\operatorname{softplus}\!\left(-z_{ij}\left(t \cdot u_i^\top v_j + b\right)\right)$$

تهيئة الانحياز بقيمة سالبة مناسبة (مثل $b_0 = -6$) أمر حاسم رياضياً لأن عدد الأزواج السلبية ($B^2 - B$) يفوق الأزواج الموجبة ($B$) بكثير؛ فبدون انحياز سالب تطغى تدرجات الأزواج السلبية على التدريب في الحقب الأولى.

### 3. تشخيص انهيار التمثيل عبر الرتبة الفعالة (`SVD Effective Rank`)

لمصفوفة التضمينات $Z \in \mathbb{R}^{N \times d}$ ذات القيم المفردة $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_d \ge 0$، نطبّع الطيف المفرد إلى توزيع احتمالي $\tilde{\sigma}_k = \frac{\sigma_k}{\sum_{j=1}^{d} \sigma_j}$ ونحسب **الرتبة الفعالة (`Effective Rank`)**:

$$H(\tilde{\sigma}) = -\sum_{k=1}^{d} \tilde{\sigma}_k \log \tilde{\sigma}_k, \qquad \operatorname{erank}(Z) = \exp\!\left(H(\tilde{\sigma})\right) \in [1, d]$$

في حالة **انهيار التمثيل التام** ($z_i \approx c$) تتركز الطاقة كلها في القيمة المفردة الأولى فتهبط $\operatorname{erank}(Z) \to 1.0$ ويهبط الانحراف المعياري للأبعاد نحو الصفر، بينما يمتلك التمثيل الصحي رتبة فعالة مرتفعة وتبايناً متوازناً عبر الأبعاد.

---

## 3. أعطال التعلّم التبايني الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. الانهيار الصامت (`Representation Collapse`)** | هبوط خسارة الأزواج الموجبة قرب الصفر وفشل `Linear Probe` | غياب التنافر السالب أو التقطير غير المتماثل (`Stop-Gradient`) | مراقبة `effective_rank` و`dim_std` وتفعيل `Symmetric InfoNCE / SigLIP / DINOv2` |
| **2. استخدام `InfoNCE` أحادي الاتجاه بالخطأ** | تفاوت قيمة الخسارة عند عكس الوسيطين $(Z_1, Z_2)$ وتدريب غير متوازن | إغفال حساب الخسارة العكسية $\mathcal{L}_{2 \to 1}$ وأخذ المتوسط | اعتماد `0.5 * (L_{1->2} + L_{2->1})` واختبار التناظر بدقة `< 1e-6` |
| **3. تهيئة `SigLIP` بانحياز قريب من الصفر ($b_0 \approx 0$)** | انفجار خسارة الأزواج السلبية وتفكك العناقيد في `Linear Probe` | هيمنة $B^2 - B$ زوجاً سالباً على التدرج المبكر | تهيئة $b_0$ بقيمة سالبة مناسبة (مثل `-6.0` إلى `-10.0`) مع `log_t` متعلّم |
| **4. تشغيل `Linear Probe` على مخرج `Projector` لا `Backbone`** | تراجع الدقة اللاحقة رغم جودة التدريب التبايني | رأس الإسقاط يطرح معلومات مفيدة لتحقيق ثبات التحويلات | تجميد `encoder.backbone` وتدريب المسبار على مخرجه مباشرةً |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: منحنيات خسارة `Symmetric InfoNCE` مقابل `SigLIP`، وطيف القيم المفردة `SVD` المقارِن بين التمثيل الصحي والتمثيل المنهار، ومخطط دقة `Frozen Linear Probe` مقابل المشفّر العشوائي والضبط الكامل، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/contrastive_infonce.py --out /tmp/sdc_t03_s12.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_contrastive_learning_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Chen et al. — SimCLR: A Simple Framework for Contrastive Learning](https://arxiv.org/abs/2002.05709) — الورقة المرجعية لخسارة `NT-Xent / InfoNCE` ودور رأس الإسقاط غير الخطي.
- [Radford et al. — CLIP: Learning Transferable Visual Models](https://arxiv.org/abs/2103.00020) — التعلّم التبايني المتناظر بين الصور والنصوص والتصنيف الصفري (`Zero-Shot`).
- [Zhai et al. — SigLIP: Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343) — خسارة سيغمويد الزوجية لفك اقتران الدفعة العالمية وتوسيع التدريب.
- [Wang & Isola — Understanding Contrastive Representation Learning through Alignment and Uniformity](https://arxiv.org/abs/2005.10242) — تحليل هندسي لمقياسي المحاذاة والانتظام على سطح كرة الوحدة.
- [Oquab et al. — DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) — التعلّم الذاتي الإشراف غير التبايني لإنتاج تمثيلات بصرية عامة عالية الجودة.
- [Assran et al. — I-JEPA: Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) — بنية التنبؤ في الفضاء الكامن كبديل معاصر للتعلّم التبايني.

### شروحات فيديو مختارة (YouTube)
- [Deepia — Contrastive Learning with SimCLR | Deep Learning Animated](https://www.youtube.com/watch?v=UqJauYELn6c) *(EN — شرح بصري متحرك للتعلّم التبايني والأزواج الموجبة والسالبة ومنع الانهيار)*.
- [StatQuest — Cosine Similarity, Clearly Explained](https://www.youtube.com/watch?v=e9U0QAFbfLI) *(EN — حدس التشابه الجيبي وتطبيع `L2` على كرة الوحدة)*.
- [Umar Jamil — Coding a Vision-Language Model from Scratch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN — تنفيذ مشفّر `SigLIP` وربط التمثيلات البصرية واللغوية من الصفر في `PyTorch`)*.

---

[المحطة السابقة: المعماريات التوليدية](../11-generative-architectures/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التدريب الموزع والدقة المختلطة](../13-distributed-and-mixed-precision-training/README.md)
