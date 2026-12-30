[المحطة السابقة: محاذاة ما بعد التدريب والتقطير](../14b-post-training-alignment-and-distillation/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع المستوى المتقدم](../project-fine-tune-benchmark-advanced-model/README.md)

---

# المحطة 15 — `Debugging and Interpretability` | تشخيص الأخطاء وقابلية التفسير العميقة (`Hooks` و`IG` و`SAE`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/15-debugging-and-interpretability/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` بروتوكول `Overfit-One-Batch` وخطافات `PyTorch` ومعادلات `Integrated Gradients` و`SAE` + `40 د` تشغيل الخطافات لالتقاط موت `ReLU` وانفجار التدرج و`NaN` + `35 د` إثبات مسلمة الاكتمال لخوارزمية `IG` وتدريب `SAE` وإتمام `# TODO` + `30 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 14b — محاذاة ما بعد التدريب والتقطير](../14b-post-training-alignment-and-distillation/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/dl_diagnostics_and_saliency.py`](examples/dl_diagnostics_and_saliency.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_dl_debugging_interp_checkpoint.py`](tests/test_dl_debugging_interp_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تُعدّ الأخطاء الصامتة (`Silent Failures`) أخطر تحدٍّ في هندسة التعلّم العميق؛ إذ قد يعمل سكريبت التدريب ساعات دون أي استثناء برمجي بينما يعاني النموذج من موت طبقات `ReLU` أو انفجار تدرجات غير مرصود أو اعتمادٍ على ميزات ضوضائية زائفة (`Shortcut Learning`). يتطلب العمل الهندسي المنضبط **حزمة تشخيص حتمية قابلة للأتمتة** قبل إنفاق موارد البطاقات، مقترنةً بأدوات **قابلية تفسير كمّية** تتجاوز الرسوم البصرية الانطباعية إلى إثباتات مسلّمات رياضية وتفكيك للتمثيلات الداخلية.

ينفّذ هذا المختبر في `PyTorch` ثلاث منظومات تشخيص وتفسير حقيقية بالكامل:
- **بوابة `Overfit-One-Batch` وخطافات `PyTorch` الأمامية والخلفية (`register_forward_hook` و`register_full_backward_hook`):** التحقق أولاً من قدرة الشبكة على خفض خسارة دفعة من `8` عينات بأكثر من `95%` (وفشل البوابة عند أي خلل في مسار التحديث)، ثم التقاط تشبّع موت `ReLU` (`Dead-ReLU Saturation`) وانفجار التدرج (`Exploding Gradients`) وحقن قيم `NaN` آلياً مع تحرير جميع مقابض الخطافات بأمان.
- **التدرجات المتكاملة الدقيقة (`Integrated Gradients — IG`):** تنفيذ التكامل العددي عبر `torch.autograd.grad` بطريقة نقطة المنتصف (`Midpoint Riemann`) وإثبات **مسلّمة الاكتمال (`Axiom of Completeness`)** بدقة $|\sum_i \text{IG}_i(x) - (F(x) - F(x'))| < 10^{-2}$ مع عزل الميزات الحقيقية عن ميزة ضوضاء ذات قيمة كبيرة.
- **التفسير الآلي بالمشفر الذاتي المتناثر (`Sparse Autoencoder — SAE`):** تدريب `SAE` مفرط الاكتمال (`Overcomplete`: `8 -> 24`) بعقوبة تناثر $L_1$ وتطبيع أعمدة مفكك التشفير لفك تراكب (`Superposition`) الميزات داخل التفعيلات المخفية بمتوسط عدد ميزات نشطة منخفض ($L_0$) ومعامل تفسير تباين مرتفع ($R^2 > 0.85$).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **التحقق الأولي قبل أي تشغيل تدريب مكلف** | **بوابة `Overfit-One-Batch` الآلية + خطافات `Forward/Backward` على أول `5` خطوات** | فعّل `torch.autograd.detect_anomaly()` فقط عند ملاحقة `NaN` محددة لأنها تبطئ التنفيذ بشدة | تشغيل تدريب متعدد الساعات قبل إثبات هبوط الخسارة على دفعة واحدة أو إبقاء الخطافات دون إزالتها (`handle.remove()`) |
| **إسناد أهمية ميزات الإدخال لنموذج قابل للتفاضل** | **`Integrated Gradients (IG)` عبر `Captum` مع فحص مسلمة الاكتمال + اختيار مرجع `Baseline` ذي معنى** | استخدم `SHAP` للنماذج الجدولية أو المجمّعة (`Tree Ensembles`) غير القابلة للتفاضل | الاعتماد على خرائط `abs(dF/dx)` الخام وحدها دون التحقق من الاكتمال أو اختبار عشوائية الأوزان |
| **فحص الدوائر والمفاهيم داخل الطبقات المخفية لنماذج كبيرة** | **تفسير آلي (`Mechanistic Interpretability`) عبر `Sparse Autoencoders (SAEs)` وتصحيح التفعيلات (`Activation Patching`)** | استخدم المسبار الخطي (`Linear Probing`) للتحقق السريع من وجود مفهوم محدد مسبقاً | افتراض أن كل عصبون مفرد يمثّل مفهوماً واحداً (`Monosemantic`) وتجاهل ظاهرة التراكب (`Superposition`) |

> **متى تُضلّلك خرائط البروز (`Saliency Maps Sanity Checks`)؟**
> 1. **فشل اختبار عشوائية الأوزان (`Model Parameter Randomization Test — Adebayo et al.`):** أثبتت التجارب أن عدة طرق بصرية شائعة لإسناد البروز تنتج خرائط تبدو «مقنعة» وتبرز حواف الصورة حتى بعد إعادة تهيئة أوزان الشبكة عشوائياً تماماً؛ أي أنها تعمل ككاشف حواف للصورة المدخلة لا كتفسير لقرار النموذج!
> 2. **مرجع (`Baseline`) غير محايد في `Integrated Gradients`:** اختيار مرجع صفري في صور تحوي مساحات سوداء مهمّة يجعل $(x_i - x'_i) = 0$ على تلك البكسلات، فيخفي أهميتها تماماً؛ لذلك يجب اختيار مرجع محايد (`Blurred / Expected Gradients`) والتحقق عبر أكثر من مرجع.
> 3. **الاعتماد على الإسناد الارتباطي دون اختبار سببي (`Causal Perturbation`):** إسناد مرتفع لميزة لا يثبت سببيتها إلا إذا تغيّر التنبؤ فعلياً عند حجبها أو تعديلها (`Faithfulness / Ablation Check`).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart TD
    OOB["1. Overfit-One-Batch Gate<br/>(8 Samples · Loss Drop >= 95%)"] --> HOOKS["2. PyTorch Forward & Backward Hooks<br/>(Dead ReLU · Exploding Grad · NaN)"]
    HOOKS --> IG["3. Integrated Gradients (IG)<br/>Verify Completeness Axiom < 1e-2"]
    IG --> SAE["4. Overcomplete Sparse Autoencoder (SAE)<br/>Untangle Superposition (Low L_0 · High R^2)"]
```

### 1. تشخيص أمراض التدريب عبر الخطافات (`Forward` و`Full Backward Hooks`)

يرصد خطاف التمرير الأمامي نسبة العصبونات الميتة في كل طبقة `ReLU` عبر الدفعة كاملة (العصبون الذي لا يتجاوز تفعيله الصفر لأي عينة في الدفعة)، بينما يقيس خطاف التمرير الخلفي معيار $L_2$ لتدرج المخرج لكل طبقة خطية:

$$\text{DeadReLU}(\ell) = \frac{1}{D_\ell}\sum_{j=1}^{D_\ell} \mathbb{I}\!\left(\max_{b \in \mathcal{B}} a_{b, j}^{(\ell)} \le 0\right), \qquad \|g^{(\ell)}\|_2 = \sqrt{\sum_{i} \left(\frac{\partial \mathcal{L}}{\partial y_i^{(\ell)}}\right)^2}$$

### 2. التدرجات المتكاملة (`Integrated Gradients`) ومسلّمة الاكتمال (`Completeness Axiom`)

لتجاوز مشكلة تشبّع التدرج المحلي عند نقطة الإدخال $x$، تكامل خوارزمية `Integrated Gradients` التدرج على المسار المستقيم من مرجع محايد $x'$ إلى $x$ باستخدام تقريب نقطة المنتصف من $M$ خطوة:

$$\text{IG}_i(x) = (x_i - x'_i) \int_0^1 \frac{\partial F\!\left(x' + \alpha (x - x')\right)}{\partial x_i}\, d\alpha \approx (x_i - x'_i)\,\frac{1}{M}\sum_{k=0}^{M-1} \frac{\partial F\!\left(x' + \frac{k + 0.5}{M}(x - x')\right)}{\partial x_i}$$

وبفضل النظرية الأساسية للتفاضل والتكامل للتكاملات الخطية، تحقق `IG` **مسلّمة الاكتمال** التي توفر فحصاً رقمياً فورياً لسلامة التنفيذ:

$$\sum_{i=1}^{d} \text{IG}_i(x) = F(x) - F(x')$$

### 3. المشفر الذاتي المتناثر (`Sparse Autoencoder — SAE`) لفك التراكب

عندما تخزّن الشبكة $K > d$ مفهوماً داخل فضاء تمثيل أبعاده $d$ (`Superposition`)، يفك المشفر الذاتي المتناثر مفرط الاكتمال (`d_dict > d_in`) متجه التفعيل $h \in \mathbb{R}^{d}$ إلى معاملات متناثرة غير سالبة $z \in \mathbb{R}_{\ge 0}^{d_{\text{dict}}}$ مع تقييد أعمدة مفكك التشفير بمعيار وحدوي ($\|W_{\text{dec}, :, j}\|_2 = 1$):

$$z = \text{ReLU}\!\left(W_{\text{enc}}(h - b_{\text{dec}}) + b_{\text{enc}}\right), \qquad \hat{h} = W_{\text{dec}} z + b_{\text{dec}}$$

$$\mathcal{L}_{\text{SAE}} = \|h - \hat{h}\|_2^2 + \lambda \|z\|_1, \qquad R^2 = 1 - \frac{\mathbb{E}[\|h - \hat{h}\|_2^2]}{\text{Var}(h)}, \qquad L_0 = \mathbb{E}\!\left[\|z\|_0\right]$$

---

## 3. أعطال التشخيص وقابلية التفسير ودليل الإصلاح السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. بدء التدريب الواسع قبل اجتياز `Overfit-One-Batch`** | خسارة شبه ثابتة بعد ساعات من استهلاك `GPU` | خلل صامت في توصيل التسميات أو `zero_grad` أو شكل الموترات | فرض بوابة `Overfit-One-Batch` (`> 95%` هبوط خسارة على `8` عينات) قبل كل تجربة |
| **2. ترك خطافات `PyTorch` متصلة دون `handle.remove()`** | تسرب متسارع في الذاكرة (`OOM`) وتباطؤ مستمر في كل حقبة | احتفاظ الخطاف بمراجع لموترات التفعيلات أو الرسم البياني للتفاضل | تغليف الخطافات في كتلة `try / finally` وإزالة كل `RemovableHandle` مع استخدام `.detach()` دائماً |
| **3. خطأ اكتمال مرتفع في `Integrated Gradients`** | تجاوز `abs(sum(IG) - (F(x) - F(x')))` العتبة `1e-2` | عدد خطوات تكامل قليل جداً ($M < 20$) أو بقاء النموذج في وضع `.train()` (`Dropout` عشوائي) | تفعيل `model.eval()` ورفع عدد خطوات نقطة المنتصف إلى $M \ge 50$ |
| **4. انهيار ميزات `SAE` دون تطبيع أعمدة مفكك التشفير** | تصغير `z` إلى أصفار قريبة وتضخيم أوزان $W_{\text{dec}}$ للتحايل على عقوبة $L_1$ | إمكانية تقليل $\|z\|_1$ بضرب $W_{\text{dec}}$ في ثابت كبير وقسمة $z$ على الثابت نفسه | تطبيع أعمدة $W_{\text{dec}}$ إلى معيار وحدوي (`F.normalize(..., dim=0)`) بعد كل خطوة تحسين |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: قياسات الخطافات الأمامية والخلفية (السليم مقابل انفجار التدرج وموت `ReLU`)، وإسناد ميزات `Integrated Gradients` مع خطأ الاكتمال، وتطوّر معامل التفسير $R^2$ مقابل التناثر $L_0$ في المشفر الذاتي المتناثر `SAE`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/dl_diagnostics_and_saliency.py --out /tmp/sdc_t03_s15.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_dl_debugging_interp_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Andrej Karpathy — A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) — المنهجية الهندسية المرجعية للفحص التدريجي واختبار `Overfit-One-Batch` وتشخيص الشبكات.
- [Sundararajan, Taly & Yan — Axiomatic Attribution for Deep Networks (Integrated Gradients)](https://arxiv.org/abs/1703.01365) — الاشتقاق الرسمي للتدرجات المتكاملة ومسلّمتي الحساسية والاكتمال.
- [Adebayo et al. — Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292) — اختبارات التحقق الصارمة لكشف خرائط البروز المضللة عبر عشوائية الأوزان والتسميات.
- [Anthropic — Towards Monosemanticity: Decomposing Language Models With Dictionary Learning (SAEs)](https://transformer-circuits.pub/2023/monosemantic-features) — استخدام المشفرات الذاتية المتناثرة لفك تراكب الميزات في التفسير الآلي.
- [Captum — Model Interpretability for PyTorch](https://captum.ai/docs/introduction) — المكتبة الرسمية في `PyTorch` لحساب `Integrated Gradients` واختبارات التفسير.
- [PyTorch Documentation — `torch.nn.Module` Forward & Full Backward Hooks](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) — التوثيق الرسمي لربط وإزالة الخطافات التشخيصية على الطبقات.

### شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Building makemore Part 3: Activations & Gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) *(EN — تشخيص توزيع التفعيلات وتشبعها ومعايير التدرجات عبر الطبقات عملياً)*.
- [PyTorch Foundation — Model Understanding with Captum](https://www.youtube.com/watch?v=Am2EF9CLu-g) *(EN — تطبيق أدوات التفسير و`Integrated Gradients` داخل `PyTorch`)*.
- [Papers Are Wonderful — A Window Into LLMs: Sparse Autoencoders Explained](https://www.youtube.com/watch?v=TKozVZoXAYs) *(EN — شرح التفسير الآلي وفك التراكب باستخدام المشفرات الذاتية المتناثرة `SAEs`)*.

---

[المحطة السابقة: محاذاة ما بعد التدريب والتقطير](../14b-post-training-alignment-and-distillation/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع المستوى المتقدم](../project-fine-tune-benchmark-advanced-model/README.md)
