[المحطة السابقة: استراتيجيات الضبط الدقيق الفعّال](../14-fine-tuning-strategies/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تشخيص الأخطاء وقابلية التفسير العميقة](../15-debugging-and-interpretability/README.md)

---

# المحطة 14b — `Post-Training Alignment and Distillation` | محاذاة ما بعد التدريب والتقطير (`SFT` و`DPO` و`GRPO` و`KD`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/14b-post-training-alignment-and-distillation/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` اشتقاق `SFT Masking` و`DPO` و`GRPO` وتقطير اللوجيتات والميزات + `45 د` تنفيذ إخفاء `-100` ومعادلة `DPO` ومزايا `GRPO` في `PyTorch` + `50 د` تقطير معلم إلى طالب مدمج وإتمام `# TODO` + `35 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 14 — استراتيجيات الضبط الدقيق الفعّال](../14-fine-tuning-strategies/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/post_training_and_distillation.py`](examples/post_training_and_distillation.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_post_training_kd_checkpoint.py`](tests/test_post_training_kd_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

لا يتوقف بناء النماذج الحديثة عند التدريب المسبق أو مجرد تركيب محوّلات `LoRA`؛ إذ يكتسب النموذج قدرته الحقيقية على اتباع التعليمات والتفكير المنظم والالتزام بتفضيلات المستخدم عبر **خط أنابيب ما بعد التدريب (`Post-Training Pipeline`)** الذي يبدأ بمرحلة **`SFT`** المقنّع، ثم يمر بمرحلة **المحاذاة (`Alignment`)** عبر **`DPO`** أو **`GRPO`**، ويُضغط أخيراً للنشر الطرفي أو منخفض الكلفة عبر **تقطير المعرفة (`Knowledge Distillation`)**.

ينفّذ هذا المختبر في `PyTorch` أربع لبنات رياضية وبرمجية حقيقية دون أي اختصارات شكلية:
- **إخفاء رموز الطلب في `SFT` (`ignore_index=-100`):** إثبات كمّي مباشر بأن إسناد القيمة `-100` إلى رموز الطلب (`Prompt Tokens`) يجعل مساهمتها في التدرج تساوي `0.0` بالضبط، فيتعلّم النموذج توليد الإجابة فقط دون إضاعة سعته في حفظ صياغة السؤال.
- **التحسين المباشر للتفضيلات (`DPO`):** تطبيق المعادلة الكاملة لخسارة `DPO` بين سياسة قابلة للتدريب $\pi_\theta$ وسياسة مرجعية مجمدة $\pi_{\text{ref}}$، والتحقق من أن خسارة الخطوة صفر تساوي $\ln(2) \approx 0.6931$، وبقاء $\pi_{\text{ref}}$ دون أي انحراف (`0.0`)، وارتفاع هامش المكافأة الضمني $r_\theta(y_w) - r_\theta(y_l)$ بثبات.
- **التحسين النسبي للمجموعات (`GRPO` — بلا شبكة ناقد `Critic-Free`):** أخذ $G$ إجابات لكل طلب وحساب الميزة النسبية للمجموعة $\hat{A}_i = \frac{r_i - \bar{r}}{\text{std}(r) + \epsilon}$ (بمتوسط صفري وانحراف معياري أحادي) مع نسبة ترجيح مقصوصة ومثبّت `KL` غير سالب (مقدّر `Schulman k3`) لإثبات ارتفاع المكافأة القابلة للتحقق دون الحاجة إلى تدريب نموذج قيمة (`Value Model`) إضافي.
- **تقطير المعرفة الموزون بدرجة الحرارة مع محاذاة التمثيلات الوسيطة (`Logit + Feature KD`):** تدريب معلم عريض (`Teacher`) وتقطير «المعرفة الخفية» (`Dark Knowledge`) وتمثيلاته الداخلية إلى طالب أصغر بأكثر من `15x` مع إثبات تفوّق الطالب المقطّر على الطالب المماثل المدرّب من الصفر.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **مهام ذات مكافآت قابلة للتحقق آلياً (كود ورياضيات وتحقق منطقي)** | **`SFT` مقنّع بالقيمة `-100` ← `GRPO` (`Critic-Free` مع `KL` إلى $\pi_{\text{ref}}$)** | استخدم **`DPO`** عند غياب محكّم آلي وتوفر أزواج تفضيل بشرية $(y_w, y_l)$ عالية الجودة | تدريب `PPO` بشبكة ناقد كاملة تضاعف ذاكرة `VRAM` عندما تكون المكافآت قابلة للتحقق |
| **محاذاة الأسلوب والنبرة وتفضيلات المحادثة المفتوحة** | **`SFT` مقنّع ← `DPO` (`beta = 0.1..0.3`) مع تحديث دوري للبيانات (`Iterative/Online DPO`)** | انتقل إلى `GRPO` أو `RLAIF` متى أمكن تحويل معايير الجودة إلى قواعد فحص أو محكّمات دقيقة | تشغيل `DPO` بدون مرحلة `SFT` أولية أو باستخدام `beta` صغير جداً يسبب انحرافاً حاداً عن $\pi_{\text{ref}}$ |
| **نشر نموذج صغير وسريع على الحافة أو بتكلفة رموز منخفضة** | **تقطير هجين: `Soft-Logit KL` ($\tau = 2..4$) + محاذاة التمثيلات الوسيطة (`Feature Projection`)** | اكتفِ بنمط `On-Policy Logit KD` فقط عند غياب إمكانية الوصول إلى الطبقات المخفية للمعلم | تقطير طالب على لوجيتات حادة ($\tau = 1$) أو نسيان ضرب خسارة `KL` في العامل $\tau^2$ |

> **متى يفشل `DPO` (`Distribution Shift` و`Reward Hacking`)؟**
> 1. **انزياح التوزيع خارج السياسة (`Off-Policy Distribution Shift`):** إذا جُمعت أزواج التفضيل $(y_w, y_l)$ من نموذج مختلف عن $\pi_{\text{ref}}$، فقد يرفع `DPO` احتمال إجابات خارج التوزيع أو يخفض احتمال الإجابتين معاً ($\log\pi_\theta(y_w)$ و$\log\pi_\theta(y_l)$ تنخفضان كلتاهما لكن $y_l$ تهبط أسرع!) مما يدهور جودة التوليد.
> 2. **القرصنة الضمنية للمكافأة وتضخيم الطول (`Length Exploitation / Reward Hacking`):** إذا كانت الإجابات المختارة $y_w$ أطول بصورة منهجية من المرفوضة $y_l$، يلتقط `DPO` الاختصار الزائف فينتج إجابات مطوّلة وحشوية، ما لم تُوازن الأطوال أو يُطبَّع الترجيح.
> 3. **ضوضاء التسميات والتناقض في التفضيلات:** لأن `DPO` لا يملك خطوة أخذ عينات تفاعلية متكررة، فإن نسبة خطأ `10%–15%` في أزواج التفضيل تدفع السياسة نحو الحفظ المفرط (`Overfitting`) سريعاً بعد حقبة واحدة أو اثنتين.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    PT["Pretrained Base"] --> SFT["1. Masked SFT<br/>(Prompt = -100 · Completion Loss Only)"]
    SFT --> SPLIT{"Feedback Type?"}
    SPLIT -- "Preference Pairs (y_w, y_l)" --> DPO["2a. DPO Loss<br/>Implicit Reward vs Frozen pi_ref"]
    SPLIT -- "Verifiable Rewards r_i" --> GRPO["2b. GRPO (Critic-Free)<br/>Group Advantage A_i + Clipped Ratio + KL"]
    DPO --> KD["3. Logit + Feature KD<br/>Teacher -> Compact Edge Student"]
    GRPO --> KD
```

### 1. إخفاء رموز الطلب في `SFT` (`Prompt Masking`)

لتسلسل مركّب من طلب $x = (x_1, \dots, x_m)$ وإجابة $y = (y_1, \dots, y_T)$، تُحسب خسارة `SFT` الصحيحة على رموز الإجابة حصراً بتعيين التسمية الهدف $-100$ على رموز الطلب:

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t}), \qquad \frac{\partial \mathcal{L}_{\text{SFT}}}{\partial z_k} = 0 \;\;\forall k \le m$$

### 2. معادلة التحسين المباشر للتفضيلات (`DPO`)

بإعادة صياغة العلاقة المثلى بين دالة المكافأة والسياسة المقيّدة بقيد `KL` في نموذج `Bradley-Terry`، يلغي `DPO` الحاجة إلى تدريب نموذج مكافأة منفصل:

$$\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \left(\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right)\right]$$

حيث المكافأة الضمنية هي $r_\theta(x, y) = \beta \log\frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$. عند الخطوة صفر تكون $\pi_\theta = \pi_{\text{ref}}$ ومن ثم الهامش $r_\theta(y_w) - r_\theta(y_l) = 0$ وخسارة الخطوة صفر تساوي تماماً $-\log\sigma(0) = \ln 2 \approx 0.69315$.

### 3. التحسين النسبي للمجموعات (`GRPO`) بدون شبكة ناقد

لكل طلب $x$ تُسحب مجموعة من $G$ مخرجات $\{y_1, \dots, y_G\}$ من السياسة القديمة $\pi_{\text{old}}$ وتُقاس مكافآتها القابلة للتحقق $\{r_1, \dots, r_G\}$، ثم تُطبَّع الميزة داخل المجموعة ذاتها دون أي شبكة قيمة (`Critic`):

$$\hat{A}_i = \frac{r_i - \bar{r}}{\text{std}(r) + \epsilon}, \qquad \rho_i(\theta) = \frac{\pi_\theta(y_i \mid x)}{\pi_{\text{old}}(y_i \mid x)}$$

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^{G}\left(\min\!\left(\rho_i \hat{A}_i,\;\text{clip}(\rho_i, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\right) - \beta\, \mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})\right)\right]$$

ويُقدَّر حد `KL` بمقدّر `Schulman k3` غير السالب دائماً: $\hat{D}_{\text{KL}} = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0$.

### 4. تقطير المعرفة بدرجة الحرارة مع محاذاة التمثيلات الوسيطة (`Logit + Feature KD`)

تُلين درجة الحرارة $\tau > 1$ توزيع لوجيتات المعلم $p_\tau^{(T)} = \text{softmax}(z^{(T)}/\tau)$ لكشف التشابهات النسبية بين الفئات، مع ضرب حد `KL` في $\tau^2$ لتعويض تصغير التدرجات بمقدار $1/\tau^2$:

$$\mathcal{L}_{\text{KD}} = (1 - \alpha)\,\mathcal{L}_{\text{CE}}(z^{(S)}, y) + \alpha\,\tau^2\, D_{\text{KL}}\!\left(p_\tau^{(T)} \,\|\, p_\tau^{(S)}\right) + \gamma\,\left\|\tilde{h}^{(T)} - \widetilde{W_{\text{proj}} h^{(S)}}\right\|_2^2$$

---

## 3. أعطال محاذاة ما بعد التدريب والتقطير ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان إخفاء رموز الطلب (`-100`) في `SFT`** | النموذج يكرر صياغة السؤال في الإجابة وتهبط دقة الاتباع | حساب `Cross-Entropy` على كامل التسلسل يشتت التدرجات نحو الطلب | تعيين `labels[:, :prompt_len] = -100` والتحقق من أن `prompt_grad == 0.0` |
| **2. استخدام المتوسط بدل الجمع (أو العكس) عشوائياً في `DPO`** | انحياز شديد للإجابات القصيرة أو الطويلة وانفجار `margin` | عدم اتساق طول الإجابة بين $y_w$ و$y_l$ مع `beta` غير معاير | فحص خسارة الخطوة صفر (`ln 2`) ومراقبة `logp(y_w)` و`logp(y_l)` كليهما منفصلين |
| **3. انعدام التباين داخل مجموعة `GRPO` (`std(r) == 0`)** | ظهور `NaN` في المزايا $\hat{A}_i$ عند تساوي مكافآت المجموعة | القسمة على انحراف معياري صفري عندما تنجح أو تفشل كل العينات معاً | إضافة $\epsilon > 0$ في المقام وتصفية المجموعات عديمة التباين في التدريب الواسع |
| **4. نسيان عامل $\tau^2$ في تقطير اللوجيتات (`KD`)** | تقارب بطيء وعدم تفوّق الطالب المقطّر على التدريب من الصفر | مشتقة `KL` بالنسبة للوجيتات تتقلص بعامل $1/\tau^2$ فيطغى حد `CE` | ضرب ناتج `F.kl_div(..., reduction="batchmean")` في `tau ** 2` دائماً |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: صعود هامش المكافأة الضمني وخسارة `DPO`، ومنحنى المكافأة القابلة للتحقق في `GRPO` بدون ناقد، ومقارنة دقة المعلم مقابل الطالب من الصفر والطالب المقطّر مع نسبة الضغط، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/post_training_and_distillation.py --out /tmp/sdc_t03_s14b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_post_training_kd_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Rafailov et al. — Direct Preference Optimization (DPO): Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) — الاشتقاق الأصلي لخسارة `DPO` والمكافأة الضمنية بدون نموذج مكافأة منفصل.
- [Shao et al. — DeepSeekMath: Pushing the Limits of Mathematical Reasoning (GRPO)](https://arxiv.org/abs/2402.03300) — تقديم خوارزمية `GRPO` ومزايا المجموعات دون شبكة ناقد ومقدّر `KL` غير السالب.
- [Hinton, Vinyals & Dean — Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) — الورقة التأسيسية لتقطير المعرفة باللوجيتات المليّنة بدرجة الحرارة $\tau$ وعامل $\tau^2$.
- [Hugging Face TRL — Documentation Overview](https://huggingface.co/docs/trl/index) — المكتبة العملية القياسية لخط أنابيب ما بعد التدريب (`SFT` و`DPO` و`GRPO`).
- [Hugging Face TRL — DPO Trainer](https://huggingface.co/docs/trl/main/en/dpo_trainer) — دليل تطبيق `DPO` وضبط `beta` ومراقبة هوامش المكافأة.
- [Hugging Face TRL — GRPO Trainer](https://huggingface.co/docs/trl/main/en/grpo_trainer) — دليل تطبيق `GRPO` مع دالات المكافأة القابلة للتحقق.

### شروحات فيديو مختارة (YouTube)
- [Umar Jamil — Direct Preference Optimization (DPO) Explained: Bradley-Terry Model, Log Probabilities & Math](https://www.youtube.com/watch?v=hvGa5Mba4c8) *(EN — اشتقاق رياضي متكامل لخسارة `DPO` خطوة بخطوة)*.
- [StatQuest with Josh Starmer — Reinforcement Learning with GRPO, Clearly Explained](https://www.youtube.com/watch?v=4XqexiQSx_Y) *(EN — شرح بصري واضح لمعادلة `GRPO` والميزة النسبية للمجموعة ومقدّر `KL`)*.
- [Julia Turc — Knowledge Distillation: How LLMs Train Each Other](https://www.youtube.com/watch?v=jrJKRYAdh7I) *(EN — كيف ينقل النموذج المعلم معرفته إلى نموذج طالب أصغر وأسرع)*.

---

[المحطة السابقة: استراتيجيات الضبط الدقيق الفعّال](../14-fine-tuning-strategies/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تشخيص الأخطاء وقابلية التفسير العميقة](../15-debugging-and-interpretability/README.md)
