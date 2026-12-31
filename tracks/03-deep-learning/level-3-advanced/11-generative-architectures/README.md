[المحطة السابقة: نقل التعلّم](../../level-2-intermediate/10-transfer-learning/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تعلّم التمثيلات والتعلّم التبايني](../12-representation-and-contrastive-learning/README.md)

---

# المحطة 11 — `Generative Architectures` | المعماريات التوليدية (`VAE` و`Rectified Flow` و`DDPM`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/11-generative-architectures/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **210 دقيقة** (`40 د` معادلات `ELBO` و`Reparameterization` و`Rectified Flow` وجداول `DDPM` + `65 د` بناء وتدريب `VAE` وتشخيص `Posterior Collapse` مقابل `KL-Warmup + Free-Bits` + `65 د` تدريب شبكة سرعة `Rectified Flow` وتكامل `Euler ODE` وإتمام `# TODO` + `40 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [مشروع المستوى المتوسط — تطبيق نقل التعلّم](../../level-2-intermediate/project-transfer-learn-cnn-or-transformer/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vae_and_diffusion_basics.py`](examples/vae_and_diffusion_basics.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_generative_architectures_checkpoint.py`](tests/test_generative_architectures_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تنتقل **المعماريات التوليدية (`Generative Architectures`)** من التمييز بين الفئات ($p(y \mid x)$) إلى نمذجة توزيع البيانات نفسه ($p(x)$) لتوليد عينات جديدة متماسكة أو ضغط البيانات في فضاء كامن منظم. في المشهد الإنتاجي لعام `2026`، استقر التوليد عالي الدقة على معمارية من طبقتين: **مُرمّز تلقائي تغايري (`VAE`)** يضغط البيانات الخام إلى تمثيل كامن متصل ومنخفض الأبعاد، يليه نموذج **مطابقة التدفق المستقيم (`Latent Flow Matching / Rectified Flow`)** يحوّل الضوضاء الغاوسية إلى عينات كامنة عبر مسار تفاضلي مستقيم بقليل من الخطوات بدلاً من مسارات الانتشار الكلاسيكية البطيئة ذات `1000` خطوة.

ينفّذ هذا المختبر في `PyTorch` ثلاثة إثباتات عملية حقيقية على توزيع ثنائي الأبعاد متعدد الأنماط (`4` أنماط منفصلة):
- **المُرمّز التلقائي التغايري (`VariationalAutoencoder`) وإثبات التدرجات:** التحقق المباشر من تدفق تدرجات غير صفرية إلى كل من $\mu$ و$\log\sigma^2$ عبر حيلة إعادة التموضع (`Reparameterization Trick`) وتصفير تباعد `KL` بدقة عند $\mathcal{N}(0, I)$.
- **تشخيص انهيار التوزيع اللاحق (`Posterior Collapse`) مقابل `KL-Warmup + Free-Bits`:** تدريب نموذجي `VAE` متطابقين على البيانات نفسها لإثبات كيف يؤدي رفع $\beta$ باكراً إلى تصفير الوحدات الكامنة النشطة (`0` وحدة نشطة وخطأ إعادة بناء مرتفع `> 2.0`)، بينما يحافظ الإحماء التدريجي مع حد أدنى للبتات الحرة (`Free-Bits`) على وحدات كامنة نشطة ويهبط بخطأ إعادة البناء بأكثر من `85%`.
- **مطابقة التدفق المستقيم (`Rectified Flow`) وجداول ضوضاء `DDPM`:** تدريب شبكة سرعة شرطية بالزمن (`TimeConditionedVelocityMLP`) وتوليد العينات بتكامل `Euler ODE` بعدد `16` خطوة مقابل خطوة واحدة، مع التحقق الكمي من مطابقة العزوم وتغطية الأنماط الأربعة كافة ومقارنة جدولي `Linear` و`Cosine` في `DDPM`. وللتوسع نحو خطوط توليد الصور الكاملة والنماذج البصرية متعددة الوسائط، راجع [**المسار 06 — الرؤية الحاسوبية**](../../../06-computer-vision/README.md) و[**محطة نماذج الرؤية واللغة متعددة الوسائط**](../../../06-computer-vision/level-3-advanced/14-multimodal-vision-language-models/README.md).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **توليد الصور والفيديو والصوت عالي الجودة** | **`Latent Flow Matching / Rectified Flow` (مع `DiT` أو `MMDiT`)** | استخدم `DDIM / DPM-Solver` عند العمل على أوزان انتشار كلاسيكية جاهزة بالفعل | تدريب `DDPM` كلاسيكي بعدد `1000` خطوة أخذ عينات في الإنتاج |
| **ضغط البيانات إلى فضاء كامن منظم أو كشف الشذوذ** | **`VAE` مضبوط عبر `KL-Warmup` و`Free-Bits` (أو `KL-Autoencoder`)** | استخدم `VQ-VAE / FSQ` عندما تتطلب المعالجة اللاحقة رموزاً متقطعة (`Discrete Tokens`) | تفعيل `beta >= 1` منذ الخطوة الأولى دون مراقبة عدد الوحدات الكامنة النشطة |
| **توليد بيانات جدولية مهيكلة أو كميات إحصائية بسيطة** | **مصفوفات ارتباط و`Copulas` أو نماذج إحصائية صريحة** | استخدم `Diffusion / Flow` الجداولي فقط مع تفاعلات غير خطية معقدة وحجم بيانات ضخم | بناء نموذج توليدي عميق لتوزيع يمكن نمذجته إحصائياً في ثوانٍ |

> **متى لا تحتاج نموذجاً توليدياً عميقاً؟**
> 1. **المهام التمييزية الصرفة (التصنيف والانحدار والكشف):** إذا كان هدفك التنبؤ بالتسمية $p(y \mid x)$ فقط، فإن نمذجة التوزيع المشترك $p(x)$ تهدر سعة النموذج على تفاصيل غير ذات صلة بالقرار.
> 2. **البيانات الجدولية الصغيرة أو منخفضة الأبعاد:** تتفوق النماذج الإحصائية (`GMM / Copula`) على الشبكات التوليدية العميقة من حيث المعايرة والسرعة واستقرار العينات.
> 3. **بيئات الكمون الصارم على الأجهزة الطرفية (`Edge Latency < 10ms`):** التكامل التكراري متعدد الخطوات مكلف زمنياً ما لم يُقطَّر النموذج (`Consistency / Rectified Reflow Distillation`) أو يُستبدل بنموذج أمامي أحادي المرور.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    X["Data x ~ p_data"] --> ENC["VAE Encoder<br/>(mu, logvar)"]
    ENC --> REP["Reparameterization<br/>z = mu + sigma * eps"]
    REP --> DEC["VAE Decoder -> x_hat<br/>ELBO = Recon + beta*KL"]
    N0["Noise x_0 ~ N(0, I)"] --> INTERP["Rectified Flow Path<br/>x_t = (1-t)*x_0 + t*x_1"]
    INTERP --> VEL["Velocity MLP v_theta(x_t, t)<br/>Target v* = x_1 - x_0"]
    VEL --> ODE["Euler ODE Sampler<br/>16 Steps -> Multimodal x_1"]
```

### 1. الحد الأدنى للدليل (`ELBO`) وحيلة إعادة التموضع في `VAE`

يعظّم نموذج `VAE` الحد الأدنى للوغاريتم الاحتمال الهامشي (`Evidence Lower Bound`)، أي يقلّل دالة الخسارة التالية بوزن تنظيم $\beta$:

$$\mathcal{L}_{\text{ELBO}}(\theta, \phi; x) = \mathbb{E}_{q_\phi(z \mid x)}\!\left[\log p_\theta(x \mid z)\right] - \beta \, D_{\text{KL}}\!\left(q_\phi(z \mid x)\,\|\,p(z)\right)$$

وللغاوسيات القطرية $q_\phi(z \mid x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$ مقابل التوزيع المسبق $p(z) = \mathcal{N}(0, I)$، تُحسب صيغة `KL` التحليلية المغلقة لكل بُعد كامن كالتالي:

$$D_{\text{KL}}\!\left(\mathcal{N}(\mu, \sigma^2)\,\|\,\mathcal{N}(0, I)\right) = -\frac{1}{2}\sum_{j=1}^{d_z}\left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$

ولتمكين الانتشار العكسي عبر عملية أخذ العينة العشوائية، تُفصل العشوائية في متغير خارجي مستقل $\epsilon \sim \mathcal{N}(0, I)$ عبر **حيلة إعادة التموضع (`Reparameterization Trick`)**:

$$z = \mu + \sigma \odot \epsilon, \qquad \sigma = \exp\!\left(\tfrac{1}{2}\log\sigma^2\right)$$

عندما يكون معامل $\beta$ مرتفعاً منذ البداية، يجد المُحسّن حلاً تافهاً يصفّر حد `KL` عبر دفع $q_\phi(z \mid x) \approx \mathcal{N}(0, I)$ لكل المدخلات؛ وهو ما يُعرف باسم **انهيار التوزيع اللاحق (`Posterior Collapse`)** حيث يتجاهل المفكّك المتغير الكامن $z$ تماماً. يمنع **إحماء `KL` التدريجي (`KL-Warmup`)** مع **حد البتات الحرة (`Free-Bits`)** $\max(\lambda_{\text{fb}}, D_{\text{KL}, j})$ هذا الانهيار ويضمن بقاء أبعاد كامنة نشطة.

### 2. المسار المستقيم في `Rectified Flow` (مطابقة التدفق) مقابل ضوضاء `DDPM`

في **نماذج الانتشار (`DDPM`)** تُضاف الضوضاء تدريجياً عبر $T$ خطوة وفق جدول الإشارة التراكمي $\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$ بحيث يحفظ المعامل التباين ($(\sqrt{\bar{\alpha}_t})^2 + (\sqrt{1-\bar{\alpha}_t})^2 = 1$):

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$

أما **مطابقة التدفق المستقيم (`Rectified Flow / Flow Matching`)** فتعرّف مساراً خطياً مستقيماً بين الضوضاء $x_0 \sim \mathcal{N}(0, I)$ والبيانات الحقيقية $x_1 \sim p_{\text{data}}$ عند زمن مستمر $t \in [0, 1]$، مع هدف سرعة ثابت على طول المسار:

$$x_t = (1 - t)\, x_0 + t\, x_1, \qquad v^* = \frac{dx_t}{dt} = x_1 - x_0$$

$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0,1),\, x_0,\, x_1}\!\left[\left\|v_\theta(x_t, t) - (x_1 - x_0)\right\|_2^2\right]$$

وعند التوليد، يكفي تكامل المعادلة التفاضلية العادية $\frac{dx}{dt} = v_\theta(x_t, t)$ بطريقة `Euler` عبر عدد صغير من الخطوات ($x_{k+1} = x_k + \Delta t \, v_\theta(x_k, t_k)$) لأن المسارات المستقيمة تقلل خطأ التقطيع العددي جذرياً مقارنة بالمسارات المنحنية في `DDPM`.

---

## 3. أعطال النماذج التوليدية الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار التوزيع اللاحق (`Posterior Collapse`)** | هبوط `KL` قرب الصفر وتقارب كل العينات المُعاد بناؤها نحو المتوسط | وزن $\beta$ مرتفع باكراً أو مفكك فائق السعة يتجاهل $z$ | تفعيل `KL-Warmup` تدريجي + `Free-Bits` ومراقبة عدد الوحدات الكامنة النشطة |
| **2. تدرجات صفرية في المُشفّر رغم تدريب `VAE`** | عدم تغير أوزان `fc_mu` و`fc_logvar` | سحب عينة مباشرة غير قابلة للاشتقاق بدلاً من `reparameterize` | فصل $\epsilon \sim \mathcal{N}(0, I)$ وتقييد `logvar` داخل `[-8, 4]` لمنع انفجار `exp` |
| **3. تآكل الإشارة باكراً في جدول `DDPM` الخطي** | تحوّل البيانات إلى ضوضاء خالصة في النصف الأول من الخطوات | جدول بيتا خطي سريع التشبع في الصور منخفضة الدقة | فحص منحنى $\bar{\alpha}_t$ أو استخدام جدول جيب التمام (`Cosine Schedule`) أو `Flow Matching` |
| **4. عينات `Flow Matching` متجمعة في المنتصف عند خطوة واحدة** | سقوط دقة الأنماط (`Mode Hit Rate`) قرب `0%` مع `1-step Euler` | تقاطع المسارات العشوائية بين الضوضاء والبيانات يعطي متوسط سرعة في المنتصف | استخدام `12–20` خطوة تكامل `ODE` أو تطبيق مرحلة `Reflow` لتقويم المسارات |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: مقارنة `VAE` في حالتي انهيار التوزيع اللاحق و`KL-Warmup + Free-Bits`، ومنحنى `Linear` مقابل `Cosine` في `DDPM` مع خسارة `Rectified Flow`، ومسارات تكامل `Euler ODE` وتوزيع العينات المولّدة مقابل الأنماط الأربعة الحقيقية، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/vae_and_diffusion_basics.py --out /tmp/sdc_t03_s11.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_generative_architectures_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Kingma & Welling — Auto-Encoding Variational Bayes (VAE)](https://arxiv.org/abs/1312.6114) — الورقة التأسيسية لنموذج `VAE` واشتقاق `ELBO` وحيلة إعادة التموضع.
- [Ho et al. — Denoising Diffusion Probabilistic Models (DDPM)](https://arxiv.org/abs/2006.11239) — صياغة الانتشار الأمامي والخلفي وجدول الضوضاء التراكمي.
- [Nichol & Dhariwal — Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672) — إدخال جدول ضوضاء جيب التمام (`Cosine Schedule`) لتحسين حفظ الإشارة.
- [Lipman et al. — Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) — الأساس النظري والعملي لمطابقة التدفق دون محاكاة تفاضلية أثناء التدريب.
- [Liu et al. — Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003) — المسارات المستقيمة (`Rectified Flow`) وتقليص خطوات التوليد عبر `ODE`.
- [Lilian Weng — What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) — دليل رياضي مرجعي شامل يربط `VAE` و`DDPM` و`DDIM` والانتشار الموجه.

### شروحات فيديو مختارة (YouTube)
- [Deepia — Variational Autoencoders | Generative AI Animated](https://www.youtube.com/watch?v=qJeaCHQ1k2w) *(EN — شرح بصري متحرك لنموذج `VAE` ومعادلة `ELBO` وتنظيم الفضاء الكامن)*.
- [Umar Jamil — How Diffusion Models Work (Explanation and Code)](https://www.youtube.com/watch?v=I1sPXkm2NH4) *(EN — تفصيل رياضي وتنفيذي لآلية الانتشار وجداول الضوضاء)*.
- [Outlier — Flow Matching | Explanation + PyTorch Implementation](https://www.youtube.com/watch?v=7cMzfkWFWhI) *(EN — اشتقاق مطابقة التدفق المستقيم وتطبيقه عملياً في `PyTorch`)*.

---

[المحطة السابقة: نقل التعلّم](../../level-2-intermediate/10-transfer-learning/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تعلّم التمثيلات والتعلّم التبايني](../12-representation-and-contrastive-learning/README.md)
