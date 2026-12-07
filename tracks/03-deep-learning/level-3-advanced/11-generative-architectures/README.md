[⬅️ المحطة السابقة](../../level-2-intermediate/10-transfer-learning/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-representation-and-contrastive-learning/README.md)

---

# المحطة 11 — `Generative architectures` | المعماريات التوليدية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/11-generative-architectures/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المتوسط — المحطات `06`–`10`](../../level-2-intermediate/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vae_and_diffusion_basics.py`](examples/vae_and_diffusion_basics.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تنتقل **المعماريات التوليدية (`Generative Architectures`)** من التمييز بين الفئات إلى تعلّم توزيع البيانات الأصلي لإنتاج عينات جديدة متماسكة.  
في الترميز التلقائي المتغير (`VAE`) يتوازن حد إعادة البناء مع حد تقارب `KL` لتكوين فضاء كامن منظم عبر حيلة إعادة التموضع (`Reparameterization Trick`)، بينما تحوّل نماذج الانتشار (`DDPM`) البيانات تدريجياً إلى ضوضاء غاوسية وفق جدول `alpha_bar_t` ثم تتعلم عكس هذه العملية.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم الفرق الجوهري بين الفضاء الكامن غير المنظم في `Autoencoder` التقليدي والفضاء الكامن المستمر في `VAE`.
2. تطبيق حيلة إعادة التموضع `z = mu + eps * exp(0.5 * logvar)` للسماح بتدفق التدرجات عبر العينة العشوائية.
3. حساب دالة الخسارة `ELBO` التي توازن بين خطأ إعادة البناء وتباعد `KL Divergence` نحو التوزيع القياسي.
4. نمذجة جدول الضوضاء الأمامي في نماذج الانتشار (`Forward Diffusion`) وحساب نسبة الإشارة إلى الضوضاء عبر الزمن.

---

## 3. الشرح المفاهيمي والتقني المركز

### المقارنة المعمارية بين الفضاء الكامن في VAE ومسار الضوضاء في Diffusion

```mermaid
flowchart LR
    X["Input x"] --> ENC["VAE Encoder -> (mu, logvar)"]
    ENC --> REP["Reparameterize: z = mu + eps * sigma"]
    REP --> DEC["VAE Decoder -> x_hat + ELBO(Recon + KL)"]
    X0["Clean x_0"] --> DIFF["Forward Diffusion Schedule<br/>sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*eps"]
    DIFF --> DN["Denoising U-Net / DiT<br/>Predict Added Noise eps"]
```

- **انهيار الفضاء الخلفي (`Posterior Collapse`):** إذا كان المفكك (`Decoder`) قوياً جداً أو كان وزن `KL` مرتفعاً منذ الخطوة الأولى، فقد يتجاهل الفضاء الكامن تماماً (`mu=0, var=1`)؛ لذا يُستخدم إحماء تدريجي لمعامل `beta`.
- **قوة الانتشار التدريجي:** توزيع عملية التحويل على `T` خطوات صغيرة يجعل كل خطوة إزالة ضوضاء أسهل بكثير من توليد عينة معقدة بقفزة واحدة.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| أخذ عينة عشوائية مباشرة `N(mu, sigma^2)` بدون إعادة تموضع | انقطاع الرسم البياني للتدرج وعجز المشفر عن التحديث بالانتشار العكسي | فصل العشوائية في متغير خارجي `eps ~ N(0, I)` وحساب `z = mu + eps * sigma` |
| إغفال عامل الاستقرار أو رفع `beta` في `KL` باكراً في التدريب | ظهور `Posterior Collapse` وإنتاج مخرجات باهتة متشابهة | استخدام إحماء تدريجي (`KL Warmup`) يبدأ بقيمة `beta=0` ويرتفع تدريجياً إلى `1.0` |
| اختيار جدول `beta` سريع التشبّع في نماذج الانتشار | تحول البيانات لضوضاء خالصة في أول `15%` من الخطوات وهدر بقية السعة | فحص منحنى `alpha_bar_t` أو اعتماد جدول `Cosine Schedule` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Kingma & Welling — Auto-Encoding Variational Bayes (VAE)](https://arxiv.org/abs/1312.6114) — الورقة البحثية المؤسسة لنموذج `VAE` ومعادلة `ELBO` وحيلة إعادة التموضع.
- [Ho et al. — Denoising Diffusion Probabilistic Models (DDPM)](https://arxiv.org/abs/2006.11239) — الصياغة العملية الحديثة لجدولة الضوضاء ومسار إزالة الضوضاء.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Building makemore (Language Modeling)](https://www.youtube.com/watch?v=PaCmpygFfXo) *(EN)* — *أسس النماذج التوليدية وتعلّم توزيع الاحتمالات.*
- [Umar Jamil — Coding a Vision-Language Model from Scratch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN)* — *بناء وتدريب المعماريات التوليدية المتقدمة من الصفر.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال دالتي `reparameterize` و`kl_divergence_gaussian` وحساب `ELBO` لنموذج `VAE`، بالإضافة إلى محاكاة جدول بيتا الخطي ومسار الانتشار الأمامي `forward_diffusion_sample` عبر `100` خطوة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/vae_and_diffusion_basics.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — المعماريات التوليدية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] كتابة معادلة `KL Divergence` المغلقة لتوزيعين غاوسيين والتحقق من تصفيرها عند `(mu=0, logvar=0)`.
- [ ] تفسير كيف توازن `alpha_bar_t` بين الإشارة الأصلية والضوضاء المضافة في كل خطوة زمنية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/vae_and_diffusion_basics.py`](examples/vae_and_diffusion_basics.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-2-intermediate/10-transfer-learning/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-representation-and-contrastive-learning/README.md)
