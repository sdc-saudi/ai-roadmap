[الوحدة السابقة: التفاضل والتدرجات والتحسين](../12-calculus-and-optimization/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [اختر مسارك التخصصي](../../README.md#جدول-المسارات-الثمانية)

# الاحتمالات والإحصاء ونظرية المعلومات (التوزيعات، بايز و`MLE/MAP`، فترات الثقة، و`Cross-Entropy` و`KL`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/13-probability-statistics-and-info-theory/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | الأساس الرياضي للذكاء الاصطناعي (`Mathematical Foundations for AI`) — دفتر Colab تفاعلي (`Colab Notebook` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`35 د` التوزيعات الاحتمالية وبايز و`MLE/MAP` وفترات الثقة ونظرية المعلومات + `45 د` تنفيذ تجارب `SciPy` البصرية لزمن الاستجابة ذي الذيل الطويل و`KL` + `35 د` إكمال تحدي `# TODO` لخسارة التوكن التالي وتنظيم `KL` + `35 د` بوابة `--out` و`pytest`) |
| **المتطلبات السابقة** | [الوحدة 08 — NumPy وPandas](../08-numpy-and-pandas/README.md) · [الوحدة 10 — تصوير البيانات](../10-data-visualization/README.md) · [الوحدة 11 — الجبر الخطي](../11-linear-algebra-for-ai/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/prob_info_lab.py`](examples/prob_info_lab.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_prob_stats_checkpoint.py`](tests/test_prob_stats_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

كل قرار حرج في هندسة الذكاء الاصطناعي وعلوم البيانات يواجه **عدم اليقين (`Uncertainty`)**: هل ارتفاع زمن استجابة واجهة LLM عند `p99` طبيعي ضمن توزيع `Gamma` ملتوي أم عطل حقيقي؟ هل تحسّن دقة النموذج على `12` عينة تقييم حقيقي أم ضجيج إحصائي ينكشف فوراً عند حساب **فترة ثقة `Student-t`** أو **إعادة المعاينة بالبوتستراب (`Bootstrap CI`)**؟ ولماذا يُدرَّب كل نموذج لغوي كبير بتصغير **الانتروبي المتقاطع (`Cross-Entropy`)** بينما يضبط تدريب **`RLHF`/`DPO`** انحراف السياسة عن النموذج المرجعي عبر **تباعد كولباك–لايبلر (`KL Divergence`)**؟ هذه الوحدة تضع الأساس الاحتمالي والمعلوماتي الدقيق بلغة `NumPy` و`SciPy`.

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- نمذجة المتغيرات العشوائية الأساسية (**برنولي `Bernoulli`**، **الطبيعي `Normal`**، و**غاما `Gamma`** لأزمنة الاستجابة ذات الذيل الطويل `p50/p95/p99`) عبر `scipy.stats` وإثبات فشل التوزيع الطبيعي في تمثيل ذيل `p99`.
- تطبيق **مبرهنة بايز (`Bayes' Theorem`)** لكشف مغالطة المعدل الأساسي (`Base-Rate Fallacy`)، ومقارنة **تقدير الإمكان الأعظم (`MLE`)** ضد **تقدير الاحتمال البعدي الأعظم (`MAP`)** عبر نموذج `Beta-Binomial`.
- بناء ومقارنة **فترة الثقة الطبيعية ($z$-CI)**، و**فترة ثقة `Student-t`** (`scipy.stats.t.interval`)، و**فترة ثقة `Bootstrap`** (`scipy.stats.bootstrap`) على عينات صغيرة وملتوية.
- حساب **انتروبي شانون (`Shannon Entropy`)** و**الانتروبي المتقاطع (`Cross-Entropy`)** و**تباعد `KL Divergence`** عبر `scipy.special.rel_entr`، وربطها مباشرةً بخسارة التوكن التالي (`Next-Token Cross-Entropy`) و**الحيرة (`Perplexity`)** وتنظيم **`RLHF`/`DPO`**.
- اجتياز جميع اختبارات [`tests/test_prob_stats_checkpoint.py`](tests/test_prob_stats_checkpoint.py) بنسبة `100%` وتصدير المخططات عبر `--out`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

اختر الأداة الإحصائية والمقياس المعلوماتي الأنسب لحجم العينة وشكل التوزيع:

| المهمة الهندسية | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **قياس أزمنة الاستجابة (`TTFT` / `Latency`) وتخطيط `SLO`** | **المئينات (`p50/p95/p99`) + ملاءمة توزيع `Gamma`/`LogNormal`** عبر `scipy.stats` | استخدم التوزيع الطبيعي فقط عندما تكون البيانات متماثلة فعلاً (مثل أخطاء قياس متوازنة) | استخدام المتوسط $\pm 2\sigma$ من التوزيع الطبيعي على أزمنة استجابة ملتوية يميناً |
| **فترات الثقة لمقاييس التقييم (`Eval Benchmarks` و`A/B Tests`)** | **`Bootstrap CI`** للعينات الملتوية أو مقاييس النسب غير الخطية (`F1`/`p95`)، و**`Student-t CI`** لمتوسطات العينات الصغيرة ($n < 30$) | يكفي تقريب $z$-CI الطبيعي فقط عند عينات كبيرة ومتقاربة التباين ($n \ge 100$) | استخدام معامل `1.96` الطبيعي على `5` أو `10` تشغيلات عشوائية (`random seeds`) مما يقلّص فترة الثقة ويضخّم الثقة الوهمية |
| **التقدير الاحتمالي عند ندرة البيانات** | **`MAP` / التنظيم البايزي (`Beta-Binomial` أو تنظيم $L_2$)** لتفادي التقديرات المتطرفة `0.0` و`1.0` | يتطابق `MLE` مع `MAP` عملياً عندما يكبر حجم البيانات $n \to \infty$ وتضعف هيمنة التوزيع القبلي | الاعتماد على `MLE` خام (مثل `2/2 = 100%`) لاتخاذ قرارات توجيه أو تسعير في الإنتاج |
| **خسارة التصنيف وتدريب النماذج اللغوية ومواءمتها** | **`logsumexp` المستقر عددياً لحساب `Cross-Entropy`** مع حد **`KL` (`scipy.special.rel_entr`)** في `RLHF`/`DPO` | استخدم `Jensen-Shannon` فقط عند الحاجة لمسافة متماثلة ومحدودة للمراقبة (`Drift`) | حساب `np.log(np.exp(logits) / sum(np.exp(logits)))` المباشر الذي يفيض إلى `inf`/`NaN` عند قيم كبيرة |

> **متى لا يكفي التقييم النقطي (`Point Estimate`) وحده؟**
> إعلان أن النموذج `B` يتفوق على `A` بنتيجة `0.84` مقابل `0.82` دون فترة ثقة أو اختبار دلالة على مجموعة اختبار صغيرة (`n = 30`) هو قرار أعمى. دائماً أرفق مقياس التقييم بفترة ثقة `Student-t` أو `Bootstrap`؛ فإذا تداخلت الفترتان بشدة، فالفرق غير حاسم هندسياً.

---

## الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    OBS["عينات ومشاهدات الإنتاج"] --> DIST["توزيعات: Bernoulli / Normal / Gamma (p50, p95, p99)"]
    OBS --> BAYES["بايز و MLE مقابل MAP (تقليص الانحياز في العينات الصغيرة)"]
    OBS --> CI["فترات الثقة: Student-t مقابل Bootstrap Resampling"]
    DIST --> INFO["نظرية المعلومات: H(P) و H(P,Q) و D_KL(P||Q)"]
    INFO --> LLM["خسارة التوكن التالي (Perplexity) وتنظيم RLHF / DPO"]
```

### 1. مبرهنة بايز (`Bayes`) و`MLE` مقابل `MAP`

تربط مبرهنة بايز الاحتمال البعدي بالمعدل الأساسي (`Prior`) ودقة الكاشف (`Likelihood`):

$$P(H \mid E) = \frac{P(E \mid H) \, P(H)}{P(E \mid H) \, P(H) + P(E \mid \neg H) \, \bigl(1 - P(H)\bigr)}$$

وعند ملاحظة $k$ نجاحاً من $n$ محاولة برنولي، يعطي تقدير الإمكان الأعظم (`MLE`) وتقدير `MAP` مع توزيع قبلي $\text{Beta}(\alpha, \beta)$:

$$\hat{\theta}_{\text{MLE}} = \frac{k}{n}, \qquad \hat{\theta}_{\text{MAP}} = \frac{k + \alpha - 1}{n + \alpha + \beta - 2} \quad (\alpha, \beta \ge 1)$$

هنا نرى المعنى العميق للتنظيم (`Regularization`): المعاملان $\alpha, \beta$ يضيفان "مشاهدات قبلية افتراضية" تمنع النموذج من الجزم بنسبة `100%` أو `0%` بعد تجربتين فقط، ثم يتلاشى أثرهما تدريجياً مع ازدياد $n$.

### 2. فترات الثقة: `Student-t` مقابل الطبيعي و`Bootstrap`

عندما يكون التباين الحقيقي للمجتمع غير معروف ونقدّره بالانحراف المعياري للعينة $s$ على $n$ مشاهدة، فإن فترة الثقة الدقيقة وفق توزيع `Student-t` (بدرجات حرية $\nu = n - 1$) تكون أوسع من فترة $z$ الطبيعية لحماية التغطية في العينات الصغيرة:

$$\text{CI}_{1-\alpha} = \bar{x} \pm t_{\nu,\, 1-\alpha/2} \cdot \frac{s}{\sqrt{n}}$$

أما عندما يكون التوزيع ملتوياً بشدة (مثل أزمنة الاستجابة `Gamma`) أو المقياس غير خطي، فنستخدم **البوتستراب غير المعلمي (`Non-parametric Bootstrap`)** بإعادة السحب مع الإرجاع $B$ مرة لحساب فترة الثقة المئينية مباشرةً من التوزيع التجريبي.

### 3. انتروبي شانون، الانتروبي المتقاطع، تباعد `KL`، وخسارة النماذج اللغوية (`LLMs`)

لتوزيع حقيقي $P$ وتوزيع متوقع من النموذج $Q$ على مفردات متقطعة $\mathcal{V}$:

$$H(P) = -\sum_{x \in \mathcal{V}} P(x)\log_2 P(x), \qquad H(P, Q) = -\sum_{x \in \mathcal{V}} P(x)\log_2 Q(x)$$

$$D_{\text{KL}}(P \,\|\, Q) = \sum_{x \in \mathcal{V}} P(x) \log_2 \frac{P(x)}{Q(x)} \ge 0, \qquad H(P, Q) = H(P) + D_{\text{KL}}(P \,\|\, Q)$$

لاحظ خاصيتين محوريتين في هندسة `LLMs`:
1. **عدم التماثل (`Asymmetry`):** عموماً $D_{\text{KL}}(P \| Q) \ne D_{\text{KL}}(Q \| P)$؛ فالتباعد الأمامي يفرض تغطية جميع أنماط $P$ (`Mean-Seeking`)، بينما يميل التباعد العكسي للتركيز على نمط واحد (`Mode-Seeking`).
2. **خسارة التوكن التالي والحيرة (`Perplexity`) وتنظيم `RLHF`/`DPO`:** في تدريب LLM على التوكن الصحيح $y^*$ باستخدام `log-softmax` المستقر عددياً:

$$\mathcal{L}_{\text{CE}}(\mathbf{z}, y^*) = -\log \frac{e^{z_{y^*}}}{\sum_j e^{z_j}} = \operatorname{logsumexp}(\mathbf{z}) - z_{y^*}, \qquad \text{PPL} = e^{\mathcal{L}_{\text{CE}}}$$

وفي مواءمة النماذج (`RLHF`/`PPO`/`GRPO`) نضيف حد عقوبة $-\beta \, D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ لمنع السياسة المُدرَّبة من الانهيار والانحراف المفرط عن النموذج المرجعي (`Reward Hacking`).

---

## أعطال الاحتمالات والإحصاء الشائعة في الإنتاج ودليل التشخيص السريع

| العطل الإحصائي أو العددي الشائع | الأثر التشغيلي على النظام | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. مغالطة المعدل الأساسي (`Base-Rate Fallacy`)** | إغراق فرق الأمن بإنذارات كاذبة (`> 80%` كاذبة) رغم دقة كاشف `95%` | تجاهل ندرة الحدث الحقيقي ($P(H) = 0.01$) عند تفسير الحساسية | تطبيق مبرهنة بايز لحساب القيمة التنبؤية الموجبة (`Precision / Posterior`) وضبط العتبة |
| **2. افتراض التوزيع الطبيعي لأزمنة الاستجابة** | تقدير `p99` أقل بكثير من الواقع وإعطاء احتمال لزمن سالب (`< 0 ms`) | استخدام `mean + 2.33 * std` على توزيع ملتوي يميناً | الاعتماد على المئينات التجريبية وملاءمة `scipy.stats.gamma(..., floc=0)` أو `LogNormal` |
| **3. فيضان `softmax` إلى `NaN` في `Cross-Entropy`** | انهيار التدريب أو التقييم عند قيم `logits` كبيرة (`> 710`) | حساب `np.exp(logits)` مباشرة دون طرح الحد الأقصى | استخدام `scipy.special.logsumexp(logits)` لحساب `log_probs = logits - logsumexp(logits)` |
| **4. استخدام $z = 1.96$ على عينات تقييم صغيرة** | فترات ثقة ضيقة زائفاً وقرارات إطلاق نماذج خاطئة | تجاهل عدم اليقين في تقدير الانحراف المعياري $s$ عند $n < 30$ | استخدام `scipy.stats.t.interval` أو `scipy.stats.bootstrap` عند صغر العينة أو التوائها |
| **5. ظهور `0 * log(0) = NaN` أو `inf` في `KL`** | تعطل مراقبة الانزياح أو دالة الخسارة عند احتمالات صفرية | تطبيق `p * np.log(p / q)` يدوياً دون معالجة حالات الصفر | الاعتماد على `scipy.special.rel_entr(p, q)` والتأكد من دعم $Q$ حيثما يكون $P > 0$ |
| **6. تجاهل عدم تماثل `KL Divergence`** | سلوك غير متوقع في التقطير (`Distillation`) أو مواءمة السياسات | تبديل $D_{\text{KL}}(P \,\Vert\, Q)$ مكان $D_{\text{KL}}(Q \,\Vert\, P)$ ظناً أنهما مسافة متماثلة | تحديد اتجاه `KL` صراحةً في المعادلات والاختبارات (`Forward` مقابل `Reverse KL`) |

---

## التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** في الأعلى) لمعاينة **رسوم `Matplotlib` المدمجة فعلياً داخل الدفتر**: لوحة **ملاءمة توزيع `Gamma` مقابل الطبيعي لأزمنة الاستجابة ومقارنة فترات الثقة `Normal` و`Student-t` و`Bootstrap`**، ولوحة **تقليص `MAP` مقابل `MLE` ومقارنة `Entropy` و`Cross-Entropy` وعدم تماثل `KL`**، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل مع خيار التصدير `--out` وبوابة `pytest` من داخل مجلد الوحدة:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/prob_info_lab.py --out /tmp/sdc_prob.png
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_prob_stats_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **الأساس الاحتمالي والمعلوماتي (35 دقيقة):** التوزيعات (`Bernoulli`/`Normal`/`Gamma`)، بايز و`MLE/MAP`، `Student-t`/`Bootstrap`، و`Entropy/CE/KL`.
2. **التطبيق البصري عبر `SciPy` في الدفتر (45 دقيقة):** تشغيل [`notebook.ipynb`](notebook.ipynb) واستكشاف ذيل `p99` وفترات الثقة وعدم تماثل `KL`.
3. **إكمال تحدي المتعلّم `# TODO` (35 دقيقة):** بناء دالة مكافأة مُنظَّمة بتباعد `KL` على نمط `RLHF` (`rlhf_kl_regularized_objective`) والتحقق من سلوك المعامل $\beta$ ومن تطابق `H(P, Q) = H(P) + D_KL(P || Q)`.
4. **بوابة إثبات البناء و`--out` (35 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_prob_stats_checkpoint.py`](tests/test_prob_stats_checkpoint.py) بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Seeing Theory — Visual Introduction to Probability & Statistics (Brown University)](https://seeing-theory.brown.edu/) — مرجع بصري تفاعلي مفتوح لفهم التوزيعات ومبرهنة بايز وفترات الثقة.
- [SciPy Statistical Functions (`scipy.stats`)](https://docs.scipy.org/doc/scipy/reference/stats.html) — التوثيق الرسمي للتوزيعات الاحتمالية واختبارات الفرضيات وملاءمة التوزيعات.
- [SciPy `bootstrap` Official Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) — الدليل الرسمي لحساب فترات الثقة غير المعلمية عبر إعادة المعاينة.
- [SciPy `special.rel_entr` Official Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.rel_entr.html) — المرجع الدقيق لحساب تباعد `KL` باستقرار عددي عند الاحتمالات الصفرية.
- [Dive into Deep Learning — Information Theory (Entropy, Cross-Entropy, KL)](https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/information-theory.html) — فصل متكامل يربط نظرية المعلومات بخسائر التدريب والنماذج التوليدية.
- [Visual Information Theory — Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/) — أفضل شرح هندسي بصري مفتوح لفهم الانتروبي والانتروبي المتقاطع وتباعد `KL`.
- [Stanford CS229 — Probability Theory Review (PDF)](https://cs229.stanford.edu/section/cs229-prob.pdf) — ملخص جامعي منضبط للتوزيعات الشرطية والتوقع والتباين وبايز.

### شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Bayes Theorem, the Geometry of Changing Beliefs](https://www.youtube.com/watch?v=HZGCoVF3YvM) *(EN — الحدس الهندسي لمبرهنة بايز ومغالطة المعدل الأساسي)*.
- [StatQuest — Maximum Likelihood, Clearly Explained](https://www.youtube.com/watch?v=XepXtl9YKwc) *(EN — شرح واضح لمفهوم الإمكان الأعظم `MLE` وكيفية ملاءمة التوزيعات)*.
- [StatQuest — Bootstrapping Main Ideas](https://www.youtube.com/watch?v=isEcgoCmlO0) *(EN — كيف تعمل إعادة المعاينة بالبوتستراب لبناء فترات ثقة موثوقة)*.
- [StatQuest — Entropy for Data Science](https://www.youtube.com/watch?v=YtebGVx-Fxw) *(EN — شرح مبسّط لانتروبي شانون وقياس عدم اليقين في التوزيعات)*.
- [StatQuest — Cross Entropy](https://www.youtube.com/watch?v=6ArSys5qHAU) *(EN — العلاقة المباشرة بين الانتروبي المتقاطع ودالة الخسارة في الشبكات العصبية)*.

[الوحدة السابقة: التفاضل والتدرجات والتحسين](../12-calculus-and-optimization/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [اختر مسارك التخصصي](../../README.md#جدول-المسارات-الثمانية)
