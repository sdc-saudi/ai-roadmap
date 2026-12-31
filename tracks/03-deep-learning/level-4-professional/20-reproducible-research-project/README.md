[المحطة السابقة: السلامة وبطاقات النماذج](../19-safety-and-model-cards/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى: خط تعلّم عميق قابل للتوسع](../project-optimize-document-scalable-dl-pipeline/README.md)

---

# المحطة 20 — `Reproducible Research Project` | مشروع بحثي قابل لإعادة الإنتاج (`Determinism` و`5-Seed Ablations` و`Student-t`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/20-reproducible-research-project/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **210 دقائق** (`45 د` معادلات توزيع `Student-t` والاختبار المزدوج وحجم الأثر `Cohen's d_z` وخطأ `z = 1.96` + `60 د` تنفيذ منصة تجارب الاستبعاد الحقيقية في `PyTorch` عبر `5` بذور مع إثبات التطابق الحرفي + `55 د` تحليل الرسوم التشخيصية وإتمام `# TODO` + `50 د` بوابة `pytest` وتصدير بيان `JSON`) |
| **المتطلبات السابقة** | [المحطة 19 — السلامة وبطاقات النماذج](../19-safety-and-model-cards/README.md) |
| **الحزم الفعلية** | `torch>=2.5`، `scipy>=1.13`، `numpy>=1.26`، `matplotlib>=3.8`، `pydantic>=2.9` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/reproducible_ablation_harness.py`](examples/reproducible_ablation_harness.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_reproducible_ablation_checkpoint.py`](tests/test_reproducible_ablation_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

إعلان تفوّق معمارية جديدة استناداً إلى بذرة عشوائية واحدة محظوظة (`seed=42`) أو إلى فاصل ثقة تقريبي مضلل (`z = 1.96` على `n = 5` بذور!) هو أحد أوسع أخطاء البحث التطبيقي انتشاراً. فعندما يكون عدد البذور صغيراً ($n = 5$، درجات الحرية $\nu = n - 1 = 4$)، تبلغ القيمة الحرجة الدقيقة لتوزيع **`Student-t`** عند ثقة `95%` بالضبط $t_{0.975, 4} = 2.7764$؛ أي إن استخدام التقريب الطبيعي `z = 1.96` يقلّص عرض فاصل الثقة بنسبة **`29.41%`** ويخلق إيحاءً زائفاً بالدلالة الإحصائية!

ينفّذ هذا المختبر في [`examples/reproducible_ablation_harness.py`](examples/reproducible_ablation_harness.py) منصة تجارب بحثية حقيقية في `PyTorch` دون أي أرقام مصطنعة:
- **الحتمية الرقمية والتحقق الحرفي (`Bitwise Determinism`):** تثبيت مولّدات `random` و`numpy` و`torch.manual_seed` وتفعيل `torch.use_deterministic_algorithms(True)`، ثم إعادة تشغيل التكوين نفسه مرتين متتاليتين وإثبات أن الفارق الأقصى في اللوجيتات والدقة يساوي صفراً حرفياً (`0.0`).
- **دراسة استبعاد منضبطة عبر `5` بذور حقيقية (`DeepAblationNet`, `d=32`, `depth=12`):** تدريب شبكة عميقة فعلية على مجموعة بيانات تصنيف غير خطية عبر `5` بذور مطابقة (`11` و`22` و`33` و`44` و`55`) مع عزل محورين حقيقيين:
  1. **محور المعمارية:** شبكة عميقة مسطّحة دون تطبيع أو وصلات متبقية مقابل **`Pre-Norm Residual + nn.RMSNorm`**.
  2. **محور جدول التعلّم:** معدل تعلّم ثابت مقابل **`Linear Warmup + Cosine Annealing`**.
- **الاستدلال الإحصائي الدقيق عبر `scipy.stats` وبيان التجربة (`Manifest JSON`):** حساب فواصل ثقة `Student-t` الدقيقة (`t.ppf(0.975, df=n-1)`)، واختبار **`Paired Two-Sided Student-t`** (`scipy.stats.ttest_rel`) على فروق البذور المطابقة $\Delta_i = y_i^{(B)} - y_i^{(A)}$، وحجم الأثر **`Cohen's d_z`**، وتصدير بيان `Pydantic v2` موثّق ببصمة `SHA-256` وإصدارات المكتبات.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد البحثي والهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **تقدير عدم اليقين لعدد بذور صغير (`n = 3..10`)** | **فاصل ثقة `Student-t` الدقيق (`df = n - 1`) + اختبار `Paired t-test` عبر بذور مطابقة + `Cohen's d_z`** | استخدم `Stratified Bootstrap` أو `Wilcoxon Signed-Rank` عندما يتضح انحراف حاد عن التوزيع الطبيعي للفروق | استخدام `z = 1.96` على `n = 5` بذور (خطأ تقليص `29.4%`) أو إعلان تحسّن من بذرة يتيمة |
| **تصميم دراسة الاستبعاد (`Ablation Study`)** | **تغيير عامل واحد فقط في كل صف مع تثبيت البذور والبيانات وتوليد `SHA-256 config_hash`** | استخدم تصميم عاملي كامل (`Full Factorial`) عند توقع تفاعل قوي بين عاملين (مثل المعمارية وجدول التعلّم) | تغيير المعمارية والمحسن ومعدل التعلّم معاً ثم نسبة التحسّن لأحدها فقط |
| **إعادة الإنتاج وتوثيق التجربة** | **`torch.use_deterministic_algorithms(True)` + بيان `JSON` يحفظ البذور والإصدارات والبصمة** | استخدم `warn_only=True` في تدريب `GPU` واسع النطاق مع توثيق التشتت عبر `5` بذور بدلاً من توقع تطابق البتات عبر عتاد مختلف | الاعتماد على لقطات شاشة أو دفاتر غير محفوظة المخرجات دون تسجيل `config_hash` وإصدار `PyTorch` |

> **حدود الحتمية المطلقة على `GPU` (`cuBLAS` / `Atomic Adds`)**
> 1. **العمليات الذرية المتوازية (`atomicAdd`):** بعض نوى `CUDA` مثل `scatter_add_` و`index_add_` و`MaxPool` العكسي تجمع التدرجات بترتيب غير مضمون بين خيوط البطاقة؛ وبما أن جمع الأعداد العائمة (`FP32 / BF16`) غير تجميعي (`(a+b)+c != a+(b+c)`)، تظهر فروق ضئيلة (`1e-6`–`1e-4`) حتى مع تثبيت البذرة ما لم تُفعَّل البدائل الحتمية الأبطأ.
> 2. **اختلاف خوارزميات `cuBLAS / cuDNN` وتباين العتاد:** تتطلب الحتمية الصارمة على `CUDA` ضبط متغير البيئة `CUBLAS_WORKSPACE_CONFIG=:4096:8` وتعطيل `torch.backends.cudnn.benchmark`، ومع ذلك لا تضمن `PyTorch` تطابق البتات عبر معماريات `GPU` مختلفة (مثل `T4` مقابل `H100`) أو بين `CPU` و`GPU`.
> 3. **الحل الهندسي العملي:** افصل بين **التحقق الحتمي المحلي** (`CPU` أو `GPU` واحد ببذرة ثابتة لكشف أخطاء الكود بتطابق `0.0`) وبين **الصرامة الإحصائية متعددة البذور** (`5+` بذور + اختبار `Paired Student-t`) لإثبات أن مكسب المعمارية حقيقي وأكبر من ضوضاء التهيئة والعتاد.

---

## 2. الآلية الرياضية والحدس الإحصائي (`KaTeX`)

```mermaid
flowchart LR
    CFG["AblationRunConfig<br/>SHA-256 Hash + Deterministic Ops"] --> BIT{"Bitwise Repeat Check<br/>Run A == Run B (diff == 0.0)?"}
    BIT -- "Yes" --> SWEEP["5-Seed Controlled PyTorch Sweep<br/>Plain MLP vs +PreNorm RMSNorm vs +Cosine Warmup"]
    SWEEP --> STAT["Exact Student-t CI (df=4, t=2.7764)<br/>Paired ttest_rel + Cohen's d_z"]
    STAT --> MAN["Pydantic v2 Manifest JSON<br/>+ 3-Panel Diagnostic PNG"]
```

### 1. لماذا يخطئ `z = 1.96` بنسبة `29.4%` عند `n = 5` بذور؟

عند تقدير متوسط أداء نموذج من عينة صغيرة $n$ بانحراف معياري عيني $s$ ($\text{ddof}=1$)، يجب استخدام القيمة الحرجة $t_{1-\alpha/2,\,n-1}$ لا $z_{0.975} = 1.96$:

$$\text{CI}_{95\%}(\bar{x}) = \bar{x} \pm t_{0.975,\,n-1}\,\frac{s}{\sqrt{n}}, \qquad 1 - \frac{1.96}{t_{0.975,\,4}} = 1 - \frac{1.96}{2.7764} = 29.41\%$$

### 2. اختبار `Student-t` المزدوج (`Paired t-test`) وحجم الأثر (`Cohen's d_z`)

بما أن النموذج الأساسي $A$ والمرشّح $B$ يُدرّبان على البذور الخمس المطابقة نفسها، نحسب متجه الفروق المزدوجة $\Delta_i = y_i^{(B)} - y_i^{(A)}$ بمتوسط $\bar{\Delta}$ وانحراف معياري $s_\Delta$:

$$t_{\text{paired}} = \frac{\bar{\Delta}}{s_\Delta / \sqrt{n}} \sim t_{n-1}, \qquad \text{CI}_{95\%}(\bar{\Delta}) = \bar{\Delta} \pm t_{0.975,\,n-1}\,\frac{s_\Delta}{\sqrt{n}}, \qquad d_z = \frac{\bar{\Delta}}{s_\Delta}$$

يلغي الاختبار المزدوج التباين المشترك بين البذور ويكشف بدقة ما إذا كان التحسّن حقيقياً (`p < 0.05` وفاصل ثقة لا يتضمن الصفر) ومهماً عملياً ($|d_z| \ge 0.8$).

---

## 3. أعطال إعادة الإنتاج والإحصاء البحثي ودليل الإصلاح السريع

| العطل البحثي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. استخدام `z = 1.96` على `n = 5` بذور** | فواصل ثقة ضيقة زائفاً بنسبة `29.4%` وإدعاء دلالة غير حقيقية | تجاهل تباين تقدير $s$ في العينات الصغيرة | استخدام `scipy.stats.t.ppf(0.975, df=n-1)` دائماً وحفظ `t_critical_95` في البيان |
| **2. مقارنة المتوسطين بشكل مستقل بدل الاختبار المزدوج** | فقدان القوة الإحصائية وتضخم التباين بسبب سهولة أو صعوبة بذرة معينة | إهمال الاقتران الطبيعي للبذور بين التجربة وخط الأساس | استخدام `scipy.stats.ttest_rel(b, a)` وحساب `Cohen's d_z` على الفروق $\Delta_i$ |
| **3. تسرّب عشوائية غير مثبّتة بين التشغيلين** | تغيّر الدقة عند إعادة تشغيل السكربت نفسه على `CPU` | نسيان تهيئة `numpy` أو عدم استدعاء `torch.use_deterministic_algorithms(True)` | استدعاء `set_deterministic_seed(seed)` قبل كل تجربة وفحص `repeat_logit_diff == 0.0` |
| **4. استنتاجات مبنية على أرقام محاكاة بدل تدريب حقيقي** | أرقام مصطنعة لا تعكس سلوك التدرجات أو تلاشيها في الشبكات العميقة | استبدال التدريب الفعلي بصيغة عشوائية بسيطة | تدريب نماذج `PyTorch` حقيقية (معمارية مدمجة سريعة) وتسجيل منحنيات التعلّم الكاملة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: مخطط البذور الخمس مع فواصل `Student-t` الدقيقة، ومقارنة خطأ `z = 1.96` (`-29.4%`)، ومنحنيات التعلّم بمدى `Mean ± Std` عبر البذور، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/reproducible_ablation_harness.py --out /tmp/sdc_t03_s20.png --manifest-json /tmp/sdc_t03_s20_manifest.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_reproducible_ablation_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع رسمية وأوراق منهجية
- [PyTorch Documentation — Reproducibility Notes](https://docs.pytorch.org/docs/stable/notes/randomness.html) — المرجع الرسمي لضبط البذور والخوارزميات الحتمية وقيود `cuBLAS` في `PyTorch`.
- [Pineau / NeurIPS — ML Reproducibility Checklist (PDF)](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf) — القائمة المرجعية المعتمدة في مؤتمر `NeurIPS` لتوثيق التجارب ودراسات الاستبعاد.
- [Pineau et al. — Improving Reproducibility in Machine Learning Research (arXiv:2003.12206)](https://arxiv.org/abs/2003.12206) — تقرير برنامج إعادة الإنتاج في `NeurIPS` وتحليل التباين الإحصائي للتجارب.
- [SciPy Documentation — `scipy.stats.ttest_rel`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html) — التوثيق الرسمي لاختبار `Student-t` المزدوج ثنائي الطرف للعينات المترابطة.

### شروحات فيديو مختارة (YouTube)
- [StatQuest with Josh Starmer — Confidence Intervals, Clearly Explained!!!](https://www.youtube.com/watch?v=TqOeMYtOc1w) *(EN — شرح بصري واضح لمعنى فواصل الثقة وكيفية تفسيرها في التجارب العلمية)*.
- [StatQuest with Josh Starmer — p-values: What they are and how to interpret them](https://www.youtube.com/watch?v=vemZtEM63GY) *(EN — التفسير الصحيح لقيم `p-value` وتجنب الأخطاء الشائعة في اختبار الفرضيات)*.
- [StatQuest with Josh Starmer — Using Linear Models for t-tests and ANOVA, Clearly Explained!!!](https://www.youtube.com/watch?v=NF5_btOaCig) *(EN — ربط اختبارات `t-test` ومقارنة النماذج بالإطار الإحصائي الموحد)*.

---

[المحطة السابقة: السلامة وبطاقات النماذج](../19-safety-and-model-cards/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى: خط تعلّم عميق قابل للتوسع](../project-optimize-document-scalable-dl-pipeline/README.md)
