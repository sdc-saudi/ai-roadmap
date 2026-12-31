[المحطة السابقة: تمثيلات النصوص والتضمينات](../02-text-representations-and-embeddings/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات النماذج اللغوية](../04-language-models-basics/README.md)

---

# المحطة 03 — `NLP Tasks and Metrics` | مهام معالجة اللغة ومقاييس تقييمها (`chrF++` و`rapidfuzz` و`CheckList`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-1-beginner/03-nlp-tasks-and-metrics/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المبتدئ (`Level 1: Beginner`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `CPU` بحتمية كاملة باستخدام `sacrebleu` و`rapidfuzz` و`scikit-learn` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` انهيار `BLEU` على اللواصق العربية مقابل `chrF++` و`ROUGE-L` و`distinct-n` + `35 د` كشف تسرب شبه المكررات عبر `rapidfuzz` وتضخم `Macro-F1` + `35 د` اختبارات `CheckList` السلوكية للنفي واللهجات السعودية/الخليجية والتبديل اللغوي + `25 د` معاينة `BPB` ونقد تحيزات محكّمات `LLM` وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 02 — تمثيلات النصوص والتضمينات](../02-text-representations-and-embeddings/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/nlp_evaluation_metrics.py`](examples/nlp_evaluation_metrics.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_nlp_metrics_checkpoint.py`](tests/test_nlp_metrics_checkpoint.py) |
| **امتداد متقدم مرتبط** | [المحطة 04 — أساسيات النماذج اللغوية (`BPB` و`Decoding`)](../04-language-models-basics/README.md) · [المحطة 10 — تقييم جودة النصوص المولّدة](../../level-2-intermediate/10-generation-evaluation/README.md) |

---

## 1. المشكلة الهندسية والقرار المعماري

اختيار مقياس تقييم خاطئ في معالجة اللغة الطبيعية أخطر من تدريب نموذج متوسط الأداء؛ لأن الرقم المضلّل يقنع الفريق بإطلاق نموذج مكسور إلى الإنتاج. في النصوص العربية وثنائية اللغة تحديداً، تتكرر ثلاث كوارث تقييمية صامتة:
1. **انهيار `BLEU` المعتمد على المسافات أمام الصرف واللواصق العربية (`Arabic Clitic Collapse`):** ربط حرف عطف أو جر أو ضمير متصل (`وسيكتبونها` مقابل `سيكتبونها`، و`بالرياض` مقابل `في الرياض`، و`والشركات` مقابل `الشركات`) يكسر تطابق الكلمات التام فيسقط `SacreBLEU` إلى ما دون `20` نقطة رغم أن المعنى متطابق، بينما يلتقط **`chrF++` (`word_order=2`)** تداخل المقاطع الحرفية والكلمات معاً بدقة عالية، ويكشف **`distinct-n`** انهيار التوليد التكراري (`Degeneration`).
2. **تضخّم `Macro-F1` الزائف بسبب تسرب شبه المكررات (`Near-Duplicate Leakage`) واختفاء الفئات النادرة تحت `Accuracy`:** عند وجود تذاكر مكررة مع تعديل طفيف في التشكيل أو علامات الترقيم أو كلمة بادئة (`عاجل:`)، يوزع التقسيم العشوائي (`train_test_split`) نسخ العنقود الواحد بين التدريب والاختبار فينفخ `Macro-F1` إلى قرابة `1.00` بينما الأداء الحقيقي على تذاكر جديدة أقل بأكثر من `20` نقطة؛ ويُكشف هذا التسرب قبل التدريب عبر **`rapidfuzz.fuzz.token_set_ratio`** والتقسيم المجموعي (`GroupShuffleSplit`).
3. **إخفاق السلوك اللغوي خلف رقم تقييم إجمالي واحد (`CheckList` Behavioral Slicing):** قد يحقق المصنّف دقة عالية على الفصحى القياسية ثم ينهار على النفي العامي والفصيح (`مو كويس`، `ما يشتغل`، `غير مقبول`، `not helpful`) أو على شريحة اللهجة السعودية/الخليجية والتبديل اللغوي العربي-الإنجليزي، وهو ما تكشفه اختبارات **`CheckList`** (`DIR` و`INV`) والتقييم المقطعي للشرائح (`Subgroup Slice Audit`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| مهمة معالجة اللغة | التوصية الافتراضية (2026) | متى تضيف مقياساً مكمّلاً؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **التصنيف غير المتوازن (تذاكر / أمان / نوايا)** | **`Macro-F1` + تقرير كل فئة (`Per-Class F1`) بعد تدقيق `rapidfuzz` (`GroupShuffleSplit`)** | أضف `PR-AUC` و`Recall@Fixed-FPR` لفئات الأمان والاحتيال الحرجة | الاكتفاء بمقياس `Accuracy` أو `Micro-F1` أو تقسيم عشوائي دون فحص شبه المكررات |
| **الترجمة وإعادة الصياغة العربية** | **`sacrebleu.corpus_chrf(word_order=2)` (`chrF++`) + مقياس دلالي عصبي (`COMET`)** | أضف `ROUGE-L` للتلخيص الاستخلاصي و`distinct-2` لكشف التكرار التوليدي | الاعتماد على `BLEU` بالمسافات وحده لترتيب نماذج عربية غنية باللواصق |
| **فحص الموثوقية السلوكية قبل الإطلاق** | **مجموعة اختبارات `CheckList` (النفي `DIR` + ثبات اللهجة والتبديل اللغوي `INV` + شرائح `MSA` ضد اللهجات)** | أضف تقييم `LLM-as-a-Judge` مع تبديل المواضع ومعايرة بشرية في [المحطة 10](../../level-2-intermediate/10-generation-evaluation/README.md) | إعلان الجاهزية اعتماداً على رقم `F1` إجمالي واحد يخفي فشل النفي واللهجات |
| **مقارنة النماذج اللغوية ذات المقطّعات المختلفة** | **`Bits-Per-Byte (BPB)` المحسوب على بايتات `UTF-8` كما في [المحطة 04](../04-language-models-basics/README.md)** | استخدم `Perplexity` فقط لمقارنة نقطتي فحص تشتركان في نفس المقطّع تماماً | مقارنة `Perplexity` خام بين نموذجين لكل منهما قاموس ومقطّع مختلف |

> **متى تُضلّلك مقاييس التطابق المعجمي (`BLEU` / `ROUGE`)؟**
> 1. **اللغات ذات الصرف الاشتقاقي واللواصق مثل العربية:** اختلاف سابقة حرف واحد (`و` أو `ب` أو `ف`) أو جمع تكسير يصفّر تطابق الكلمات التام رغم صحة المعنى، لذلك نستخدم **`chrF++`** مع مقاطع الحروف.
> 2. **الترادف وإعادة الصياغة الحرة في الإجابات المفتوحة:** جملتان صحيحتان بمفردات مختلفة تحصلان على `BLEU` و`ROUGE-L` متدنيين رغم تطابقهما الدلالي.
> 3. **تجاهل النفي والوقائع الحرجة:** تغيير كلمة واحدة مثل `لا` أو `غير` أو رقم جرعة دوائية يبقي `BLEU` و`ROUGE-L` أعلى من `85%` بينما المعنى مقلوب تماماً؛ ولا يكشف ذلك إلا اختبارات النفي السلوكية (`CheckList DIR`) والتحقق من الوقائع.
> 4. **انحيازات محكّم `LLM-as-a-Judge` البديل:** اللجوء العشوائي لمحكّم `LLM` دون ضبط يوقعك في **تحيز الطول (`Verbosity Bias`)** و**تحيز الموضع (`Position Bias`)** (تفضيل الإجابة الأولى عند التقارب)، وهو ما يُعالج عملياً بتبديل المواضع ومعايرة القاضي على عينات بشرية في [المحطة 10](../../level-2-intermediate/10-generation-evaluation/README.md).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    GEN["Arabic/Bilingual Generation"] --> CHRF["chrF++ (Char + Word F_beta)<br/>& ROUGE-L (LCS) + distinct-n"]
    CLS["Imbalanced Text Classification"] --> DEDUP["rapidfuzz Near-Dup Audit<br/>(token_set_ratio >= 85 -> Group Split)"]
    DEDUP --> F1["Macro-F1 vs Micro-F1<br/>(Minority Class Visibility)"]
    F1 --> CHK["CheckList Behavioral Suite<br/>(Negation DIR · Dialect Slice · Code-Switch INV)"]
    CHK --> BPB["BPB & Judge Bias Preview<br/>(Bridge to 04/04 & 04/10)"]
```

### 1. مقياس `chrF++` (المتوسط التوافقي الموزون على مقاطع الحروف والكلمات)

يجمع `chrF++` بين مقاطع الحروف ($n = 1\dots 6$) ومقاطع الكلمات ($w = 1\dots 2$) مع إعطاء وزن أعلى للاستدعاء ($\beta = 2$):

$$\text{chrF}_\beta = \left(1 + \beta^2\right)\frac{\text{chrP}\cdot\text{chrR}}{\beta^2\,\text{chrP} + \text{chrR}}, \qquad \beta = 2$$

### 2. مقياس `ROUGE-L` المعتمد على أطول سلسلة فرعية مشتركة (`LCS`)

$$P_{\text{LCS}} = \frac{\text{LCS}(C, R)}{|C|}, \qquad R_{\text{LCS}} = \frac{\text{LCS}(C, R)}{|R|}, \qquad \text{ROUGE-L}_{F_1} = \frac{2\,P_{\text{LCS}}\,R_{\text{LCS}}}{P_{\text{LCS}} + R_{\text{LCS}}}$$

### 3. مقياس `Macro-F1` وتنوع التوليد `distinct-n`

$$\text{Macro-F1} = \frac{1}{K}\sum_{k=1}^{K} \frac{2\,P_k R_k}{P_k + R_k}, \qquad \text{distinct-}n = \frac{\left|\text{Unique } n\text{-grams}\right|}{\left|\text{Total } n\text{-grams}\right|}$$

### 4. معاينة المقياس العادل عبر المقطّعات `Bits-Per-Byte (BPB)`

لأن الخسارة الكلية $\text{NLL}_{\text{total}}$ تُقسَم على عدد بايتات النص الخام $N_{\text{bytes}}$ بدلاً من عدد الرموز المتغير باختلاف المقطّع:

$$\text{BPB} = \frac{\text{NLL}_{\text{total}}}{N_{\text{bytes}}\,\ln 2}$$

---

## 3. أعطال التقييم الشائعة في الإنتاج ودليل التشخيص السريع

| العطل التقييمي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار `BLEU` على نصوص عربية سليمة** | درجة `SacreBLEU < 20` رغم تقييم بشري ممتاز | حساسية التقطيع بالمسافات للواصق العربية (`و/ب/ف/ل/ال`) | اعتماد `sacrebleu.corpus_chrf(word_order=2)` (`chrF++`) مقياساً أساسياً |
| **2. تفاؤل وهمي في `Macro-F1` قبل النشر** | `Macro-F1 > 0.95` محلياً ثم هبوط حاد إلى `< 0.70` في الإنتاج | تسرّب نسخ شبه مكررة (`Near-Duplicates`) بين التدريب والاختبار | فحص التشابه عبر `rapidfuzz.fuzz.token_set_ratio` واستخدام `GroupShuffleSplit` |
| **3. اختفاء فئة نادرة حرجة (`security_fraud`)** | `Accuracy = 0.94` بينما `Recall` لفئة الاحتيال يساوي `0.00` | هيمنة الفئة الكبرى على `Accuracy` و`Micro-F1` | فرض `Macro-F1` وتقارير الفئات الفردية في بوابة القبول الآلي |
| **4. عمى النفي واللهجات (`CheckList Failure`)** | نجاح عالٍ على الفصحى مقابل فشل `> 50%` على `مو كويس` و`غير مقبول` | نموذج أحادي الكلمات مدرّب على الفصحى فقط دون اختبارات سلوكية | بناء اختبارات `CheckList` (`DIR`/`INV`) وتدريب `Char+Word` مع تغطية النفي واللهجات |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab**) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: انهيار `SacreBLEU` أمام اللواصق العربية مقارنةً بمقياسي `chrF++` و`ROUGE-L` وتنوع `distinct-2`، وتضخم `Macro-F1` الناتج عن تسرب شبه المكررات وتوزيع تشابه `rapidfuzz`، ومعدلات اجتياز اختبارات `CheckList` للنفي واللهجة السعودية/الخليجية والتبديل اللغوي، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 examples/nlp_evaluation_metrics.py --out /tmp/sdc_t04_s03.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_nlp_metrics_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Post (WMT 2018) — A Call for Clarity in Reporting BLEU Scores (SacreBLEU)](https://aclanthology.org/W18-6319/) — الورقة المرجعية التي أسّست مكتبة `SacreBLEU` لتوحيد تقطيع وتقييم الترجمة.
- [Popović (WMT 2017) — chrF++: Words Helping Character n-grams](https://aclanthology.org/W17-4770/) — الصياغة الرياضية لمقياس `chrF++` المتفوق على `BLEU` في اللغات الغنية صرفياً كالعربية.
- [Ribeiro et al. (ACL 2020) — Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442/) — منهجية الاختبارات السلوكية (`MFT` و`INV` و`DIR`) لكشف أعطال النفي والثبات اللغوي.
- [Hugging Face — Evaluate Library Documentation](https://huggingface.co/docs/evaluate/index) — التوثيق الرسمي لمقاييس التقييم اللغوي وتقاريرها القياسية.
- [scikit-learn — Metrics and Scoring Documentation](https://scikit-learn.org/stable/modules/model_evaluation.html) — المرجع الرسمي لحساب `Macro-F1` و`Micro-F1` ومقاييس التصنيف غير المتوازن.
- [RapidFuzz Official Documentation](https://rapidfuzz.github.io/RapidFuzz/) — التوثيق الرسمي لخوارزميات المطابقة التقريبية (`token_set_ratio`) لكشف تسرب شبه المكررات بسرعة عالية.

### شروحات فيديو مختارة (YouTube)
- [Hugging Face — What is the BLEU metric?](https://www.youtube.com/watch?v=M05L1DhFqcw) *(EN — شرح مختصر وواضح لآلية حساب `BLEU` ومواضع قصوره في تقييم التوليد)*.
- [DataMListic — BLEU Score Explained](https://www.youtube.com/watch?v=25kutmqou6o) *(EN — تفصيل عملي لدقة مقاطع `n-grams` المقصوصة وعقوبة الإيجاز `Brevity Penalty`)*.
- [John Snow Labs — Beyond Accuracy: Behavioral Testing of NLP Models with CheckList (NLP Summit 2020)](https://www.youtube.com/watch?v=ytN72XLqzhk) *(EN — تطبيق منهجية `CheckList` لاختبار النفي والثبات السلوكي لنماذج اللغة)*.

---

[المحطة السابقة: تمثيلات النصوص والتضمينات](../02-text-representations-and-embeddings/README.md) · [المستوى المبتدئ](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أساسيات النماذج اللغوية](../04-language-models-basics/README.md)
