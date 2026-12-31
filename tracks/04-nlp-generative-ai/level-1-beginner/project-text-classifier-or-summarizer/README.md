[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المحطة السابقة: أساسيات النماذج اللغوية](../04-language-models-basics/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المتوسط](../../level-2-intermediate/README.md)

---

# مشروع المستوى المبتدئ — `Text Classifier or Summarizer` | حزمة فرز وتصنيف النصوص العربية والإنجليزية

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`04-nlp-generative-ai`) — مشروع المستوى المبتدئ (`Level 1 Capstone`) |
| **الوقت الواقعي** | **420 دقيقة (`7 ساعات`)** (`75 د` بناء مجموعة التذاكر ثنائية اللغة `360` تذكرة والمطبّع العربي الواعي بالمهمة وتدقيق انعدام تسرب شبه المكررات عبر `rapidfuzz` + `120 د` بناء خط الأساس `Char(3-5)+Word TF-IDF + LogisticRegression` ومصنّف `BertForSequenceClassification` مدمج مع مقطّع `Rust BPE` محلي + `105 د` حفظ/استعادة `SafeTensors` وبصمة `SHA-256` واختبارات `CheckList` وشرائح الفصحى واللهجات + `120 د` اختبارات `pytest` وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | `CPU` محلي (حزمة `Python` معيارية عبر `starter/pyproject.toml` بلا أي اتصال شبكي، مع حفظ `SafeTensors` واختبارات `pytest` حتمية) |
| **المتطلبات السابقة** | إكمال محطات المستوى المبتدئ (`01` و`01b` و`02` و`03` و`04`) |
| **الحزم الفعلية** | `torch>=2.5`، `transformers>=4.46`، `tokenizers>=0.20`، `scikit-learn>=1.5`، `rapidfuzz>=3.9`، `safetensors>=0.4`، `numpy>=1.26`، `pydantic>=2.9` |
| **الشهادة المقترحة** | [NVIDIA-Certified Associate: Generative AI LLMs (NCA-GENL)](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/nlp_triage_pkg/`](starter/nlp_triage_pkg/__init__.py) · [`starter/nlp_triage_pkg/evaluate.py`](starter/nlp_triage_pkg/evaluate.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

يركّب هذا المشروع الختامي مهارات المستوى المبتدئ الخمس في حزمة إنتاجية معيارية (`nlp_triage_pkg`) لفرز تذاكر العملاء ثنائية اللغة (العربية الفصحى واللهجة السعودية/الخليجية والمصرية والتبديل اللغوي العربي-الإنجليزي والإنجليزية) عبر `4` نوايا حرجة (`billing_payments` و`technical_bug` و`account_access` و`security_fraud`)، مستبدلاً السكربت البسيط القديم بهندسة قابلة للتدقيق في الإنتاج:

1. **مجموعة بيانات ثنائية اللغة نظيفة وتدقيق تسرب `rapidfuzz` (`dataset_and_norm.py`):** `360` تذكرة واقعية موزّعة عبر `5` شرائح لغوية (`msa` و`saudi_gulf` و`egyptian` و`code_switch` و`english`) مع مطبّع عربي واعٍ بالمهمة (`normalize_arabic_for_triage`) وتقسيم مجموعي صارم (`Train / Val / Locked Test`) تتحقق فيه الدالة **`assert_no_near_duplicate_leakage()`** عبر `rapidfuzz.fuzz.token_set_ratio < 85.0` من عدم تسرّب أي تذكرة شبه مكررة بين التدريب والاختبار.
2. **مقارنة عادلة بين خط أساس متناثر قوي و`Transformer` عصبي محلي (`models.py`):**
   - **خط الأساس المتناثر (`Char(3-5)+Word TF-IDF + LogisticRegression`):** سريع على `CPU` وقابل للتفسير ويلتقط اللواصق العربية واللهجات.
   - **مصنّف المحوّل المدمج (`transformers.BertForSequenceClassification`):** مبني من `BertConfig` صريح (`hidden_size=48`، طبقتان، `4` رؤوس انتباه، صفر شبكة) مع مقطّع `Rust ByteLevel BPE` محلي وتدريب `AdamW` وحفظ أفضل وزن عبر **`safetensors.torch`** مع بصمة **`SHA-256`** والتحقق البتي من تطابق `logits` (`torch.allclose`) بعد إعادة التحميل.
3. **التقييم السلوكي وشرائح اللهجات وتقرير `Pydantic v2` (`evaluate.py`):** حساب `Macro-F1` و`Micro-F1` وتقارير الفئات الفردية على شريحة الاختبار المقفلة (`Locked Test`)، وتشغيل اختبارات **`CheckList`** السلوكية (النفي والتشويش `DIR` وثبات التبديل اللغوي `INV`)، وتفصيل شرائح الفصحى مقابل اللهجات، وتصدير تقرير `NLPTriageReport` بصيغة `JSON`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **خط الأساس الأول لفرز التذاكر ثنائية اللغة** | **`Char(3-5)+Word TF-IDF` + `LogisticRegression` مع تطبيع عربي واعٍ بالمهمة** | انتقل إلى مشفّر عصبي مدرّب مسبقاً (`CAMeLBERT` / `MARBERT` / `BGE-M3`) عندما يتطلب الفرز فهماً دلالياً معقداً أو نفيّاً متعدد الجمل | القفز مباشرةً إلى نموذج `LLM` مكلف دون بناء خط أساس متناثر سريع وقياس الفجوة الحقيقية |
| **ضمان نزاهة تقسيم البيانات النصية** | **التقسيم المجموعي (`GroupShuffleSplit`) متبوعاً ببوابة `rapidfuzz` (`token_set_ratio < 85`)** | أضف `MinHash / LSH` عند تجاوز حجم البيانات `100k` تذكرة | التقسيم العشوائي الخام الذي يسمح بتسرب التذاكر المكررة بين التدريب والاختبار |
| **حفظ أوزان نماذج `Transformers` الإنتاجية** | **`safetensors.torch.save_file` + بصمة `SHA-256` + اختبار تطابق `logits`** | استخدم `ONNX` أو تكميم `INT8` فقط بعد تثبيت مرجعية `SafeTensors` | حفظ أوزان `PyTorch` بصيغة `pickle` غير مدققة أو تقييم `Locked Test` قبل التحقق من الاستعادة |
| **بوابة قبول الإطلاق (`Release Gate`)** | **`Macro-F1` + تقرير الفئات النادرة + شرائح اللهجات (`MSA` ضد الخليجية والمصرية) + اختبارات `CheckList`** | أضف مراجعة بشرية دورية على التذاكر منخفضة الثقة | الاكتفاء بمقياس `Accuracy` الإجمالي الذي يخفي فشل فئة `security_fraud` أو انهيار اللهجات |

> **متى يكفي `Char+Word TF-IDF` ومتى نرقّيه إلى `Transformer` مضبوط بدقة؟**
> على `360` تذكرة مصنّفة عبر عدة لهجات، يثبت هذا المشروع عملياً أن خط الأساس المتناثر **`Char(3-5)+Word TF-IDF + LogisticRegression`** يحقق أداءً فائقاً ومنافساً أو متفوقاً على شبكة `BERT` صغيرة مدرّبة من الصفر، وبزمن استدلال يقل عن ملي ثانية! أما عند توافر آلاف الأمثلة أو الحاجة لتفكيك جمل نفي معقدة أو تلخيص توليدي، فستنتقل في [المستوى المتوسط](../../level-2-intermediate/README.md) إلى ضبط نماذج `Transformers` المدرّبة مسبقاً (`Fine-tuning`) وتقنيات `RAG`.

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    RAW["1. dataset_and_norm.py<br/>360 Bilingual Tickets (4 Intents · 5 Subgroups)<br/>Arabic Normalizer + rapidfuzz Leakage Gate"] --> SP["2a. Sparse Baseline<br/>Char(3-5)+Word TF-IDF + LogReg"]
    RAW --> BT["2b. Offline Neural Baseline<br/>Rust BPE + BertForSequenceClassification<br/>AdamW -> SafeTensors + SHA-256"]
    SP --> EV["3. evaluate.py<br/>Locked Test Macro/Micro-F1<br/>MSA vs Dialect Slices + CheckList DIR/INV"]
    BT --> EV
    EV --> RPT["4. NLPTriageReport (Pydantic v2 JSON)"]
```

### المعادلات الحاكمة للتقييم العادل وبوابة عدم التسرب

1. **مقياس `Macro-F1` العادل عبر النوايا الأربع (لحماية الفئات الحرجة مثل `security_fraud`):**

$$\text{Macro-F1} = \frac{1}{4}\sum_{c=1}^{4}\frac{2\,P_c R_c}{P_c + R_c}$$

2. **بوابة انعدام تسرب شبه المكررات بين شريحة التدريب وشريحة التقييم (`rapidfuzz`):**

$$\max_{x \in \mathcal{D}_{\text{eval}}}\;\max_{u \in \mathcal{D}_{\text{train}}}\;\text{TokenSetRatio}\!\left(\mathcal{N}(x),\,\mathcal{N}(u)\right) < 85.0$$

---

## 3. أعطال أنظمة الفرز اللغوي الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب قوالب التذاكر المكررة** | `Val Macro-F1` يقترب من `1.00` مع انهيار مفاجئ في الإنتاج | تقسيم عشوائي وزّع نسخ العنقود الواحد بين التدريب والاختبار | تفعيل `assert_no_near_duplicate_leakage()` مع `GroupShuffleSplit` |
| **2. تباين إملائي وأرقام هندية غير موحدة** | فقدان إشارات حرجة مثل `٥٠٢` مقابل `502` أو `أخطاء` مقابل `اخطاء` | غياب التطبيع العربي الواعي بالمهمة قبل استخراج الميزات | تمرير جميع النصوص عبر `normalize_arabic_for_triage()` في التدريب والاستدلال |
| **3. انحراف صامت بعد حفظ نموذج `BERT`** | اختلاف تصنيف التذاكر بعد إعادة تحميل الأوزان من القرص | عدم حفظ التنسورات المتصلة أو غياب التحقق البتي بعد الاستعادة | الحفظ عبر `safetensors.torch.save_file` وفحص `SHA-256` و`torch.allclose` |
| **4. إخفاق شريحة اللهجات والتبديل اللغوي** | دقة مرتفعة على الفصحى والإنجليزية مع إخفاق في الخليجية والمصرية | غياب تفصيل الأداء حسب الشريحة اللغوية واختبارات `CheckList` | فرض تقرير `subgroup_slices` واختبارات `Negation` و`CodeSwitch_INV` |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة `Python` معيارية متعددة الملفات جاهزة للتشغيل والتوسيع:
- [`starter/README.md`](starter/README.md) — تعليمات التشغيل السريع وهيكلة حزمة `nlp_triage_pkg`.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف الحزمة وتبعياتها ومجموعة `dev` (`PEP 735`).
- [`starter/nlp_triage_pkg/dataset_and_norm.py`](starter/nlp_triage_pkg/dataset_and_norm.py) — بناء `360` تذكرة ثنائية اللغة، المطبّع العربي الواعي بالمهمة، وتدقيق `rapidfuzz`.
- [`starter/nlp_triage_pkg/models.py`](starter/nlp_triage_pkg/models.py) — مقطّع `Rust BPE` المحلي، وخط الأساس `Char(3-5)+Word TF-IDF + LogisticRegression`، ومصنّف `BertForSequenceClassification` مع حفظ `SafeTensors` وبصمة `SHA-256`.
- [`starter/nlp_triage_pkg/evaluate.py`](starter/nlp_triage_pkg/evaluate.py) — محرك التقييم (`Macro/Micro-F1`، شرائح الفصحى واللهجات، اختبارات `CheckList`، ونقطة التشغيل الطرفية وتصدير `NLPTriageReport`).

```bash
# التشغيل الكامل لخط الفرز والتقييم من داخل مجلد المشروع
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 starter/nlp_triage_pkg/evaluate.py

# تشغيل حزمة اختبارات القبول الكاملة
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **التطبيع العربي وانعدام تسرب `rapidfuzz`** | 25% | تغطية `360` تذكرة واجتياز `assert_no_near_duplicate_leakage` (`0` تسرب في `Val` و`Locked Test`) |
| **أداء خط الأساس المتناثر و`BERT` المحلي** | 25% | تحقيق `Char+Word TF-IDF` لمقياس `Macro-F1 >= 0.85` و`BertForSequenceClassification` لمقياس `Macro-F1 >= 0.70` |
| **حفظ `SafeTensors` وبصمة `SHA-256` وتطابق `logits`** | 25% | تحقق `torch.allclose(..., atol=1e-6)` بعد إعادة التحميل ومطابقة بصمة `SHA-256` |
| **شرائح اللهجات و`CheckList` ونظافة الحزمة** | 25% | تغطية الشرائح الخمس واختبارات النفي والتبديل اللغوي وصحة `NLPTriageReport` ونجاح `pytest` بنسبة `100%` |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Hugging Face Transformers — BERT Model Documentation](https://huggingface.co/docs/transformers/model_doc/bert) — التوثيق الرسمي لإعداد `BertConfig` و`BertForSequenceClassification`.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — التوثيق الرسمي لحفظ واستعادة الأوزان بأمان بلا `pickle`.
- [RapidFuzz Official Documentation](https://rapidfuzz.github.io/RapidFuzz/) — التوثيق الرسمي لدوال `token_set_ratio` لاكتشاف تسرب شبه المكررات.
- [Ribeiro et al. (ACL 2020) — Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442/) — المرجع التأسيسي للاختبارات السلوكية ومقاييس الثبات والتوجيه.
- [scikit-learn — Metrics and Scoring Documentation](https://scikit-learn.org/stable/modules/model_evaluation.html) — المرجع الرسمي لحساب `Macro-F1` و`Micro-F1` وتقارير الفئات.

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع الاختبارات في [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات في أقل من `4` ثوانٍ.
- [ ] نشر حزمة `nlp_triage_pkg` على GitHub مع تقرير `NLPTriageReport` ونتائج شرائح اللهجات وبصمة `SafeTensors`.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتوسط](../../level-2-intermediate/README.md).

[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المستوى التالي: المتوسط](../../level-2-intermediate/README.md)
