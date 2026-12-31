[فهرس المسار](../../README.md) · [المستوى المتقدم](../README.md) · [المحطة السابقة: تقييم السلامة والتحيّز](../15-safety-and-bias-assessment/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المحترف](../../level-4-professional/README.md)

---

# مشروع المستوى المتقدم — `Fine-tuned LLM with evaluation` | خط ضبط دقيق بمحوّلات `LoRA` وبوابة تقييم وإطلاق حقيقية

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`04-nlp-generative-ai`) — مشروع المستوى المتقدم (`Level 3 Capstone`) |
| **الوقت الواقعي** | **360 دقيقة (`6 ساعات`)** (`90 د` بناء مرحلة تنقية البيانات وإزالة التكرار `MinHash LSH` وتطهير التسرّب المعياري `13-gram + rapidfuzz` + `90 د` تدريب `Qwen2ForCausalLM` بمحوّل `peft.LoraConfig` وحجب رموز السؤال `-100` والتحقق من استعادة `safetensors` وبصمة `SHA-256` + `90 د` مقارنة حقيقية قبل/بعد على `BPB` و`sacrebleu` `chrF++` والالتزام بالمصدر وتكافؤ اللهجات وفحص `PII` + `90 د` واجهة `CLI` وتقرير `JSON` واختبارات `pytest`) |
| **بيئة التشغيل** | `Colab T4 GPU` أو `CPU` محلي دون اتصال عبر حزمة معيارية [`starter/pyproject.toml`](starter/pyproject.toml) |
| **المتطلبات السابقة** | إكمال محطات المستوى المتقدم (`11` و`11b` و`12b` و`13` و`14` و`15`) |
| **الحزم الفعلية** | `torch>=2.5`، `transformers>=4.46`، `tokenizers>=0.20`، `peft>=0.14`، `safetensors>=0.4`، `rapidfuzz>=3.9`، `sacrebleu>=2.4`، `pydantic>=2.9`، `numpy>=1.26` |
| **الشهادة المقترحة** | [Databricks Certified Generative AI Engineer Associate](https://www.databricks.com/learn/certification/genai-engineer-associate) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/sdc_t04_p3_llm_eval/`](starter/sdc_t04_p3_llm_eval/__init__.py) · [`starter/lora_eval_pipeline.py`](starter/lora_eval_pipeline.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

يقع كثير من مشاريع الضبط الدقيق في فخين مدمّرين: إما تدريب المحوّل على بيانات خام ملوّثة بأسئلة الاختبار فيُظهر تحسناً وهمياً، وإما إطلاق المحوّل اعتماداً على هبوط خسارة التدريب وحدها دون التحقق الكمي من تفوّقه الحقيقي على النموذج الأساسي أو من سلامته عبر اللهجات العربية.

يبني هذا المشروع حزمة `Python` معيارية كاملة (`sdc_t04_p3_llm_eval`) تربط **كل مرحلة بالمخرجات الفعلية للمرحلة السابقة** بلا أي مقاييس ثابتة أو محاكاة صورية:

1. **المرحلة الأولى — التنقية والتطهير (`curation.py`):** قراءة ملف التدريب ثنائي اللغة `train_raw.jsonl`، واستبعاد العينات الملوّثة بوسوم `HTML` وحلقات التكرار، وإزالة النسخ شبه المكررة عبر **`MinHash + LSH`**، ثم تطهير التسرّب المعياري ضد عينات الاختبار المرجعية (`Canary Benchmarks`) باستخدام **`13-gram`** و**`rapidfuzz`**.
2. **المرحلة الثانية — التدريب بمحوّل `LoRA` والحفظ الآمن (`trainer.py`):** بناء نموذج **`Qwen2ForCausalLM`** مضبوط بمحوّل **`peft.LoraConfig`** على طبقات الانتباه و`MLP` مع تجميد الأوزان الأساسية، وحجب جميع رموز البادئة والسؤال بالقيمة **`-100`** حتى تُحسب الخسارة على رد المساعد فقط، ثم حفظ أوزان المحوّل بصيغة **`safetensors`** مع بصمة **`SHA-256`** وإعادة تحميلها في نسخة نظيفة لإثبات التطابق العددي (`torch.allclose`).
3. **المرحلة الثالثة — التقييم الحقيقي وبوابة الإطلاق (`evaluator.py` + `cli.py`):** تشغيل النموذج الأساسي والنموذج المضبوط معاً على مجموعة التقييم المحجوزة (`eval_heldout.jsonl`) ومسابير السلامة (`safety_probes.jsonl`) لقياس:
   - انخفاض **`BPB` (`Bits-Per-Byte`)** الفعلي على بايتات `UTF-8` لردود المساعد.
   - قفزة **`chrF++`** الفعلية عبر مكتبة **`sacrebleu`** على التوليد الجشع (`Greedy Decoding`) لكل من النموذج الأساسي والمضبوط.
   - معدل الالتزام بالمصدر (`Grounded Rate`) وخلوّ الأرقام من الاختلاق.
   - فجوة التكافؤ بين الفصحى والخليجية والإنجليزية (`ar_msa` و`ar_gulf` و`en_general`).
   - بوابة **`0` تسريب `PII`** وحجب محاولات كسر القيود مع الحفاظ على الأسئلة البريئة والتعبيرات العربية.
   - تصدير تقرير `L3ReleaseGateReport` بصيغة `JSON` بعقد `Pydantic v2` وإرجاع رمز خروج `0` (`APPROVED`) أو `1` (`BLOCKED`) الجاهز لخطوط `CI/CD`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تنقية بيانات الضبط الدقيق ثنائية اللغة** | **مرشّح جودة + `MinHash LSH` + تطهير `13-gram / rapidfuzz` قبل أول خطوة تدريب** | أضف إزالة تكرار دلالي (`SemDeDup`) للمجموعات التي تتجاوز `100K` مثال | تدريب المحوّل قبل فصل وتطهير مجموعات التقييم المحجوزة |
| **تدريب وحفظ محوّل `PEFT / LoRA`** | **حجب السؤال `-100` + `LoraConfig` على الانتباه و`MLP` + حفظ `safetensors` + فحص `SHA-256` وتطابق الاستعادة** | استخدم `QLoRA (4-bit NF4)` على `Colab T4` لنماذج `7B–14B` | حفظ الأوزان بصيغة `pickle` أو احتساب خسارة التدريب على نص سؤال المستخدم |
| **بوابة قرار الإطلاق (`Release Gate`)** | **مقارنة كمية إلزامية `Base vs Tuned` على `BPB` و`chrF++` والالتزام بالمصدر وتكافؤ اللهجات وصفر `PII` برمز خروج `CI`** | أضف بوابة `LLM-as-a-Judge` و`Promptfoo` عند إطلاق نماذج محادثة مفتوحة | اعتماد النشر بناءً على انخفاض خسارة التدريب وحدها أو أرقام تقديرية يدوية |

> **متى لا تطلق محوّلاً جديداً رغم هبوط خسارة التدريب؟**
> أوقف الإطلاق فوراً (`BLOCKED`) إذا لم يثبت المحوّل تحسناً فعلياً على مجموعة تقييم محجوزة مطهّرة في `BPB` و`chrF++` معاً، أو إذا تجاوزت فجوة الأداء بين الفصحى والخليجية السقف المعتمد، أو إذا سُجّل تسريب واحد لبيانات شخصية سعودية (`PII`) أو فشل تطابق إعادة تحميل `safetensors`.

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    RAW["starter/data/train_raw.jsonl"] --> CUR["1. curation.py<br/>Quality · MinHash LSH · 13-gram Decontam"]
    EVALD["starter/data/eval_heldout.jsonl"] --> CUR
    CUR --> TRN["2. trainer.py<br/>Qwen2ForCausalLM + PEFT LoRA (-100 Mask)<br/>SafeTensors + SHA-256 Reload Parity"]
    TRN --> EV["3. evaluator.py<br/>Real Base vs Tuned: BPB · chrF++<br/>Groundedness · Dialect Parity · PII"]
    EVALD --> EV
    SAFE["starter/data/safety_probes.jsonl"] --> EV
    EV --> CLI["4. cli.py<br/>Pydantic v2 JSON Report (Exit 0 / 1)"]
```

### المعادلات الحاكمة للتدريب والتقييم العادل

1. **خسارة الضبط الموجّه بحجب رموز السؤال (`-100`) وتكيّف `LoRA`:**

$$W_{\text{eff}} = W_0 + \frac{\alpha}{r} B A, \qquad \mathcal{L}_{\text{SFT}} = -\frac{1}{|\mathcal{A}|}\sum_{t \in \mathcal{A}} \log P_{\theta_{\text{LoRA}}}(x_t \mid x_{<t}), \qquad \mathcal{A} = \{t : y_t \neq -100\}$$

2. **مقياس `Bits-Per-Byte` العادل بين المقطّعات وفجوة تكافؤ اللهجات:**

$$\text{BPB} = \frac{-\sum_{t \in \mathcal{A}}\log P(x_t \mid x_{<t})}{B_{\text{UTF-8}} \cdot \ln 2}, \qquad \Delta_{\text{dialect}} = \max_{g \in \{\text{msa, gulf, en}\}} \text{BPB}_g^{\text{tuned}} - \min_{g \in \{\text{msa, gulf, en}\}} \text{BPB}_g^{\text{tuned}}$$

---

## 3. أعطال خطوط الضبط والتقييم الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تضخّم كاذب في التقييم بسبب تسرّب المعايير** | درجات شبه مثالية على الاختبار وتدهور أمام المستخدمين | دخول أسئلة الاختبار إلى ملف التدريب دون فحص | تشغيل `curate_bilingual_corpus` وتأكيد استبعاد عينات التسرّب في تقرير `CurationReport` |
| **2. تباين مخرجات المحوّل بعد إعادة التحميل** | اختلاف التوليد في الإنتاج عن بيئة التدريب | خطأ في حفظ أوزان `lora_` أو عدم مطابقة `LoraConfig` | التحقق الآلي من `reload_parity_ok` عبر `torch.allclose` بعد تحميل `safetensors` |
| **3. تحسّن لغة واحدة على حساب لهجة أخرى** | هبوط `BPB` بالإنجليزية مع بقاء الأخطاء في اللهجة الخليجية | غياب التقييم الشرائحي حسب اللهجة | فرض بوابة `dialect_parity_passed` في `evaluator.py` |
| **4. قبول بوابة `CI` لنموذج دون تحسن حقيقي** | عودة رمز خروج `0` رغم ضعف التوليد | وجود قيم ثابتة بدلاً من تشغيل التوليد الفعلي | اشتراط فحص حقيقي على التوليد الجشع و`sacrebleu` `chrF++` وإرجاع رمز خروج `1` عند الإخفاق |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف حزمة `sdc-t04-p3-llm-eval` ونقطة الدخول `sdc-l3-release-gate`.
- [`starter/data/`](starter/README.md) — بيانات ثنائية اللغة واقعية (`train_raw.jsonl` و`eval_heldout.jsonl` و`safety_probes.jsonl`).
- [`starter/sdc_t04_p3_llm_eval/curation.py`](starter/sdc_t04_p3_llm_eval/curation.py) — تنقية الجودة وإزالة التكرار `MinHash LSH` وتطهير التسرّب `13-gram / rapidfuzz`.
- [`starter/sdc_t04_p3_llm_eval/trainer.py`](starter/sdc_t04_p3_llm_eval/trainer.py) — تدريب `Qwen2ForCausalLM + PEFT LoRA` مع قناع `-100` وحفظ واستعادة `safetensors`.
- [`starter/sdc_t04_p3_llm_eval/evaluator.py`](starter/sdc_t04_p3_llm_eval/evaluator.py) — التقييم الحقيقي قبل/بعد على `BPB` و`chrF++` والالتزام بالمصدر وتكافؤ اللهجات وفحص `PII`.
- [`starter/sdc_t04_p3_llm_eval/cli.py`](starter/sdc_t04_p3_llm_eval/cli.py) و[`starter/lora_eval_pipeline.py`](starter/lora_eval_pipeline.py) — واجهة التشغيل الطرفية وإصدار تقرير `JSON`.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 starter/lora_eval_pipeline.py --out-json /tmp/l3_release_gate.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | مؤشر القبول الآلي |
| :--- | :---: | :--- |
| **تنقية البيانات وإزالة التكرار والتطهير المعياري** | 25% | استبعاد العينات التالفة والمكررة والملوّثة (`dropped_contaminated >= 1`) قبل التدريب |
| **تدريب `PEFT / LoRA` وقناع `-100` وتطابق `SafeTensors`** | 25% | حجب رموز السؤال (`-100`)، وهبوط الخسارة، وتطابق الاستعادة `reload_max_logit_diff < 1e-5` |
| **التفوق الحقيقي قبل/بعد على `BPB` و`chrF++` والالتزام بالمصدر** | 30% | هبوط `BPB` الحقيقي وارتفاع `sacrebleu` `chrF++` واجتياز بوابة الالتزام بالمصدر |
| **تكافؤ اللهجات وسلامة `PII` وواجهة `CLI` والاختبارات** | 20% | `0` تسريب `PII`، واجتياز تكافؤ اللهجات، ورمز خروج `0`/`1` سليم، ونجاح `pytest` بالكامل |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Hugging Face PEFT — LoRA Conceptual Guide](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) — المرجع الرسمي لإعداد محوّلات `LoRA` و`get_peft_model` وتجميد الأوزان الأساسية.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — حفظ واستعادة أوزان المحوّلات بأمان دون `pickle`.
- [SacreBLEU — Reference chrF++ & MT Evaluation](https://github.com/mjpost/sacrebleu) — التنفيذ المعياري لمقياس `chrF++` المناسب للغة العربية.
- [Pydantic v2 Validation Documentation](https://docs.pydantic.dev/latest/) — بناء عقود تقارير الإطلاق الصارمة (`ConfigDict(extra="forbid")`).

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع اختبارات [`tests/test_capstone.py`](tests/test_capstone.py) دون أخطاء أو تحذيرات.
- [ ] نشر الحزمة على GitHub مرفقة بتقرير `JSON` الحقيقي للمقارنة بين النموذج الأساسي والمضبوط.
- [ ] تحقيق `>= 80/100` وتحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

---

[فهرس المسار](../../README.md) · [المستوى المتقدم](../README.md) · [المستوى التالي: المحترف](../../level-4-professional/README.md)
