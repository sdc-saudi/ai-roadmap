[المحطة السابقة: مشروع المستوى المتوسط](../../level-2-intermediate/project-grounded-rag-assistant/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: ما بعد التدريب ومواءمة DPO وSimPO وORPO](../11b-post-training-sft-dpo-and-alignment/README.md)

---

# المحطة 11 — `Fine-Tuning, PEFT & QLoRA` | تنقية البيانات وتدريب محوّلات `LoRA / QLoRA` والتعبئة المعزولة `4D Packing`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/11-fine-tuning-peft-and-lora/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` لتشغيل `QLoRA` بترميز `4-bit NF4` مع نموذج حقيقي، ومسار محلي حتمي دون اتصال على `CPU` عبر `torch` و`transformers` و`peft` و`safetensors` و`rapidfuzz` و`matplotlib` و`pydantic`) |
| **الوقت الواقعي** | **180 دقيقة** (`35 د` تنقية النصوص العربية والإنجليزية وبناء `MinHash + LSH` وتطهير التسرّب المعياري `13-gram + rapidfuzz` + `45 د` رياضيات `LoRA / QLoRA` وميزانية الذاكرة `VRAM` لنماذج `7B` + `50 د` تطبيق `peft.LoraConfig` وحجب رموز السؤال `-100` والتعبئة المعزولة بقناع `4D Block-Diagonal` والتحقق من تطابق `safetensors` والدمج `merge_and_unload` + `50 د` الدفتر والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [مشروع المستوى المتوسط — منظومة استخراج الكيانات والتوليد المقيّد](../../level-2-intermediate/project-grounded-rag-assistant/README.md) · لمبادئ الشبكات العميقة وتدريب `PyTorch` راجع [المسار 03 — التعلّم العميق](../../../03-deep-learning/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/lora_peft_simulator.py`](examples/lora_peft_simulator.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_peft_lora_checkpoint.py`](tests/test_peft_lora_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يفشل معظم مهندسي النماذج اللغوية في الضبط الدقيق (`Fine-Tuning`) قبل أن تبدأ أول خطوة تدريب بسبب أربعة أعطال هندسية متكررة:

1. **بيانات تدريب ملوّثة ومكررة (`Data Pollution & Benchmark Contamination`):** إدخال وثائق تحتوي على قوالب `HTML` أو حلقات تكرار أو نسخ شبه مكررة يسبّب حفظاً أعمى (`Memorization`) وتضخماً وهمياً في درجات التقييم؛ كما أن تسرّب أسئلة من معايير مثل **`ArabicMMLU`** إلى مجموعة التدريب يُفسد مصداقية القياس تماماً. نعالج ذلك بخط تنقية من ثلاث مراحل: مرشّح جودة لغوي ثنائي اللغة، ثم تجميع النسخ شبه المكررة عبر **`MinHash + LSH`**، ثم التطهير عبر تطابق **`13-gram`** و**`rapidfuzz`** ضد أسئلة المرجع المحجوزة.
2. **جدار الذاكرة (`VRAM Wall`) في الضبط الكامل:** ضبط نموذج بحجم `7.6B` معامل (مثل `Qwen2.5-7B` أو `ALLaM-7B`) ضبطاً كاملاً بدقة `BF16` مع حالات محسّن `AdamW` يستهلك أكثر من **`120 GB`** من ذاكرة البطاقة الرسومية (`VRAM`). تحل **`LoRA`** و**`QLoRA` (`4-bit NF4` مع التكميم المزدوج)** هذه العقبة عبر تجميد الأوزان الأساسية وتدريب مصفوفتين منخفضتي الرتبة فقط (`~1.5%` من المعاملات)، مما يهبط بالاستهلاك إلى أقل من **`8 GB`** على بطاقة **`Colab T4 (16 GB)`** مجانية.
3. **تسميم الخسارة برموز السؤال (`Unmasked Prompt Loss`) وتسرّب الانتباه عند التعبئة (`Cross-Document Bleed`):** حساب خسارة الانتروبيا المتقاطعة على نص السؤال يضيّع سعة المحوّل في حفظ تعليمات المستخدم بدلاً من إتقان رد المساعد؛ لذلك نُجبر كل رمز قبل حدّ الرد على القيمة **`-100`** (`ignore_index=-100`). وعند تكديس عدة مستندات قصيرة داخل متوالية واحدة لرفع استغلال `GPU`، يؤدي القناع السببي القياسي إلى تسرّب انتباه المستند الثاني إلى رموز المستند الأول؛ لذا نستخدم **قناعاً رباعي الأبعاد قطرياً كتلياً (`4D Block-Diagonal Causal Mask`)** مع إعادة تصفير `position_ids` لكل مستند، ونثبت عددياً أن التسرّب يهبط إلى الصفر (`< 1e-5`).
4. **أمان التسلسل والتطابق الصفري عند الدمج (`SafeTensors` & `merge_and_unload`):** حفظ المحوّلات بصيغة `pickle` يفتح ثغرة تنفيذ كود عشوائي، بينما يوفّر **`safetensors`** مع بصمة `SHA-256` تحميلاً آمناً ومطابقاً، ويتيح `merge_and_unload()` دمج $W_{\text{eff}} = W_0 + \frac{\alpha}{r}BA$ في الأوزان الأساسية دون أي زيادة في كمون الاستدلال.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| حالة الاستخدام | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **ضبط نموذج `7B–14B` على بطاقة `GPU` واحدة (`16–24 GB`)** | **`QLoRA` (`4-bit NF4` + `Double Quant` + `peft` `r=16, alpha=32` على جميع طبقات الانتباه و`MLP`)** | انتقل إلى `LoRA BF16` عند توفر `A100/H100 (80 GB)` لتجنب كلفة فكّ التكميم أثناء الخطوة الأمامية | قصر `LoRA` على `q_proj, v_proj` فقط في المهام العربية المعقدة أو استخدام `r=256` على مجموعات صغيرة |
| **تنظيف وتقليل التكرار في مجموعات `SFT` العربية والإنجليزية** | **مرشّح جودة نصي + `MinHash LSH` + تطهير `13-gram` و`rapidfuzz` ضد المعايير المحجوزة** | أضف إزالة التكرار الدلالي (`SemDeDup`) عند تجاوز المجموعة مئات الآلاف من الوثائق | تدريب المحوّل على بيانات خام مكررة أو خلط عينات التقييم داخل مجموعة التدريب |
| **تكديس أمثلة قصيرة لتسريع التدريب (`Sequence Packing`)** | **تعبئة معزولة بقناع `4D Block-Diagonal` وإعادة تصفير `position_ids` + حجب السؤال بالقيمة `-100`** | استخدم `FlashAttention-2 varlen` (`cu_seqlens`) على بطاقات `Ampere/Hopper` للأداء الأقصى | لصق مستندات متجاورة مع قناع سببي تقليدي يسبّب تسرّب السياق بين الأمثلة |
| **حقن حقائق متجددة يومياً (أسعار، لوائح، جداول)** | **استخدم `RAG` (انظر المسار `01` — المحطة `10`) بدلاً من `Fine-Tuning`** | اجمع `LoRA + RAG` عندما تحتاج أسلوباً/لهجة صارمة مع وثائق حيّة | استخدام `LoRA` كقاعدة بيانات لحفظ حقائق متغيرة لا يمكن تحديثها فورياً |

> **متى لا تستخدم `Fine-Tuning / LoRA`؟**
> لا تلجأ إلى الضبط الدقيق إذا كانت المشكلة هي **غياب معرفة متغيرة يومياً** (استخدم `RAG`)، أو إذا لم تملك على الأقل **`500–2000` مثال ثنائي اللغة عالي الجودة ومطهّراً من التسرّب**، أو قبل إثبات فشل هندسة السياق وفكّ التشفير المقيّد (`المحطة 08`) على مجموعة قياس حقيقية. الضبط الدقيق على بيانات ضعيفة أو قليلة يُضعف قدرات الاستدلال العامة للنموذج (`Catastrophic Forgetting`) ويرفع كلفة الصيانة عند كل ترقية للنموذج الأساسي.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["Bilingual Raw Corpus<br/>(Arabic + English)"] --> FLT["1. Quality Filter<br/>HTML · Script · Repeat-3g"]
    FLT --> LSH["2. MinHash + LSH<br/>Near-Duplicate Clustering"]
    LSH --> DEC["3. 13-gram & RapidFuzz<br/>ArabicMMLU Decontamination"]
    DEC --> PACK["4. Assistant -100 Mask<br/>+ 4D Block-Diagonal Pack"]
    PACK --> LORA["5. Qwen2 + PEFT LoRA<br/>W_eff = W_0 + (alpha/r) B A"]
    LORA --> ST["6. SafeTensors + SHA-256<br/>& merge_and_unload() Parity"]
```

### 1. معادلة التكيّف منخفض الرتبة (`LoRA`) ونسبة المعاملات القابلة للتدريب

$$W_{\text{eff}} = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\,B A, \qquad W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}},\; A \in \mathbb{R}^{r \times d_{\text{in}}},\; B \in \mathbb{R}^{d_{\text{out}} \times r}$$

تُهيّأ $A \sim \mathcal{N}(0, \sigma^2)$ و$B = 0$ بحيث يبدأ المحوّل عند $\Delta W = 0$ (مطابقاً تماماً للنموذج الأساسي عند الخطوة الصفرية)، بينما تكون نسبة المعاملات القابلة للتدريب في طبقة مربعة $d \times d$:

$$\text{Trainable Ratio} = \frac{r(d_{\text{in}} + d_{\text{out}})}{d_{\text{in}} d_{\text{out}}} = \frac{2r}{d}$$

### 2. منحنى تصادم `MinHash + LSH` (`b` حزم × `r` صفوف)

$$P(\text{Candidate Pair} \mid J) = 1 - \left(1 - J^r\right)^b, \qquad J^* \approx \left(\frac{1}{b}\right)^{1/r}$$

عند $b = 8$ و$r = 4$ تقع نقطة الانقلاب عند $J^* \approx 0.59$، فيلتقط النظام النسخ شبه المكررة ($J = 0.80 \Rightarrow P > 0.98$) ويتجاهل الأزواج المتباينة ($J = 0.20 \Rightarrow P < 0.02$).

### 3. خسارة الضبط الموجّه مع حجب رموز السؤال (`-100`) وميزانية الذاكرة (`VRAM`)

$$\mathcal{L}_{\text{SFT}}(\theta_{\text{LoRA}}) = -\frac{1}{|\mathcal{A}|}\sum_{t \in \mathcal{A}} \log P_{\theta_{\text{LoRA}}}\!\left(x_t \mid x_{<t},\; M_{\text{4D}}\right), \qquad \mathcal{A} = \{t : y_t \neq -100\}$$

$$\text{VRAM}_{\text{Full FT}} \approx 16 N_{\text{params}} + V_{\text{act}}, \qquad \text{VRAM}_{\text{QLoRA}} \approx 0.516 N_{\text{params}} + 12 N_{\text{LoRA}} + V_{\text{act}}^{\text{ckpt}}$$

---

## 3. أعطال الضبط الدقيق الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تضخّم وهمي في نتائج التقييم بعد التدريب** | قفزة غير طبيعية على `ArabicMMLU` مع أداء ضعيف أمام أسئلة المستخدمين الجدد | تسرّب أسئلة الاختبار أو صياغات شبه مطابقة داخل مجموعة التدريب | تمرير كل البيانات عبر بوابة `13-gram` + `rapidfuzz` ضد المعايير المحجوزة قبل التدريب |
| **2. تسرّب السياق بين الأمثلة المكدّسة (`Packing Bleed`)** | تداخل عبارات من مثال تدريبي في إجابة سؤال غير مرتبط به | تكديس المستندات دون عزل قناع الانتباه أو دون إعادة تصفير `position_ids` | فرض قناع `4D Block-Diagonal` وإثبات `isolated_4d_cross_doc_max_diff < 1e-5` في اختبارات الوحدة |
| **3. تعلّم النموذج توليد أسئلة المستخدم بدلاً من الإجابة** | يكرر النموذج صيغة السؤال أو يكمل تعليمات النظام عند الاستدلال | عدم حجب رموز السؤال بالقيمة `-100` في دالة الخسارة | فصل حدود دور المساعد وحجب جميع رموز البادئة والسؤال بالقيمة `-100` |
| **4. نفاد الذاكرة (`CUDA OOM`) على `Colab T4 (16 GB)`** | توقف التدريب فوراً عند تحميل `7B` بدقة `BF16` أو بدون `gradient_checkpointing` | تجاوز أوزان `BF16` وحالات `AdamW` حد `16 GB` | تفعيل `QLoRA` (`4-bit NF4` + `bnb_4bit_use_double_quant=True`) مع `paged_adamw_8bit` وحفظ المحوّل بصيغة `safetensors` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) محلياً أو عبر **Open in Colab** (على `T4 GPU` لتشغيل خلية `QLoRA` الاختيارية عبر `bitsandbytes` على `Qwen2.5` / `ALLaM`، أو على `CPU` بالكامل دون اتصال) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)** وإكمال تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/lora_peft_simulator.py --out /tmp/sdc_t04_s11.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_peft_lora_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Hu et al. (ICLR 2022) — LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — الورقة البحثية الأصلية للتكيّف منخفض الرتبة وتجميد الأوزان الأساسية والدمج الصفري عند الاستدلال.
- [Dettmers et al. (NeurIPS 2023) — QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) — الورقة التأسيسية لتمثيل `4-bit NormalFloat (NF4)` والتكميم المزدوج والمحسّنات المصفّحة.
- [Hugging Face PEFT — LoRA Conceptual Guide](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) — المرجع العملي الرسمي لإعداد `LoraConfig` و`get_peft_model` و`merge_and_unload`.
- [Hugging Face TRL — SFTTrainer Documentation](https://huggingface.co/docs/trl/sft_trainer) — الدليل الرسمي للتدريب الموجّه وتعبئة المتواليات وحجب رموز السؤال (`assistant_only_loss`).
- [Lee et al. (ACL 2022) — Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) — البرهان التجريبي على أن إزالة التكرار عبر `MinHash` تقلّل الحفظ الأعمى وترفع التعميم.
- [Penedo et al. (2024) — The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) — منهجية تنقية النصوص وتقليل التكرار وتطهير المعايير على نطاق واسع.
- [Hugging Face — SafeTensors Documentation](https://huggingface.co/docs/safetensors/index) — التوثيق الرسمي لصيغة حفظ أوزان المحوّلات الآمنة والسريعة بدلاً من `pickle`.

### شروحات فيديو مختارة (YouTube)
- [Umar Jamil — LoRA: Low-Rank Adaptation of Large Language Models (Explained Visually + PyTorch Code)](https://www.youtube.com/watch?v=PXWYUTMt-AU) *(EN — شرح بصري ورياضي كامل لآلية `LoRA` وتنفيذها باستخدام `PyTorch` من الصفر)*.
- [Mark Hennings — LoRA & QLoRA Fine-tuning Explained In-Depth](https://www.youtube.com/watch?v=t1caDsMzWBk) *(EN — تفصيل عملي لتقنية `QLoRA` وتكميم `NF4` وتقليل استهلاك `VRAM` على بطاقات المستهلك)*.
- [Sebastian Raschka — Insights from Finetuning LLMs with Low-Rank Adaptation](https://www.youtube.com/watch?v=rgmJep4Sba4) *(EN — خلاصة تجارب عملية حول اختيار الرتبة `r` و`alpha` والطبقات المستهدفة في `LoRA`)*.

---

[المحطة السابقة: مشروع المستوى المتوسط](../../level-2-intermediate/project-grounded-rag-assistant/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: ما بعد التدريب ومواءمة DPO وSimPO وORPO](../11b-post-training-sft-dpo-and-alignment/README.md)
