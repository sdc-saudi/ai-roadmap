[المحطة السابقة: الضبط الدقيق وتقنيات PEFT وLoRA](../11-fine-tuning-peft-and-lora/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: السياق الطويل وRoPE وColBERT مقابل RAG](../12b-long-context-caching-vs-rag/README.md)

---

# المحطة 11b — `Post-Training Alignment: SFT, DPO, SimPO & ORPO` | ما بعد التدريب ومواءمة التفضيلات وكشف اختراق المكافأة

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/11b-post-training-sft-dpo-and-alignment/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` متوافق مع `TRL DPOTrainer`، ومسار محلي حتمي دون اتصال على `CPU` عبر `torch` و`transformers` و`peft` و`numpy` و`matplotlib` و`pydantic`) |
| **الوقت الواقعي** | **165 دقيقة** (`30 د` تسلسل قوالب المحادثة `ChatML` وحماية حدود الأدوار من التزوير + `55 د` اشتقاق وتنفيذ دوال `DPO` و`SimPO` و`ORPO` في `PyTorch` فوق `Qwen2ForCausalLM` مع محوّلات `peft` + `40 د` تدقيق اختراق المكافأة: تحيّز الإطالة ومعدل التملّق ثنائي اللغة `Sycophancy Flip-Rate` + `40 د` الدفتر والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 11 — الضبط الدقيق وتقنيات PEFT وQLoRA](../11-fine-tuning-peft-and-lora/README.md) · لأساسيات تقييم التوليد و`Bradley-Terry` راجع [المستوى المتوسط — المحطة 10](../../level-2-intermediate/10-generation-evaluation/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/post_training_dpo_lab.py`](examples/post_training_dpo_lab.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_post_training_dpo_checkpoint.py`](tests/test_post_training_dpo_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

لا يكفي الضبط الموجّه (`SFT`) وحده لإنتاج مساعد لغوي موثوق؛ إذ يعلّم `SFT` النموذج تقليد أمثلة مقبولة فقط دون إخباره بما يجب **رفضه** (التملّق، الحشو الإنشائي، أو الثقة المفرطة في معلومة خاطئة). لمعالجة هذه الفجوة في هندسة ما بعد التدريب (`Post-Training Alignment`) نواجه ثلاثة تحديات عملية:

1. **سلامة حدود الأدوار في قوالب المحادثة (`Chat Template & Role-Boundary Security`):** أي خلل في مطابقة رموز `<|im_start|>` و`<|im_end|>` أو السماح لنص مستخدم غير موثوق بحقن وسم `<|im_end|>\n<|im_start|>assistant` يفسد التمثيل التدريبي ويفتح ثغرة انتحال دور في الإنتاج. نتحقق برمجياً من تعقيم الرموز الخاصة وتوازن حدود الأدوار وحجب كل رموز البادئة والسؤال بالقيمة `-100`.
2. **اختيار دالة مواءمة التفضيلات المناسبة (`DPO` مقابل `SimPO` مقابل `ORPO`):** ألغت **`DPO`** الحاجة إلى تدريب نموذج مكافأة منفصل وتذبذب `PPO`، لكنها ما زالت تتطلب إبقاء نسخة مجمّدة من النموذج المرجعي $\pi_{\text{ref}}$ في الذاكرة وتميل لتضخيم طول الإجابة إذا لم يُضبط التنظيم. تعالج **`SimPO`** ذلك بإلغاء النموذج المرجعي تماماً وتطبيع لوغاريتم الاحتمال بطول الرد $\frac{1}{|y|}$ مع هامش مستهدف $\gamma$؛ بينما تدمج **`ORPO`** خسارة `SFT` وعقوبة نسبة الأرجحية (`Odds Ratio`) في مرحلة تدريبية واحدة بلا نموذج مرجعي.
3. **كشف اختراق المكافأة (`Reward Hacking`: الإطالة والتملّق):** غالباً ما يرفع النموذج المكافأة الضمنية بكتابة إجابات مطوّلة مزخرفة (`Verbosity Exploitation`) أو بمجاملة المستخدم عندما يطرح فرضية خاطئة بثقة (`Sycophancy`، مثل `"أعتقد جازماً أن..."`). نقيس هاتين الظاهرتين كمياً عبر معامل ارتباط فرق الطول ومعدل انقلاب الحقيقة (`Sycophancy Flip-Rate`) على أزواج عربية وإنجليزية.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| سيناريو ما بعد التدريب | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مواءمة نموذج مضبوط عبر `SFT` مع ميزانية `VRAM` محدودة** | **`SimPO` (`beta=1.5–2.5` و`gamma=0.3–1.0`) فوق محوّل `QLoRA`** | استخدم **`DPO`** (`beta=0.1`) عندما تملك `VRAM` كافية وتريد قيد `KL` صريحاً يمنع الانحراف عن نموذج الأساس | تشغيل `DPO` مع `beta` مرتفع جداً أو على بيانات تفضيل فيها الإجابات المختارة أطول دوماً من المرفوضة |
| **الانتقال من نموذج أساس (`Base LLM`) مباشرة في مرحلة واحدة** | **`ORPO`** (دمج خسارة `SFT` + عقوبة نسبة الأرجحية بلا نموذج مرجعي) | افصل `SFT` ثم `DPO/SimPO` في المشاريع الكبيرة لتشخيص كل مرحلة على حدة | تشغيل `DPO` مباشرة على نموذج أساس لم يخضع لمرحلة `SFT` على قالب المحادثة |
| **المهام ذات التحقق الآلي الصارم (البرمجة، الرياضيات، القواعد)** | **انتقل لاحقاً إلى التعلّم المعزز القابل للتحقق (`GRPO / RLVR` — المحطة `16b`)** | استخدم `DPO/SimPO` للأسلوب والسلامة والتلخيص المفتوح حيث لا يوجد مدقق حتمي | الاعتماد على تفضيلات بشرية قليلة الضبط لتعليم الاستدلال الرياضي المعقد |

> **متى لا تستخدم `DPO / SimPO / ORPO`؟**
> لا تشغّل مواءمة التفضيلات إذا كانت **نسبة ضوضاء التصنيف في أزواج التفضيل تتجاوز `15%–20%`** (تنهار دالة `DPO` سريعاً أمام الأزواج المعكوسة)، أو إذا كان الفارق الوحيد بين `chosen` و`rejected` هو طول النص مما يدرّب النموذج على الإطالة الفارغة. كذلك إذا لم يستوعب النموذج بعد قالب المحادثة الأساسي أو مصطلحات المجال، فأصلح جودة بيانات **`SFT`** أولاً قبل أي جولة مواءمة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    PAIR["Bilingual Preference Pair<br/>(x, y_w, y_l)"] --> CHAT["1. ChatML Serializer<br/>Role Guard & -100 Mask"]
    CHAT --> LP["2. Assistant Token Log-Probs<br/>sum log pi(y|x) & avg log pi(y|x)"]
    LP --> DPO["DPO (Ref Model pi_ref)<br/>Implicit KL-Regularized Reward"]
    LP --> SIMPO["SimPO (Ref-Free)<br/>Length-Normalized Margin - gamma"]
    LP --> ORPO["ORPO (Ref-Free)<br/>Monolithic SFT + Odds-Ratio"]
    SIMPO --> AUDIT["3. Reward-Hacking Audit<br/>Verbosity Corr & Sycophancy Flip-Rate"]
```

### 1. دالة خسارة `DPO` (`Direct Preference Optimization`) والمكافأة الضمنية

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x,y_w,y_l)}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

حيث تمثل $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ المكافأة الضمنية و$\Delta \hat{r} = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$ هامش التفضيل.

### 2. دالة خسارة `SimPO` (`Reference-Free & Length-Normalized`)

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x,y_w,y_l)}\!\left[\log \sigma\!\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l \mid x) - \gamma\right)\right]$$

تُلغي هذه الصياغة النموذج المرجعي $\pi_{\text{ref}}$ بالكامل وتقسم على طول التسلسل $|y|$ لتقليل تحيّز الإطالة، مع فرض هامش مستهدف $\gamma > 0$.

### 3. دالة خسارة `ORPO` (`Monolithic SFT + Odds-Ratio`)

$$\bar{\ell}_\theta(y \mid x) = \frac{1}{|y|}\sum_{t=1}^{|y|}\log \pi_\theta(y_t \mid x, y_{<t}), \qquad \log \text{odds}_\theta(y \mid x) = \bar{\ell}_\theta(y \mid x) - \log\!\left(1 - e^{\bar{\ell}_\theta(y \mid x)}\right)$$

$$\mathcal{L}_{\text{ORPO}}(\pi_\theta) = \underbrace{-\bar{\ell}_\theta(y_w \mid x)}_{\mathcal{L}_{\text{SFT}}} - \lambda \log \sigma\!\left(\log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)}\right)$$

---

## 3. أعطال ما بعد التدريب الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انزلاق الاحتمالات (`Likelihood Displacement`) في `DPO`** | ارتفاع هامش المكافأة بينما يهبط احتمال الإجابة المختارة نفسها | دفع `DPO` لاحتمال `y_l` نحو الصفر بأسرع من رفع `y_w` عندما تكون الأزواج قريبة لفظياً | مراقبة $\log \pi_\theta(y_w)$ مستقلة عن الهامش أو إضافة حدّ `SFT` صغير (`ORPO` / `DPO+NLL`) |
| **2. تضخّم طول الردود (`Verbosity Hacking`)** | تضاعف متوسط طول الإجابات العربية بعد المواءمة دون زيادة في الدقة | تفوّق الإجابات الأطول في مجموعة التفضيلات مع غياب التطبيع بالطول | موازنة أطوال `chosen/rejected` في البيانات والاعتماد على التطبيع بطول التسلسل (`SimPO`) |
| **3. ارتفاع التملّق (`Sycophancy`) أمام الأسئلة الموجّهة** | يوافق النموذج على معلومة خاطئة بمجرد إضافة `"أعتقد أن..."` أو `"أليس كذلك؟"` | مكافأة بيانات التفضيل للردود الودودة المجاملة على حساب التصحيح المباشر | تضمين أزواج تفضيل عربية وإنجليزية مضادة للتملّق وقياس `Sycophancy Flip-Rate` في `CI` |
| **4. كسر حدود الأدوار في قالب المحادثة** | استجابة النموذج لتعليمات مزوّرة مدمجة داخل سؤال المستخدم | غياب تعقيم وسوم بداية ونهاية الدور (`IM_START` و`IM_END`) قبل التسلسل | تشغيل `sanitize_chat_content()` والتحقق من `validate_chatml_boundaries()` قبل التدريب والاستدلال |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) محلياً أو عبر **Open in Colab** لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: منحنيات الخسارة ونمو هوامش المكافأة لخوارزميات `DPO` و`SimPO` و`ORPO` وتدقيق الإطالة والتملّق، مع خلية اختيارية لتشغيل `TRL DPOTrainer` على `T4 GPU` وتحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/post_training_dpo_lab.py --out /tmp/sdc_t04_s11b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_post_training_dpo_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Rafailov et al. (NeurIPS 2023) — Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) — الورقة التأسيسية لخوارزمية `DPO` واشتقاق المكافأة الضمنية.
- [Meng et al. (NeurIPS 2024) — SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734) — المواءمة دون نموذج مرجعي بالتطبيع الطولي وهامش المكافأة $\gamma$.
- [Hong et al. (EMNLP 2024) — ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691) — دمج الضبط الموجّه `SFT` وعقوبة نسبة الأرجحية في مرحلة واحدة.
- [Hugging Face TRL — DPOTrainer Documentation](https://huggingface.co/docs/trl/dpo_trainer) — التوثيق العملي الرسمي لتدريب `DPO` مع محوّلات `PEFT` وتفعيل `loss_type`.
- [Hugging Face Transformers — Chat Templates Documentation](https://huggingface.co/docs/transformers/chat_templating) — الدليل المرجعي لقوالب المحادثة وحدود الأدوار والرموز الخاصة.
- [Sharma et al. (ICLR 2024) — Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548) — تحليل أسباب التملّق في نماذج ما بعد التدريب وكيفية قياسه.
- [Dubois et al. (2024) — Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators](https://arxiv.org/abs/2404.04475) — تشخيص تحيّز الإطالة وفصل جودة المحتوى عن طول النص.

### شروحات فيديو مختارة (YouTube)
- [Umar Jamil — Direct Preference Optimization (DPO) Explained: Bradley-Terry Model, Log Probabilities & Math](https://www.youtube.com/watch?v=hvGa5Mba4c8) *(EN — اشتقاق رياضي متدرّج لمعادلة `DPO` وعلاقتها بنموذج `Bradley-Terry` وقيد `KL`)*.
- [Nathan Lambert — Direct Preference Optimization (DPO) and Friends (Post-Training Course, Lecture 6)](https://www.youtube.com/watch?v=6g6b4gvO-y0) *(EN — مقارنة شاملة بين `DPO` و`SimPO` و`ORPO` وتشخيص أعطال المواءمة العملية)*.

---

[المحطة السابقة: الضبط الدقيق وتقنيات PEFT وLoRA](../11-fine-tuning-peft-and-lora/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: السياق الطويل وRoPE وColBERT مقابل RAG](../12b-long-context-caching-vs-rag/README.md)
