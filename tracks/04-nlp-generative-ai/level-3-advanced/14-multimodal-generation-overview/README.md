[المحطة السابقة: اختبارات الهلوسة والالتزام بالمصدر](../13-hallucination-and-groundedness-tests/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تقييم السلامة والتحيّز](../15-safety-and-bias-assessment/README.md)

---

# المحطة 14 — `Multimodal Generation: Vision Patching, Log-Mel ASR & Bilingual VLMs` | التوليد متعدد الوسائط وتقطيع الرؤية والصوت وفحص المستندات العربية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-3-advanced/14-multimodal-generation-overview/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` بحتمية كاملة دون اتصال باستخدام `torch` و`Pillow` و`numpy` و`pydantic` و`rapidfuzz` و`matplotlib` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **150 دقيقة** (`40 د` توليد صور فواتير `PNG` حقيقية عبر `Pillow` والتحقق بالبايتات السحرية وإسقاط رقَع الرؤية في `PyTorch ViT nn.Conv2d` ومقارنة ميزانية الرموز بدقة `PSNR` + `40 د` استخراج طيف `STFT / Log-Mel` ذي `80` نطاقاً في `PyTorch` وحساب `CER / WER` للتفريغ الصوتي العربي + `35 د` مستخرج فواتير `VLM` ثنائي الوضع بعقد `Pydantic v2` وفحص التطابق الحسابي والمرجعي + `35 د` الدفتر والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 13 — اختبارات الهلوسة والالتزام بالمصدر](../13-hallucination-and-groundedness-tests/README.md) · ولتكامل الملفات وخطوط معالجة المستندات على مستوى التطبيق راجع [المسار `01` — المحطة `11`](../../../01-ai-engineering/level-3-advanced/11-multimodal-integrations/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/multimodal_payload_fusion.py`](examples/multimodal_payload_fusion.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_multimodal_checkpoint.py`](tests/test_multimodal_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تتعامل النماذج متعددة الوسائط الحديثة (`Qwen2.5-VL` و`Gemini` و`Claude` و`GPT-4o` و`Whisper v3`) مع الصور والصوت والنصوص بوصفها **متواليات رموز موحّدة (`Unified Token Sequences`)** تتنافس كلها على نافذة السياق والميزانية نفسها. وتظهر في الإنتاج أربعة تحديات حاسمة لا تحلها المعالجات السطحية:

1. **التحقق الحقيقي من الصور وتقطيع رقَع الرؤية (`ViT Patching & Dynamic Resolution`):** فحص الامتداد `.png` وحده ثغرة أمنية؛ يجب فحص البايتات السحرية (`Magic Bytes`) ثم فكّ الصورة فعلياً عبر `Pillow`. وبعدها تُحوّل الصورة إلى رقَع بصرية (`Vision Patches`) عبر طبقة `nn.Conv2d(3, D, kernel_size=P, stride=P)`. تقليص الصورة بإفراط يوفّر الرموز لكنه يطمس الأرقام الصغيرة ورموز `QR` (هبوط حاد في `PSNR`)، بينما إرسال صور `4K` خام يضخّم فاتورة الرموز دون مكسب حقيقي.
2. **تمثيل الصوت عبر طيف `Log-Mel` ومفارقة تقييم التفريغ الصوتي العربي (`Arabic ASR CER / WER`):** نماذج التعرف على الكلام مثل `Whisper` لا تقرأ الموجة الصوتية الخام مباشرة، بل تحوّلها عبر تحويل فورييه قصير الزمن (`STFT` بنافذة `25 ms` وخطوة `10 ms`) ومصفوفة مرشّحات `Mel` المثلثية إلى طيف **`Log-Mel`** ذي `80` نطاقاً ترددياً. وعند قياس جودة التفريغ العربي بمقياسي `CER` و`WER`، تفرض الحركات التشكيلية والهمزات والتاء المربوطة مفاضلة دقيقة: التقييم الصارم يعاقب اختلافات إملائية بريئة (`أ` مقابل `ا` و`ة` مقابل `ه`)، بينما التطبيع المفرط قد يخفي أخطاءً نحوية حقيقية في الوثائق القانونية.
3. **استخراج الفواتير والمستندات عبر `VLM` مع تحقق حسابي ومرجعي (`Pydantic v2 + OCR Cross-Check`):** حتى أفضل النماذج البصرية قد تُخطئ في رقم واحد داخل فاتورة ضريبية (`ZATCA`). الحل الإنتاجي هو إخضاع مخرجات النموذج البصري لعقد **`Pydantic v2`** صارم يتحقق آلياً من معادلات الضريبة (`subtotal * vat_rate == vat_amount` و`subtotal + vat_amount == total_amount`)، ثم مطابقة رقم الفاتورة والمجموع الإجمالي مع مسار `OCR` مستقل عبر `rapidfuzz`.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| حالة الاستخدام | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **استخراج فواتير ووثائق عربية/إنجليزية معقدة (جداول + `QR`)** | **نموذج بصري أصيل بدقة ديناميكية (`Qwen2.5-VL` أو `Gemini/Claude Vision`) + عقد `Pydantic v2` وتحقق حسابي** | استخدم `OCR` تقليدياً (`PaddleOCR` / `Docling`) للمستندات الضخمة موحدة القالب لتقليل التكلفة `10x` | إرسال صور `4K` غير مضبوطة أو قبول المجموع الرقمي دون تحقق حسابي آلي |
| **تفريغ المكالمات الصوتية باللهجات العربية (الخليجية والفصحى)** | **`Whisper large-v3-turbo` (أو نسخة مضبوطة على اللهجات) + قياس `CER` و`WER` الخام والمطبّع معاً** | استخدم نماذج صوتية متدفقة (`Streaming Conformer`) في المساعدات الصوتية الفورية (`< 300 ms`) | الاكتفاء بمقياس `WER` واحد دون فصل أخطاء التشكيل والهمزات عن أخطاء الكلمات الجوهرية |
| **التحكم في ميزانية رموز الرؤية (`Vision Token Budgeting`)** | **حساب الدقة المثلى قبل الإرسال (`NaViT Dynamic Patches` أو شرائح `512x512`) ومراقبة منحنى `PSNR`** | استخدم وضع الدقة المنخفضة (`85` رمزاً) عند تصنيف نوع الصورة فقط دون قراءة نصوص | معاملة كل الصور بوضع `high` تلقائياً أو تمرير بايتات ملفات غير مفحوصة |

> **متى لا تستخدم `VLM` ثقيلاً على كل مستند؟**
> لا تُمرّر ملفات `PDF` النصية الأصلية (التي تحوي طبقة نص قابلة للاستخراج المباشر) أو النماذج الثابتة عبر نموذج بصري عالي التكلفة؛ استخرج النص والجدول مباشرة عبر محلّل وثائق (`PyMuPDF` / `Docling`) وخصّص `VLM` فقط للصفحات الممسوحة ضوئياً والرسوم البيانية والفواتير المعقّدة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    IMG["Pillow Invoice PNG"] --> MAG["1. Magic Bytes & Decode"] --> VIT["ViT Conv2d Patching<br/>N_patches & PSNR Curve"]
    WAV["16 kHz Audio Waveform"] --> STFT["2. PyTorch STFT + 80-bin Mel<br/>Log-Mel Spectrogram"] --> ASR["Arabic ASR Eval<br/>Raw vs Norm CER / WER"]
    VIT --> VLM["3. Dual-Mode VLM Extractor<br/>Pydantic v2 + Math & OCR Gate"]
    ASR --> BUD["4. Unified Context Budget Gate"]
    VLM --> BUD
```

### 1. ميزانية رقَع الرؤية الديناميكية (`NaViT`) وشرائح الدقة العالية وجودة الصورة (`PSNR`)

$$N_{\text{patches}} = \left\lceil \frac{H}{P} \right\rceil \cdot \left\lceil \frac{W}{P} \right\rceil, \qquad N_{\text{merged}} = \left\lceil \frac{\lceil H/P \rceil}{2} \right\rceil \cdot \left\lceil \frac{\lceil W/P \rceil}{2} \right\rceil$$

$$\text{Tokens}_{\text{high}} = 85 + 170 \cdot N_{\text{slices}}(512 \times 512), \qquad \text{PSNR} = 10 \log_{10}\!\left(\frac{255^2}{\text{MSE}}\right)$$

### 2. تحويل التردد إلى مقياس `Mel` ومقاييس خطأ التفريغ الصوتي (`CER` و`WER`)

$$m(f) = 2595\,\log_{10}\!\left(1 + \frac{f}{700}\right), \qquad \text{WER} = \frac{S + D + I}{N_{\text{words}}}, \qquad \text{CER} = \frac{d_{\text{Lev}}(r_{\text{chars}},\, h_{\text{chars}})}{|r_{\text{chars}}|}$$

---

## 3. أعطال الأنظمة متعددة الوسائط الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. أخطاء قراءة الأرقام الصغيرة في الفواتير (`1380` -> `1880`)** | نجاح التحليل الشكلي مع فشل التحقق الحسابي للمجموع | تصغير الصورة بشدة أو استخدام `detail="low"` لطمس النصوص الدقيقة | رفع الدقة حتى `PSNR >= 30 dB` وإلزام عقد `Pydantic` بالتحقق الحسابي ومطابقة `OCR` |
| **2. انفجار تكلفة الرموز والكمون على الصور عالية الدقة** | تضاعف الفاتورة `5x` عند رفع صور هواتف `4K` | تمرير الصور دون تحجيم وتقدير مسبق لميزانية شرائح الصورة | تطبيق بوابة تحجيم وميزانية رموز قبل النداء مع تسجيل `navit_merged_tokens` |
| **3. تقييم مضلّل لنماذج التفريغ الصوتي العربي** | قفزة `WER > 40%` رغم صحة المعنى المسموع | حساب `WER` خام فقط على نصوص مشكّلة ومختلفة الهمزات | الإبلاغ المتوازي عن `Raw CER/WER` و`Normalized CER/WER` وتوثيق قواعد التطبيع |
| **4. قبول ملفات مموهة أو تالفة عند بوابة الرفع** | انهيار خادم الاستدلال أو استغلال أمني | الاعتماد على امتداد الملف فقط بدلاً من البايتات السحرية وفكّ الصورة | التحقق من `PNG_MAGIC` / `JPEG_MAGIC` ثم فكّ التحقق الفعلي عبر `Pillow` قبل أي استدلال |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) محلياً أو عبر **Open in Colab** لاستعراض **اللوحة التشخيصية المدمجة من `3` رسوم (`image/png`)**: الفاتورة المولّدة عبر `Pillow` مع شبكة رقَع `ViT`، وطيف `Log-Mel` المولّد عبر `PyTorch`، ومنحنى تكلفة رموز الرؤية مقابل دقة `PSNR`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/multimodal_payload_fusion.py --out /tmp/sdc_t04_s14.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_multimodal_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Dosovitskiy et al. (ICLR 2021) — An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)](https://arxiv.org/abs/2010.11929) — الورقة التأسيسية لتقطيع الصور إلى رقَع بصرية وإسقاطها داخل المحوّلات.
- [Wang et al. (2024) — Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191) — معمارية الدقة الديناميكية الأصلية (`Naive Dynamic Resolution`) ودمج رقَع الرؤية.
- [Radford et al. (ICML 2023) — Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)](https://arxiv.org/abs/2212.04356) — معمارية `Whisper` وطيف `Log-Mel` ذو `80` نطاقاً للتفريغ متعدد اللغات.
- [OpenAI — Images and Vision Guide](https://developers.openai.com/api/docs/guides/images-vision) — الدليل الرسمي لحساب ميزانية رموز الرؤية ومستويات الدقة (`low` مقابل `high`).
- [Hugging Face Transformers — Image-Text-to-Text Pipelines](https://huggingface.co/docs/transformers/tasks/image_text_to_text) — تشغيل النماذج البصرية اللغوية المفتوحة بواجهة موحدة.
- [Hugging Face Transformers — Whisper Model Documentation](https://huggingface.co/docs/transformers/model_doc/whisper) — التوثيق الرسمي لاستخراج خصائص `Log-Mel` والتفريغ الصوتي العربي والإنجليزي.
- [Pillow (PIL Fork) Documentation](https://pillow.readthedocs.io/en/stable/) — المرجع الرسمي لفكّ الصور والتحجيم والتحقق الهيكلي الآمن في `Python`.

### شروحات فيديو مختارة (YouTube)
- [Umar Jamil — Coding a Multimodal (Vision) Language Model from Scratch in PyTorch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN — شرح وبناء كامل لنموذج بصري لغوي من الصفر باستخدام `PyTorch` شاملاً مشفّر الرؤية والإسقاط المتعدد الوسائط)*.
- [Yannic Kilcher — An Image is Worth 16x16 Words: Vision Transformer (ViT) Paper Explained](https://www.youtube.com/watch?v=TrdevFK_am4) *(EN — تفصيل هندسي لآلية تقطيع الصور إلى رقَع بصرية والترميز الموضعي في `ViT`)*.
- [Aladdin Persson — Whisper Paper Explained: Robust Speech Recognition via Large-Scale Weak Supervision](https://www.youtube.com/watch?v=Kh058oMt-08) *(EN — شرح معمارية `Whisper` وتحويل الموجات الصوتية إلى طيف `Log-Mel` وتقييم `WER`)*.

---

[المحطة السابقة: اختبارات الهلوسة والالتزام بالمصدر](../13-hallucination-and-groundedness-tests/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تقييم السلامة والتحيّز](../15-safety-and-bias-assessment/README.md)
