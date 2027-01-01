[المحطة السابقة: مدخل إلى الرؤية ثلاثية الأبعاد وتقدير العمق](../13-3d-vision-and-depth-overview/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: المتانة وتحيز مجموعات البيانات البصرية](../15-robustness-and-dataset-bias/README.md)

---

# المحطة 14 — `Multimodal vision-language models` | نماذج الرؤية واللغة التوليدية (`VLMs`) والانتشار الكامن (`ControlNet`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/14-multimodal-vision-language-models/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتقدم (`Level 3: Advanced`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة وتشغيل غير متصل بالكامل `HF_HUB_OFFLINE=1`) |
| **الوقت الواقعي** | **180 دقيقة** (`35 د` هندسة التقطيع الديناميكي لنسبة العرض وضغط الرموز عبر `PixelShuffle` وتقييم هلوسة `POPE` وتوجيه `CFG` وفرع `ControlNet` الصفري + `75 د` مختبر `Qwen2ForCausalLM` غير المتصل مع استخلاص صناديق `[0..1000]` عبر `box_iou` ومختبر الانتشار الكامن بكتل `AdaLN-Zero` وحواف `cv2.Canny` + `45 د` تحدي المتعلّم `# TODO` لبناء دالة التوجيه `CFG` وفحص الصناديق المطبّعة + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 13 — مدخل إلى الرؤية ثلاثية الأبعاد وتقدير العمق](../13-3d-vision-and-depth-overview/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/clip_zero_shot_vlm.py`](examples/clip_zero_shot_vlm.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_vlm_diffusion_controlnet_checkpoint.py`](tests/test_vlm_diffusion_controlnet_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تجاوزت الرؤية متعددة الوسائط في أواخر `2026` حدود التصنيف الثابت أو نماذج `CLIP` أحادية المتجه؛ إذ تعتمد الأنظمة الحديثة على ركيزتين متكاملتين هما **نماذج الرؤية واللغة التوليدية عالية الدقة (`Native VLMs`)** و**نماذج الانتشار الكامن الموجهة مكانياً (`Latent Diffusion + ControlNet`)**:
1. **التقطيع الديناميكي لنسبة العرض (`Dynamic Aspect-Ratio Tiling`) وضغط `PixelShuffle` ($2\times 2 \to 4\times$):** عندما يُسحق مستند عريض (`96×192`) بسذاجة إلى مربع صغير (`32×32`)، تنهار الرموز الشريطية والخطوط الدقيقة تماماً (`PSNR` منخفض وفقدان حاد للطاقة عالية التردد). الحل في `Qwen2.5-VL` و`InternVL` هو تقسيم المشهد ديناميكياً إلى رقع محلية تحافظ على النسبة مع مصغّرة شاملة، ثم طيّ كل رقعة مكانية $2\times 2$ عبر **`nn.PixelUnshuffle(2)`** لتقليص عدد الرموز البصرية بمقدار **`4×`** (`192 -> 48` رمزاً) قبل حقنها في جذع لغوي حقيقي (**`Qwen2ForCausalLM`** غير متصل).
2. **التأريض البصري (`[0..1000]` Visual Grounding) وتدقيق الهلوسة (`POPE`):** تحويل إحداثيات الصناديق المطبّعة من مخرجات النموذج (`<box>[x1, y1, x2, y2]</box>`) إلى إحداثيات البكسل الفعلية مع قياس `torchvision.ops.box_iou` وكشف خطأ فك التشفير المربّع، ثم تشغيل اختبار **`POPE` (Polling-based Object Probing Evaluation)** لكشف **انحياز الإجابة بنعم (`Yes-Bias`)** الذي يرفع معدل الهلوسة على الكائنات الغائبة رغم ارتفاع الاستدعاء (`Recall`) الظاهري!
3. **الانتشار الكامن (`AdaLN-Zero`) وتوجيه `CFG` وفرع `Canny ControlNet` الصفري:** ضغط المشهد عبر مشفّر مكاني (`CompactSpatialVAE`)، وتدريب مزيل ضوضاء كامن مكيّف زمنياً عبر كتل **`AdaLN-Zero`**، ثم مسح معامل التوجيه الخالي من المصنّف **`CFG`** ($w \in \{1.0, 3.0, 7.5, 15.0\}$) لإثبات تشبّع البكسلات وانجراف المعيار عند القيم المتطرفة، وأخيراً إضافة فرع **`ControlNet`** مهيأ بصفر تام (`zero_conv`) يغذى بخرائط حواف **`cv2.Canny`** مع إثبات اضطراب صفري دقيق عند الخطوة `0` قبل تعلّم المحاذاة المكانية الصارمة.

### مصفوفة القرار الهندسي (أواخر 2026): النماذج متعددة الوسائط والتوليد الموجّه

| المهمة البصرية الإنتاجية | الخيار المعماري الموصى به (2026) | السبب الهندسي الحاسم | القيد أو الفخ الواجب تجنبه |
| :--- | :--- | :--- | :--- |
| **قراءة المستندات والتأريض البصري (`VQA / Grounding`)** | **نموذج `VLM` توليدي بتقطيع ديناميكي (`Qwen2.5-VL` / `InternVL`) وضغط `PixelShuffle`** | يحافظ على التفاصيل الدقيقة في المستندات العريضة ويقلّص تكلفة الانتباه `4×` مع إخراج إحداثيات `[0..1000]` | سحق الصورة العريضة إلى `224×224` أو إهمال تدقيق هلوسة `POPE` |
| **استرجاع سريع لملايين الصور بالنص** | **مرمّز ثنائي متباين (`SigLIP 2` / `OpenCLIP`) مع فهرس متجهات** | زمن استعلام بالملي ثانية (`O(1)` عبر `FAISS`) بتكلفة حوسبة ضئيلة جداً | تشغيل `VLM` توليدي ثقيل على كل صورة مرشحة أثناء الاسترجاع الأولي |
| **توليد صور مقيدة هندسياً بمخطط أو حواف** | **انتشار كامن (`DiT` / `Flux` / `SD3`) + فرع `ControlNet` مهيأ عبر `zero_conv`** | يضمن التهيئة الصفرية الحفاظ على قدرات النموذج الأساسي عند الخطوة `0` ثم يفرض تطابق الحواف | رفع معامل `CFG` إلى قيم متطرفة (`w >= 15`) يسبب تشبّع الألوان وتشويه التباين |

> **لماذا نهيّئ طبقة الإخراج في `ControlNet` بأوزان صفرية تماماً (`zero_conv`)؟**
> لأن حقن ضوضاء عشوائية من فرع تكييف جديد مباشرة في خرائط ميزات مزيل ضوضاء مدرب مسبقاً يدمّر تمثيلاته المتعلّمة في أول خطوات التدرج! تضمن `zero_conv` أن يكون الخرج متطابقاً رياضياً مع النموذج الأساسي عند الخطوة `0` (`max_diff == 0.0`)، بينما تسمح التدرجات بتنمية الأوزان تدريجياً لتوجيه المشهد وفق خريطة `Canny`.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    DOC["مستند عريض 96x192"] --> TILE["تقطيع ديناميكي 1x2 مع مصغرة شاملة"]
    TILE --> PS["مشفّر رقع + ضغط PixelShuffle 4x"]
    PS --> LLM["جذع Qwen2ForCausalLM غير متصل + تأريض [0..1000] وتدقيق POPE"]
    IMG["مشهد 32x32 + حواف cv2.Canny"] --> VAE["مشفّر كامن 8x8x4 ومزيل ضوضاء AdaLN-Zero"]
    VAE --> CFG["مسح توجيه CFG وفرع ControlNet الصفري"]
```

### 1. فك تشفير صناديق التأريض `[0..1000]` ومقاييس `POPE`

تُحوَّل إحداثيات الصندوق المطبّعة $(n_{x1}, n_{y1}, n_{x2}, n_{y2}) \in [0, 1000]^4$ إلى بكسل المشهد الفعلي بأبعاده الحقيقية $(W, H)$، بينما يقيس `POPE` معدل الهلوسة كمعامل الإيجابيات الكاذبة على الكائنات الغائبة:

$$x_k = \frac{n_{xk}}{1000} \cdot W, \qquad y_k = \frac{n_{yk}}{1000} \cdot H, \qquad \text{Hallucination Rate} = \frac{\text{FP}_{\text{absent}}}{\text{FP}_{\text{absent}} + \text{TN}_{\text{absent}}}$$

### 2. معادلة التوجيه الخالي من المصنّف (`CFG`) وفرع `ControlNet` الصفري

يُحسب التنبؤ الموجّه بالجمع الخطي بين التنبؤ غير المشروط $\epsilon_\emptyset$ والمشروط $\epsilon_c$، ويُضاف أثر فرع `ControlNet` عبر طبقة التهيئة الصفرية $\mathcal{Z}(\cdot;\Theta_z)$ التي تحقق $\mathcal{Z}(h;\Theta_z^{(0)}) = 0$:

$$\hat{\epsilon}(z_t, c) = \epsilon_\emptyset(z_t) + w \cdot \bigl(\epsilon_c(z_t) - \epsilon_\emptyset(z_t)\bigr), \qquad h' = h + \mathcal{Z}\!\left(\mathcal{F}_{\text{ctrl}}(z_t, E_{\text{Canny}});\Theta_z\right)$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. عجز نموذج `VLM` عن قراءة الرموز الشريطية والنصوص الصغيرة** | هبوط `PSNR` بأكثر من `6 dB` وفقدان حواف المستند العريض | سحق الصورة العريضة مباشرة إلى مربع صغير مثل `32×32` أو `224×224` | اعتماد التقطيع الديناميكي المطابق لنسبة العرض مع مصغّرة شاملة وضغط `PixelShuffle` |
| **2. انزياح صناديق التأريض أفقياً إلى نصف العرض** | هبوط `box_iou` من `> 0.85` إلى `< 0.35` على الصور المستطيلة | ضرب إحداثيات `[0..1000]` في `H` للمحورين معاً بدلاً من `W` للأفقي و`H` للرأسي | فك تشفير الإحداثي السيني بعرض الصورة الحقيقي $W$ والصادي بارتفاعها $H$ دائماً |
| **3. هلوسة `VLM` رغم `Recall > 95%` في التقييم** | إجابة النموذج بكلمة `"Yes"` على أكثر من `75%` من الأسئلة حتى للكائنات الغائبة | غلبة الانحياز اللغوي المسبق (`Yes-Bias`) على الدليل البصري الفعلي | تشغيل بوابة `POPE` المتوازنة ومراقبة `Yes Ratio` و`Hallucination FPR` معاً |
| **4. احتراق ألوان الانتشار وتشوه الحواف عند التوليد** | ارتفاع حاد في نسبة البكسلات المشبّعة ومعيار الفضاء الكامن | ضبط معامل `CFG` عند قيمة متطرفة (`w >= 15`) أو تهيئة فرع `ControlNet` عشوائياً | حصر `CFG` ضمن النطاق المستقر (`w ∈ [3.0, 7.5]`) وتهيئة `zero_conv` بأصفار تامة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: مقارنة السحق الساذج مقابل التقطيع الديناميكي مع صناديق التأريض `[0..1000]`، ومصفوفة تدقيق هلوسة `POPE` مع ضغط `PixelShuffle 4×`، ومنحنى تشبّع `CFG` مقارنةً بمخرجات **`Canny ControlNet`**، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة (بوضع غير متصل بالكامل):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/clip_zero_shot_vlm.py --out /tmp/sdc_t06_s14.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_vlm_diffusion_controlnet_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Wang et al. — Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191) — الورقة المرجعية للدقة الديناميكية وتمثيل الرموز البصرية والتأريض الدقيق في نماذج `VLM` الحديثة.
- [Li et al. — Evaluating Object Hallucination in Large Vision-Language Models (`POPE`)](https://arxiv.org/abs/2305.10355) — معيار `POPE` القياسي لقياس انحياز الإجابة بنعم ومعدل هلوسة الكائنات في `VLMs`.
- [Ho & Salimans — Classifier-Free Diffusion Guidance (`CFG`)](https://arxiv.org/abs/2207.12598) — اشتقاق معادلة التوجيه الخالي من المصنّف والمفاضلة بين جودة العينة والتنوّع.
- [Peebles & Xie — Scalable Diffusion Models with Transformers (`DiT` & `AdaLN-Zero`)](https://arxiv.org/abs/2212.09748) — معمارية محوّلات الانتشار الكامن وكتل التكييف الصفرية `AdaLN-Zero`.
- [Zhang et al. — Adding Conditional Control to Text-to-Image Diffusion Models (`ControlNet`)](https://arxiv.org/abs/2302.05543) — تصميم فرع التحكم المكاني بحواف `Canny` وطبقات الالتفاف الصفرية `zero_conv`.
- [Hugging Face Transformers — `Qwen2-VL` Model Documentation](https://huggingface.co/docs/transformers/model_doc/qwen2_vl) — التوثيق الرسمي لتشغيل معالجات الرؤية الديناميكية والتأريض في `transformers`.
- [Hugging Face Diffusers — `ControlNet` Documentation](https://huggingface.co/docs/diffusers/using-diffusers/controlnet) — الدليل التطبيقي الرسمي لتشغيل خطوط `ControlNet` الموجهة بالحواف والعمق.

### شروحات فيديو مختارة (YouTube)
- [Umar Jamil — Coding a Multimodal (Vision) Language Model from Scratch in PyTorch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN — بناء كامل لمسقط الرؤية وربطه بجذع لغوي سببي خطوة بخطوة في PyTorch)*.
- [Umar Jamil — How Diffusion Models Work (Explanation and Code)](https://www.youtube.com/watch?v=I1sPXkm2NH4) *(EN — اشتقاق رياضي وبرمجي لعملية الانتشار الكامن وتوجيه CFG)*.
- [Umar Jamil — Coding Stable Diffusion from Scratch in PyTorch](https://www.youtube.com/watch?v=ZBKpAp_6TGI) *(EN — تفصيل معماري للمشفّر الكامن VAE والتكييف الزمني والفضاء الكامن)*.

---

[المحطة السابقة: مدخل إلى الرؤية ثلاثية الأبعاد وتقدير العمق](../13-3d-vision-and-depth-overview/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: المتانة وتحيز مجموعات البيانات البصرية](../15-robustness-and-dataset-bias/README.md)
