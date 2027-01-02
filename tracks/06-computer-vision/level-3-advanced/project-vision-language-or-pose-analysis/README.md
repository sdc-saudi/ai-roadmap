[فهرس المسار](../../README.md) · [المستوى المتقدم](../README.md) · [المحطة السابقة: المتانة وتحيز البيانات البصرية](../15-robustness-and-dataset-bias/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المحترف](../../level-4-professional/README.md)

---

# مشروع المستوى المتقدم — `Vision-language or pose-analysis project` | حزمة تقييم الرؤية-اللغة والوضعية والمتانة

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`06-computer-vision`) — مشروع المستوى المتقدم (`Level 3 Capstone`) |
| **الوقت الواقعي** | **840 دقيقة (`14 ساعة`)** (`180 د` بناء ركيزة الفيديو والتدفق البصري `Farneback` وشبكة خرائط الحرارة `GroupNorm` (`PCK`/`OKS`) ومصنّف `(2+1)D` وتدقيق تسرب تقسيم الفيديو + `240 د` بناء ركيزة نموذج `VLM` بالتقطيع الديناميكي وضغط `PixelShuffle 4×` وجذع `Qwen2ForCausalLM` وتأريض `[0..1000]` وتدقيق هلوسة `POPE` + `240 د` بناء ركيزة المتانة: `ViT PatchCore AUROC` ومراقب الانجراف البصري والرقعة الخصامية `PGD` وتفاوت الشرائح وتوثيق `SafeTensors` + `180 د` واجهة `Pydantic v2 CLI` وبوابة الإطلاق واختبارات `pytest`) |
| **بيئة التشغيل** | `T4 GPU` في `Colab` للتوسع على نماذج وأوزان كاملة، مع تشغيل حتمي كامل بلا اتصال (`HF_HUB_OFFLINE=1`) على `CPU` محلي عبر حزمة `starter/pyproject.toml` و`pytest` |
| **المتطلبات السابقة** | إكمال محطات المستوى المتقدم (`11` و`12` و`13` و`14` و`15`) |
| **الحزم الفعلية** | `torch>=2.5` و`torchvision>=0.20` و`transformers>=4.46` و`opencv-python-headless>=4.10` و`pillow>=10.4` و`safetensors>=0.4` و`scipy>=1.13` و`scikit-learn>=1.5` و`pydantic>=2.9` و`numpy>=1.26` |
| **الشهادة المقترحة** | [NVIDIA-Certified Associate: Generative AI Multimodal (NCA-GENM)](https://www.nvidia.com/en-us/learn/certification/generative-ai-multimodal-associate/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/sdc_t06_p3_vlm_pose/__init__.py`](starter/sdc_t06_p3_vlm_pose/__init__.py) · [`starter/sdc_t06_p3_vlm_pose/cli.py`](starter/sdc_t06_p3_vlm_pose/cli.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

تواجه أنظمة الرؤية متعددة الوسائط وتحليل الفيديو في الإنتاج أربعة مخاطر هندسية لا يكتشفها تقييم دقة منفرد: تسرب إطارات نفس الفيديو بين التدريب والتحقق (`Same-Video Split Leakage`) مما يضخّم دقة تصنيف الأفعال زائفاً عبر حفظ لون الغرفة، وانهيار تفاصيل المستندات العريضة وتأريض الصناديق `[0..1000]` مع هلوسة `Yes-Bias` في نماذج `VLM`، وتدهور الكاميرا الصامت مع الهجمات الخصامية الفيزيائية وتفاوت الشرائح، وأخيراً غياب توثيق أوزان آمن يضمن تطابق الاستعادة قبل الإطلاق.

يبني هذا المشروع الختامي حزمة برمجية معيارية قابلة للتثبيت (**`sdc_t06_p3_vlm_pose`**) توحّد مهارات المستوى المتقدم الخمس ضمن بوابة إطلاق إنتاجية واحدة:

1. **ركيزة الفيديو والوضعية وتدقيق تسرب الفيديو (`pose_video.py`):**
   - تركيب مقاطع فيديو `RGB` متعددة الإطارات بخلفيات غرف مميزة لكل مقطع، وحساب شدة التدفق البصري الكثيف عبر **`cv2.calcOpticalFlowFarneback`**.
   - تدريب شبكة خرائط حرارية غاوسية ثنائية الأبعاد بطبقات **`GroupNorm`** لخمسة مفاصل وتقييمها عبر **`PCK@0.15`** و**`COCO OKS`**.
   - تدريب مصنّف أفعال مفكك **`(2+1)D`** على فروقات الحركة وتنفيذ **تدقيق تسرب تقسيم نفس الفيديو** لكشف التضخم الوهمي الناتج عن حفظ الخلفية.
2. **ركيزة نموذج `VLM` والتقطيع الديناميكي وتدقيق هلوسة `POPE` (`vlm_grounding.py`):**
   - مقارنة السحق الساذج `32×32` بالتقطيع الديناميكي لمشهد عريض (`96×192` عبر `Pillow`) وضغط الرموز البصرية بمقدار **`4×`** (`192 -> 48`) عبر **`PixelShuffle`** (`nn.PixelUnshuffle(2)`).
   - تمرير التضمينات البصرية والنصية في جذع **`Qwen2ForCausalLM`** غير متصل، وفك تشفير صناديق التأريض المطبّعة `[0..1000]` بحساب **`torchvision.ops.box_iou`**، وتنفيذ اختبار **`POPE`** لقياس كبح انحياز `"Yes"` ومعدل الهلوسة.
3. **ركيزة كشف الشذوذ والمتانة وتوثيق `SafeTensors` وبوابة الإطلاق (`robustness_audit.py` + `cli.py`):**
   - استخلاص ميزات رقع من **`ViTModel`** غير متصل وبناء بنك ذاكرة **`PatchCore` (`Greedy k-Center Coreset`)** من الصور السليمة فقط لقياس **`Image AUROC`**.
   - تشغيل مراقب الانجراف البصري (`cv2.Laplacian` و`PSI` و`scipy.stats.wasserstein_distance`)، واختبار هجوم الرقعة الخصامية `12×12` عبر **`PyTorch autograd PGD`** مع تعافي الدفاع المحصّن و`Median+JPEG`، وبوابة تفاوت الشرائح (`Worst-Group Acc` و`Acc/FPR Gap`).
   - حفظ واستعادة نماذج الوضعية والأفعال بصيغة **`safetensors.torch`** ببصمة **`SHA-256`** وفحص تطابق عددي **`< 1e-6`**، وإصدار تقرير **`Pydantic v2 JSON`** ورمز خروج طرفي (`exit 0` للقبول و`exit 1` للرفض).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تحليل الحركة والفيديو** | **تقدير مفاصل بخرائط حرارية `GroupNorm` (`PCK`/`OKS`) + مصنّف `(2+1)D` بتقسيم مجموع بمعرّف الفيديو** | استخدم نماذج فيديو تأسيسية (`VideoMAE` / `V-JEPA`) عند تفاعل معقد مع أدوات متعددة | تقسيم الإطارات عشوائياً من نفس الفيديو أو إغفال إزالة انحياز الخلفية |
| **النماذج متعددة الوسائط (`VLMs`)** | **تقطيع ديناميكي لنسبة العرض + ضغط `PixelShuffle 4×` + فحص `box_iou` و`POPE`** | اعتمد `SigLIP 2` عند الاسترجاع المليوني السريع قبل استدعاء `VLM` توليدي | سحق المستندات العريضة إلى مربع صغير أو قبول مخرجات `VLM` بلا تدقيق هلوسة |
| **المتانة وكشف الشذوذ والتوثيق** | **`PatchCore` + مراقب `Laplacian`/`PSI`/`Wasserstein` + تدريب خصامي + `SafeTensors SHA-256`** | انتقل إلى تسريع `TensorRT`/`OpenVINO` في المستوى المحترف بعد ثبات الدقة | نشر نموذج بصري بلا بوابة `Worst-Group Acc` أو اعتماد `pickle` غير موثّق |

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    P1["1. pose_video.py<br/>Farneback Flow + خرائط حرارة GroupNorm<br/>مصنف (2+1)D وتدقيق تسرب الفيديو"] --> ST["4. SafeTensors SHA-256<br/>تطابق استعادة < 1e-6"]
    P2["2. vlm_grounding.py<br/>تقطيع 96x192 + PixelShuffle 4x<br/>Qwen2ForCausalLM + box_iou + POPE"] --> GATE["5. cli.py + schemas.py<br/>تقرير Pydantic v2 JSON<br/>بوابة إطلاق exit 0 أو 1"]
    P3["3. robustness_audit.py<br/>ViT PatchCore AUROC + مراقب انجراف<br/>رقعة PGD 12x12 + تفاوت الشرائح"] --> GATE
    ST --> GATE
```

### المعادلات الحاكمة للركائز الثلاث

1. **مقياس `COCO OKS` لتقدير المفاصل وضغط الرموز البصرية عبر `PixelShuffle` ($2\times 2$):**

$$\text{OKS} = \frac{1}{K}\sum_{i=1}^{K}\exp\!\left(-\frac{d_i^2}{2\,s^2\,\kappa_i^2}\right), \qquad N_{\text{compressed}} = \frac{N_{\text{raw}}}{2 \times 2} = \frac{192}{4} = 48$$

2. **بوابة تطابق `SafeTensors` وفجوة التفاوت عبر الشرائح التشغيلية:**

$$\max_{x}\left\|\mathbf{f}_{\text{orig}}(x) - \mathbf{f}_{\text{reloaded}}(x)\right\|_{\infty} < 10^{-6}, \qquad \Delta_{\text{Acc}} = \max_{g} \text{Acc}_g - \min_{g} \text{Acc}_g \le 0.14$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تضخم دقة تصنيف الأفعال فوق `95%` ثم انهيارها على كاميرا جديدة** | فجوة تسرب `leakage_inflation_gap >= 0.25` بين التقسيم العشوائي والمجموع | ظهور إطارات من نفس الفيديو في التدريب والتحقق | فرض التقسيم المجموع بمعرّف الفيديو وطرح الإطار المرجعي لعزل الحركة |
| **2. تدهور `box_iou` على المستندات العريضة في `VLM`** | انخفاض `box_iou` بأكثر من `0.30` عند فك التشفير المربّع | ضرب الإحداثي الأفقي في الارتفاع $H$ بدلاً من العرض الحقيقي $W$ | ربط المحور السيني بالعرض $W$ والصادي بالارتفاع $H$ مع التحقق الآلي عبر `box_iou` |
| **3. تسلّل صور مشوشة أو هجوم رقعة `12×12` إلى القرار** | فشل صامت عند انزياح التركز أو إلصاق ملصق عالي التباين | غياب حارس `Laplacian`/`PSI` والتدريب المحصّن بالرقع | تفعيل إنذار الانجراف قبل الاستدلال ودمج التحصين التدريبي مع `Median+JPEG` |
| **4. كسر التوافق أو تلف ملف الأوزان عند التسليم** | فشل تطابق الاستعادة `>= 1e-6` أو تغيّر بصمة `SHA-256` | تسلسل غير آمن عبر `pickle` أو تعديل غير متتبع للأوزان | الحفظ الحصري عبر `safetensors.torch` مع بصمة `SHA-256` وفحص تطابق آلي |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة `Python` معيارية كاملة جاهزة للتثبيت والتشغيل والاختبار:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع ومكونات الحزمة.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف حزمة `sdc-t06-p3-vlm-pose` والأمر الطرفي `sdc-vlm-pose-eval`.
- [`starter/sdc_t06_p3_vlm_pose/schemas.py`](starter/sdc_t06_p3_vlm_pose/schemas.py) — عقود `Pydantic v2` الصارمة.
- [`starter/sdc_t06_p3_vlm_pose/pose_video.py`](starter/sdc_t06_p3_vlm_pose/pose_video.py) — التدفق البصري `Farneback` وشبكة خرائط الحرارة ومصنّف `(2+1)D` وتدقيق التسرب.
- [`starter/sdc_t06_p3_vlm_pose/vlm_grounding.py`](starter/sdc_t06_p3_vlm_pose/vlm_grounding.py) — التقطيع الديناميكي و`PixelShuffle 4×` و`Qwen2ForCausalLM` و`box_iou` و`POPE`.
- [`starter/sdc_t06_p3_vlm_pose/robustness_audit.py`](starter/sdc_t06_p3_vlm_pose/robustness_audit.py) — `ViT PatchCore` ومراقب الانجراف وهجوم `PGD` وتفاوت الشرائح وتوثيق `SafeTensors`.
- [`starter/sdc_t06_p3_vlm_pose/cli.py`](starter/sdc_t06_p3_vlm_pose/cli.py) — واجهة سطر الأوامر (`exit 0` للقبول و`exit 1` للرفض).

```bash
PYTHONPATH=starter PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 -m sdc_t06_p3_vlm_pose.cli --output-dir /tmp/sdc_t06_p3_artifacts
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **ركيزة الوضعية والفيديو وتدقيق التسرب** | 25% | تدفق `Farneback` حقيقي و`PCK@0.15 >= 0.80` و`OKS >= 0.65` و`action_acc >= 0.85` ورصد فجوة تسرب `>= 0.25` |
| **ركيزة نموذج `VLM` والتأريض وتدقيق `POPE`** | 25% | تفوّق التقطيع `+3.5 dB` وضغط `PixelShuffle 4×` وتشغيل `Qwen2ForCausalLM` و`box_iou >= 0.85` وهلوسة `<= 0.20` |
| **ركيزة `PatchCore` والانجراف والرقعة الخصامية والتحيز** | 25% | `PatchCore AUROC >= 0.90` ورصد تدهور التركز والإضاءة وتعافي الدفاع `>= 0.84` و`worst_group >= 0.82` |
| **توثيق `SafeTensors` وبوابة `CLI` و`pytest`** | 25% | بصمات `SHA-256` وتطابق استعادة `< 1e-6` وخروج `0`/`1` سليم واجتياز [`tests/test_capstone.py`](tests/test_capstone.py) في `< 4` ثوانٍ |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Hugging Face Transformers — `Qwen2-VL` Model Documentation](https://huggingface.co/docs/transformers/model_doc/qwen2_vl) — المرجع التطبيقي للدقة الديناميكية وتمثيل الرموز البصرية والتأريض.
- [Hugging Face Transformers — Vision Transformer (`ViT`) Documentation](https://huggingface.co/docs/transformers/model_doc/vit) — التوثيق الرسمي لاستخراج ميزات الرقع المكانية لنظام `PatchCore`.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — المعيار الآمن لحفظ واستعادة أوزان النماذج دون مخاطر `pickle`.
- [Pydantic v2 Official Documentation](https://docs.pydantic.dev/latest/) — بناء عقود التحقق الصارمة لتقارير وبوابات الإطلاق الإنتاجية.
- [COCO Dataset — Official Keypoint Evaluation (`OKS`)](https://cocodataset.org/#keypoints-eval) — المعيار القياسي لتقييم دقة المفاصل ومقياس `OKS`.

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع اختبارات القبول في [`tests/test_capstone.py`](tests/test_capstone.py) بنسبة `100%` في أقل من `4` ثوانٍ وبصفر تحذيرات.
- [ ] نشر حزمة `sdc_t06_p3_vlm_pose` على GitHub مرفقةً بتقرير `vlm_pose_robustness_report.json` وبصمات `SHA-256` لملفات `SafeTensors`.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

[فهرس المسار](../../README.md) · [المستوى المتقدم](../README.md) · [المستوى التالي: المحترف](../../level-4-professional/README.md)
