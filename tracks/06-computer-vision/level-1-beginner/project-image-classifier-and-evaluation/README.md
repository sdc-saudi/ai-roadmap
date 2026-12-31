[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المحطة السابقة: مقاييس التقييم في الرؤية الحاسوبية](../05-vision-evaluation-metrics/README.md) · [الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي: المتوسط](../../level-2-intermediate/README.md)

---

# مشروع المستوى المبتدئ — `Image classifier and evaluation` | مصنّف صور مع تقييم متكامل

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`06-computer-vision`) — مشروع المستوى المبتدئ (`Level 1 Capstone`) |
| **الوقت الواقعي** | **600 دقيقة (`10 ساعات`)** (`90 د` هندسة التجهيز الآمن لتوجيه `EXIF` وتوليد البيانات المنزوعة من اختصار اللون وبوابة `DCT pHash` + `150 د` بناء خط الأساس الكلاسيكي `cv2 HOG + LogisticRegression` ومقارنته بشبكة `PyTorch` مع `transforms.v2` و`SafeTensors` + `180 د` بناء مقيّم `Grad-CAM` وشرائح تشوهات `cv2` ومعايرة `ECE` وبوابة الإطلاق عبر `Pydantic v2` و`CLI` + `180 د` اختبارات `pytest` وتوثيق معرض الأعمال) |
| **بيئة التشغيل** | `T4 GPU` في `Colab` للتوسّع على هياكل `torchvision.models` مع تشغيل كامل حتمي على `CPU` محلي (حزمة `starter/pyproject.toml` واختبارات `pytest`) |
| **المتطلبات السابقة** | إكمال محطات المستوى المبتدئ (`01` و`02` و`03` و`04` و`05`) |
| **الحزم الفعلية** | `pillow>=11.0`، `opencv-python-headless>=4.10`، `torch>=2.5`، `torchvision>=0.20`، `safetensors>=0.4`، `scikit-learn>=1.5`، `pydantic>=2.9`، `numpy>=1.26` |
| **الشهادة المقترحة** | [IBM SkillsBuild AI Credential](https://skillsbuild.org/) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))* |
| **ملفات العمل** | [`starter/README.md`](starter/README.md) · [`starter/pyproject.toml`](starter/pyproject.toml) · [`starter/sdc_t06_p1_vision_qc/__init__.py`](starter/sdc_t06_p1_vision_qc/__init__.py) · [`starter/sdc_t06_p1_vision_qc/cli.py`](starter/sdc_t06_p1_vision_qc/cli.py) · [`tests/test_capstone.py`](tests/test_capstone.py) |

---

## 1. المشكلة الهندسية ونطاق المشروع

تقع معظم مشاريع تصنيف الصور التعليمية في عيبين مميتين يبطلان مصداقيتها الهندسية: الأول هو **تسرّب اختصار اللون والسطوع (`Color-Luminance Shortcut Leakage`)** حين ترتبط كل فئة بلون `RGB` ثابت فتُحل المسألة بمتوسط بكسل واحد دون تعلّم أي هندسة بصرية؛ والثاني هو غياب بوابات التدقيق الإنتاجية التي تفحص توجيه `EXIF` والتسرب البصري عبر `pHash` وسلامة استعادة الأوزان وتركيز `Grad-CAM` والصمود أمام تشوهات الكاميرا قبل الإطلاق.

يبني هذا المشروع الختامي حزمة برمجية معيارية قابلة للتثبيت (**`sdc_t06_p1_vision_qc`**) لنظام فحص جودة صناعي بصري بأربع فئات (`ok_ring` و`crack_slash` و`pin_grid` و`notch_frame`) تدمج مهارات المستوى الأول الخمس كاملةً:

1. **خط الاستيعاب والتدقيق الآمن (`ingestion.py`):**
   - تصحيح توجيه **`EXIF`** عبر `PIL.ImageOps.exif_transpose` مع فحص تلقائي لدورة `EXIF Tag 6` (`90° CW`).
   - توليد صور `RGB` (`48×48`) بإضاءة وتدرجات وألوان خلفية وأمامية **عشوائية بالكامل ومستقلة عن الفئة**، مع **بوابة نفي اختصار اللون والسطوع (`verify_no_color_luminance_shortcut`)** التي تتحقق من أن مسبار `LogisticRegression` على متوسط `RGB` والسطوع يعجز عن التصنيف (`color_probe_acc <= 0.42` وتباين سطوع `< 15.0`).
   - **بوابة التسرب البصري عبر `DCT pHash` (`cv2.dct`):** التأكد من وجود `0` تسرب بين `Train` و`Test` مع اختبار ذاتي يلتقط `100%` من اللقطات المحقونة بعد إعادة ضغط `JPEG` وتغيير السطوع.
2. **خط الأساس الكلاسيكي مقابل شبكة `PyTorch` مع `transforms.v2` و`SafeTensors` (`models.py`):**
   - **النموذج الكلاسيكي:** استخلاص ميزات `cv2.HOGDescriptor` (تطبيع كتل `2×2 L2-Hys`) ومؤشرات مورفولوجية ومكونات متصلة + `StandardScaler` + `LogisticRegression`.
   - **الشبكة الالتفافية `PyTorch`:** تدريب `CompactVisionQCCNN` باستخدام خط **`torchvision.transforms.v2`** (`RandomHorizontalFlip` و`ColorJitter` على التدريب فقط) ومحسّن `AdamW` وجدولة `CosineAnnealingLR`، مع مصنع جاهز لهياكل **`torchvision.models`** (`mobilenet_v3_small` و`resnet18` مع `weights=None` محلياً).
   - **حفظ وتدقيق `SafeTensors + SHA-256`:** حفظ الأوزان عبر `safetensors.torch.save_file` وحساب بصمة `SHA-256` وإعادة التحميل في نسخة جديدة والتحقق من تطابق الدرجات الخام (`max_abs_diff < 1e-6`).
3. **التقييم العميق وبوابة الإطلاق الآلي (`evaluator.py` + `cli.py` + `schemas.py`):**
   - تطبيق **`Grad-CAM`** عبر خطّافات `PyTorch` لقياس **نسبة كتلة الإسناد الأمامية (`fg_attribution_ratio >= 0.45`)**.
   - تقييم الشرائح البصرية عبر `cv2` (`clean` و`blur` و`low_light` و`occlusion`) بمقاييس `Accuracy` و`Macro-F1` و`ECE`.
   - إصدار تقرير `Pydantic v2` مهيكل (`VisionQCReport`) وقرار بوابة إطلاق عبر الطرفية (`CLI`) يعيد رمز خروج `0` عند النجاح و`1` عند خرق أي عتبة.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **النماذج وتدفق التكثير** | **`cv2 HOG + LogReg` كخط أساس سريع + شبكة `PyTorch` مع `torchvision.transforms.v2` (و`ConvNeXt`/`MobileNetV3` بأوزان مدرّبة على `GPU`)** | اكتفِ بخط `cv2` الكلاسيكي إذا كانت الإضاءة مخبرية ثابتة والميزانية الحسابية `< 1ms` على متحكم دقيق | شحن مصنّف عميق دون مقارنته بخط أساس كلاسيكي أو دون تكثير بيانات متسق |
| **توثيق الأوزان ونشرها** | **`safetensors.torch` + بصمة `SHA-256` + اختبار تطابق `logits` (`< 1e-6`)** | صدّر إلى `ONNX Runtime` أو `OpenVINO` في المستوى الرابع لتسريع الاستدلال الطرفي | حفظ الأوزان بصيغة `torch.save` (`pickle`) دون تدقيق بصمة أو تطابق عددي |
| **بوابة الإطلاق قبل النشر** | **بوابة متعددة المعايير (`EXIF` + نفي الاختصار + `pHash` + `Macro-F1` + `Grad-CAM FG` + `ECE` + شرائح التشوهات)** | أضف اختبار حمل زمن الاستجابة `p99` عند نشر خدمة فحص فورية على خط إنتاج | اتخاذ قرار الإطلاق من رقم دقة إجمالي واحد على شريحة نظيفة |

> **متى لا يكفي تصنيف الصورة الكاملة (`Image Classification`) لمسألة الفحص الصناعي؟**
> عندما تحتوي الصورة الواحدة على **عدة عيوب في مواقع مختلفة** أو يلزم تحديد مساحة الشرخ بالمليمتر أو حساب عدد القطع، ينبغي الانتقال إلى **كشف الأجسام (`Object Detection`)** أو **التجزئة الدلالية (`Segmentation`)** في المستوى المتوسط من هذا المسار؛ لأن التصنيف يخصّص تسمية واحدة للصورة كاملةً ولا يوفّر إحداثيات دقيقة متعددة.

---

## 2. المعمارية والرياضيات الحاكمة (`KaTeX`)

```mermaid
flowchart LR
    ING["1. ingestion.py<br/>EXIF Tag-6 وبيانات منزوعة الاختصار<br/>تدقيق اللون وبوابة DCT pHash"] --> BASE["2a. models.py الكلاسيكي<br/>cv2 HOG 2x2 ومورفولوجيا وLogReg"]
    ING --> CNN["2b. models.py العميق<br/>PyTorch CNN مع transforms.v2<br/>حفظ SafeTensors وبصمة SHA-256"]
    BASE --> EVAL["3. evaluator.py<br/>Grad-CAM الأمامي وشرائح cv2 ومعايرة ECE"]
    CNN --> EVAL
    EVAL --> CLI["4. cli.py وبوابة الإطلاق<br/>تقرير Pydantic JSON وخروج 0 أو 1"]
```

### المعادلات الحاكمة لبوابة نفي الاختصار وتكامل الأوزان

1. **التحقق من انعدام اختصار السطوع واللون (`BT.601 Luminance Probe`):**
   لكل صورة $\mathbf{I}_i$ نُشتق متوسط القنوات اللونية والسطوع $Y_i = 0.299\,\bar{R}_i + 0.587\,\bar{G}_i + 0.114\,\bar{B}_i$، ونُلزم فشل المصنّف الخطي المعتمد على هذه القيم وحدها في فصل الفئات الأربع:

$$\text{Acc}\!\left(\text{LogReg}(\bar{R}, \bar{G}, \bar{B}, Y)\right) \le 0.42, \qquad \max_{c}\mu_{Y,c} - \min_{c}\mu_{Y,c} < 15.0$$

2. **تطابق استعادة `SafeTensors` العددي ونسبة كتلة `Grad-CAM` الأمامية:**

$$\max_{i,c}\left|z^{\text{orig}}_{i,c} - z^{\text{reloaded}}_{i,c}\right| < 10^{-6}, \qquad R_{\text{fg}} = \frac{\sum_{y,x} L^c_{\text{Grad-CAM}}(y,x)\,M_{\text{fg}}(y,x)}{\sum_{y,x} L^c_{\text{Grad-CAM}}(y,x) + \varepsilon} \ge 0.45$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب اختصار اللون (`Color Shortcut`)** | يحقّق مسبار متوسط اللون وحده دقة `> 85%` | ربط كل فئة بلون `RGB` أو خلفية إضاءة مميّزة في البيانات | عشوائية ألوان الخلفية والأمامية وتفعيل `verify_no_color_luminance_shortcut` في بوابة CI |
| **2. تسرّب لقطات الكاميرا المتتالية (`Burst Leakage`)** | دقة اختبار `99%` تنهار فور تصوير دفعة جديدة | وجود صور شبه مكررة بين `Train` و`Test` بفارق ضغط `JPEG` فقط | تشغيل `detect_cross_split_phash_leaks` (`d_H <= 8`) ورفض البناء عند أي تسرب |
| **3. انعكاس التوجيه الصامت (`EXIF Tag 6`)** | تشوّه نسبة الأبعاد وانخفاض حاد في دقة الصور الملتقطة بالهاتف | تجاهل وسم `EXIF 274` أثناء قراءة ملفات `JPEG` | فرض `PIL.ImageOps.exif_transpose` داخل `load_exif_safe_rgb` لكل مدخل |
| **4. خطأ صامت بعد إعادة تحميل الأوزان** | اختلاف التنبؤات في الإنتاج عن بيئة التدريب | عدم تطابق أسماء الطبقات أو وضع `train()` بدل `eval()` | التحقق الآلي عبر `save_and_verify_safetensors` بعتبة `< 1e-6` وبصمة `SHA-256` |

---

## 4. بنية ملفات البداية والتشغيل (`starter/`)

يوفر مجلد [`starter/`](starter/) حزمة `Python` متعددة الملفات جاهزة للتثبيت والتطوير:
- [`starter/README.md`](starter/README.md) — دليل التشغيل السريع وبنية الحزمة.
- [`starter/pyproject.toml`](starter/pyproject.toml) — تعريف حزمة `sdc-t06-p1-vision-qc` ونقطة التشغيل الطرفية `sdc-vision-qc`.
- [`starter/sdc_t06_p1_vision_qc/schemas.py`](starter/sdc_t06_p1_vision_qc/schemas.py) — عقود `Pydantic v2` للتكوين وتقرير البوابة.
- [`starter/sdc_t06_p1_vision_qc/ingestion.py`](starter/sdc_t06_p1_vision_qc/ingestion.py) — تحميل `EXIF` وتوليد البيانات المنزوعة من الاختصار وتدقيق `DCT pHash`.
- [`starter/sdc_t06_p1_vision_qc/models.py`](starter/sdc_t06_p1_vision_qc/models.py) — خط الأساس `cv2 HOG + LogReg` وشبكة `PyTorch` مع `transforms.v2` وحفظ `SafeTensors + SHA-256`.
- [`starter/sdc_t06_p1_vision_qc/evaluator.py`](starter/sdc_t06_p1_vision_qc/evaluator.py) — `Grad-CAM` وشرائح تشوهات `cv2` ومعايرة `ECE` وبوابة الإطلاق.
- [`starter/sdc_t06_p1_vision_qc/cli.py`](starter/sdc_t06_p1_vision_qc/cli.py) — واجهة سطر الأوامر (رمز خروج `0` للقبول و`1` للفشل).

```bash
# تشغيل خط الفحص وبوابة الإطلاق وتوليد تقرير JSON من داخل مجلد المشروع
PYTHONPATH=starter PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 -m sdc_t06_p1_vision_qc.cli --output-dir /tmp/sdc_t06_p1_artifacts

# تشغيل حزمة اختبارات القبول الكاملة
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

---

## 5. معيار التقييم الذاتي (`100-Point Rubric`)

| المعيار | الوزن | الوصف ومؤشر القبول الآلي |
| :--- | :---: | :--- |
| **سلامة `EXIF` ونفي اختصار اللون وبوابة `pHash`** | 25% | اجتياز `EXIF Tag-6` وفشل مسبار اللون (`<= 0.42`) و`0` تسرب `pHash` والتقاط `4/4` لقطات محقونة |
| **خط الأساس `cv2 HOG` مقابل شبكة `PyTorch` و`SafeTensors`** | 25% | تحقيق `CNN Macro-F1 >= 0.85` مع بصمة `SHA-256` وتطابق استعادة `< 1e-6` |
| **تفسير `Grad-CAM` وشرائح التشوهات ومعايرة `ECE`** | 25% | تحقيق نسبة كتلة أمامية `>= 0.45` وتقييم شرائح `cv2` الأربع ومعايرة `ECE <= 0.25` |
| **نظافة الحزمة وبوابة `CLI` واختبارات `pytest`** | 25% | إرجاع `CLI` لرمزي الخروج `0` و`1` بدقة واجتياز [`tests/test_capstone.py`](tests/test_capstone.py) دون تحذيرات في `< 4` ثوانٍ |

---

## 6. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

- [Torchvision Official Docs — `transforms.v2`](https://docs.pytorch.org/vision/stable/transforms.html) — التوثيق الرسمي لخطوط التكثير والتطبيع الحديثة في `PyTorch`.
- [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) — المعيار الآمن والسريع لحفظ واستعادة أوزان النماذج دون مخاطر `pickle`.
- [scikit-learn Official Docs — `LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) — بناء خط الأساس الخطي المرجعي فوق ميزات `HOG` الكلاسيكية.
- [Pydantic v2 Official Documentation](https://docs.pydantic.dev/latest/) — التحقق الصارم من عقود البيانات وتقارير بوابات الإطلاق `JSON`.

---

## 7. قائمة تسليم المشروع ومعرض الأعمال (`Portfolio`)

- [ ] اجتياز جميع الاختبارات في [`tests/test_capstone.py`](tests/test_capstone.py) بنسبة `100%` دون أخطاء أو تحذيرات في أقل من `4` ثوانٍ.
- [ ] نشر حزمة `sdc_t06_p1_vision_qc` على GitHub مرفقةً بتقرير `vision_qc_report.json` وبصمة `SHA-256` وجدول مقارنة `HOG` مقابل `CNN` وشرائح التشوهات.
- [ ] تحقيق `>= 80/100` في معيار التقييم الذاتي وتحديث [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المتوسط](../../level-2-intermediate/README.md).

[فهرس المسار](../../README.md) · [المستوى المبتدئ](../README.md) · [المستوى التالي: المتوسط](../../level-2-intermediate/README.md)
