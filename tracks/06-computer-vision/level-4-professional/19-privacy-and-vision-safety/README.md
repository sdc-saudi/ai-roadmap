[المحطة السابقة: نشر خطوط معالجة الفيديو](../18-video-pipeline-deployment/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نظام رؤية حاسوبية جاهز للإنتاج](../20-production-vision-system/README.md)

---

# المحطة 19 — `Privacy and vision safety` | الخصوصية وسلامة أنظمة الرؤية (`PDPL` و`De-Pixelation` و`C2PA` و`EU AI Act`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | ورقة عمل ودراسة حالة هندسية (`Case Study Worksheet` — بدون `notebook.ipynb`؛ تشغيل حتمي على `CPU`) |
| **الوقت الواقعي** | **90 دقيقة** (`20 د` رياضيات عكس البكسلة وتفاوت الشرائح وضوابط `SDAIA / PDPL` و`C2PA` و`EU AI Act` + `25 د` تشغيل مدقّق الخصوصية البصري عبر الطرفية برموز خروج `0 / 1` + `30 د` تعبئة ورقة تقييم المخاطر غير المحلولة `worksheet.md` + `15 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | [المحطة 18 — نشر خطوط معالجة الفيديو](../18-video-pipeline-deployment/README.md) |
| **الحزم الفعلية** | `opencv-python-headless>=4.10` (`cv2`) و`numpy>=1.26` و`pydantic>=2.9` |
| **ملفات العمل** | [`worksheet.md`](worksheet.md) · [`examples/vision_privacy_auditor.py`](examples/vision_privacy_auditor.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_vision_privacy_safety_checkpoint.py`](tests/test_vision_privacy_safety_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يفترض كثير من مطوّري كاميرات المدن الذكية والمراكز التجارية أن تطبيق **بكسلة مربّعة (`8x8 Block Pixelation`)** على الصناديق المكتشفة يكفي للامتثال لنظام حماية البيانات الشخصية السعودي (**`SDAIA / PDPL`**). في الواقع الإنتاجي ينهار هذا الافتراض من أربع زوايا هندسية وقانونية خطيرة:
1. **ثغرة الكشف الفائت (`False-Negative PII Leak`) وعكس البكسلة (`De-Pixelation Re-ID`):** الطمس لا يعمل على صناديق الحقيقة المرجعية؛ بل على ما يكتشفه الكاشف الفعلي. إذا أخفق الكاشف غير المعايَر في التقاط وجه في زاوية خافتة أو لوحة مركبة منخفضة التباين خرجت الهوية خاماً بالكامل. وحتى عند نجاح الكشف فإن البكسلة `8x8` هي إسقاط خطي متوسّط؛ فيكفي أن يطبّق المهاجم نفس مرشح `8x8` على صور المرشّحين المسجّلين ليطابق الهوية عبر الارتباط المتقاطع المطبّع (`NCC`) بدقة تتجاوز `85%` (وفق برهان `McPherson et al.`).
2. **تفاوت الدقة والإنذارات الكاذبة عبر الشرائح (`Subgroup Disparity`):** كاشف السلامة المعتمد على عتبة سطوع خام يتدهور بشدة على درجات البشرة الداكنة تحت إضاءة الغسق وكاميرات `CCTV` المضغوطة؛ مما يرفع فجوة `TPR` و`FPR` بين الشرائح.
3. **غياب سلسلة نسب البيانات ومعيار `C2PA`:** خلط صور أشخاص حقيقيين دون موافقة موثّقة أو بث وسائط معالجة/مولّدة دون بيان مصدر مشفّر (`SHA-256 + C2PA Content Credentials`) يعرّض المؤسسة للمساءلة النظامية والتلاعب بالأدلة.
4. **ممارسات القياسات الحيوية المحظورة وعالية المخاطر (`EU AI Act` و`SDAIA / PDPL`):** كشط صور الوجوه غير المستهدف لبناء قواعد تعرّف هو ممارسة **محظورة تماماً (`Article 5`)** لا يشفع لها أي طمس لاحق.

تبني هذه المحطة بوابة تدقيق خصوصية وسلامة بصرية حقيقية من الطرفية داخل [`examples/vision_privacy_auditor.py`](examples/vision_privacy_auditor.py) تقيس فعلياً عبر **`OpenCV` (`cv2`)** استدعاء كاشف الوجوه واللوحات دون لمس صناديق الحقيقة أثناء الطمس، وتنفّذ هجوم إعادة التعرّف على بكسلة `8x8` مقابل الطمس الصلب والتمويه الغاوسي المقرون بضجيج عشوائي، وتفحص فجوة `TPR / FPR` عبر `6` شرائح متقاطعة، وتتحقق من بيان `C2PA` وبصمة `SHA-256`، وتصنّف المخاطر التنظيمية بتقرير **`Pydantic v2`** ورمز خروج حتمي (`0` للقبول و`1` للحظر).

### مصفوفة القرار الهندسي (أواخر 2026): طمس الخصوصية وحوكمة أنظمة الرؤية

| البُعد الأمني والتنظيمي | التوصية الإنتاجية الافتراضية (2026) | المقياس الكمي الحاكم | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **طمس الوجوه ولوحات المركبات عند الحافة (`Edge Redaction`)** | **كاشف معايَر بالإضاءة (`CLAHE`) بهامش أمان + طمس صلب (`Solid Fill`) أو تمويه غاوسي متعدد التمريرات مع ضجيج عشوائي** | `Redaction Recall >= 0.95` و`Missed FN == 0` و`Re-ID Attack Acc <= 0.25` | الاكتفاء ببكسلة `8x8` القابلة للعكس بمطابقة القوالب أو قياس الطمس على صناديق الحقيقة المرجعية |
| **حفظ اللقطات والمتجهات الحيوية (`SDAIA / PDPL`)** | **معالجة عابرة في الذاكرة (`0h Raw Retention`) وحظر تخزين `Face Embeddings` لعدّ الزوار وإقامة بيانات داخل المملكة** | `raw_retention_hours == 0` و`ksa-riyadh / jeddah / dammam` | رفع الفيديو الخام `72` ساعة إلى منطقة خارجية أو حفظ بصمات الوجوه لربط الزيارات دون مسوّغ نظامي |
| **الإنصاف عبر الإضاءة والبشرة والكاميرات (`Fairness`)** | **تطبيع التباين المحلّي (`CLAHE` في فضاء `LAB / YCrCb`) وفحص شرائح متقاطعة إلزامي قبل الإطلاق** | `Worst-Group TPR >= 0.85` و`TPR Gap <= 0.12` و`FPR Gap <= 0.10` | الاعتماد على متوسط الدقة الإجمالي الذي يخفي انهيار الكشف في الإضاءة الخافتة |
| **توثيق مصدر الوسائط والامتثال التنظيمي (`C2PA & EU AI Act`)** | **ربط بصمة `SHA-256` ببيان `C2PA v2.1` موقّع + مصنّف مخاطر آلي يحظر ممارسات `Article 5` في `CI/CD`** | تطابق `SHA-256` و`HMAC` وصفر مخالفات `prohibited_article_5` | استخدام مجموعات وجوه مكشوطة من الويب أو شحن وسائط مصنّعة دون وسم `digitalSourceType` |

---

## 2. الآلية الرياضية وبوابة القرار الحتمية (`KaTeX`)

```mermaid
flowchart LR
    CAM["إطار كاميرا RGB<br/>وجوه ولوحات في إضاءة متباينة"] --> DET["كاشف OpenCV فعلي<br/>CLAHE + YCrCb + Sobel Contours"]
    DET --> RED["طمس غير عكوس<br/>Solid Fill أو Heavy Gaussian + Noise"]
    RED --> ATK["تدقيق استدعاء الكشف<br/>وهجوم مطابقة القوالب NCC"]
    ATK --> SUB["تدقيق تفاوت الشرائح<br/>إضاءة x بشرة x ضغط كاميرا"]
    SUB --> C2PA["مدقق SHA-256 وبيان C2PA<br/>ومصنف EU AI Act وPDPL"]
    C2PA --> GATE{"بوابة الإطلاق Pydantic v2<br/>Exit 0 APPROVED / Exit 1 BLOCKED"}
```

### 1. لماذا تفشل البكسلة الخطية أمام هجوم مطابقة القوالب (`NCC`)؟

تُسقط البكسلة ذات الكتلة $B \times B$ الصورة الأصلية $I$ عبر مؤثّر تجميع خطي معروف $\mathcal{P}_B(I)$. يستطيع المهاجم الذي يملك معرض قوالب مرشّحة $\{T_k\}_{k=1}^{M}$ إسقاط كل قالب بنفس المؤثّر $\tilde{T}_k = \mathcal{P}_B(T_k)$ وحساب معامل الارتباط المتقاطع المطبّع (`Normalized Cross-Correlation`):

$$\operatorname{NCC}(R, \tilde{T}_k) = \frac{\sum_{i} (R_i - \bar{R})(\tilde{T}_{k,i} - \bar{\tilde{T}}_k)}{\sqrt{\sum_{i}(R_i - \bar{R})^2}\;\sqrt{\sum_{i}(\tilde{T}_{k,i} - \bar{\tilde{T}}_k)^2}}, \qquad \hat{k} = \arg\max_{k} \operatorname{NCC}(R, \tilde{T}_k)$$

بينما يسحق الطمس الغاوسي الكثيف المقرون بضجيج عشوائي $\mathcal{N}(0, \sigma^2)$ أو الطمس الصلب التباين المكاني والمعلومات المتبادلة؛ فيهبط نجاح الهجوم إلى مستوى التخمين العشوائي ($\approx 1/M$).

### 2. استدعاء الطمس الفعلي وفجوة التفاوت عبر الشرائح (`Subgroup Disparity`)

لا يُقبل الطمس إلا بتحقيق استدعاء مرتفع على صناديق البيانات الحساسة الفعلية مع ضبط فجوة الكشف والإنذار الكاذب عبر جميع الشرائح التشغيلية $g \in \mathcal{G}$:

$$\text{Recall}_{\text{PII}} = \frac{\text{TP}_{\text{IoU} \ge 0.40}}{\text{TP}_{\text{IoU} \ge 0.40} + \text{FN}_{\text{missed}}}, \qquad \Delta_{\text{TPR}} = \max_{g \in \mathcal{G}} \text{TPR}_g - \min_{g \in \mathcal{G}} \text{TPR}_g, \qquad \Delta_{\text{FPR}} = \max_{g \in \mathcal{G}} \text{FPR}_g - \min_{g \in \mathcal{G}} \text{FPR}_g$$

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الأمني أو التنظيمي الشائع | البصمة الظاهرة في التدقيق | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرب وجوه أو لوحات كاملة في الزوايا المظلمة** | `missed_pii_false_negatives > 0` وهبوط `redaction_recall` دون `0.85` | عتبات كشف ثابتة دون تطبيع تباين محلّي وهامش توسيع للصندوق | تفعيل `cv2.createCLAHE` قبل الكشف وتوسيع الصندوق المكتشف بهامش أمان (`+3..6 px`) |
| **2. استعادة هوية الأشخاص رغم تفعيل البكسلة `8x8`** | ارتفاع `reid_top1_attack_accuracy >= 0.85` و`mean_max_ncc > 0.90` | احتفاظ البكسلة بتوقيع التوزيع اللوني والهندسي منخفض التردد لكل هوية | استبدال البكسلة بطمس صلب (`Solid Fill`) أو تمويه غاوسي كثيف متعدد التمريرات مع ضجيج عشوائي |
| **3. تدهور كشف سترات السلامة على شريحة البشرة الداكنة ليلاً** | هبوط `worst_group_tpr < 0.60` واتساع `tpr_disparity_gap > 0.30` | ربط القرار بمتوسط السطوع الخام للرأس والجذع بدلاً من السمات اللونية والتركيبية | فصل الإضاءة في فضاء `LAB` عبر `CLAHE` والاعتماد على نسبة اللون العاكس وكثافة الحواف |
| **4. قبول بيانات مكشوطة أو ملفات وسائط معدّلة بصمت** | فشل `hard_binding_verified` أو تصنيف `prohibited_article_5` | غياب التحقق من بصمة `SHA-256` وتوقيع `C2PA` وترخيص الموافقة في `CI` | فرض `verify_c2pa_provenance_manifest` وحظر أي ملف تعريف يحمل `untargeted_facial_scraping` |

---

## 4. التطبيق العملي (`worksheet.md` + `examples/`)

> **ملاحظة الصيغة:** هذه المحطة من نوع **ورقة عمل ودراسة حالة (`case_study_worksheet`)**؛ لذا لا تحتوي على `notebook.ipynb` وتعتمد على الأداة الطرفية الحقيقية وورقة التقييم غير المحلولة.

1. افتح ورقة العمل غير المحلولة [`worksheet.md`](worksheet.md) واطّلع على ملفات التعريف الثلاثة المرشّحة للإطلاق.
2. شغّل مدقّق الخصوصية البصري وبوابة `pytest` من داخل مجلد المحطة لتوليد الأرقام الفعلية وتعبئة ورقة القرار:

```bash
# 1. مقارنة ملفات التعريف الثلاثة (mallvision_v1_draft و mallvision_v2_prod و scraped_face_db_prohibited)
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/vision_privacy_auditor.py --all-profiles

# 2. إصدار تقرير Pydantic v2 JSON لملف التعريف الإنتاجي (رمز خروج 0) مقابل المسودة (رمز خروج 1)
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 examples/vision_privacy_auditor.py --profile mallvision_v2_prod --json

# 3. تشغيل بوابة اختبارات إثبات البناء
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_vision_privacy_safety_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية ومعايير أمنية وتنظيمية
- [NIST — Face Recognition Vendor Test (FRVT) & Biometric Privacy](https://www.nist.gov/programs-projects/face-recognition-vendor-test-frvt) — المرجع القياسي لتقييم دقة أنظمة التعرّف على الوجوه وتفاوت الأداء عبر الشرائح الديموغرافية.
- [SDAIA — Personal Data Protection Law (PDPL Official English Text PDF)](https://sdaia.gov.sa/en/SDAIA/about/Documents/Personal%20Data%20English%20V2-23April2023-%20Reviewed-.pdf) — النص الرسمي لنظام حماية البيانات الشخصية السعودي وضوابط البيانات الحيوية وتقليل البيانات وإقامتها داخل المملكة.
- [C2PA — Coalition for Content Provenance and Authenticity Specification v2.1](https://c2pa.org/specifications/specifications/2.1/specs/C2PA_Specification.html) — المواصفة التقنية الرسمية لربط الوسائط البصرية ببيانات المصدر والتعديلات وبصمات التحقق المشفّرة.
- [McPherson et al. — Defeating Image Obfuscation with Deep Learning (arXiv:1609.00809)](https://arxiv.org/abs/1609.00809) — الدراسة المرجعية التي تبرهن قابلية استرجاع الهوية من الصور المموّهة بالبكسلة المربّعة.
- [EU Artificial Intelligence Act — Article 5 Prohibited Biometric Practices](https://artificialintelligenceact.eu/article/5/) — الضوابط القانونية للممارسات الحيوية المحظورة مثل الكشط غير المستهدف لصور الوجوه.

### شروحات فيديو مختارة (YouTube)
- [Sefik Ilkin Serengil — Real-Time Facial Area Blurring and Anonymizing with OpenCV in Python](https://www.youtube.com/watch?v=OCKjzxCpIso) *(EN — تطبيق عملي لكشف وطمس مناطق الوجه لحظياً باستخدام `OpenCV` في بايثون)*.
- [Eye on Tech — What is C2PA? C2PA and Digital Authenticity](https://www.youtube.com/watch?v=wMnVHeXPb6c) *(EN — شرح معيار `C2PA` وبيانات اعتماد المحتوى لإثبات مصدر الصور والفيديو وكشف التلاعب)*.
- [Smart Universe — The AI Governance Toolbox: EU AI Act, NIST AI RMF, ISO 42001](https://www.youtube.com/watch?v=2LVUjFeudxU) *(EN — ربط تصنيفات المخاطر في `EU AI Act` وإطار `NIST AI RMF` ببوابات اعتماد الأنظمة الإنتاجية)*.

---

[المحطة السابقة: نشر خطوط معالجة الفيديو](../18-video-pipeline-deployment/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نظام رؤية حاسوبية جاهز للإنتاج](../20-production-vision-system/README.md)
