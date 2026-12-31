[المحطة السابقة: التجزئة الدلالية وتجزئة الكائنات](../07-semantic-and-instance-segmentation/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التتبع وخطوط معالجة الفيديو](../08-tracking-and-video-pipelines/README.md)

---

# المحطة 07b — `Open-vocabulary detection and SAM 2` | الكشف مفتوح المفردات وتجزئة SAM 2

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/07b-open-vocabulary-detection-and-sam2/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | الرؤية الحاسوبية (`Computer Vision`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` مع رسوم `PNG` مدمجة وتشغيل غير متصل بالكامل) |
| **الوقت الواقعي** | **165 دقيقة** (`30 د` اشتقاق `CLIP InfoNCE` مقابل `SigLIP Sigmoid` وآلية ذاكرة `SAM 2` + `70 د` مختبر مرمّز الرؤية والنص المزدوج ومفكك الأقنعة الموجه بالأوامر ونشر الفيديو عبر بنك الذاكرة + `40 د` تحدي المتعلّم `# TODO` لبناء بوابة قبول الذاكرة الواعية بالاحتجاب + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 06 — كشف الأجسام](../06-object-detection/README.md) · [المحطة 07 — التجزئة الدلالية وتجزئة الكائنات](../07-semantic-and-instance-segmentation/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/open_vocab_and_sam2.py`](examples/open_vocab_and_sam2.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_open_vocab_sam2_checkpoint.py`](tests/test_open_vocab_sam2_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

الكواشف والمجزئات التقليدية مغلقة المفردات (`Closed-Set`): إذا درّبت نموذجك على `80` فئة قياسية ثم ظهر في خط الإنتاج عيب جديد أو أداة لم تكن في قائمة الفئات، يعجز النموذج تماماً حتى تجمع آلاف الصور الموسومة وتعيد التدريب! غيّر جيل النماذج التأسيسية البصرية هذا النموذج جذرياً عبر ركيزتين متكاملتين: **الكشف مفتوح المفردات (`Open-Vocabulary Detection`)** بمحاذاة الرؤية والنص (`CLIP`/`SigLIP` و`Grounding DINO`)، و**التجزئة الموجهة بالأوامر البصرية والمتدفقة عبر الفيديو (`SAM 2`)** باستخدام نقاط أو صناديق وبنك ذاكرة متقاطع الانتباه.

تبني هذه المحطة المختبرين بالكامل دون أي تنزيلات خارجية باستخدام **`torch`** و**`transformers` (`CLIPTextConfig` و`CLIPTextModel` محلياً بلا اتصال)** و**`torchvision.ops` (`batched_nms` و`box_iou`)** و**`cv2`** و**`matplotlib`**:
- **الكشف مفتوح المفردات (`CLIP InfoNCE` مقابل `SigLIP Pairwise Sigmoid`):** تدريب مرمّز رؤية ونص مزدوج لمقارنة خسارة `InfoNCE` المتناظرة ضد خسارة `SigLIP` الثنائية المنفصلة عن حجم الدفعة، ثم إثبات التعميم التركيبي الصفري (`Zero-Shot`) على تراكيب نصية جديدة لم تجتمع أبداً أثناء التدريب (`"yellow triangle"` و`"green square"`) وتوطينها داخل مشهد متعدد الأجسام عبر `batched_nms` بدقة `IoU > 0.85`!
- **مفكك أقنعة موجه بالأوامر البصرية (`Promptable Mask Decoder`) مع رأس توقّع `IoU`:** بناء مفكك يستقبل ميزات الصورة مع إشارات التوجيه البصري (نقطة موجبة `+` ونقطة سالبة `-` وصندوق محيط) لإصدار `3` أقنعة مرشحة متعددة الدلالة مع درجات `IoU` متنبأ بها، مع إثبات التبديل النظيف بين كائنين في الصورة نفسها بصفر تسرّب (`0.00` leakage).
- **انتشار الفيديو بذاكرة `SAM 2` المتدفقة (`Streaming Memory-Bank Cross-Attention`):** تنفيذ وحدة انتباه متقاطع (`nn.MultiheadAttention`) تقرأ من بنك ذاكرة محدود السعة (`FIFO`) يحتفظ بالإطار المرجعي `0` وأحدث الإطارات الموثوقة مع بوابة واعية بالاحتجاب، لإثبات تتبع قناع الكائن عبر `8` إطارات تتضمن احتجاباً جزئياً في الإطار `4` بمتوسط `IoU > 0.80` (مقابل انهيار النسخ الثابت إلى `0.18`).

### مصفوفة القرار الهندسي (أواخر 2026): متى يربح `Grounded-SAM2` ومتى يربح النموذج المضبوط محلياً؟

| المحور الهندسي | النماذج مفتوحة المفردات و`Grounded-SAM2` | نموذج مخصص مضبوط (`RT-DETR` / `YOLO` / `U-Net`) |
| :--- | :--- | :--- |
| **أفضل حالات الاستخدام** | التوسيم الآلي (`Auto-Labeling`) والفئات النادرة طويلة الذيل والتفتيش الصفري السريع | خطوط الإنتاج ذات الفئات الثابتة وبزمن استجابة حرج على الطرفية (`Edge`) |
| **الكمون (`Latency`) والتكلفة** | مرتفع نسبياً (`40–180ms` على `GPU`؛ تكلفة استدلال أعلى لكل إطار) | حتمي ومنخفض جداً (`< 15ms` على `GPU` أو `NPU` طرفي بدقة `INT8`) |
| **انزياح المجال (`Domain Shift`)** | يضعف في الأشعة الطبية المتخصصة والعيوب المجهرية الدقيقة دون ضبط دقيق | يتفوق بوضوح بعد الضبط الدقيق على بيانات المجال المحددة |
| **التوصية العملية (2026)** | **استخدم `Grounded-SAM2` كمحرك توليد بيانات وتوسيم شبه آلي ومراقبة فئات ناشئة** | **اقطف نتائجه لتدريب وتقطير `RT-DETR` أو `U-Net` خفيف لخدمة الإنتاج الفعلي** |

> **متى لا تنشر `Grounded-SAM2` مباشرة في مسار الإنتاج الحرج؟**
> إذا كان لديك اتفاق مستوى خدمة بزمن استجابة أقل من `15` مللي ثانية لكل إطار، أو كاميرات طرفية بلا بطاقة `GPU` سحابية، أو فئات طبية/صناعية دقيقة لا تملك أسماءً وصفية مألوفة في بيانات الويب العامة، فلا تعتمد الاستدلال مفتوح المفردات مباشرة في الإنتاج؛ بل استخدمه في مرحلة إعداد البيانات والتوسيم ثم درّب كاشفاً أو مجزئاً مخصصاً ومُكمَّماً.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    TXT["وصف نصي مفتوح المفردات"] --> TE["مرمز النص CLIPTextModel"]
    REG["مقترحات مناطق المشهد"] --> VE["مرمز الرؤية المزدوج"]
    TE --> SIM["محاذاة CLIP أو SigLIP<br/>ثم تصفية batched_nms"]
    VE --> SIM
    SIM --> PMD["مفكك أقنعة موجه بالأوامر<br/>نقطة موجبة وسالبة وصندوق"]
    PMD --> MEM["بنك ذاكرة SAM 2 المتدفق<br/>انتباه متقاطع عبر إطارات الفيديو"]
```

### 1. خسارة `CLIP InfoNCE` مقابل خسارة `SigLIP` الثنائية

تتطلب **خسارة `CLIP`** (Radford et al. 2021) تطبيع `Softmax` متناظراً عبر كامل الدفعة $B \times B$، مما يجعل التدرج معتمداً بشدة على حجم الدفعة ويتطلب مزامنة مكلفة عبر المعالجات. أما **خسارة `SigLIP`** (Zhai et al. 2023) فتُحوّل المسألة إلى تصنيف ثنائي مستقل لكل زوج صورة ونص $(i, j)$ مع معامل مقياس $t = e^{\tau}$ وانحياز سالب قابل للتعلم $b$ يعوّض هيمنة الأزواج السالبة $(B^2 - B)$:

$$\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{2B}\sum_{i=1}^{B}\left[\log\frac{\exp(t\,\mathbf{x}_i^\top \mathbf{y}_i)}{\sum_{j=1}^{B}\exp(t\,\mathbf{x}_i^\top \mathbf{y}_j)} + \log\frac{\exp(t\,\mathbf{x}_i^\top \mathbf{y}_i)}{\sum_{j=1}^{B}\exp(t\,\mathbf{x}_j^\top \mathbf{y}_i)}\right]$$

$$\mathcal{L}_{\text{SigLIP}} = -\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B}\log\sigma\!\Big(z_{ij}\big(t\,\mathbf{x}_i^\top \mathbf{y}_j + b\big)\Big), \qquad z_{ij} = \begin{cases}+1 & i = j \\ -1 & i \neq j\end{cases}$$

### 2. انتباه بنك الذاكرة المتدفق في `SAM 2`

بدلاً من إعادة تشغيل التوجيه البشري على كل إطار، يُسقِط `SAM 2` رموز الإطار الحالي $Q_t$ عبر الانتباه المتقاطع على مفاتيح وقيم بنك الذاكرة المحدود $\mathcal{M}_t$ الذي يضم الإطار المرجعي الأول (`Anchor Frame 0`) وأحدث $M-1$ إطاراً نظيفاً:

$$\mathbf{F}_t^{\text{mem}} = \text{MultiHeadAttn}\!\left(Q_t,\; K_{\mathcal{M}_t},\; V_{\mathcal{M}_t}\right), \qquad \mathcal{M}_{t+1} = \begin{cases}\text{FIFO}\!\left(\mathcal{M}_t \cup \{\text{MemEnc}(F_t, \hat{M}_t)\}\right) & \text{conf}_t > \tau_{\text{occ}} \\ \mathcal{M}_t & \text{otherwise}\end{cases}$$

بوابة التحديث الواعية بالاحتجاب ($\text{conf}_t > \tau_{\text{occ}}$) تمنع تلويث بنك الذاكرة بقناع مشوّه أثناء لحظة الاحتجاب، فيستعيد المتتبع الكائن فوراً بمجرد عودته للظهور!

---

## 3. دليل الأعطال الإنتاجية والتشخيص السريع (`Failure Playbook`)

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. انهيار `SigLIP` إلى تمثيل ثابت مبكراً** | ثبات الخسارة قرب نقطة السرج وتساوي جميع التشابهات في المصفوفة | تهيئة الانحياز $b$ قريباً من الصفر مع طغيان الأزواج السالبة $(B^2 - B)$ | تهيئة $b_0 < 0$ سالباً بوضوح واستخدام إسقاط خطي بلا انحياز ثابت ومعدل تعلم متزن |
| **2. تسمم بنك ذاكرة `SAM 2` أثناء الاحتجاب** | التصاق القناع بالخلفية أو بالجسم الحاجب بعد انتهاء الاحتجاب | إدراج كل إطار متنبأ به في بنك الذاكرة دون فحص الثقة أو المساحة | إضافة بوابة قبول للذاكرة (`Occlusion Gating`) والإبقاء الدائم على الإطار المرجعي `0` |
| **3. غموض التوجيه بنقطة واحدة مفردة** | تجزئة الجزء فقط بدلاً من الكائن الكامل (أو العكس) | عدم كفاية نقطة موجبة وحيدة لحسم مستوى التفصيل المقصود | تفعيل مخرج الأقنعة المتعددة (`3` أقنعة + رأس `IoU`) وإضافة نقطة سالبة `-` أو صندوق |
| **4. كلفة استدلال غير مستدامة في الإنتاج** | اختناق الخادم عند تمرير آلاف الإطارات عبر `Grounded-SAM2` مباشرة | استخدام نموذج تأسيسي ثقيل لمهام مغلقة الفئات وذات زمن استجابة صارم | توظيفه في خط التوسيم الآلي وتقطير المعرفة إلى `RT-DETR` أو `U-Net` خفيف |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر زر **Open in Colab** أعلى الصفحة) لمعاينة **الشبكة التشخيصية ثلاثية اللوحات (`image/png`)**: التوطين مفتوح المفردات عبر `SigLIP` مع إبراز التراكيب الجديدة غير المرئية (`NOVEL`)، ومفكك الأقنعة الموجه بالنقاط الموجبة والسالبة لتبديل الهدفين على المشهد نفسه، ومنحنى احتفاظ `IoU` عبر `8` إطارات لانتشار ذاكرة `SAM 2` مقابل النسخ الثابت مع تجاوز احتجاب الإطار `4`، ثم أكمل تحدي المتعلّم غير المحلول (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة (دون اتصال بالشبكة نهائياً):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 examples/open_vocab_and_sam2.py --out /tmp/sdc_t06_s07b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_open_vocab_sam2_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق بحثية رسمية
- [Ravi et al. — SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714) — الورقة الرسمية لمعمارية `SAM 2` وبنك الذاكرة المتدفق للصور والفيديو.
- [Meta AI — Official SAM 2 Repository (`facebookresearch/sam2`)](https://github.com/facebookresearch/sam2) — المستودع المرجعي الرسمي لتشغيل ونشر `SAM 2`.
- [Zhai et al. — Sigmoid Loss for Language Image Pre-Training (`SigLIP`)](https://arxiv.org/abs/2303.15343) — الورقة المؤسسة لخسارة `SigLIP` الثنائية المنفصلة عن حجم الدفعة.
- [Liu et al. — Grounding DINO: Marrying DINO with Grounded Pre-Training](https://arxiv.org/abs/2303.05499) — المرجع الهندسي لكشف الأجسام مفتوح المفردات الموجه بالنصوص.
- [Radford et al. — Learning Transferable Visual Models From Natural Language Supervision (`CLIP`)](https://arxiv.org/abs/2103.00020) — الورقة التأسيسية لمحاذاة الرؤية والنص التباينية.
- [Hugging Face Transformers Docs — `SigLIP` & `SAM 2` Model Documentation](https://huggingface.co/docs/transformers/model_doc/sam2) — التوثيق الرسمي لدمج وتشغيل `SAM 2` عبر مكتبة `transformers`.

### شروحات فيديو مختارة (YouTube)
- [Yannic Kilcher — OpenAI CLIP: Connecting Text and Images (Paper Explained)](https://www.youtube.com/watch?v=T9XSU0pKX2E) *(EN — تحليل علمي وهندسي لآلية التعلم التبايني في CLIP وتعميمه الصفري)*.
- [Roboflow — Detect Anything You Want with Grounding DINO (Zero-Shot Object Detection)](https://www.youtube.com/watch?v=cMa77r3YrDk) *(EN — تطبيق عملي للكشف مفتوح المفردات باستخدام Grounding DINO)*.
- [Roboflow — Segment Anything 2 (SAM 2): Meta AI's Newest Model](https://www.youtube.com/watch?v=Dv003fTyO-Y) *(EN — استعراض هندسي لمعمارية SAM 2 وانتشار الأقنعة عبر الفيديو)*.

---

[المحطة السابقة: التجزئة الدلالية وتجزئة الكائنات](../07-semantic-and-instance-segmentation/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التتبع وخطوط معالجة الفيديو](../08-tracking-and-video-pipelines/README.md)
