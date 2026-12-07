[⬅️ المحطة السابقة](../13-3d-vision-and-depth-overview/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../15-robustness-and-dataset-bias/README.md)

---

# المحطة 14 — `Multimodal vision-language models` | نماذج الرؤية واللغة متعددة الوسائط (VLMs)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/14-multimodal-vision-language-models/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 13 — مدخل إلى الرؤية ثلاثية الأبعاد وتقدير العمق](../13-3d-vision-and-depth-overview/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/clip_zero_shot_vlm.py`](examples/clip_zero_shot_vlm.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

كانت مصنفات الرؤية التقليدية مقيّدة بقائمة ثابتة من الفئات وقت التدريب؛ وإذا أردت إضافة فئة جديدة وجب جمع صور وتدريب الرأس من جديد!  
غيّرت **نماذج الرؤية واللغة (`VLMs`) مثل `CLIP`** هذه القاعدة بمواءمة مرمّز بصري (`Image Encoder`) ومرمّز نصي (`Text Encoder`) داخل **فضاء متجهات مشترك مطبّع**، مما يتيح **التصنيف دون تدريب مسبق (`Zero-Shot Classification`)** والبحث الدلالي في الصور بالنص الطبيعي مباشرة.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء معمارية **ثنائية المرمّز (`Dual-Encoder`)**: برج بصري يرمّز الصورة وبرج نصي يرمّز الأوصاف العربية والإنجليزية.
2. تطبيق تطبيع المتجهات (`L2 Normalization`) وحساب **تشابه جيب التمام (`Cosine Similarity`)** مقيّساً بمعامل الحرارة (`Temperature`).
3. تنفيذ **التصنيف الصفري (`Zero-Shot`)** لثلاثة مشاهد بصرية بأوصاف إنجليزية وعربية دون أي أمثلة تدريبية مسبقة.
4. فهم تأثير **هندسة القوالب النصية (`Prompt Engineering for VLMs`)** ومعامل الحرارة في حسم الفروق القريبة.

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية التصنيف الصفري بنمط CLIP

```mermaid
flowchart LR
    IMG["RGB Scene"] --> VE["Vision Encoder + L2 Norm<br/>6-Dim Unit Vector v"]
    TXT["Candidate Text Prompts<br/>(EN / AR)"] --> TE["Text Encoder + L2 Norm<br/>6-Dim Unit Vectors t_i"]
    VE --> SIM["Cosine Similarity / Temperature<br/>(v · t_i) / tau"]
    TE --> SIM
    SIM --> SM["Softmax Zero-Shot Probabilities"]
```

- **دور معامل الحرارة (`tau`):** قسمة تشابه جيب التمام (المحصور بين `-1` و`+1`) على حرارة صغيرة مثل `0.08` أو `0.10` يبرز الفارق بين أقرب وصف وبقية الأوصاف في مخرجات `Softmax`.
- **تعدد اللغات والبحث الدلالي:** بمجرد ترميز الصور مرة واحدة وفهرسة متجهاتها، يكفي تمرير وصف نصي جديد لإجراء استرجاع صوري فوري (`Text-to-Image Retrieval`).

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في الأداء | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تمرير كلمة وحيدة مبهمة مثل `"box"` بدون سياق وصفي | التباس دلالي يضعف تشابه `CLIP` مع الصورة الحقيقية | استخدام قوالب وصفية مثل `"a photo of a ..., a visual object"` أو تجميع قوالب (`Prompt Ensembling`) |
| مقارنة متجهات الصورة والنص قبل تطبيع `L2` | تحيز التشابه لأطوال المتجهات بدلاً من الاتجاه الدلالي | تطبيق `v / \|\|v\|\|_2` دائماً على مخرجات المرمّزين قبل الضرب النقطي |
| الاعتماد على `Zero-Shot` في فئات دقيقة جداً (أمراض نادرة أو أرقام تسلسلية) | دقة منخفضة لأن الفئة نادرة في نصوص الويب المسبقة | تطبيق ضبط تكيفي خفيف (`Linear Probe / LoRA`) على عينات المجال |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — فهم التمثيلات متعددة الوسائط والربط بين الصورة والنص.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التعلّم التبايني ودوال الخسارة متعددة الوسائط.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — حساب مصفوفات التشابه المطبّعة وتدريب الأبراج المزدوجة.

### ب) مصادر إضافية مختارة
- [Radford et al. — Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020) — الورقة المؤسسة لنماذج `CLIP` والتصنيف الصفري.
- [Hugging Face — CLIP Model Documentation](https://huggingface.co/docs/transformers/model_doc/clip) — المرجع العملي لاستخدام نماذج `CLIP` وتجميع القوالب النصية.


### ج) شروحات فيديو مختارة (YouTube)
- [Umar Jamil — Coding a Vision-Language Model from Scratch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN)* — *شرح وبناء نموذج رؤية ولغة متعدد الوسائط من الصفر.*
- [3Blue1Brown — Transformers, the Tech Behind LLMs (Ch. 5)](https://www.youtube.com/watch?v=wjZofJX0v4M) *(EN)* — *الأساس المفاهيمي لربط المحولات اللغوية بالمجال البصري.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محاكاة متكاملة لنموذج `CLIP` ثنائي المرمّز يصنف مشاهد (`sunny_beach`، `green_forest`، `night_city`) عبر أوصاف نصية بالإنجليزية ثم بالعربية (`شاطئ مشمس`، `غابة خضراء`، `مدينة ليلية`) بدقة `100%` ودون أي تدريب مسبق.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/clip_zero_shot_vlm.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — تجميع القوالب النصية والبحث الدلالي للصور (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم سبب تطبيع `L2` قبل حساب تشابه جيب التمام بين المرمّز البصري والنصي.
- [ ] تتبع أثر معامل الحرارة `temperature` على توزيع احتمالات `Softmax`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/clip_zero_shot_vlm.py`](examples/clip_zero_shot_vlm.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../13-3d-vision-and-depth-overview/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../15-robustness-and-dataset-bias/README.md)
