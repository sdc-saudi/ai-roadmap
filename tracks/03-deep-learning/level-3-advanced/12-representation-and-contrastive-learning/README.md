[⬅️ المحطة السابقة](../11-generative-architectures/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-distributed-and-mixed-precision-training/README.md)

---

# المحطة 12 — `Representation and contrastive learning` | تعلّم التمثيلات والتعلّم التبايني

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/12-representation-and-contrastive-learning/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 11 — المعماريات التوليدية](../11-generative-architectures/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/contrastive_infonce.py`](examples/contrastive_infonce.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

يتيح **التعلّم التبايني وتعلّم التمثيلات (`Contrastive & Representation Learning`)** تدريب نماذج قوية دون تسميات يدوية باهظة (`Self-Supervised`) أو عبر محاذاة وسائط متعددة مثل الصور والنصوص (`CLIP`).  
تقوم الفكرة على جذب الأزواج المتشابهة (`Positive Pairs`) وتبعيد بقية عينات الدفعة (`Negatives`) على سطح كرة الوحدة باستخدام خسارة **`InfoNCE`** المضبوطة بعامل الحرارة `tau`، مع رصد خطر انهيار التمثيلات (`Representation Collapse`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم تطبيع المتجهات (`L2 Normalization`) وإسقاطها على سطح كرة الوحدة لحساب تشابه الجيب تمام (`Cosine Similarity`).
2. بناء دالة خسارة `InfoNCE / NT-Xent` بدقة واستيعاب أثر عامل الحرارة `Temperature tau`.
3. قياس جودتي الفضاء التمثيلي: **المحاذاة (`Alignment`)** للأزواج المتقاربة و**الانتظام (`Uniformity`)** للتوزع في الفضاء.
4. اكتشاف ظاهرة انهيار التمثيل (`Representation Collapse`) حيث يخرج المشفر المتجه نفسه لجميع المدخلات.

---

## 3. الشرح المفاهيمي والتقني المركز

### آلية الجذب والتنافر في خسارة InfoNCE على كرة الوحدة

```mermaid
flowchart LR
    X1["View 1 / Image"] --> ENC1["Encoder + L2 Norm"]
    X2["View 2 / Caption"] --> ENC2["Encoder + L2 Norm"]
    ENC1 --> SIM["Cosine Similarity Matrix / tau"]
    ENC2 --> SIM
    SIM --> POS["Maximize Diagonal (Positive Pairs)"]
    SIM --> NEG["Push Off-Diagonal (In-Batch Negatives)"]
```

- **دور عامل الحرارة `tau`:** قيم صغيرة (`0.07`) تجعل النموذج يركز بقسوة على العينات السلبية الصعبة القريبة، بينما قيم كبيرة (`1.0`) تعامل جميع العينات السلبية بوزن متقارب.
- **توازن المحاذاة والانتظام:** لا يكفي تقريب المتطابقات (`Alignment`)؛ لأنه لو انهار النموذج إلى متجه ثابت واحد لأصبح خطأ المحاذاة صفراً! لذلك يقيس مقياس `Uniformity` توزع المتجهات على كامل الكرة.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| نسيان تطبيع متجهات الإسقاط (`L2 Normalize`) قبل الضرب النقطي | اختلال مقاييس المعايير (`Norms`) وهيمنة متجهات طويلة على خسارة `InfoNCE` | تطبيق تطبيع `L2 Norm` (`v / L2_norm(v)`) قبل قسمة الضرب النقطي على `tau` |
| تدريب نموذج تبايني بدفعات صغيرة جداً (`Batch Size = 4`) دون بنك ذاكرة | ضعف عينات التنافر السلبية وسهولة حفظ المهمة دون تعلم تمثيلات عميقة | توسيع الدفعات أو تجميع التمثيلات عبر البطاقات (`All-Gather Negatives`) |
| إغفال التحقق من تساوي جميع المخرجات (`Representation Collapse`) | نزول خسارة المحاذاة ظاهرياً بينما يفشل النموذج تماماً في المهام اللاحقة | مراقبة تباين أبعاد التضمين ومقياس `Uniformity` باستمرار |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Chen et al. — SimCLR: Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709) — المرجع الأساس لتطبيق `NT-Xent / InfoNCE` ودور رأس الإسقاط غير الخطي.
- [Radford et al. — CLIP: Learning Transferable Visual Models](https://arxiv.org/abs/2103.00020) — تطبيق التعلّم التبايني لمحاذاة النصوص والصور والتصنيف الصفري (`Zero-Shot`).


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Cosine Similarity, Clearly Explained](https://www.youtube.com/watch?v=e9U0QAFbfLI) *(EN)* — *فهم التشابه الجيبي وتقريب التمثيلات المتشابهة في الفضاء.*
- [Umar Jamil — Coding a Vision-Language Model from Scratch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN)* — *التعلّم التبايني وربط التمثيلات المتجهية بين الوسائط.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحسب السكربت خسارة `InfoNCE` عبر قيم حرارة متعددة، ويقيس `Alignment` و`Uniformity` لتمثيلات موزعة جيداً مقارنة بحالة انهيار التمثيل (`Collapsed Embeddings`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/contrastive_infonce.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — تعلّم التمثيلات والتعلّم التبايني (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تفسير العلاقة بين التشابه الجيبي (`Cosine Similarity`) وعامل الحرارة `tau` في خسارة `InfoNCE`.
- [ ] تشخيص حالة `Representation Collapse` عبر مقياس الانتظام (`Uniformity`).
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/contrastive_infonce.py`](examples/contrastive_infonce.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../11-generative-architectures/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../13-distributed-and-mixed-precision-training/README.md)
