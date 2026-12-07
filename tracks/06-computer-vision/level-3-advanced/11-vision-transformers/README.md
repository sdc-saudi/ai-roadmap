[⬅️ المحطة السابقة](../../level-2-intermediate/10-transfer-learning-for-vision/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-pose-estimation-and-action-recognition/README.md)

---

# المحطة 11 — `Vision Transformers` | محولات الرؤية (ViT)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/11-vision-transformers/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المستوى المتوسط — المحطات `06`–`10`](../../level-2-intermediate/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vit_patch_attention.py`](examples/vit_patch_attention.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

بدلاً من الاعتماد الحصري على نوافذ الالتفاف المحلية (`CNNs`) التي تتوسع مجال رؤيتها تدريجياً عبر الطبقات، تعاملت **محولات الرؤية (`Vision Transformers — ViT`)** مع الصورة كسلسلة من الرقع (`Image Patches`) مشابهة لكلمات الجملة!  
بهذا التصميم يستطيع كل جزء في الصورة الانتباه مباشرة لأي جزء آخر منذ الطبقة الأولى عبر **الانتباه الذاتي (`Scaled Dot-Product Self-Attention`)** مع حفظ المواضع عبر **التضمين المكاني (`2D Positional Embeddings`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تقطيع الصورة `16×16` إلى `16` رقعة غير متداخلة (`4×4`) وإسقاطها خطياً لفضاء التضمين.
2. إضافة الرمز الخاص بالتصنيف **`[CLS]`** وتضمينات المواضع ثنائية الأبعاد (`Positional Embeddings`).
3. تنفيذ معادلة الانتباه الذاتي المقيّس (`softmax(QK^T / sqrt(d)) V`) وتطبيع الطبقة (`LayerNorm`).
4. إثبات أثر تضمين المواضع تجريبياً: غيابه يجعل الانتباه الذاتي محايداً تماماً تجاه تبديل المواقع (`Permutation Equivariant`).

---

## 3. الشرح المفاهيمي والتقني المركز

### معمارية محوّل الرؤية من تقطيع الرقع إلى الانتباه الذاتي

```mermaid
flowchart LR
    IMG["16x16 Image"] --> PAT["Patchify 4x4<br/>16 Non-Overlapping Patches"]
    PAT --> PROJ["Linear Projection + [CLS] Token<br/>(17 x D)"]
    PROJ --> POS["+ 2D Positional Embedding"]
    POS --> LN["LayerNorm -> Q, K, V"]
    LN --> ATTN["Scaled Dot-Product Attention<br/>softmax(QK^T / sqrt(d)) V"]
```

- **لماذا يتفوق `ViT` في ربط السياق البعيد ويحتاج بيانات أكثر من `CNN`؟** لأن `ViT` لا يمتلك تحيزاً استقرائياً مسبقاً للجوار المكاني (`Translation Equivariance & Locality`) مثل الالتفاف؛ لذا يتفوق عند التدريب على مجموعات ضخمة أو مع نقل التعلّم.
- **تكلفة الانتباه التربيعية $O(N^2)$:** مضاعفة أبعاد الصورة مرتين تزيد عدد الرقع `4×` فتتضاعف مصفوفة الانتباه `16×`؛ لذا يُختار `patch_size` بعناية (مثل `14×14` أو `16×16`).

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في النموذج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تدريب `ViT` قياسي من الصفر على مئات الصور فقط | ضعف التعميم مقارنة بنماذج `ResNet / ConvNeXt` على نفس البيانات | استخدام أوزان مسبقة (`ImageNet-21k / DINOv2`) أو تقطير معرفي |
| تغيير دقة الصورة أثناء الاستدلال دون استيفاء تضمين المواضع | تعطل تطابق أبعاد `pos_embed` أو تشوّه التموضع | تطبيق استيفاء ثنائي (`Bicubic Interpolation`) على `pos_embed` |
| نسيان عامل التحجيم `1 / sqrt(d_k)` داخل الانتباه | تشبّع دالة `Softmax` واختفاء التدرجات مع زيادة البُعد | القسمة الدائمة على `math.sqrt(d_k)` قبل حساب `Softmax` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — مقارنة عمالقة الرؤية الحديثة (`ConvNeXt` مقابل `ViT`) عملياً.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — آليات الانتباه الذاتي وتحويل الموترات والانتباه متعدد الرؤوس.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — بناء طبقات `Transformer` والتعامل مع أبعاد الدفعات والرموز.

### ب) مصادر إضافية مختارة
- [Dosovitskiy et al. — An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929) — الورقة المرجعية التي أطلقت معمارية محولات الرؤية.
- [Hugging Face — Vision Transformer (ViT) Docs](https://huggingface.co/docs/transformers/model_doc/vit) — التوثيق التطبيقي لتفاصيل الرقع وتضمين المواضع في `ViT`.


### ج) شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Attention in Transformers Step-by-Step (Ch. 6)](https://www.youtube.com/watch?v=eMlx5fFNoYc) *(EN)* — *آلية الانتباه الذاتي المطبّقة على رقع الصورة في ViT.*
- [Umar Jamil — Coding a Vision-Language Model from Scratch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN)* — *بناء مشفّر Vision Transformer ومعالجة رقع الصور برمجياً.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال محول رؤية خالصاً (`MiniViTEncoder`) يقطّع صورة `16×16` إلى `16` رقعة، ويضيف رمز `[CLS]` وتضمين المواضع، ثم يعرض كيف يركّز `[CLS]` انتباهاً أعلى على الرقعة النشطة `#6` ويثبت اختفاء التمييز المكاني عند تعطيل `pos_embed`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/vit_patch_attention.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — محولات الرؤية والانتباه متعدد الرؤوس (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب عدد الرقع $N = (H/P) \times (W/P)$ وفهم أثر حجم الرقعة على تعقيد الذاكرة.
- [ ] إثبات الدور الجوهري لتضمين المواضع (`Positional Embeddings`) في التمييز المكاني داخل `ViT`.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/vit_patch_attention.py`](examples/vit_patch_attention.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-2-intermediate/10-transfer-learning-for-vision/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-pose-estimation-and-action-recognition/README.md)
