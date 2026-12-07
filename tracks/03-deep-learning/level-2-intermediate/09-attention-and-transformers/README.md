[⬅️ المحطة السابقة](../08-sequence-models/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-transfer-learning/README.md)

---

# المحطة 09 — `Attention and Transformers` | آلية الانتباه والمحولات (Transformers)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/09-attention-and-transformers/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 60 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 08 — نماذج التسلسلات الزمنية والنصية](../08-sequence-models/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/multihead_attention_transformer.py`](examples/multihead_attention_transformer.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

أحدثت معمارية **المحولات (`Transformers`)** تحولاً جذرياً عبر استبدال المعالجة التكرارية البطيئة بآلية **الانتباه الذاتي (`Self-Attention`)** الذي يربط أي رمزين مباشرة بخطوة واحدة (`O(1)` مسافة مسار) وبالتوازي الكامل.  
تتضافر أربعة أركان لتشغيل المحوّل بكفاءة: الترميز الموضعي (`Positional Encoding`)، التحجيم بقسمة `sqrt(d_k)`، تقسيم الرؤوس المتعددة (`Multi-Head`)، والقناع السببي (`Causal Mask`) لمنع تسرب المستقبل.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم حساب `Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V` ودور التحجيم في منع تشبّع `Softmax`.
2. إضافة الترميز الموضعي الجيبي (`Sinusoidal Positional Encoding`) لتعويض غياب الترتيب التلقائي في الانتباه.
3. تطبيق القناع السببي (`Causal Upper-Triangular Mask = -1e9`) في نماذج التوليد التلقائي.
4. تقسيم التمثيلات إلى رؤوس انتباه متعددة (`Multi-Head Attention`) ثم دمجها وإسقاطها خطياً.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار حساب الانتباه متعدد الرؤوس مع القناع السببي

```mermaid
flowchart LR
    X["Tokens + Positional Encoding"] --> PRJ["Linear Projections (Q, K, V)"]
    PRJ --> SPL["Split into h Heads (d_head = d_model / h)"]
    SPL --> ATT["Scaled Dot-Product<br/>QK^T / sqrt(d_k) + Causal Mask"]
    ATT --> SM["Softmax Weights * V"]
    SM --> CAT["Concat Heads + Output Proj"]
```

- **لماذا نقسم على `sqrt(d_k)`؟** عندما يكبر البعد `d_k` يتضخم تباين الضرب النقطي `Q·K` فتقترب `Softmax` من دوال الدرج الحادة وتموت تدرجاتها؛ والقسمة على `sqrt(d_k)` تعيد التباين إلى `1`.
- **التعقيد التربيعي للانتباه:** يستهلك الانتباه ذاكرة وزمن `O(L^2)` نسبة لطول التسلسل `L`، وهو السبب الرئيس وراء صعوبة توسيع النوافذ الطويلة دون تحسينات مثل `FlashAttention` أو `GQA`.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تطبيق القناع السببي بضرب الأصفار بعد `Softmax` بدلاً من `-inf` قبلها | يتغير مجموع الأوزان عن `1.0` وتفقد الاحتمالات تطبيعها الصحيح | إضافة قيمة سالبة كبيرة (`-1e9`) على المثلث العلوي (`j > i`) قبل `Softmax` مباشرة |
| تمرير الرموز للانتباه بدون أي ترميز موضعي | تصبح المعمارية غير حساسة للترتيب (`Permutation Equivariant`) وتتعامل مع الجمل كحقيبة كلمات | جمع `Positional Encoding` أو تطبيق `RoPE` على `Q` و`K` |
| إغفال قياس كلفة `L^2` عند اختبار نصوص طويلة جداً | نفاد ذاكرة البطاقة (`OOM`) فجأة عند تضاعف طول السياق | مراقبة أبعاد مصفوفة الانتباه `L × L` وتقدير الذاكرة مسبقاً |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Vaswani et al. — Attention Is All You Need](https://arxiv.org/abs/1706.03762) — الورقة المؤسسة لمعمارية المحول والانتباه المقيس متعدد الرؤوس.
- [Jay Alammar — The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — شرح مرئي مبسط لتدفق الاستعلام والمفتاح والقيمة داخل كتلة المحوّل.


### ج) شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Transformers, the Tech Behind LLMs (Ch. 5)](https://www.youtube.com/watch?v=wjZofJX0v4M) *(EN)* — *الفهم البصري لمعمارية المحولات Transformers.*
- [3Blue1Brown — Attention in Transformers Step-by-Step (Ch. 6)](https://www.youtube.com/watch?v=eMlx5fFNoYc) *(EN)* — *آلية الانتباه الذاتي Q وK وV خطوة بخطوة.*
- [Umar Jamil — Attention Is All You Need (Math & Code)](https://www.youtube.com/watch?v=bCz4OMemCcA) *(EN)* — *بناء نموذج Transformer من الصفر مع المعادلات والشيفرة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ الكود الترميز الموضعي الجيبي، والانتباه المقيس مع القناع السببي، وتقسيم الرؤوس المتعددة `multi_head_attention`، ويتحقق من تصفير جميع أوزان الرموز المستقبلية (`j > i`).

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/multihead_attention_transformer.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — آلية الانتباه والمحولات (Transformers) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تفسير كل مكون من `(Q, K, V)` ودور القسمة على `sqrt(d_k)`.
- [ ] التأكد من خلو مصفوفة الانتباه السببية من أي وزن مستقبلي غير صفري فوق القطر.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/multihead_attention_transformer.py`](examples/multihead_attention_transformer.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../08-sequence-models/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../10-transfer-learning/README.md)
