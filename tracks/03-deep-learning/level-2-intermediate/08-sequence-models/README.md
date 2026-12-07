[⬅️ المحطة السابقة](../07-cnn-architectures/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-attention-and-transformers/README.md)

---

# المحطة 08 — `Sequence models` | نماذج التسلسلات الزمنية والنصية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/08-sequence-models/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المتوسط (`Intermediate`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 07 — معماريات الشبكات الالتفافية](../07-cnn-architectures/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rnn_gru_sequence.py`](examples/rnn_gru_sequence.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

البيانات الزمنية والنصية متسلسلة بطبيعتها ويعتمد فهم الخطوة الحالية فيها على ما سبقها.  
تتعرض الشبكات التكرارية التقليدية (`Vanilla RNN`) لمشكلة **تلاشي أو انفجار التدرجات** عبر الضرب المتكرر للمصفوفة مع الزمن، لذلك ظهرت البنى ذات البوابات مثل **`GRU`** و**`LSTM`** التي توفر مساراً إضافياً للذاكرة عبر بوابة التحديث، مع إدارة أطوال الدفعات عبر الحشو والأقنعة (`Padding & Masking`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم آلية تحديث الحالة المخفية `h_t` في `Vanilla RNN` وسبب التضاؤل الأسي للتدرج عبر الزمن.
2. استيعاب دور بوابتي التحديث (`Update Gate z_t`) وإعادة الضبط (`Reset Gate r_t`) في خلية `GRU`.
3. إعداد دفعات متغيرة الطول باستخدام الحشو (`Padding`) وبناء قناع الانتباه/الخسارة (`Attention/Loss Mask`).
4. إدراك قيود المعالجة التسلسلية (`O(T)` خطوات زمنية متتالية) التي مهدت لظهور المحولات.

---

## 3. الشرح المفاهيمي والتقني المركز

### بوابة التحديث في GRU التي تمنع تلاشي الذاكرة مقارنة بالشبكة التكرارية التقليدية (Vanilla RNN)

```mermaid
flowchart LR
    HP["Prev State h_{t-1}"] --> RG["Reset Gate r_t<br/>تحديد ما يُنسى من الماضي"]
    XT["Input x_t"] --> RG
    XT --> ZG["Update Gate z_t<br/>نسبة المزج بين الماضي والجديد"]
    HP --> ZG
    RG --> CAND["Candidate h_tilde = tanh(...)"]
    ZG --> MIX["h_t = (1 - z_t)*h_{t-1} + z_t*h_tilde"]
    HP --> MIX
    CAND --> MIX
```

- **طريق الذاكرة السريع (`Additive Highway`):** عندما تقترب بوابة التحديث `z_t` من الصفر يصبح `h_t ≈ h_{t-1}`، فتنتقل المعلومة والتدرج عبر عشرات الخطوات دون ضرب متكرر يتسبب في التلاشي.
- **خطر الحشو دون قناع (`Masking`):** إذا لم تُستثنَ رموز `<PAD>` من حساب الخسارة والانتباه فستتعلم الشبكة توقع الأصفار مما يفسد الدقة الفعلية.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| حساب الخسارة على مواقع الحشو `<PAD>` داخل الدفعات متغيرة الطول | انحياز النموذج إلى التنبؤ برموز الحشو المتكررة وهبوط الجودة الواقعية | ضرب خسارة كل موقع بقناع `mask` (`1` للرمز الحقيقي و`0` للحشو) قبل أخذ المتوسط |
| تدريب `RNN` على تسلسلات طويلة دون قص التدرج (`Gradient Clipping`) | انفجار مفاجئ في الأوزان وظهور `NaN` في الخسارة | فرض قص التدرج وتفضيل `GRU/LSTM` أو المحولات للتسلسلات الطويلة |
| إعادة استخدام الحالة المخفية من دفعة سابقة دون فصل الرسم البياني (`detach`) | تدفق تدرجات خاطئ عبر عينات مستقلة وانفجار استهلاك الذاكرة | تصفير أو فصل الحالة المخفية في بداية كل تسلسل مستقل |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Christopher Olah — Understanding LSTM & GRU Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) — الشرح البصري الكلاسيكي لفهم البوابات وتدفق الحالة عبر الزمن.
- [PyTorch Documentation — Recurrent Layers](https://pytorch.org/docs/stable/nn.html#recurrent-layers) — التوثيق التفصيلي لمعادلات وأبعاد `nn.RNN` و`nn.GRU` و`nn.LSTM`.


### ج) شروحات فيديو مختارة (YouTube)
- [StatQuest — Recurrent Neural Networks (RNNs)](https://www.youtube.com/watch?v=AsNTP8Kwu80) *(EN)* — *آلية الشبكات المتكررة ومعالجة التسلسلات الزمنية والنصية.*
- [Andrej Karpathy — Building makemore (Language Modeling)](https://www.youtube.com/watch?v=PaCmpygFfXo) *(EN)* — *نمذجة التسلسلات المتكررة والتنبؤ بالعنصر التالي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحسب الكود تضاؤل التدرج الأسي في `Vanilla RNN` عبر `50` خطوة مقارنة ببقاء المعلومة في `SimpleGRUCell`، كما يطبّق `pad_and_mask` على تسلسلات بأطوال متفاوتة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/rnn_gru_sequence.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — نماذج التسلسلات الزمنية والنصية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] تفسير العلاقة بين بوابة `z_t` وبقاء الحالة المخفية حية عبر الفجوات الطويلة.
- [ ] كتابة دالة `pad_and_mask` واستخدام القناع في حصر التجميع على الرموز الحقيقية فقط.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/rnn_gru_sequence.py`](examples/rnn_gru_sequence.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../07-cnn-architectures/README.md) · [📚 المستوى المتوسط](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../09-attention-and-transformers/README.md)
