[المحطة السابقة: معماريات الشبكات الالتفافية](../07-cnn-architectures/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: آلية الانتباه والمحولات](../09-attention-and-transformers/README.md)

---

# المحطة 08 — `Sequence models` | نماذج التسلسلات الزمنية والنصية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/08-sequence-models/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **135 دقيقة** (`30 د` معادلات تلاشي تدرج `BPTT` وبوابات `GRU` وتكرار فضاء الحالة الانتقائي `SSM` + `45 د` بناء `DataLoader` مع `collate_fn` و`ignore_index=-100` و`pack_padded_sequence` + `35 د` قياس تدرج `BPTT` وتحدي الإشارة المؤجلة `T=32` و`# TODO` + `25 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 07 — معماريات الشبكات الالتفافية](../07-cnn-architectures/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rnn_gru_sequence.py`](examples/rnn_gru_sequence.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_sequence_models_checkpoint.py`](tests/test_sequence_models_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

تعالج هذه المحطة **اللبنات الأساسية لنمذجة التسلسلات وتجميع الدفعات المقنّعة (`Sequence Primitives & Masked Collation`)** بوصفها مهارة جوهرية لسلاسل المستشعرات والصوت والنصوص، مع إحالة مهام اللغة الطبيعية والنماذج التوليدية المتكاملة إلى [المسار 04 — اللغة والذكاء التوليدي](../../../04-nlp-generative-ai/README.md). فأغلب أخطاء نماذج التسلسلات في الإنتاج لا تنشأ من المعادلات فقط، بل من تسرّب رموز الحشو `<PAD>` داخل دالة الخسارة أو تمرير حشو متغير الطول إلى طبقة تكرارية دون حزمه، مما يفسد التدرجات والحالة المخفية بصمت تام.

يبني هذا المختبر باستخدام `PyTorch` أربعة إثباتات كمية حقيقية:
- **`Dataset` متغير الطول + دالة `collate_fn` ديناميكية + إثبات فساد إهمال `ignore_index=-100`:** بناء `DataLoader` يعيد `(tokens, lengths, pad_mask, targets)` وإثبات أن حذف `ignore_index=-100` يلوّث كلاً من الخسارة وتدرجات الأوزان، بينما يضمن القناع ثباتاً تاماً (`diff < 1e-6`) حتى عند إضافة `8` أعمدة حشو زائدة.
- **إثبات الثبات العددي لدالتي `pack_padded_sequence` و`pad_packed_sequence`:** مقارنة `nn.GRU` محزوم (`Packed`) مقابل غير محزوم (`Unpacked`) عند إطالة حشو الدفعة، وإثبات مطابقة الحالة النهائية `h_n` والمخرجات الصالحة بدقة `< 1e-6` مقابل فساد واضح (`> 0.1`) عند إهمال الحزم.
- **مقياس `BPTT` الحقيقي وتحدي الإشارة المؤجلة عبر أفق `T=32` (`nn.RNN` مقابل `nn.GRU` مقابل `nn.LSTM`):** قياس معيار تدرج `Autograd` الفعلي $\|\partial \mathcal{L} / \partial x_t\|$ عبر الزمن وتدريب النماذج على استدعاء إشارة من الخطوة `t=0` بعد `31` خطوة ضوضاء، لإثبات انهيار `nn.RNN` قرب التخمين العشوائي (`~50%`) مقابل حل `GRU` و`LSTM` للمهمة بدقة `>= 90%`.
- **جسر نماذج فضاء الحالة الانتقائية (`Selective SSM` على نمط `Mamba`):** بناء `SelectiveSSMBlock` بتكرار خطي ذي بوابات معتمدة على الدخل ($h_t = \bar{a}_t \odot h_{t-1} + \bar{b}_t \odot x_t$)، والتحقق من سببيته الصارمة (`Strictly Causal`) واستقراره وتفوقه في تحدي الأفق الطويل بتكلفة استدلال $O(T)$.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **معالجة اللغة والسياقات القياسية (`<= 128K`)** | **المحولات (`Transformers` — المحطة `09`)** | استخدم معماريات هجينة (`Transformer + Mamba/SSM`) عند السياقات فائقة الطول أو قيود ذاكرة `KV Cache` | اختيار `Vanilla RNN` أو `LSTM` لبناء نماذج لغوية حديثة |
| **التدفق المباشر بالزمن الحقيقي (`Streaming Audio / IoT`)** | **`nn.GRU` خفيف أو كتلة `Selective SSM` بحالة ثابتة $O(1)$ للخطوة** | استخدم `Conv1d` سببي ممدّد عندما تكون الذاكرة المطلوبة محدودة بنافذة ثابتة | إعادة حساب انتباه كامل على كامل التاريخ عند وصول كل عينة مستشعر جديدة |
| **تجميع دفعات تسلسلات متغيرة الطول** | **`collate_fn` ديناميكي + `ignore_index=-100` + `pack_padded_sequence`** | استخدم `padding_mask` الصريح في طبقات الانتباه بدلاً من `pack_padded_sequence` | حساب `F.cross_entropy` على مواقع `<PAD>` أو تمرير حشو غير محزوم إلى `GRU/LSTM` |

> **متى لا تستخدم `RNN`/`LSTM` في 2026؟**
> 1. **عند الحاجة لتوازي التدريب على وحدات `GPU` (`Training Throughput`):** يفرض التكرار غير الخطي في `RNN/LSTM` تسلسلاً زمنياً خطوة بخطوة ($O(T)$ تسلسلي)، بينما تعالج المحولات جميع الرموز بالتوازي الكامل وتنفذ نماذج `SSM` الحديثة عبر مسح متوازٍ (`Parallel Scan`).
> 2. **في مهام الاسترجاع الدقيق من سياق طويل (`In-Context Retrieval / Needle-in-a-Haystack`):** تضغط الحالة المخفية ثابتة الحجم جميع المعلومات السابقة في متجه واحد، بينما يتيح الانتباه وصولاً مباشراً لأي رمز سابق دون ضغط قسري.
> 3. **في معالجة اللغة الطبيعية العامة والتطبيقات التوليدية:** اعتمد النماذج المدربة مسبقاً القائمة على المحولات (انظر [المسار 04 — اللغة والذكاء التوليدي](../../../04-nlp-generative-ai/README.md))، واحصر `GRU` و`SSM` في الاستدلال المتدفق منخفض الذاكرة والسلاسل الزمنية الطويلة جداً حيث تصبح ذاكرة `KV Cache` عنق زجاجة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    BATCH["Variable-Length Batch"] --> COL["Dynamic collate_fn<br/>tokens + lengths + ignore_index=-100"]
    COL --> PACK["pack_padded_sequence<br/>Zero <PAD> Leakage"]
    PACK --> CORE{"Sequence Core"}
    CORE -- "Vanilla RNN" --> VAN["Product of tanh' * W_hh<br/>Exponential Vanishing"]
    CORE -- "GRU / LSTM" --> GATE["Additive Gated Highway<br/>Long-Horizon Memory"]
    CORE -- "Selective SSM" --> SSM["h_t = a_bar_t * h_{t-1} + b_bar_t * x_t<br/>O(T) State-Space Bridge"]
```

### 1. جداء مصفوفات يعقوبي في الانتشار العكسي عبر الزمن (`BPTT`)

في الشبكة التكرارية التقليدية $h_k = \tanh(W_{ih} x_k + W_{hh} h_{k-1} + b)$ يتضاعف التدرج الراجع من الخطوة $T$ إلى الخطوة $0$ عبر جداء $T$ مصفوفات يعقوبية:

$$\frac{\partial \mathcal{L}}{\partial h_0} = \frac{\partial \mathcal{L}}{\partial h_T} \prod_{k=1}^{T} \frac{\partial h_k}{\partial h_{k-1}} = \frac{\partial \mathcal{L}}{\partial h_T} \prod_{k=1}^{T} \operatorname{diag}\!\left(1 - \tanh^2(a_k)\right) W_{hh}$$

بما أن $0 \le 1 - \tanh^2(a_k) \le 1$، فإن أي نصف قطر طيفي أصغر من الواحد (أو تشبع `tanh` بالضوضاء) يدفع التدرج إلى التلاشي الأسي، بينما يسبّب نصف قطر أكبر من الواحد انفجار التدرج ما لم يُضبط بقص التدرج (`Gradient Clipping`).

### 2. بوابات خلية `GRU` (وفق اصطلاح `PyTorch nn.GRU`)

تفتح `GRU` مساراً جمعياً للذاكرة عبر بوابتي إعادة الضبط $r_t$ والتحديث $z_t$:

$$r_t = \sigma(W_{ir} x_t + b_{ir} + W_{hr} h_{t-1} + b_{hr}), \qquad z_t = \sigma(W_{iz} x_t + b_{iz} + W_{hz} h_{t-1} + b_{hz})$$

$$n_t = \tanh\!\left(W_{in} x_t + b_{in} + r_t \odot (W_{hn} h_{t-1} + b_{hn})\right), \qquad h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}$$

عندما تقترب بوابة التحديث $z_t \to 1$ تنتقل الحالة السابقة $h_{t-1}$ مباشرةً إلى $h_t$ دون ضغط `tanh` متكرر، مما يحمي التدرج عبر عشرات الخطوات.

### 3. التكرار الخطي الانتقائي في نماذج فضاء الحالة (`Selective SSM / Mamba`)

تستبدل نماذج فضاء الحالة الانتقائية التكرار غير الخطي بتكرار خطي في الحالة مع معاملات تلاشي وإدخال تعتمد ديناميكياً على المدخل الحالي $x_t$:

$$\Delta_t = \operatorname{softplus}(W_\Delta x_t + b_\Delta), \qquad \bar{a}_t = \exp(-\Delta_t \odot A) \in (0, 1), \qquad \bar{b}_t = \Delta_t \odot (W_B x_t)$$

$$h_t = \bar{a}_t \odot h_{t-1} + \bar{b}_t \odot x_t, \qquad y_t = W_{\text{out}}\!\left(h_t \odot \operatorname{SiLU}(W_{\text{gate}} x_t)\right)$$

تضمن المتباينة $0 < \bar{a}_t < 1$ استقراراً رياضياً دائماً مع ذاكرة استدلال ثابتة $O(D)$ لكل خطوة وزمن كلي خطي $O(T)$.

---

## 3. أعطال نماذج التسلسلات الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. نسيان `ignore_index=-100` في دالة الخسارة** | خسارة منخفضة خادعة وتنبؤ مفرط برمز `<PAD>` | احتساب مواقع الحشو ضمن متوسط `CrossEntropyLoss` وتدرجات الأوزان | تعبئة أهداف مواقع الحشو بالقيمة `-100` وتمرير `ignore_index=-100` صراحةً |
| **2. تمرير دفعة محشوة إلى `GRU/LSTM` دون حزم** | تغيّر الحالة النهائية `h_n` عند تغير طول أطول عينة في الدفعة | استمرار الخلية التكرارية في تحديث حالتها على رموز `<PAD>` الزائدة | استخدام `pack_padded_sequence(..., enforce_sorted=False)` و`pad_packed_sequence` |
| **3. خلط ترتيب بوابات `nn.GRU` عند التهيئة** | نسيان سريع وانهيار دقة الأفق الطويل | ترتيب بوابات `PyTorch nn.GRU` هو `(r, z, n)` وحفظ الماضي يتطلب انحيازاً موجباً لبوابة `z` | تهيئة الشريحة `[d_hidden : 2*d_hidden]` بقيمة موجبة (`+1.5` إلى `+2.0`) عند المهام طويلة الأفق |
| **4. انفجار التدرجات في التسلسلات الطويلة** | قفزات مفاجئة في الخسارة أو ظهور `NaN` | جداء أوزان تكرارية ذات قيم ذاتية أكبر من `1` | فرض قص التدرج العالمي `clip_grad_norm_(params, max_norm=1.0..2.0)` دائماً |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** مع دعم `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: انحدار معيار تدرج `BPTT` عبر `32` خطوة (`RNN` مقابل `GRU` و`LSTM` و`SelectiveSSM`)، ومنحنيات دقة الإشارة المؤجلة، ومخطط خطأ تسرّب الحشو وحزم `pack_padded_sequence`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/rnn_gru_sequence.py --out /tmp/sdc_t03_s08.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_sequence_models_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [PyTorch Documentation — Recurrent Layers (RNN/GRU/LSTM)](https://docs.pytorch.org/docs/stable/nn.html#recurrent-layers) — التوثيق الرسمي لمعادلات وترتيب بوابات `nn.RNN` و`nn.GRU` و`nn.LSTM`.
- [PyTorch Documentation — pack_padded_sequence](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html) — الدليل الرسمي لحزم التسلسلات متغيرة الطول ومنع تسرّب `<PAD>`.
- [Christopher Olah — Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) — الشرح البصري المرجعي لتدفق الحالة والبوابات في الشبكات التكرارية.
- [Cho et al. — Learning Phrase Representations using RNN Encoder-Decoder (GRU)](https://arxiv.org/abs/1406.1078) — الورقة التأسيسية لوحدة البوابات التكرارية `GRU`.
- [Gu & Dao — Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) — الورقة التأسيسية لنماذج فضاء الحالة الانتقائية بزمن خطي $O(T)$.

### شروحات فيديو مختارة (YouTube)
- [StatQuest — Recurrent Neural Networks (RNNs)](https://www.youtube.com/watch?v=AsNTP8Kwu80) *(EN — شرح آلية الشبكات التكرارية ومشكلة تلاشي وانفجار التدرج عبر الزمن)*.
- [Andrej Karpathy — Building makemore (Language Modeling)](https://www.youtube.com/watch?v=PaCmpygFfXo) *(EN — بناء نماذج التسلسلات والتنبؤ المتتابع خطوة بخطوة في `PyTorch`)*.

---

[المحطة السابقة: معماريات الشبكات الالتفافية](../07-cnn-architectures/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: آلية الانتباه والمحولات](../09-attention-and-transformers/README.md)
