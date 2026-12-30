[المحطة السابقة: نماذج التسلسلات الزمنية والنصية](../08-sequence-models/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نقل التعلّم](../10-transfer-learning/README.md)

---

# المحطة 09 — `Attention and Transformers` | آلية الانتباه والمحولات (`Transformers`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/09-attention-and-transformers/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المتوسط (`Level 2: Intermediate`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` جاهز لتشغيل `T4 GPU` مع حتمية كاملة على `CPU` ورسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **210 دقيقة** (`40 د` معادلات الانتباه المقيس و`RoPE` و`GQA` وذاكرة `KV-Cache` + `60 د` بناء كتلة `Mini-GPT` الحديثة عبر `einops` و`nn.RMSNorm` و`SwiGLU` و`SDPA` + `65 د` التحقق من تطابق `KV-Cache` وتدريب نموذج الاستدعاء وإتمام `# TODO` + `45 د` بوابة `pytest` و`--out`) |
| **المتطلبات السابقة** | [المحطة 08 — نماذج التسلسلات الزمنية والنصية](../08-sequence-models/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/multihead_attention_transformer.py`](examples/multihead_attention_transformer.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_attention_transformers_checkpoint.py`](tests/test_attention_transformers_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

استبدلت معمارية **المحولات (`Transformers`)** التكرار التسلسلي البطيء بآلية **الانتباه الذاتي المقيس (`Scaled Dot-Product Self-Attention`)** التي تصل أي رمزين في مسافة مسار $O(1)$ وتستفيد من التوازي الكامل على مسرّعات `GPU`. غير أن التطبيق الإنتاجي في عام `2026` تجاوز الصيغة الكلاسيكية لعام `2017` (`Post-LN + Sinusoidal PE + ReLU FFN + MHA`) إلى معمارية أكثر استقراراً وكفاءة في الذاكرة تجمع بين **`Pre-Norm RMSNorm` + `RoPE` + `GQA` + `SwiGLU` + `SDPA/FlashAttention` + `KV-Cache`**.

ينفّذ هذا المختبر في `PyTorch` و`einops` أربعة إثباتات هندسية ورياضية حقيقية دون أي اختصارات:
- **الانتباه المقيس متعدد الرؤوس والمجمّع (`GQA`، حيث $H_q > H_{kv}$) عبر `einops` وتطابق `SDPA`:** تطبيق الإسقاطات الأربعة الفعلية $(W_Q, W_K, W_V, W_O)$ مع القناع السببي (`Causal Mask`) وقناع حشو المفاتيح (`Key-Padding Mask`)، والتحقق من مطابقة الناتج اليدوي لنواة `F.scaled_dot_product_attention` (التي توجّه تلقائياً إلى `FlashAttention` على `GPU`) بدقة `< 1e-5`.
- **الترميز الموضعي الدوراني (`RoPE`) + `Pre-Norm nn.RMSNorm` + شبكة `SwiGLU`:** تدوير أزواج أبعاد الاستعلام والمفتاح وإثبات خاصية الثبات النسبي للجداء النقطي $q_m^\top k_n = g(x_m, x_n, m - n)$ وحفظ المعيار الإقليدي بدقة `< 1e-5`.
- **فك التشفير التزايدي عبر `KV-Cache` وتحليل تعقيد الذاكرة:** إثبات **التطابق العددي التام (`max_abs_diff < 1e-5`)** بين الاستدلال التزايدي رمزاً برمز مع `KV-Cache` وإعادة الحساب الكامل للتسلسل، مع قياس نمو مصفوفة الانتباه $O(S^2)$ وتوفير الذاكرة في `GQA` بنسبة $H_{kv} / H_q$.
- **تدريب فعلي لكتلة `Mini-GPT` وإثبات انعدام التسرب المستقبلي (`Zero Future Peeking`):** تدريب النموذج باستخدام `CrossEntropyLoss` و`AdamW` على مهمة نسخ واستدعاء تسلسلي تبرهن هبوط الخسارة بنسبة `>= 75%` ودقة `>= 90%` مع إثبات أن تغيير أي رمز عند الموضع $t+1$ يُحدث أثراً مساوياً تماماً للصفر (`0.0`) على مخرجات المواضع $\le t$.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| السيناريو الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **بناء كتلة محوّل حديثة (`LLM / Decoder`)** | **`Pre-Norm RMSNorm` + `RoPE` + `GQA` + `SwiGLU` + `F.scaled_dot_product_attention`** | استخدم `Encoder` ثنائي الاتجاه دون قناع سببي لمهام التضمين والبحث الدلالي | استخدام `Post-LN` مع ترميز جيبي ثابت وحساب مصفوفة $S \times S$ يدوياً في الإنتاج |
| **توسيع طول السياق وتقليص ذاكرة الاستدلال** | **`GQA` بنسبة $H_q / H_{kv} \in \{4, 8\}$ + `KV-Cache` + تكميم ذاكرة المفاتيح عند الحاجة** | استخدم `MHA` القياسي فقط في النماذج الصغيرة جداً حيث لا تشكّل `KV-Cache` عنق زجاجة | الاحتفاظ بنسخة كاملة لموترات `K` و`V` لكل رأس استعلام مع سياقات `32K+` |
| **تشكيل الأبعاد وتقسيم الرؤوس** | **`einops.rearrange` و`einops.repeat` لتوثيق محاور الموترات بصراحة** | استخدم `view/transpose` فقط في مسارات منخفضة المستوى مُختبرة بدقة | سلاسل `reshape` و`permute` الصامتة التي تخلط محاور الرأس والتسلسل دون رفع خطأ |

> **متى لا تحتاج `Transformer` كاملاً؟**
> 1. **البيانات الجدولية المهيكلة الصغيرة والمتوسطة (`Tabular Data`):** تتفوق نماذج التعزيز التدرجي (`LightGBM / CatBoost / XGBoost`) دقةً وسرعةً وتكلفةً على المحولات في الجداول المهيكلة.
> 2. **الاستشعار المحلي منخفض الكمون على الأجهزة الطرفية (`Edge Audio / IoT`):** تكفي شبكة `Conv1d` العميقة القابلة للفصل أو `GRU` خفيف بحالة ثابتة $O(1)$ بدلاً من كلفة الانتباه التربيعية $O(S^2)$.
> 3. **التسلسلات فائقة الطول تحت قيود ذاكرة صارمة:** عندما تصبح ذاكرة `KV-Cache` هي العائق الأول للاستدلال، الجأ إلى معماريات فضاء الحالة الانتقائية (`Selective SSM / Mamba`) أو الهجين (`Hybrid Transformer + SSM`) أو الانتباه بنافذة منزلقة (`Sliding Window Attention`).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    TOK["Token Embeddings"] --> N1["Pre-Norm<br/>nn.RMSNorm"]
    N1 --> QKV["Linear Projections<br/>W_Q, W_K, W_V (einops)"]
    QKV --> ROPE["Rotary Embeddings (RoPE)<br/>Relative Position Invariance"]
    ROPE --> KVC["KV-Cache Append<br/>H_kv < H_q (GQA)"]
    KVC --> SDPA["Scaled Dot-Product / SDPA<br/>Causal + Padding Mask"]
    SDPA --> RES1["W_O + Residual Add"]
    RES1 --> N2["Pre-Norm<br/>nn.RMSNorm"]
    N2 --> SWI["SwiGLU FFN<br/>W_down(SiLU(W_g x) * W_u x)"]
    SWI --> RES2["Residual Add -> Next Layer"]
```

### 1. الانتباه المقيس مع القناع (`Scaled Dot-Product Attention`)

يُحسب ناتج الانتباه لكل رأس بعد القسمة على $\sqrt{d_k}$ لضبط تباين الجداء النقطي ومنع تشبّع دالة `Softmax` نحو قيم حدّية شبه صفرية التدرج:

$$\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

حيث يحمل القناع الجمعي $M_{ij} = -\infty$ للرموز المستقبلية ($j > i$) أو لمواقع الحشو (`<PAD>`) و$M_{ij} = 0$ للمواقع المسموحة. عند إزالة معامل التحجيم $\frac{1}{\sqrt{d_k}}$ ينمو تباين $q^\top k$ خطياً مع $d_k$، فتنهار إنتروبيا `Softmax` وتختنق التدرجات الخلفية.

### 2. مصفوفة الدوران الثنائية في الترميز الموضعي الدوراني (`RoPE`)

بدلاً من جمع متجه موضعي ثابت، يدوّر `RoPE` كل زوج أبعاد $(x_{2i}, x_{2i+1})$ عند الموضع $m$ بزاوية $m \theta_i$ حيث $\theta_i = \theta^{-2i/d}$:

$$\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$

بفضل تعامد مصفوفة الدوران ($R_m^\top R_n = R_{n-m}$) يعتمد الجداء النقطي $q_m^\top k_n = (R_m x_m)^\top (R_n x_n) = x_m^\top R_{n-m} x_n$ حصرياً على المسافة النسبية $m - n$ ويحفظ المعيار الإقليدي $\|R_m x\| = \|x\|$.

### 3. كلفة الذاكرة التربيعية $O(S^2)$ وحجم ذاكرة `KV-Cache` في `GQA`

تتطلب مصفوفة أوزان الانتباه الصريحة لطبقة واحدة ذاكرة $O(H_q S^2)$ (والتي يتفادى `FlashAttention` تجسيدها الكامل في `HBM` عبر التبليط داخل `SRAM`)، بينما يتحدد حجم ذاكرة `KV-Cache` بالبايتات عبر $L$ طبقة ودقة $b$ بايت لكل عنصر بالمعادلة:

$$\text{KV\_Bytes} = 2 \cdot L \cdot B \cdot H_{kv} \cdot S \cdot d_{\text{head}} \cdot b$$

وبمشاركة $H_{kv}$ رأس مفتاح وقيمة بين $H_q$ رأس استعلام، تنخفض ذاكرة `KV-Cache` وعرض النطاق الترددي المطلوب لقراءتها بمعامل دقيق يساوي $\frac{H_{kv}}{H_q}$ (مثلاً توفير `4x` عند $H_q = 32$ و$H_{kv} = 8$).

---

## 3. أعطال المحولات الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تطبيق القناع السببي بعد `Softmax` أو بقيمة غير سالبة كافية** | مجموع أوزان الصف لا يساوي `1.0` أو تسرّب طفيف للمستقبل | ضرب المخرجات بصفر بعد `Softmax` يفسد التطبيع الاحتمالي | حقن $-\infty$ (أو قناع بولياني صريح في `SDPA`) قبل `Softmax` مباشرةً |
| **2. نسيان إزاحة `start_pos` في `RoPE` مع `KV-Cache`** | مخرجات الاستدلال التزايدي تختلف جذرياً عن التمرير الكامل | تدوير الرمز الجديد بالزاوية `pos=0` بدلاً من موضعه الفعلي $t$ | تمرير `start_pos=t` إلى `apply_rope` والتحقق عبر اختبار تطابق `< 1e-5` |
| **3. إسقاط `W_Q/W_K/W_V/W_O` أو خلط أبعاد الرؤوس عبر `view`** | عدم تعلم الانتباه رغم انخفاض خطأ الكود الظاهري | دمج الرؤوس عبر `reshape` دون تبديل محاور `(B, S, H, D) <-> (B, H, S, D)` | استخدام `einops.rearrange` الصريح مع إسقاطات خطية مستقلة $(W_Q, W_K, W_V, W_O)$ |
| **4. تفجّر الذاكرة عند إطالة السياق (`OOM`)** | انهيار فوري على `GPU` عند مضاعفة طول السياق `S` | تجسيد مصفوفة الانتباه $O(S^2)$ في الذاكرة دون `SDPA` أو إهمال `GQA` | استخدام `F.scaled_dot_product_attention` وتقليص $H_{kv}$ عبر `GQA` |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) (محلياً أو عبر **Open in Colab** على `T4 GPU`) لاستعراض **الرسوم التشخيصية المدمجة (`image/png`)**: خريطة حرارة الانتباه السببي المتعلّمة (`Causal GQA Heatmap`)، ومخطط مقارنة تعقيد $O(S^2)$ مقابل ذاكرة `KV-Cache` بين `MHA` و`GQA` و`MQA`، ومنحنى خسارة التدريب الفعلي لنموذج `Mini-GPT`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` من داخل مجلد المحطة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/multihead_attention_transformer.py --out /tmp/sdc_t03_s09.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_attention_transformers_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [Vaswani et al. — Attention Is All You Need](https://arxiv.org/abs/1706.03762) — الورقة التأسيسية للانتباه المقيس متعدد الرؤوس ومعمارية المحوّل.
- [Stanford CS336 — Language Modeling from Scratch](https://cs336.stanford.edu/) — مقرر ستانفورد المفتوح لتنفيذ المحولات الحديثة و`RoPE` و`GQA` و`KV-Cache` عملياً.
- [PyTorch Documentation — F.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) — التوثيق الرسمي لنواة `SDPA` وتوجيهها التلقائي إلى `FlashAttention`.
- [Su et al. — RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)](https://arxiv.org/abs/2104.09864) — الاشتقاق الرياضي للترميز الموضعي الدوراني والثبات النسبي.
- [Ainslie et al. — GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245) — الورقة المؤسسة لتجميع رؤوس المفاتيح والقيم وتقليص ذاكرة `KV-Cache`.
- [Dao et al. — FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135) — خوارزمية الانتباه الدقيق الواعية بتسلسل الذاكرة دون تجسيد مصفوفة $O(S^2)$.
- [Shazeer — GLU Variants Improve Transformer (SwiGLU)](https://arxiv.org/abs/2002.05202) — تحليل تفوق شبكة `SwiGLU` داخل كتل المحولات الحديثة.

### شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Transformers, the Tech Behind LLMs (Ch. 5)](https://www.youtube.com/watch?v=wjZofJX0v4M) *(EN — البنية البصرية الشاملة لمعمارية المحولات وتدفق التضمينات)*.
- [3Blue1Brown — Attention in Transformers, Visually Explained (Ch. 6)](https://www.youtube.com/watch?v=eMlx5fFNoYc) *(EN — شرح بصري متدرج للاستعلامات والمفاتيح والقيم والقناع السببي)*.
- [Umar Jamil — Attention Is All You Need (Math & Code)](https://www.youtube.com/watch?v=bCz4OMemCcA) *(EN — بناء المحوّل من المعادلات الرياضية حتى التنفيذ البرمجي في `PyTorch`)*.

---

[المحطة السابقة: نماذج التسلسلات الزمنية والنصية](../08-sequence-models/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: نقل التعلّم](../10-transfer-learning/README.md)
