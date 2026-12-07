[⬅️ المحطة السابقة](../03-losses-and-optimizers/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-training-loops/README.md)

---

# المحطة 04 — `Backpropagation implementation` | بناء الانتشار العكسي برمجياً

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/04-backpropagation-implementation/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 03 — دوال الخسارة والمحسّنات](../03-losses-and-optimizers/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/manual_backprop_gradcheck.py`](examples/manual_backprop_gradcheck.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

فهم **الانتشار العكسي (`Backpropagation`)** بكتابته يدوياً على مستوى المصفوفات والطبقات يمنح قدرة فائقة على اكتشاف أخطاء الشكل والأبعاد في الشبكات المعقدة.  
في التمرير الأمامي يُحفظ سجل القيم الوسطية (`Forward Cache`)، وفي التمرير الخلفي يُمرّر تدرج الخسارة عبر قاعدة السلسلة طبقة تلو أخرى، ثم يُتحقق من صحة التنفيذ عبر **فحص التدرج العددي (`Finite-Difference Gradient Check`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. حفظ `Forward Cache` اللازم لحساب مشتقات كل طبقة في المسار الخلفي.
2. اشتقاق وتنفيذ التدرج المبسط لدالة `Softmax + Cross-Entropy` وهو `probs - one_hot(target)`.
3. كتابة مسار `backward()` يدوياً لطبقتين خطيتين يفصلهما تفعيل `ReLU`.
4. تطبيق اختبار الفروق المنتهية المركزية (`Centered Finite Differences`) والتحقق من دقة كل تدرج بنسبة خطأ نسبي أقل من `1e-7`.

---

## 3. الشرح المفاهيمي والتقني المركز

### حفظ القيم الوسطية في الأمام واستهلاكها في الانتشار العكسي

```mermaid
flowchart LR
    X["x"] --> L1["Linear1: z1 = W1*x + b1"]
    L1 --> R["ReLU: h1 = max(0, z1)"]
    R --> L2["Linear2: logits = W2*h1 + b2"]
    L2 --> CE["Softmax + CE Loss"]
    CE -. "dL/dlogits = p - y" .-> B2["Backward Linear2<br/>(dW2, db2, dh1)"]
    B2 -. "dz1 = dh1 * (z1 > 0)" .-> BR["Backward ReLU"]
    BR -. "dW1, db1" .-> B1["Backward Linear1"]
```

- **بساطة مشتقة `Softmax + Cross-Entropy`:** رغم تعقيد كل دالة بمفردها، يختزل اشتقاقهما المشترك إلى الفرق المباشر بين الاحتمال المتوقع والهدف الحقيقي `(p_k - y_k)`.
- **قاعدة التحقق الذهبية:** تمنح الفروق المركزية `(L(w+eps) - L(w-eps)) / (2*eps)` دقة من الدرجة الثانية، وهي أداة لا غنى عنها عند بناء طبقة أو دالة خسارة مخصصة في `PyTorch`.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| نسيان ضرب التدرج القادم بقناع `ReLU` (`z1 > 0`) | تسرّب تدرجات غير صحيحة عبر العصبونات المغلقة وفساد التحديث | استخدام الماسك `1.0 if z1[i] > 0 else 0.0` بالاعتماد على قيمة ما قبل التفعيل `z1` المحفوظة في الذاكرة الوسيطة (`Cache`) |
| جمع أو استبدال الصفوف والأعمدة دون تبديل المصفوفة (`Transpose`) عند ضرب `W2^T @ dlogits` | خطأ أبعاد فوري أو قيم مشتقات مقلوبة بصمت في الأبعاد المربعة | اختبار كل طبقة مخصصة عبر `finite_diff_check` على مصفوفات غير مربعة |
| استخدام `eps` كبير جداً (`1e-2`) أو صغير جداً (`1e-12`) في الفحص العددي | أخطاء تقريب أو فقدان الدقة العشرية (`Floating-Point Cancellation`) | تثبيت `eps = 1e-6` لعمليات الدقة المضاعفة `float64` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Stanford CS231n — Backpropagation & Intuitions](https://cs231n.github.io/optimization-2/) — تحليل تدفق التدرجات عبر البوابات الحسابية وقواعد تبديل المصفوفات.
- [Andrej Karpathy — Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) — سلسلة تطبيقية متعمقة لبناء الانتشار العكسي في الطبقات والنماذج من الصفر.


### ج) شروحات فيديو مختارة (YouTube)
- [3Blue1Brown — Backpropagation, Intuitively (Ch. 3)](https://www.youtube.com/watch?v=Ilg3gGewQ5U) *(EN)* — *الفهم الحدسي لتوزيع الخطأ في الانتشار الخلفي.*
- [3Blue1Brown — Backpropagation Calculus (Ch. 4)](https://www.youtube.com/watch?v=tIeHLnjs5U8) *(EN)* — *الاشتقاق الرياضي وقاعدة السلسلة في الانتشار الخلفي.*
- [Andrej Karpathy — Building micrograd (Autograd & Backprop)](https://www.youtube.com/watch?v=VMj-3S1tku0) *(EN)* — *تطبيق يدوي للانتشار الخلفي مع التحقق الرقمي.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ الكود شبكة `ManualTwoLayerNet` مع `Forward Cache` و`backward()` اليدوي كاملاً، ثم يراجع تدرجات `W1` أمام الفروق المنتهية المركزية ويتحقق من انخفاض الخسارة خلال `25` خطوة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/manual_backprop_gradcheck.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — بناء الانتشار العكسي برمجياً (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] ربط كل متغير في `cache` بالمعادلة التي تستهلكه داخل `backward()`.
- [ ] تفسير كيف يعزل اختبار `finite_diff_check` أخطاء التدرج فوراً قبل تدريب طويل.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/manual_backprop_gradcheck.py`](examples/manual_backprop_gradcheck.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../03-losses-and-optimizers/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../05-training-loops/README.md)
