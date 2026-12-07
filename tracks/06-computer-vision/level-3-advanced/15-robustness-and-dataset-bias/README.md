[⬅️ المحطة السابقة](../14-multimodal-vision-language-models/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-4-professional/16-edge-inference-and-optimization/README.md)

---

# المحطة 15 — `Robustness and dataset bias` | المتانة وتحيز مجموعات البيانات البصرية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/15-robustness-and-dataset-bias/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 14 — نماذج الرؤية واللغة متعددة الوسائط](../14-multimodal-vision-language-models/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/vision_robustness_bias_audit.py`](examples/vision_robustness_bias_audit.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

قد يحقق نظام الرؤية دقة `100%` في صور المختبر ذات الإضاءة الساطعة، ثم ينهار إلى `50%` في الميدان عند خفوت الإضاءة أو وجود ضوضاء مستشعر أو حجب جزئي (`Occlusion`)، أو يتحيز ضد شريحة بيانات غير ممثلة كفايةً!  
يرسّخ هذا الدرس هندسة **اختبار المتانة (`Robustness Benchmarking`) وتدقيق التحيز عبر الشرائح (`Subgroup Bias Auditing`)** لقياس أسوأ أداء شريحة (`Worst-Group Accuracy`) وفجوة التفاوت (`Disparity Gap`) قبل اعتماد النموذج.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. بناء حزمة تشويه بصرية مضبوطة (`dim_indoor`، `noisy_sensor`، `partial_occlusion`) لقياس المتانة.
2. كشف تحيز النموذج المعتمد على عتبات سطوع مطلقة عندما ينخفض أداء الإضاءة الخافتة رغم ثبات المتوسط الظاهري.
3. تطبيق **التطبيع لكل صورة (`Per-Image Normalization`)** والسمات الهندسية الثابتة لرفع أداء الشرائح الضعيفة.
4. إصدار حكم تدقيق آلي (`PASS` مقابل `BIAS_ALERT`) استناداً إلى فجوة التفاوت القصوى (`<= 10%`).

---

## 3. الشرح المفاهيمي والتقني المركز

### بوابة تدقيق المتانة وتحيّز الشرائح البصرية

```mermaid
flowchart LR
    DATA["Evaluation Slices<br/>Daylight · Dim Indoor · Noisy · Occluded"] --> RUN["Run Model Predictions"]
    RUN --> MET["Compute Per-Slice Accuracy<br/>& Disparity Gap (Max - Min)"]
    MET --> GATE{"Gap <= 10%?"}
    GATE -- "No" --> ALERT["BIAS_ALERT -> Normalize & Augment"]
    GATE -- "Yes" --> PASS["PASS -> Eligible for Production"]
```

- **مؤشر `Worst-Group Accuracy`:** في الأنظمة الميدانية، المتانة تُقاس بأضعف حلقة (`Worst-Group`) لا بالمتوسط الكلي؛ لأن شريحة الإضاءة الخافتة في المستودعات أو الليل هي التي تسبب أعطال الإنتاج.
- **العلاقة مع بيانات التدريب:** التحيز البصري ينشأ غالباً من جمع صور التدريب في بيئة إضاءة أو زاوية تصوير واحدة؛ لذا تجتمع **البيانات المتوازنة والتطبيع والتكثير** لسد الفجوة.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في النشر الميداني | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| الاكتفاء برقم الدقة الإجمالي (`Overall Accuracy`) على مجموعة اختبار موحدة | تدهور صامت على الإضاءة الليلية أو الكاميرات منخفضة التباين | تفكيك التقييم عبر شرائح الإضاءة والبيئة والحجب دائماً |
| ضبط عتبات سطوع ثابتة غير مطبّعة في المعالجة الأولية | انحياز حاد لصالح المشاهد المضاءة وانهيار المشاهد المظللة | تطبيق تطبيع محلي لكل عينة (`Min-Max / Z-Score`) وتكثير ضوئي |
| إغفال اختبارات الحجب الجزئي (`Occlusion`) قبل النشر | أخطاء فادحة عند تغطية ربع الكائن بعائق عابر | إدراج شريحة حجب ضمن حزمة الاختبار الآلية |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — تحليل أخطاء النماذج وكشف تحيّز بيانات التدريب.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — تحليل الأخطاء (`Error Analysis`) وتحسين الأداء على الشرائح الصعبة.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — حقن تشويهات الاختبار وتقييم نماذج الرؤية تحت اضطرابات الإدخال.

### ب) مصادر إضافية مختارة
- [Hendrycks & Dietterich — Benchmarking Robustness to Common Corruptions (ImageNet-C)](https://arxiv.org/abs/1903.12261) — المعيار المرجعي لاختبارات الضوضاء والإضاءة والتمويه.
- [Buolamwini & Gebru — Gender Shades: Intersectional Accuracy Disparities](https://proceedings.mlr.press/v81/buolamwini18a.html) — الدراسة المؤسسة لتدقيق فجوات الدقة عبر الشرائح في أنظمة الرؤية.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *كشف انحياز بيانات الصور واختبار المتانة أمام الضوضاء والإضاءة.*
- [Stanford Online — CS231n Deep Learning for Computer Vision](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) *(EN)* — *تحليل إخفاقات نماذج الرؤية وتأثير جودة المجموعات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن التطبيق بين مصنف غير مطبّع يتعطل في الإضاءة الخافتة (`dim_indoor < 60%`) فيطلق `BIAS_ALERT`، وبين نموذج محصّن بالتطبيع والسمات الشكلية يرفع دقة الإضاءة الخافتة إلى `>= 90%` ويقلص فجوة التفاوت بوضوح.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/vision_robustness_bias_audit.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — اختبار تشويه جديد وضوضاء عالية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حساب `worst_group_acc` و`disparity_gap` عبر شرائح الإضاءة والضوضاء والحجب.
- [ ] فهم كيف يسبب غياب التطبيع تحيّزاً شديداً عند تغير سطوع المشهد.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/vision_robustness_bias_audit.py`](examples/vision_robustness_bias_audit.py) وإتمام [`assignment.md`](assignment.md).
- [ ] تتويج المستوى عبر [مشروع المستوى المتقدم](../project-vision-language-or-pose-analysis/README.md) قبل الانتقال إلى المستوى المحترف.

---

[⬅️ المحطة السابقة](../14-multimodal-vision-language-models/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../../level-4-professional/16-edge-inference-and-optimization/README.md)
