[⬅️ المحطة السابقة](../17-efficient-inference-and-compression/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-safety-and-model-cards/README.md)

---

# المحطة 18 — `Training at scale` | التدريب على نطاق واسع

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/18-training-at-scale/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | التعلّم العميق (`Deep Learning`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 17 — الاستدلال الفعّال وضغط النماذج](../17-efficient-inference-and-compression/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/scale_allreduce_chinchilla.py`](examples/scale_allreduce_chinchilla.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تدريب النماذج العملاقة عبر عشرات أو مئات البطاقات يواجه عنقين رئيسيين: **سقف ذاكرة البطاقة الواحدة** (خصوصاً حالات `Adam` التي تلتهم `12` بايت لكل معامل) و**زمن تواصل الشبكة (`AllReduce Communication`)** عند مزامنة التدرجات.  
للتغلب على ذلك يُقسم استهلاك الذاكرة عبر مراحل **`ZeRO` (1/2/3)** والتوازي ثلاثي الأبعاد (`Data / Tensor / Pipeline`)، بينما تحدد **قوانين التوسع (`Chinchilla Scaling Laws`)** التوزيع الأمثل لميزانية الحوسبة `C ≈ 6 N D` بين حجم النموذج `N` وعدد الرموز `D`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تحليل معادلة الذاكرة في التدريب المختلط (`16` بايت/معامل: `2B Weights + 2B Grads + 12B FP32 Adam States`).
2. المقارنة الحسابية بين `DDP (ZeRO-0)` و`ZeRO-1` (تقسيم حالات المحسن) و`ZeRO-2` (+ التدرجات) و`ZeRO-3` (+ الأوزان).
3. نمذجة زمن اتصال **`Ring AllReduce`** بوصفه `2 * (N-1)/N * Size / Bandwidth` وملاحظة أثر سرعة الوصلة البينية (`NVLink` مقابل `Ethernet`).
4. تخطيط التدريب الأمثل حسابياً باستخدام قانون `Chinchilla`: تخصيص ~`20` رمز تدريب لكل معامل ضمن ميزانية `FLOPs` محددة.

---

## 3. الشرح المفاهيمي والتقني المركز

### توزيع الذاكرة في مراحل ZeRO والتخطيط الحسابي عبر Chinchilla

```mermaid
flowchart LR
    BUD["Compute Budget C = 6*N*D"] --> CHIN["Chinchilla Optimal Split<br/>D ~ 20 * N"]
    CHIN --> MEM{"Fits Single GPU<br/>(16B * N)?"}
    MEM -- "No" --> ZERO["Apply ZeRO Stages 1 -> 2 -> 3<br/>Shard Optimizer, Grads, Weights"]
    ZERO --> COMM["Ring AllReduce Sync<br/>Bound by Interconnect Bandwidth"]
```

- **نموذج `7B` لا يحتاج `7 GB` للتدريب بل `112 GB`!** لأن `7B × 16 bytes ≈ 104 GiB` غير شاملة التفعيلات؛ وهنا يظهر سحر `ZeRO-3` عبر `8` بطاقات بتخفيض الرقم إلى `~13 GB` فقط لكل بطاقة.
- **خطأ شائع في الحوسبة (`Undertrained Models`):** تدريب نموذج كبير جداً على رموز قليلة يستهلك الميزانية نفسها لنموذج أصغر مدرب لفترة أطول، لكن الأخير يكون أرخص بكثير وقت الاستدلال (`Inference`)!

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في التدريب والإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تقدير ذاكرة التدريب بضرب عدد المعاملات في `2` أو `4` بايت فقط | انهيار فوري بنفاد الذاكرة (`OOM`) لنسيان حالات `Adam` البالغة `12` بايت لكل معامل والتفعيلات | استخدام القاعدة الهندسية `16 bytes/param + activation memory` ثم اختبار مراحل `ZeRO` |
| تفعيل `ZeRO-3` على شبكة `Ethernet` بطيئة دون حاجة فعلية | طغيان زمن تبادل الأوزان في كل طبقة على زمن الحوسبة وتباطؤ التدريب بشدة | الاكتفاء بمرحلتَي `ZeRO-1` أو `ZeRO-2` متى ما اتسعت الذاكرة للأوزان |
| تدريب نموذج ضخم على رموز أقل بكثير من نسبة `Chinchilla (20x)` | إنتاج نموذج بطيء ومكلف في الاستدلال بأداء دون المستوى الممكن | تطبيق معادلة `C = 6 N D` ومراعاة كلفة الاستدلال اللاحقة (أو زيادة نسبة `D/N` عند الانتشار الواسع) |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — التأسيس المنهجي لمفاهيم الشبكات العصبية العميقة وتهيئتها وتحسينها ومعمارياتها.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — التطبيق العملي لبناء الموترات والنماذج وحلقات التدريب في `PyTorch`.
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — منهجية التنفيذ التطبيقي وبناء وتدريب نماذج الرؤية والنصوص والبيانات الجدولية.

### ب) مصادر إضافية مختارة
- [Hoffmann et al. — Training Compute-Optimal LLMs (Chinchilla)](https://arxiv.org/abs/2203.15556) — الورقة البحثية التي أسست التوازن الأمثل بين حجم النموذج وعدد رموز التدريب.
- [Rajbhandari et al. — ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — شرح معمارية تقسيم حالات التدريب في مراحل `ZeRO 1/2/3`.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) *(EN)* — *مبادئ التدريب على نطاق واسع وقوانين التوسع.*
- [Umar Jamil — Attention Is All You Need (Math & Code)](https://www.youtube.com/watch?v=bCz4OMemCcA) *(EN)* — *توازي البيانات وتنسيق التحديثات عبر أجهزة متعددة.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحسب المثال استهلاك الذاكرة لكل بطاقة عبر مراحل `ZeRO 0–3` لنموذج `7B` على `8` بطاقات، ويقارن زمن `Ring AllReduce` على `NVLink` مقابل `100GbE`، ثم يخطط نموذجاً أمثل لميزانية `1e22 FLOPs`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/scale_allreduce_chinchilla.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — التدريب على نطاق واسع (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] حفظ توزيع الذاكرة البالغ `16` بايت لكل معامل في تدريب `Adam` بالدقة المختلطة.
- [ ] المفاضلة بين `ZeRO-2` و`ZeRO-3` بناءً على سرعة الشبكة بين البطاقات.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/scale_allreduce_chinchilla.py`](examples/scale_allreduce_chinchilla.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../17-efficient-inference-and-compression/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-safety-and-model-cards/README.md)
