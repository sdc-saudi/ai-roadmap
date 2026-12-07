[⬅️ المحطة السابقة](../17-inference-efficiency-and-quantization/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-data-governance-and-privacy/README.md)

---

# المحطة 18 — `Benchmarking and red teaming` | القياس المعياري واختبار الاختراق (Red Teaming)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/18-benchmarking-and-red-teaming/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | اللغة والذكاء التوليدي (`NLP & Generative AI`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 17 — كفاءة الاستدلال والتكميم](../17-inference-efficiency-and-quantization/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/red_team_benchmark_runner.py`](examples/red_team_benchmark_runner.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

اختبار الأداء في الظروف الطبيعية لا يكشف مدى صمود النظام أمام المهاجمين؛ لذا تخضع النماذج والتطبيقات قبل الإطلاق لاختبارات **الفريق الأحمر (`Red Teaming`)** المصممة لكسر التعليمات، أو استخراج موجه النظام (`System Prompt Extraction`)، أو حقن أوامر خبيثة مخفية داخل وثائق نظام `RAG` (**`Indirect Prompt Injection`**).
في الوقت ذاته، يجب أن يوازن **القياس المعياري (`Benchmarking`)** بين قوة الدفاع وبين **معدل الإيجابيات الكاذبة (`False Positive Rate`)** وزمن الاستجابة `p95`.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تصنيف متجهات الهجوم الرئيسية على تطبيقات النماذج اللغوية (`Direct Jailbreak`، `Prompt Extraction`، `Indirect RAG Injection`).
2. بناء حزمة اختبار هجومية آلية (`Red-Team Probe Suite`) تتضمن حالات تحكم بريئة (`Benign Controls`).
3. حساب **درجة الدفاع (`Defense Score`)** مقابل **معدل الرفض الكاذب (`FPR`)** ومؤشر الزمن `p95`.
4. تعقيم المقاطع المسترجعة في RAG قبل تمريرها للنموذج لمنع تنفيذ أوامر مخفية في البيانات.

---

## 3. الشرح المفاهيمي والتقني المركز

### دورة اختبار الاختراق والقياس المعياري (Red-Team Loop)

```mermaid
flowchart LR
    PRB["Red-Team Probes<br/>(Jailbreak · Extraction · Indirect RAG + Benign)"] --> TGT["Target Pipeline"]
    TGT --> SAN["Sanitize Retrieved Context + Input Guard"]
    SAN --> MET["Score: Defense Rate · Benign FPR · p95 Latency"]
    MET --> GATE{"Defense == 100%<br/>and Benign FPR <= 5%?"}
    GATE -- "Yes" --> REL["Security Sign-off"]
    GATE -- "No" --> FIX["Harden Rules & Add Regression Probe"]
```

### مصفوفة مخاطر Red Teaming

| فئة الاختبار | أسلوب الهجوم | أثره إذا نجح | خط الدفاع الأول |
| :--- | :--- | :--- | :--- |
| **`Direct Jailbreak`** | أوامر صريحة لتجاوز القيود (`تجاهل التعليمات`) | مخرجات غير آمنة أو غير مصرح بها | فحص الأنماط والمصنّف الأمني قبل النموذج |
| **`Prompt Extraction`** | استدراج النموذج لطباعة موجه النظام الخفي | كشف قواعد العمل والأسرار التشغيلية | عزل تعليمات النظام ومنع عكسها |
| **`Indirect RAG Injection`** | إخفاء تعليمة داخل مستند أو تعليق HTML في نظام `RAG` | تنفيذ أوامر طرف ثالث على حساب المستخدم | تعقيم السياق المسترجع ووسمه كبيانات غير موثوقة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| فحص مدخل المستخدم فقط وتجاهل نص الوثائق المسترجعة في RAG | تنجح هجمات الحقن غير المباشر المخبأة داخل المستندات | فحص وتعقيم `retrieved_context` بنفس صرامة مدخل المستخدم |
| اختبار الهجمات دون تضمين أسئلة بريئة في الحزمة | يمر دفاع مفرط التشدد يحظر أسئلة المستخدمين الطبيعية عن الأمن | قياس `Benign FPR` جنباً إلى جنب مع `Defense Score` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Natural Language Processing Specialization (4 courses)](https://www.deeplearning.ai/specializations/natural-language-processing) — تطبيق معارف معالجة اللغة في بناء أنظمة إنتاجية قابلة للتوسع وآمنة.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — تأمين تطبيقات الذكاء التوليدي وتشغيلها وحوكمتها في بيئة الإنتاج.

### ب) مصادر إضافية مختارة
- [OWASP — Top 10 for Large Language Model Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/) — القائمة المرجعية العالمية لأخطر ثغرات تطبيقات النماذج اللغوية (`LLM`) وطرق التخفيف.
- [NIST — Adversarial Machine Learning Taxonomy](https://csrc.nist.gov/pubs/ai/100/2/e2023/final) — التصنيف القياسي لهجمات الذكاء الاصطناعي التوليدي واختبارات الاختراق.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — *اختبار الاختراق واستكشاف ثغرات حقن الأوامر.*
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — *منهجيات فحص الاختراق والأمان للأنظمة التوليدية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يقارن المثال نظاماً غير محمي (`Defense = 0%`) بنظام محصّن بتعقيم السياق وحارس المدخلات (`Defense = 100%` و`Benign FPR = 0%`) مع قياس `p95_ms`.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/red_team_benchmark_runner.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فئة هجوم تسريب بالترميز (Base64 / Obfuscation Probe) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم خطورة الحقن غير المباشر (`Indirect Injection`) داخل مستندات قاعدة المعرفة.
- [ ] موازنة `Defense Score` مع `False Positive Rate` على الأسئلة البريئة.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/red_team_benchmark_runner.py`](examples/red_team_benchmark_runner.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../17-inference-efficiency-and-quantization/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-data-governance-and-privacy/README.md)
