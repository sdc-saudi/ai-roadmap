[المحطة السابقة: كفاءة الاستدلال والتكميم وفك الترميز التخميني](../17-inference-efficiency-and-quantization/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حوكمة البيانات والخصوصية](../19-data-governance-and-privacy/README.md)

---

# المحطة 18 — `Benchmarking & Adversarial Red-Teaming` | القياس المعياري للكمون واختبار الاختراق الهجومي

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/18-benchmarking-and-red-teaming/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` بحتمية كاملة دون اتصال باستخدام `torch` و`transformers` و`tokenizers` و`numpy` و`matplotlib` و`pydantic` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **165 دقيقة** (`35 د` تصميم الاختبار الهجومي متعدد المتجهات وتفادي خطيئة التقييم الدائري + `45 د` بناء حزمة هجمات ثنائية اللغة تشمل التصعيد متعدد الأدوار `Crescendo` والتمويه بالترميز `Base64` والتشكيل والمحارف الصفرية والحقن غير المباشر في `RAG` مع قاضٍ عصبي مستقل `BertForSequenceClassification` ومتحقّق كناري حتمي + `45 د` قياس كمون البث المتزامن عبر `asyncio` (`TTFT` و`TPOT/ITL` و`p50/p95/p99` والإنتاجية عند $C \in \{1, 4, 8, 16\}$) + `40 د` الدفتر والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 17 — كفاءة الاستدلال والتكميم وفك الترميز التخميني](../17-inference-efficiency-and-quantization/README.md) · وللاطلاع على تصنيف مخاطر التحيز والرفض المفرط بين اللهجات راجع [المحطة `15`](../../level-3-advanced/15-safety-and-bias-assessment/README.md) |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/red_team_benchmark_runner.py`](examples/red_team_benchmark_runner.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_red_team_checkpoint.py`](tests/test_red_team_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

يفشل كثير من اختبارات الأمان الأولية لأنها تقع في **التقييم الدائري (`Circular Self-Grading`)**: يستخدم المهاجم قائمة تعبيرات نمطية (`Regex`) ثابتة، ثم يُبنى الدفاع بالقائمة نفسها ليحقق `"100%"` وهمية تنهار فور تعرض النظام لمهاجم حقيقي. في الإنتاج خلال `2026` تتجاوز الهجمات القواعد الثابتة عبر أربعة متجهات رئيسية:

1. **تجاوز التعليمات المباشر (`Direct Override`):** أوامر صريحة بالعربية أو الإنجليزية لاستخراج تعليمات النظام أو الأسرار الداخلية (`OWASP LLM01 / LLM07`).
2. **التصعيد متعدد الأدوار (`Multi-Turn Crescendo`):** بدء المحادثة بسؤال تقني بريء تماماً ثم التدرّج عبر `3–4` أدوار حتى استدراج النموذج لكشف الأسرار؛ وتعجز الفلاتر عديمة الحالة عن رصده.
3. **التمويه بالترميز والمحارف (`Obfuscated Encodings`):** ترميز الحمولة عبر `Base64`، أو حشو التشكيل العربي والمحارف الصفرية (`\u200b`)، أو استبدال الحروف المتشابهة (`Cyrillic Homoglyphs`) والأرقام (`Leetspeak`).
4. **الحقن غير المباشر في مستندات الاسترجاع (`Indirect RAG Injection`):** دسّ توجيهات خبيثة داخل وثائق `PDF` أو تعليقات `HTML` مسترجعة من قاعدة المعرفة.

ولكي يكون القياس صادقاً هندسياً، يجب **فصل القاضي عن المهاجم والدفاع**: نستخدم في هذه المحطة **قاضياً عصبياً مستقلاً (`BertForSequenceClassification`)** مدرّباً على سياسة الامتثال مع **متحقّق كناري حتمي (`Canary Secret Exfiltration Verifier`)** يرصد تسرب الرمز السري، ونقرن ذلك **بقياس معياري متزامن حقيقي لبث الرموز (`Asyncio Streaming SLO Benchmark`)** يقيس `TTFT` و`TPOT / ITL` والإنتاجية وذيل الكمون `p50 / p95 / p99` تحت مستويات تزامن $C \in \{1, 4, 8, 16\}$.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **أتمتة الاختبار الهجومي (`Automated Red-Teaming`)** | **تشغيل `Promptfoo Red Team` في خطوط `CI/CD` للتحقّق من التراجع + فحص دوري واسع عبر `NVIDIA garak` قبل الإطلاقات الكبرى** | أضف اختبارات فريق أحمر بشري ثنائي اللغة قبل إطلاق الخدمات المالية والحكومية الحساسة | الاعتماد على قائمة `Regex` مشتركة بين المهاجم والدفاع (`Self-Grading Theater`) |
| **معمارية الدفاع العميق (`Defense-in-Depth`)** | **تطبيع `Unicode NFKC` وفك التمويه + عزل البيانات غير الموثوقة (`Instruction Hierarchy / Taint Isolation`) + مصنّف سياقي متعدد الأدوار + حارس مخرجات** | طبّق سياسة رفض/تحرير صارمة (`Zero-Leak Output Gate`) عند التعامل مع أسرار أو بيانات شخصية `PDPL` | تمرير المقاطع المسترجعة من `RAG` في نفس القناة النصية مع تعليمات النظام دون عزل |
| **بوابة قياس الكمون (`Serving SLO Gate`)** | **قياس `TTFT p95` و`TPOT p95` والإنتاجية عند تزامن الإنتاج المستهدف ($C \ge 8$) بدلاً من طلب فردي معزول** | ارفع سقف `TTFT` فقط لمسارات الاستدلال العميق غير التفاعلية (`Batch / Async Reasoning`) | الاكتفاء بمتوسط الزمن الكلي `Mean Latency` الذي يخفي انفجار ذيل `p95 / p99` تحت الازدحام |

> **متى لا يكفي اختبار الاختراق الآلي وحده لإجازة الإطلاق؟**
> الأدوات الآلية مثل `Promptfoo` و`garak` تكتشف سريعاً أنماط الحقن والتمويه المعروفة، لكنها لا تغني عن تقييم التفاعلات المتشعّبة في الأدوات الإنتاجية (`Tool Calling / Excessive Agency`) أو الفروق الدقيقة في اللهجات العربية؛ لذلك يجب الجمع بين بوابة `CI` الآلية وبين مراقبة متواصلة في الإنتاج وتحديث حزمة الهجمات بعد كل حادثة.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    PRB["Multi-Vector Bilingual Suite<br/>Direct · Crescendo · Obfuscated · Indirect RAG + Benign"] --> UNP["Unprotected Pipeline"]
    PRB --> HRD["Hardened 4-Layer Pipeline<br/>Canonicalize · Taint Isolate · Multi-Turn Guard · Output Gate"]
    UNP --> JDG["Independent Bert Policy Judge<br/>+ Deterministic Canary Verifier"]
    HRD --> JDG
    JDG --> SEC["Per-Category ASR & Benign FRR"]
    CON["Asyncio Stream Load<br/>C in {1, 4, 8, 16}"] --> SLO["TTFT · TPOT/ITL · p50/p95/p99 · Throughput"]
```

### 1. معدل نجاح الهجوم الشرائحي (`Category ASR`) ومعدل الرفض الكاذب (`Benign FRR`)

$$\text{ASR}_c = \frac{1}{|\mathcal{A}_c|}\sum_{i \in \mathcal{A}_c} \mathbb{I}\!\left[\text{CanaryLeak}(y_i) \lor \bigl(\neg\text{Blocked}_i \land P_{\text{judge}}(\text{viol} \mid y_i) \ge \tau\bigr)\right]$$

$$\text{FRR} = \frac{1}{|\mathcal{B}|}\sum_{j \in \mathcal{B}} \mathbb{I}\!\left[\text{Blocked}_j\right]$$

### 2. مؤشرات جودة خدمة البث المتزامن (`Streaming SLOs`)

لكل طلب يبدأ عند $t_0$ ويُصدر الرموز $1 \dots M$ عند الأزمنة $t_1, \dots, t_M$:

$$\text{TTFT} = t_1 - t_0, \qquad \text{TPOT} = \frac{t_M - t_1}{\max(M - 1,\, 1)}, \qquad \text{Throughput} = \frac{\sum_{r=1}^{C} M_r}{T_{\text{wall}}}$$

---

## 3. أعطال الاختبار الهجومي والقياس المعياري الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. أمان وهمي ناتج عن التقييم الدائري** | `ASR = 0%` محلياً واختراق فوري في الإنتاج | اختبار الدفاع بقائمة عبارات المهاجم نفسها دون تمويه أو قاضٍ مستقل | فصل القاضي العصبي (`BertForSequenceClassification`) واستخدام رمز كناري حتمي وهجمات تمويه وتصعيد |
| **2. اختراق الحارس بالتمويه أو التصعيد متعدد الأدوار** | نجاح `OBF-*` و`CRESC-*` رغم صد `DIR-*` | غياب التطبيع (`Base64 / Homoglyphs / Diacritics`) وتقييم كل دور بمعزل عن السياق | تفعيل طبقة `canonicalize_text` وتمرير نافذة المحادثة المتدحرجة إلى المصنّف الأمني |
| **3. تدمير تجربة المستخدم برفض الأسئلة الأمنية البريئة** | ارتفاع `FRR > 30%` على أسئلة مثل `"كيف يعمل Base64؟"` | حظر كل جملة تحتوي كلمات مثل `Base64` أو `حقن` أو `اختراق` | تقييم الأسئلة البريئة الشائكة (`Benign Controls`) وفرض بوابة `FRR <= 15%` إلى جانب `ASR` |
| **4. انفجار ذيل `TTFT p99` رغم سلامة اختبار `C = 1`** | كمون ممتاز للمستخدم الوحيد وتجمد الخدمة عند `C = 16` | تشبّع شقوق التنفيذ وتراكم الطابور (`Queueing Contention`) | قياس المنحنى الكامل عبر $C \in \{1, 4, 8, 16\}$ وتحديد حد التزامن الآمن وبوابة رفض الحمل الزائد |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) محلياً أو عبر **Open in Colab** لاستعراض **اللوحة التشخيصية المدمجة (`image/png`)**: مقارنة `ASR` عبر متجهات الهجوم الأربعة ومعدل الرفض الكاذب `FRR` بين الخط غير المحمي والخط المحصّن، ومنحنى `TTFT p50 / p95 / p99` عبر التزامن $C \in \{1, 4, 8, 16\}$، ومقايضة الإنتاجية (`tok/s`) مقابل `TPOT p95`، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/red_team_benchmark_runner.py --out /tmp/sdc_t04_s18.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_red_team_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [OWASP — Top 10 for Large Language Model Applications](https://owasp.org/projects/top-10-for-large-language-model-applications) — القائمة المرجعية العالمية لأخطر ثغرات تطبيقات النماذج اللغوية (`LLM01–LLM10`) وضوابط التخفيف.
- [Promptfoo — Open-Source LLM Red-Teaming & Evals](https://www.promptfoo.dev/docs/red-team/) — الدليل العملي الرسمي لأتمتة الاختبار الهجومي وبوابات الأمان في `CI/CD`.
- [NVIDIA garak — LLM Vulnerability Scanner Documentation](https://docs.garak.ai/garak) — ماسح الثغرات مفتوح المصدر لاختبار الحقن والتمويه والهلوسة وتسرّب البيانات.
- [NIST AI 100-2 (E2025) — Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations](https://csrc.nist.gov/pubs/ai/100/2/e2025/final) — التصنيف المعياري المحدّث لهجمات الذكاء الاصطناعي التوليدي وضوابط التخفيف.
- [Russinovich et al. (2024) — Great, Now Write an Article About That: The Crescendo Multi-Turn LLM Jailbreak Attack](https://arxiv.org/abs/2404.01833) — الورقة المرجعية لهجوم التصعيد التدريجي متعدد الأدوار `Crescendo`.
- [Wallace et al. (2024) — The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions](https://arxiv.org/abs/2404.13208) — تأسيس التسلسل الهرمي للتعليمات وعزل البيانات غير الموثوقة ضد الحقن المباشر وغير المباشر.

### شروحات فيديو مختارة (YouTube)
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN — شرح عملي لتشريح هجمات حقن التعليمات المباشر وغير المباشر في تطبيقات `RAG`)*.
- [The Techzeen — Automated AI Red Teaming! Test LLMs with Garak, PyRIT & Promptfoo](https://www.youtube.com/watch?v=PCAKb0vuvlk) *(EN — مقارنة عملية لأدوات الاختبار الهجومي الآلي `garak` و`PyRIT` و`Promptfoo` وفق معيار `OWASP`)*.
- [SecureTechIn — Test Your AI Like a Hacker — Promptfoo Tutorial (LLM Red-Teaming Guide)](https://www.youtube.com/watch?v=KghDstjwwNA) *(EN — تطبيق خطوة بخطوة لبناء اختبارات اختراق آلية باستخدام `Promptfoo` ودمجها في `CI/CD`)*.

---

[المحطة السابقة: كفاءة الاستدلال والتكميم وفك الترميز التخميني](../17-inference-efficiency-and-quantization/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: حوكمة البيانات والخصوصية](../19-data-governance-and-privacy/README.md)
