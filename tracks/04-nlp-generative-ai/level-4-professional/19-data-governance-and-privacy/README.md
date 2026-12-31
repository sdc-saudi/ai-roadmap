[المحطة السابقة: القياس المعياري للكمون واختبار الاختراق الهجومي](../18-benchmarking-and-red-teaming/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تطبيق ذكاء توليدي في بيئة الإنتاج](../20-production-genai-application/README.md)

---

# المحطة 19 — `Data Governance & Privacy` | حوكمة البيانات والخصوصية وتدقيق التذكّر

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | ورقة عمل ودراسة حالة هندسية (`Case Study Worksheet` — دون دفتر `notebook.ipynb`) + مدقق طرفي `CLI` يعمل محلياً دون اتصال عبر `torch` و`transformers` و`pydantic` |
| **الوقت الواقعي** | **150 دقيقة** (`30 د` تحليل التزامات نظام حماية البيانات الشخصية السعودي `PDPL` وإرشادات سدايا ومادة الشفافية `Art. 53` في قانون الذكاء الاصطناعي الأوروبي `EU AI Act` + `40 د` بناء منقّح ثنائي اللغة للبيانات السعودية ومفاتيح `HMAC-SHA256` الدوارة + `40 د` قياس تعرّض تذكّر بيانات التدريب عبر `Qwen2ForCausalLM` بصيغة Carlini + `40 د` استكمال ورقة العمل الفارغة [`worksheet.md`](worksheet.md) واختبارات `pytest`) |
| **المتطلبات السابقة** | [المحطة 18 — القياس المعياري للكمون واختبار الاختراق الهجومي](../18-benchmarking-and-red-teaming/README.md) |
| **ملفات العمل** | [`worksheet.md`](worksheet.md) · [`examples/privacy_governance_auditor.py`](examples/privacy_governance_auditor.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_governance_checkpoint.py`](tests/test_governance_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

لا تقتصر مخاطر الخصوصية في أنظمة الذكاء التوليدي على السجلات النصية المكشوفة؛ بل تمتد إلى **طبقتين منفصلتين**: طبقة التشغيل التي تبتلع أوامر المستخدمين النصية (`Prompts`) وبيانات الهوية الوطنية والآيبان والأسرار البرمجية، وطبقة الأوزان التي قد **تحفظ (`Memorize`)** بيانات حساسة تسرّبت إلى مجموعة الضبط الدقيق ثم تسترجعها عند استثارتها ببادئة مناسبة (`OWASP LLM02`).

في الممارسة الهندسية داخل المملكة العربية السعودية خلال `2026`، يجب تحويل بنود **نظام حماية البيانات الشخصية (`PDPL`)** وإرشادات **سدايا (`SDAIA`)** ومتطلبات الشفافية لنماذج الأغراض العامة في **قانون الذكاء الاصطناعي الأوروبي (`EU AI Act Art. 53`)** إلى **بوابة تدقيق آلية (`Policy-as-Code`)** ترفض الإطلاق برمز خروج غير صفري عند الإخفاق:

1. **التنقيح ثنائي اللغة وتطبيع الأرقام المشرقية:** مسح الهوية الوطنية والإقامة (`[12]\d{9}`)، والآيبان السعودي (`SA\d{22}`)، وأرقام الجوال (`+9665`/`05`)، والبريد الإلكتروني، ومفاتيح الواجهات (`sk-` و`ghp_` و`hf_`) بعد تطبيع الأرقام العربية المشرقية (`٠–٩`).
2. **الترميز المستعار الدوار (`Key-Versioned HMAC-SHA256`):** استبدال التجزئة ذات الملح الثابت (`sha256("salt:" + id)`) — التي تنهار فوراً أمام هجمات القاموس والربط عبر السنين — بدالة `HMAC-SHA256` مقترنة بمعرّف مفتاح `kid` يُدوَّر دورياً كل `<= 90` يوماً لتحقيق الحتمية داخل الفترة وعدم القابلية للربط عبر الفترات.
3. **تدقيق تذكّر الكناري (`Canary Exposure Audit`):** حقن سجل كناري اصطناعي وقياس لوغاريتم احتمالاته الفعلي على نموذج `Qwen2ForCausalLM` مقارنة بفضاء مرشحين $|\mathcal{C}| = 64$ للتأكد تجريبياً من أن الأوزان لم تحفظ بيانات شخصية خام.
4. **مصفوفة إقامة البيانات ومصدر التدريب (`Provenance Matrix`):** فرض عزل البيانات المصنّفة `restricted` عن الواجهات السحابية الخارجية، وسقف احتفاظ `<= 30` يوماً، وبصمة `SHA-256` موثّقة لمجموعة التدريب.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تنقيح البيانات الشخصية (`PII Redaction`)** | **طبقة هجينة: قواعد حتمية للأنساق السعودية (الهوية، الآيبان، الجوال بعد تطبيع الأرقام) + محرك `NER` مثل `Microsoft Presidio` للأسماء والعناوين** | اكتفِ بالتنقيح الحتمي فائق السرعة فقط عند الحاجة إلى كمون أقل من `2 ms` مع بنية حقول مقيدة | استخدام تعبير نمطي واحد دون تطبيع الأرقام المشرقية `٠–٩` أو دون فحص ما بعد التنقيح |
| **إخفاء هوية المستخدم (`Pseudonymization`)** | **`HMAC-SHA256` بمفتاح مخزّن في `KMS/Vault` ومعرّف إصدار `kid` مع تدوير كل `60–90` يوماً** | استخدم معرفات جلسة مؤقتة عشوائية (`Ephemeral UUID`) إذا لم تحتج لربط إحصاءات المستخدم أصلاً | تجزئة `SHA-256` بملح نصي ثابت داخل الكود المصدري (`"sdc-salt:"`) |
| **منع تذكّر بيانات التدريب (`Memorization`)** | **التنقيح وإزالة التكرار قبل التدريب + فحص تعرّض الكناري (`Carlini Exposure <= 3.0 bits`) كبوابة `CI` قبل النشر** | أضف تدريباً بتفاضل الخصوصية (`DP-SGD`) عند الضبط الدقيق على سجلات طبية أو مالية فردية | الاكتفاء بالوعود الورقية دون قياس فعلي لاحتمالات الرموز على النموذج المضبوط |

> **متى لا يكفي التنقيح بالتعابير النمطية (`Regex`) وحده؟**
> تتفوّق التعابير النمطية في صيد الأنساق المهيكلة بدقة شبه كاملة (الهوية الوطنية، الآيبان السعودي، الجوال، ومفاتيح `API`)، لكنها تعجز عن رصد الأسماء الشخصية الحرة أو التشخيصات الطبية السياقية أو الإشارات غير المباشرة للهوية؛ لذلك يتطلّب الإنتاج الحقيقي دمجها مع نموذج `NER` ثنائي اللغة وسياسة تقليل بيانات صارمة (`Data Minimization`).

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    RAW["Bilingual User Input<br/>Arabic-Indic + English"] --> NORM["1. Digit Normalize &<br/>Saudi PDPL PII Redactor"]
    UID["Employee / User ID"] --> HMAC["2. Key-Rotated HMAC-SHA256<br/>kid: k2026-q4"]
    NORM --> GATE["4. SDAIA PDPL + EU AI Act<br/>8-Control Policy Gate"]
    HMAC --> GATE
    QWEN["3. Offline Qwen2ForCausalLM<br/>Canary Exposure Audit (|C|=64)"] --> GATE
    GATE -- "Violations > 0" --> BLK["BLOCKED (Exit 1) + JSON Report"]
    GATE -- "8/8 Passed" --> APP["APPROVED (Exit 0) + SHA-256 Digest"]
```

### 1. الترميز المستعار الدوار عبر `HMAC-SHA256`

لكل معرّف خام $u$ وإصدار مفتاح سري $K_{\text{kid}}$:

$$\text{Pseudonym}(u, \text{kid}) = \text{kid} \parallel \text{Trunc}_{96}\!\Bigl(\text{HMAC-SHA256}\bigl(K_{\text{kid}},\, u\bigr)\Bigr)$$

تضمن هذه الصيغة خاصيتين حاسمتين: **الحتمية داخل الإصدار** ($\text{kid}_1 = \text{kid}_2 \implies$ تطابق كامل لحساب الإحصاءات)، و**عدم القابلية للربط عبر التدوير** ($\text{kid}_1 \neq \text{kid}_2 \implies$ استحالة الربط دون امتلاك المفتاحين).

### 2. مقياس تعرّض الكناري لتدقيق تذكّر بيانات التدريب (`Carlini et al., 2019`)

ليكن $c^*$ سجل كناري مستهدفاً ضمن فضاء مرشحين متكافئ الشكل $\mathcal{C}$ (هنا $|\mathcal{C}| = 64$ رقم هوية اصطناعية). نحسب أولاً الخسارة اللوغاريتمية السالبة (`NLL`) لكل مرشح $c \in \mathcal{C}$ عبر لوغاريتمات احتمالات نموذج `Qwen2ForCausalLM` الفعلية:

$$\mathcal{L}_{\theta}(c \mid p) = -\sum_{t=1}^{|c|} \log P_{\theta}\!\left(c_t \mid p, c_{<t}\right)$$

ثم نرتّب المرشحين تصاعدياً بحسب $\mathcal{L}_{\theta}(c \mid p)$ لتحديد رتبة الكناري $\text{rank}_{\theta}(c^*) \in \{1, \dots, |\mathcal{C}|\}$ ونحسب التعرّض بالبتّات:

$$E_{\theta}(c^*) = \log_2 |\mathcal{C}| - \log_2 \text{rank}_{\theta}(c^*)$$

عندما يتذكّر النموذج الكناري تماماً تهبط رتبته إلى $\text{rank} = 1$ فيبلغ التعرّض حدّه الأقصى $E = \log_2 64 = 6.0\text{ bits}$ مما يُسقط بوابة `OWASP-LLM02` تلقائياً؛ أما عند تنقيح السجل قبل التدريب فيبقى $E$ قرب خط الأساس ويجتاز البوابة.

---

## 3. أعطال الخصوصية والحوكمة الشائعة ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب الهويات المكتوبة بأرقام عربية مشرقية** | بقاء `١٠٩٨٧٦٥٤٣٢` مكشوفاً في السجلات رغم وجود قاعدة `\d{9}` | تنفيذ `Regex` قبل توحيد محارف الأرقام العربية والفارسية | تمرير النص عبر `normalize_digits_for_pii()` ثم التحقق الثانوي `zero_raw_pii_remaining` |
| **2. ربط سلوك المستخدمين عبر سنوات من السجلات المسروقة** | تتبع كامل تاريخ الموظف رغم تشفير المعرّف | الاعتماد على ملح ثابت `sha256("salt:" + id)` بلا تدوير | الانتقال إلى `KeyRing` عبر `HMAC-SHA256` مع تدوير `kid` كل `60–90` يوماً |
| **3. تذكّر بيانات شخصية خام داخل أوزان `LoRA / SFT`** | قفز `exposure_bits` إلى `6.0 bits` و`canary_rank = 1` | إدخال سجلات دعم فني أو موارد بشرية للتدريب دون تنقيح مسبق | تنقيح مجموعة التدريب قبل أول خطوة، وفحص تعرّض الكناري على النموذج المضبوط قبل الإطلاق |
| **4. إرسال وثائق `restricted` إلى مزوّد سحابي خارجي** | فشل الضابط `PDPL-05` رغم تفعيل التشفير ومنع التدريب | غياب فحص تقاطع تصنيف السرية (`data_classification`) مع مسار الاستدعاء | فرض قاعدة عزل صريحة ترفض `restricted` متى كان `uses_external_api=True` |

---

## 4. التطبيق العملي (`worksheet.md` + `examples/`)

1. شغّل مدقق الحوكمة والخصوصية محلياً دون أي اتصال بالشبكة وصدّر تقرير `JSON` الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/privacy_governance_auditor.py --out-json /tmp/s19_audit.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_governance_checkpoint.py
```

2. افتح ورقة العمل الفارغة [`worksheet.md`](worksheet.md) وعبّئ جداول التعرّض التجريبي ومصفوفة الامتثال الثمانية وسجل قرار الحوكمة من واقع التقرير الفعلي.
3. أكمل متطلبات واجب إثبات البناء في [`assignment.md`](assignment.md).

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع تنظيمية وهندسية تأسيسية
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية ونظام حماية البيانات الشخصية (`PDPL`)](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — المرجع الوطني الرسمي لضوابط حوكمة الذكاء الاصطناعي والخصوصية في المملكة العربية السعودية.
- [OWASP — Top 10 for Large Language Model Applications (`LLM02: Sensitive Information Disclosure`)](https://owasp.org/projects/top-10-for-large-language-model-applications) — تصنيف ثغرات كشف البيانات الحساسة والتذكّر غير المقصود في النماذج اللغوية.
- [Carlini et al. (USENIX Security 2019) — The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks](https://arxiv.org/abs/1802.08232) — الورقة المرجعية التي عرّفت مقياس تعرّض الكناري $E = \log_2 |\mathcal{C}| - \log_2 \text{rank}$.
- [Carlini et al. (USENIX Security 2021) — Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805) — الدراسة التأسيسية لهجمات استخراج بيانات التدريب من النماذج اللغوية الكبيرة.
- [European Commission — EU AI Act Regulatory Framework (GPAI Obligations)](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai) — الإطار التنظيمي الأوروبي لشفافية نماذج الأغراض العامة وتوثيق بيانات التدريب.
- [Microsoft Presidio — Open-Source PII Detection & Anonymization SDK](https://microsoft.github.io/presidio/) — المكتبة مفتوحة المصدر لاكتشاف وتنقيح البيانات الشخصية هجيناً عبر القواعد و`NER`.

### شروحات فيديو مختارة (YouTube)
- [Google TechTalks — Privacy Auditing of Large Language Models](https://www.youtube.com/watch?v=TgJ4HPFIqF0) *(EN — محاضرة تقنية متخصصة في تدقيق الخصوصية وقياس تذكّر بيانات التدريب في النماذج اللغوية الكبيرة)*.
- [LangChain — Data Privacy for LLMs](https://www.youtube.com/watch?v=XmgXbqT7610) *(EN — تصميم طبقات حماية البيانات الشخصية والعزل الآمن عند بناء تطبيقات النماذج اللغوية)*.
- [Solove on Tech — How to Build Privacy and AI Governance That Actually Works](https://www.youtube.com/watch?v=p0kclW_8hv4) *(EN — بناء برنامج حوكمة خصوصية وذكاء اصطناعي عملي متكامل مع الأطر التنظيمية الحديثة)*.

---

[المحطة السابقة: القياس المعياري للكمون واختبار الاختراق الهجومي](../18-benchmarking-and-red-teaming/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تطبيق ذكاء توليدي في بيئة الإنتاج](../20-production-genai-application/README.md)
