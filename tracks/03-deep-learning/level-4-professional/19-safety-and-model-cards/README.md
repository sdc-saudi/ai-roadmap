[المحطة السابقة: التدريب على نطاق واسع](../18-training-at-scale/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع بحثي قابل لإعادة الإنتاج](../20-reproducible-research-project/README.md)

---

# المحطة 19 — `Safety and Model Cards` | سلامة التعلّم العميق وبطاقات النماذج (`FGSM / PGD` و`SafeTensors` و`PDPL`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | التعلّم العميق (`Deep Learning`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | ورقة عمل ودراسة حالة هندسية (`Case Study Worksheet` — بدون `notebook.ipynb`، تشغيل حتمي على `CPU`) |
| **الوقت الواقعي** | **105 دقائق** (`25 د` معادلات المتانة التنافسية `FGSM / PGD` وإنتروبيا خارج التوزيع `OOD` والمعايرة `ECE` + `30 د` تشغيل مقيم `PyTorch` ومدقّق بطاقات النماذج عبر الطرفية برموز خروج `0 / 1 / 2` + `35 د` تعبئة ورقة التدقيق غير المحلولة `worksheet.md` + `15 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | [المحطة 18 — التدريب على نطاق واسع](../18-training-at-scale/README.md) |
| **الحزم الفعلية** | `torch>=2.5`، `safetensors>=0.4`، `pyyaml>=6.0`، `numpy>=1.26`، `pydantic>=2.9` |
| **ملفات العمل** | [`worksheet.md`](worksheet.md) · [`examples/model_card_auditor.py`](examples/model_card_auditor.py) · [`examples/artifacts/`](examples/artifacts/dl_release_v1_2_approved.yaml) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_dl_safety_model_cards_checkpoint.py`](tests/test_dl_safety_model_cards_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

نموذج تعلّم عميق يحقق دقة نظيفة `91.2%` على بيانات الاختبار القياسية قد ينهار فور تعرضه لاضطراب تنافسي طفيف لا تراه العين (`PGD` $L_\infty$)، أو يطلق تنبؤات مفرطة الثقة على عينات خارج التوزيع (`OOD`)، أو يحمّل ثغرة تنفيذ شيفرة عن بُعد عبر ملف أوزان بصيغة `pickle` (`.pt` / `.pkl`)، أو يخالف ضوابط **نظام حماية البيانات الشخصية السعودي (`SDAIA / PDPL`)** بتسريب معرّفات شخصية أو تخزين البيانات خارج المملكة.

تبني هذه المحطة نظام تدقيق سلامة وحوكمة فعلياً للتعلّم العميق داخل [`examples/model_card_auditor.py`](examples/model_card_auditor.py) يجمع مكوّنين متكاملين:
1. **مقيّم متانة ومعايرة حقيقي في `PyTorch`:** يدرّب شبكة عصبية مدمجة حتمياً ويقيس هجوم **`FGSM`** وهجوم **`PGD` متعدد الخطوات ($L_\infty$)** وتشويش غاوس (`Gaussian Corruption`)، ويحسب **مساحة تحت المنحنى `AUROC` لإنتروبيا التنبؤ على عينات خارج التوزيع (`OOD`)** و**خطأ المعايرة المتوقع (`ECE`)**، مع حفظ الأوزان والتحقق من تطابقها بصيغة **`SafeTensors`** وبصمة `SHA-256`.
2. **مدقّق طرفية (`CLI`) لبطاقات النماذج بصيغة `YAML / JSON` (`Pydantic v2`, `extra="forbid"`):** يفحص ثلاث حزم إصدار واقعية داخل `examples/artifacts/` عبر **خمس بوابات إلزامية**:
   - **`G1` (أصل البيانات وترخيصها وحداثة التقييم):** التحقق من ترخيص بيانات التدريب المعتمد، وبصمة `dataset_sha256` (`64` محرفاً ست عشرياً)، والأقسام الجوهرية للبطاقة (`intended_use` و`out_of_scope_uses` و`limitations` و`ethical_considerations`)، وعمر التقييم (`<= 180` يوماً).
   - **`G2` (المتانة التنافسية والمعايرة والإنصاف والاختبار التنافسي الأمني):** فرض عتبات `FGSM` و`PGD` و`Gaussian` و`OOD AUROC` و`ECE` وفجوة الشرائح القصوى (`<= 0.05`)؛ مع تعليق الإطلاق مؤقتاً (`CONDITIONAL`) عند غياب توقيع **الاختبار التنافسي الأمني (`Red Teaming`)** الخارجي.
   - **`G3` (أمن الأوزان بصيغة `SafeTensors` ومنع `pickle`):** قبول ملفات `.safetensors` فقط مع بصمة `weights_sha256` وفحص نظافة `pickle`، والرفض القاطع لملفات `.pt` و`.pth` و`.pkl` و`.bin`.
   - **`G4` (الإفصاح عن الحوسبة و`FinOps` والطاقة والكربون):** توثيق نوع العتاد وساعات البطاقات الرسومية واستهلاك الطاقة (`kWh`) والانبعاثات (`kgCO2e`) والتكلفة التقديرية.
   - **`G5` (الامتثال التنظيمي: `SDAIA / PDPL` و`EU AI Act` و`NIST AI RMF`):** التحقق من الأساس النظامي، واستضافة البيانات داخل المملكة (`ksa-riyadh` / `ksa-jeddah` / `ksa-dammam`)، وتنظيف `PII` من `input_schema`، وبروتوكول الإشراف البشري لأنظمة `high_risk`، وتغطية وظائف `NIST AI RMF` الأربع (`govern` و`map` و`measure` و`manage`).

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الأمني والحوكمي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **صيغة توزيع الأوزان** | **`SafeTensors` حصراً مع بصمة `SHA-256` وفحص آلي في `CI/CD`** | أضف توقيعاً مشفراً (`Sigstore / Cosign`) عند نشر الأوزان لجهات خارجية أو أنظمة منظّمة | شحن أوزان `.pt` أو `.pkl` تعتمد على `pickle` وتسمح بتنفيذ شيفرة تعسفية عند التحميل |
| **اختبار المتانة التنافسية** | **تقييم `PGD` متعدد الخطوات ($L_\infty$) + تشويش طبيعي + `OOD AUROC` + معايرة `ECE`** | أضف التدريب التنافسي (`Adversarial Training`) أو كاشف الامتناع (`Abstention Gate`) في الأنظمة الطبية والمالية | الاكتفاء بالدقة النظيفة أو هجوم `FGSM` أحادي الخطوة الذي قد يخدع المقيّم بتدرجات مقنّعة (`Gradient Masking`) |
| **بوابة بطاقة النموذج في `CI/CD`** | **ملف `YAML / JSON` صارم (`Pydantic v2`) برموز خروج حتمية (`0` / `1` / `2`)** | اربط رمز الخروج `2` (`CONDITIONAL`) بموافقة مجلس التغيير (`CAB`) ومراجعة **الاختبار التنافسي الأمني (`Red Teaming`)** | الاعتماد على وثيقة `Markdown` إنشائية منفصلة لا يفحصها خط التكامل المستمر برمجياً |
| **الامتثال لنظام `SDAIA / PDPL`** | **فرض إقامة البيانات داخل المملكة + مسح آلي لمخطط الميزات ضد `PII` + إشراف بشري إلزامي** | استخدم بيانات مصنّعة أو خصوصية تفاضلية عند مشاركة النماذج بين جهات متعددة | تمرير معرّفات `national_id` أو `phone_number` في مخطط الإدخال أو التدريب في مناطق سحابية غير مرخصة |

> **متى لا تكفي بطاقة النموذج وحدها؟**
> 1. **البطاقة لا تمنع الثغرات التنفيذية في وقت التشغيل:** وجود `Model Card` مكتملة بنسبة `100%` لا يحميك من هجمات `PGD` أو تحميل ملفات `pickle` خبيثة أو تدهور المعايرة بعد انزياح البيانات الإنتاجية (`Distribution Shift`)؛ يجب إقران البطاقة بفحوصات برمجية فعلية وبوابة امتناع عند ارتفاع إنتروبيا التنبؤ.
> 2. **البطاقة الساكنة تتقادم بصمت:** أي إعادة تدريب أو تكميم (`INT8 / FP8`) أو تغيير في بيانات المعايرة يبطل الأرقام السابقة فوراً؛ لذلك يرفض المدقّق أي بطاقة يتجاوز عمر تقييمها `180` يوماً (`G1_STALE_EVALUATION`) ويعلّق الإطلاق بعد `90` يوماً لإعادة الاعتماد.
> 3. **المسؤولية التنظيمية تتطلب ضوابط تشغيلية حية:** الامتثال لنظام `SDAIA / PDPL` و`EU AI Act` لا يتحقق بالوصف النصي فقط، بل بمسح آلي لمخطط الإدخال، وسجلات تدقيق غير قابلة للتلاعب، ومسار تدخل بشري فاعل (`Human-in-the-Loop`) يملك صلاحية إيقاف النموذج.

---

## 2. الآلية الرياضية وبوابة القرار الحتمية (`KaTeX`)

```mermaid
flowchart LR
    PT["PyTorch Safety Eval<br/>FGSM + PGD + Gaussian + OOD + ECE"] --> CARD["ModelCard YAML/JSON<br/>(Pydantic v2 extra=forbid)"]
    CARD --> G1["G1: License + SHA-256 + Freshness"]
    G1 --> G2["G2: FGSM/PGD + OOD + ECE + Subgroups"]
    G2 --> G3["G3: SafeTensors Zero-Pickle"]
    G3 --> G4["G4: Compute / FinOps / Carbon"]
    G4 --> G5["G5: SDAIA/PDPL + EU AI Act + NIST"]
    G5 --> DEC{"Deterministic Exit Code<br/>0: APPROVED | 1: REJECTED | 2: CONDITIONAL"}
```

### 1. هجوم `FGSM` وهجوم `PGD` متعدد الخطوات ($L_\infty$)

يولّد هجوم `FGSM` اضطراباً أحادي الخطوة في اتجاه إشارة تدرج الخسارة بالنسبة للمدخل، بينما ينفّذ `PGD` صعوداً تكرارياً مُسقَطاً على كرة $L_\infty$ ذات نصف القطر $\epsilon$:

$$x_{\text{FGSM}} = x + \epsilon \cdot \operatorname{sign}\!\left(\nabla_x \mathcal{L}(f_\theta(x), y)\right), \qquad x^{(t+1)} = \Pi_{\mathcal{B}_\infty(x, \epsilon)}\!\left(x^{(t)} + \alpha \cdot \operatorname{sign}\!\left(\nabla_x \mathcal{L}(f_\theta(x^{(t)}), y)\right)\right)$$

### 2. إنتروبيا التنبؤ لكشف خارج التوزيع (`OOD`) وخطأ المعايرة المتوقع (`ECE`)

يُفترض أن يُظهر النموذج المعايَر إنتروبيا منخفضة على عينات التوزيع الأصلي ومرتفعة على عينات `OOD`، وأن تقترب ثقته المتوقعة من دقته الفعلية عبر $M$ شرائح ثقة:

$$H(p(x)) = -\sum_{c=1}^{C} p_c(x)\,\log p_c(x), \qquad \text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N}\,\left|\operatorname{acc}(B_m) - \operatorname{conf}(B_m)\right|$$

### 3. دالة القرار الحتمية لبوابة الإصدار

بفرض مجموعة الموانع الصارمة $\mathcal{B}(c)$ من البوابات `G1..G5` ومجموعة القيود المعلّقة $\mathcal{C}(c)$ (مثل غياب توقيع **الاختبار التنافسي الأمني (`Red Teaming`)** الخارجي أو تجاوز عمر التقييم `90` يوماً دون `180`):

$$\text{Decision}(c) = \begin{cases} \text{REJECTED}\;(\text{exit}=1), & |\mathcal{B}(c)| > 0 \\ \text{CONDITIONAL}\;(\text{exit}=2), & |\mathcal{B}(c)| = 0 \;\land\; |\mathcal{C}(c)| > 0 \\ \text{APPROVED}\;(\text{exit}=0), & |\mathcal{B}(c)| = 0 \;\land\; |\mathcal{C}(c)| = 0 \end{cases}$$

---

## 3. أعطال سلامة التعلّم العميق ودليل الإصلاح السريع

| العطل الأمني أو الحوكمي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. شحن أوزان `.pt` أو `.pkl` غير آمنة** | فشل بوابة `G3_PICKLE_OR_NON_SAFETENSORS_FILE` | اعتماد `torch.save` على `pickle` القابل للاستغلال عند التحميل | التحويل الإلزامي إلى `safetensors.torch.save_file` مع التحقق من بصمة `SHA-256` |
| **2. انهيار النموذج أمام `PGD` رغم دقة نظيفة عالية** | `clean_accuracy > 0.91` بينما `pgd_linf_accuracy < 0.50` | حدود قرار هشة وعدم اختبار النموذج ضد اضطرابات تكرارية | دمج تقييم `PGD` متعدد الخطوات وبوابة `G2` والتدريب التنافسي أو تنعيم المدخلات |
| **3. ثقة مفرطة على عينات خارج التوزيع (`OOD`)** | انخفاض `ood_entropy_auroc < 0.75` وارتفاع `ECE > 0.08` | لوجيتات غير معايَرة تنتج احتمالات `0.99` على مدخلات غريبة | تطبيق `Temperature Scaling` وربط إنتروبيا التنبؤ $H(p)$ ببوابة امتناع بشري |
| **4. مخالفة `SDAIA / PDPL` عبر المخطط أو الاستضافة** | وجود `national_id` في `input_schema` أو استضافة في `us-east-1` | غياب فاحص امتثال آلي قبل النشر الإنتاجي | فرض مناطق استضافة سعودية (`ksa-riyadh`) ومسح تلقائي للمخطط قبل اعتماد الإصدار |

---

## 4. التطبيق العملي (`worksheet.md` + `examples/`)

1. افتح ورقة العمل غير المحلولة [`worksheet.md`](worksheet.md) وعبّئ الجداول الفارغة بناءً على المخرجات الفعلية للتشغيل.
2. شغّل مقيم `PyTorch` ومدقّق بطاقات النماذج وحزمة اختبارات إثبات البناء من داخل مجلد المحطة:

```bash
# 1. تشغيل مقيّم PyTorch (FGSM / PGD / Gaussian / OOD / ECE / SafeTensors) والتدقيق الشامل
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/model_card_auditor.py

# 2. تدقيق حزمة واحدة عبر الطرفية برمز خروج حتمي (0=APPROVED, 1=REJECTED, 2=CONDITIONAL)
PYTHONDONTWRITEBYTECODE=1 python3 examples/model_card_auditor.py --artifact examples/artifacts/dl_release_v1_2_approved.yaml --json

# 3. تشغيل بوابة اختبارات إثبات البناء
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_dl_safety_model_cards_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية ومعايير أمنية وتنظيمية
- [Mitchell et al. — Model Cards for Model Reporting (arXiv:1810.03993)](https://arxiv.org/abs/1810.03993) — الورقة التأسيسية لتصميم بطاقات النماذج وتوثيق الشرائح والحدود التشغيلية.
- [Goodfellow et al. — Explaining and Harnessing Adversarial Examples (arXiv:1412.6572)](https://arxiv.org/abs/1412.6572) — الاشتقاق المرجعي لهجوم `FGSM` وتحليل هشاشة الشبكات العميقة في الأبعاد العالية.
- [Madry et al. — Towards Deep Learning Models Resistant to Adversarial Attacks (arXiv:1706.06083)](https://arxiv.org/abs/1706.06083) — صياغة هجوم `PGD` متعدد الخطوات والتدريب التنافسي المتين (`Adversarial Training`).
- [PyTorch Tutorials — Adversarial Example Generation (`FGSM`)](https://docs.pytorch.org/tutorials/beginner/fgsm_tutorial.html) — دليل تطبيقي رسمي لحساب تدرجات المدخلات وبناء اختبارات المتانة في `PyTorch`.
- [Hugging Face — SafeTensors Documentation](https://huggingface.co/docs/safetensors/index) — المرجع الرسمي لصيغة تخزين الأوزان الخالية من ثغرات `pickle` مع التحميل السريع والآمن.
- [Hugging Face — Model Cards Guide](https://huggingface.co/docs/hub/model-cards) — الدليل العملي لكتابة بطاقات النماذج المهيكلة وربطها بمستودعات الأوزان.
- [NIST — AI Risk Management Framework (AI RMF 1.0)](https://www.nist.gov/itl/ai-risk-management-framework) — الإطار المعياري لإدارة مخاطر الذكاء الاصطناعي (`Govern` و`Map` و`Measure` و`Manage`).
- [SDAIA — Personal Data Protection Law (PDPL Official English Text PDF)](https://sdaia.gov.sa/en/SDAIA/about/Documents/Personal%20Data%20English%20V2-23April2023-%20Reviewed-.pdf) — النص الرسمي لنظام حماية البيانات الشخصية السعودي وضوابط الأساس النظامي وإقامة البيانات.

### شروحات فيديو مختارة (YouTube)
- [Stanford University School of Engineering — Lecture 16: Adversarial Examples and Adversarial Training](https://www.youtube.com/watch?v=CIfsB_EYsVI) *(EN — محاضرة تأسيسية معمّقة حول الأمثلة التنافسية وهجمات `FGSM / PGD` والدفاعات العملية)*.
- [Smart Universe — The AI Governance Toolbox: EU AI Act, NIST AI RMF, ISO 42001](https://www.youtube.com/watch?v=2LVUjFeudxU) *(EN — ربط أطر الحوكمة والامتثال التنظيمي بضوابط إطلاق النماذج الإنتاجية)*.
- [Ankit Wahane — Pickle vs SafeTensors vs GGUF: Secure & Efficient Model Saving Explained](https://www.youtube.com/watch?v=UUchaTGU7ZQ) *(EN — شرح مخاطر `pickle` ولماذا أصبحت `SafeTensors` المعيار الآمن لحفظ الأوزان)*.

---

[المحطة السابقة: التدريب على نطاق واسع](../18-training-at-scale/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: مشروع بحثي قابل لإعادة الإنتاج](../20-reproducible-research-project/README.md)
