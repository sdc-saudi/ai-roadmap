[المحطة السابقة: التدريب الفعّال وخطوط المعالجة](../17-efficient-training-and-pipelines/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التحقق من النماذج في بيئة الإنتاج](../19-production-model-validation/README.md)

---

# المحطة 18 — `Model governance and audit` | حوكمة النماذج والتدقيق

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | تعلّم الآلة (`Machine Learning`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة التعليمية** | ورقة عمل ودراسة حالة هندسية (`Case Study Worksheet` — بدون `notebook.ipynb`) |
| **الوقت الواقعي** | **105 دقائق** (`25 د` تصنيف المخاطر وإطار `NIST AI RMF 1.0` وضوابط نظام حماية البيانات الشخصية السعودي `SDAIA / PDPL` + `30 د` تشغيل مدقّق الحوكمة الآلي عبر الطرفية على ملفات `JSON` وفحص رموز الخروج `0 / 1 / 2` + `35 د` تعبئة ورقة التدقيق غير المحلولة `worksheet.md` + `15 د` بوابة اختبارات `pytest`) |
| **المتطلبات السابقة** | [المحطة 17 — التدريب الفعّال وخطوط المعالجة](../17-efficient-training-and-pipelines/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9` |
| **ملفات العمل** | [`worksheet.md`](worksheet.md) · [`examples/governance_audit_scorer.py`](examples/governance_audit_scorer.py) · [`examples/artifacts/`](examples/artifacts/credit_risk_v1_2_approved.json) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_ml_governance_checkpoint.py`](tests/test_ml_governance_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

إطلاق نموذج ائتمان أو توظيف أو فرز طبي (`Tier 1 High-Risk`) لمجرد ارتفاع `ROC-AUC` الكلي يفتح ثغرات تنظيمية وتشغيلية خطيرة: فقد يتسرّب عمود هوية وطنية أو آيبان (`IBAN`) أو خاصية بديلة حساسة إلى مخطط الميزات أو سجلات الاستدلال، أو تُخزَّن البيانات خارج المملكة بالمخالفة لضوابط **نظام حماية البيانات الشخصية السعودي (`SDAIA / PDPL`)**، أو يتدهور الاستدعاء (`Recall`) على شريحة أقلية أو تنهار المعايرة (`ECE`)، أو يُطلق النموذج دون اختبار التراجع السريع (`Rollback Drill`).

تستبدل هذه المحطة أي فحوصات ورقية متفرقة بمدقّق حوكمة وإطلاق حقيقي عبر **`Pydantic v2` + واجهة طرفية (`CLI`)** يقرأ ملفات تدقيق `JSON` مسلسلة (مرفقة بثلاث حالات واقعية في `examples/artifacts/`) ويطبّق **خمس بوابات إطلاق إلزامية** برموز خروج حتمية قابلة للربط مباشرةً بخطوط `CI/CD`:

1. **البوابة 1 — أرضية الأداء الذهبي وأسوأ شريحة (`Golden Eval & Slice Floor`):** فحص `ROC-AUC` و`PR-AUC` و`worst_slice_recall`؛ أي هبوط تحت الأرضية يوقف الإطلاق فوراً (`REJECTED` — رمز الخروج `1`).
2. **البوابة 2 — عتبات العدالة الشرائحية (`Fairlearn EOD / DPD`):** فحص فجوة تساوي الاحتمالات (`EOD <= 0.05` للفئة `Tier 1`) وفجوة التكافؤ الديموغرافي (`DPD <= 0.08`) (`REJECTED` — رمز الخروج `1`).
3. **البوابة 3 — المعايرة وتغطية التنبؤ التوافقي (`ECE & Conformal Coverage`):** فحص `ECE <= 0.04` وأرضية تغطية الفواصل التوافقية (`>= 0.85` للفئة `Tier 1`) (`REJECTED` — رمز الخروج `1`).
4. **البوابة 4 — فحص الامتثال لنظام `SDAIA / PDPL` وإطار `NIST AI RMF 1.0`:** مسح آلي لمخطط الميزات (`feature_schema`) وحقول السجلات (`logged_fields`) لاكتشاف المعرّفات الشخصية غير المنقّحة (`national_id` و`iqama` و`saudi_iban` و`phone_number` والخصائص البديلة الحساسة)، والتحقق من الإقامة الجغرافية داخل المملكة (`ksa-riyadh` / `ksa-dammam` / `ksa-jeddah`) وبطاقة النموذج (`Model Card`) ومسار التدخل البشري (`Human Override`) (`REJECTED` — رمز الخروج `1`).
5. **البوابة 5 — الجاهزية التشغيلية وبصمة `SHA-256` والانحراف والتراجع (`Operational Readiness`):**
   - غياب بصمة `SHA-256` الصالحة (`64` محرفاً ست عشرياً) للمنتج أو البيانات، أو تجاوز انحراف التوزيع `PSI > 0.25` يعدّ **مانعاً صارماً (`REJECTED` — رمز الخروج `1`)**.
   - أما **عدم إتمام اختبار التراجع الآلي (`rollback_verified = False`)** أو وجود انحراف متوسط (`0.15 <= PSI <= 0.25`) بعد اجتياز جميع الموانع الصارمة فيُصدر قرار **مراجعة مشروطة من مجلس اعتماد التغييرات (`CONDITIONAL_CAB_REVIEW` — رمز الخروج `2`)**، مما يوحّد سياسة `rollback_verified` بدقة بين الشرح والورقة والواجب وأداة `CLI`!

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الحوكمي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **بوابة الحوكمة في `CI/CD`** | **مدقّق `JSON` حتمي بعقد `Pydantic v2 (extra="forbid")` ورموز خروج `0 / 1 / 2`** | أضف توقيعاً مشفّراً (`Sigstore / Cosign`) لتقرير التدقيق في القطاعات المالية والطبية المنظّمة | الاعتماد على استمارة يدوية منفصلة عن خط الإطلاق أو السماح بحقول غير معروفة في ملف التدقيق |
| **حماية البيانات الشخصية (`PDPL`)** | **مسح آلي لمخطط الميزات والسجلات + فرض إقامة البيانات داخل المملكة + تنقيح `PII` قبل التخزين** | أضف معالجة خصوصية تفاضلية أو بيانات مصنّعة عند تدريب نماذج مشتركة بين جهات | تسجيل الطلبات الخام في سجلات التشخيص أو استبقاء أعمدة بديلة حساسة بدعوى تحسين الدقة |
| **معاملة `rollback_verified = False`** | **قرار `CONDITIONAL_CAB_REVIEW` (رمز خروج `2`) يمنع النشر التلقائي ويفرض تصديق `CAB` وإجراء مناورة التراجع** | اجعل `rollback_verified = False` مانعاً صارماً (`REJECTED`) للأنظمة الحرجة لحظياً (`Real-Time Payment Blocking`) | التناقض بين توثيق البوابات وسلوك الكود الفعلي أو تجاهل اختبار التراجع قبل الإطلاق |
| **توثيق النموذج والمساءلة** | **بطاقة نموذج موحّدة (`Model Card`) مرتبطة ببصمة `SHA-256` ومسار طعن بشري موثّق** | ارفع مستوى التدقيق إلى مراجع خارجي مستقل للنماذج المصنفة `Tier 1` عالية الأثر | كتابة بطاقة نموذج عامة مرة واحدة دون تحديثها مع كل إصدار جديد أو دون ذكر حدود الاستخدام الممنوع |

> **متى لا تحتاج مسار حوكمة `Tier 1` وموافقة `CAB`؟**
> لا تفرض لجنة اعتماد ومناورة تراجع ومراجعة خصوصية مطوّلة على نموذج تجريبي داخلي (`Tier 3 Low-Risk`) يعمل على بيانات عامة لا تحتوي أي بيانات شخصية ولا يؤثر في قرار مالي أو قانوني أو طبي بحق الأفراد؛ يكفي للنماذج منخفضة المخاطر فحص البصمة `SHA-256` وأرضية الجودة الأساسية. أما عند التعامل مع بيانات شخصية سعودية أو قرارات تمس الأفراد فالبوابات الخمس إلزامية بلا استثناء.

---

## 2. المعمارية وسياسة القرار الحتمية (`KaTeX`)

```mermaid
flowchart LR
    JSON["ModelAuditArtifact JSON<br/>(Pydantic v2 extra=forbid)"] --> G1["G1: Golden ROC/PR & Worst Slice"]
    G1 --> G2["G2: Fairlearn EOD / DPD"]
    G2 --> G3["G3: Calibration ECE & Conformal Cov"]
    G3 --> G4["G4: Saudi SDAIA/PDPL Schema + KSA Residency + NIST"]
    G4 --> G5["G5: SHA-256 + PSI Drift + Rollback Drill"]
    G5 --> DEC{"Decision & CLI Exit Code<br/>0: APPROVED | 1: REJECTED | 2: CONDITIONAL_CAB_REVIEW"}
```

### دالة قرار الإطلاق الحتمية (`Release Gate Decision Function`)

بفرض مجموعة الموانع الصارمة $\mathcal{B}(a)$ (من البوابات `G1..G4` إضافةً إلى بصمة `SHA-256` وعتبة `PSI > 0.25`) ومجموعة الشروط المعلّقة $\mathcal{C}(a)$ (من `rollback_verified = False` أو `0.15 <= PSI <= 0.25`):

$$\text{Decision}(a) = \begin{cases} \text{REJECTED}\;(\text{exit}=1), & |\mathcal{B}(a)| > 0 \\ \text{CONDITIONAL\_CAB\_REVIEW}\;(\text{exit}=2), & |\mathcal{B}(a)| = 0 \;\land\; |\mathcal{C}(a)| > 0 \\ \text{APPROVED}\;(\text{exit}=0), & |\mathcal{B}(a)| = 0 \;\land\; |\mathcal{C}(a)| = 0 \end{cases}$$

---

## 3. أعطال الحوكمة والتدقيق الشائعة ودليل التشخيص السريع

| العطل الحوكمي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرّب بيانات `PDPL` عبر الميزات أو السجلات** | وجود `national_id` أو `saudi_iban` أو `phone_number` في `feature_schema` أو `logged_fields` | غياب فاحص مخطط آلي قبل التدريب والتسجيل | تشغيل `scan_prohibited_fields()` كبوابة منع `G4` وتنقيح السجلات قبل التخزين |
| **2. مخالفة إقامة البيانات (`Data Residency`)** | تمرير بيانات عملاء سعوديين إلى منطقة سحابية خارجية (`eu-west-1`) | إعداد افتراضي لمنطقة الخادم دون ربطه بسياسة `PDPL` | التحقق الإلزامي من انتماء `data_residency_region` إلى المناطق السعودية المعتمدة |
| **3. تباين السياسة حول `rollback_verified`** | خلط بين التحذير والرفض عند مراجعة الإطلاق | عدم تحديد رمز خروج مستقل لمراجعة `CAB` المشروطة | اعتماد رمز الخروج الحتمي `2` (`CONDITIONAL_CAB_REVIEW`) وتوحيده في الوثائق وأداة `CLI` |
| **4. قبول نموذج جيد المتوسط لكنه فاشل على شريحة** | `ROC-AUC > 0.84` بينما `worst_slice_recall = 0.64` | الاكتفاء بالمقياس الكلي وإهمال أرضية أسوأ شريحة | فرض `worst_slice_recall >= 0.72` داخل `G1` وتوثيق الشريحة في بطاقة النموذج |

---

## 4. التطبيق العملي (`worksheet.md` + `examples/`)

```bash
# 1. استعراض قرارات التدقيق للعينات الثلاث (مرفوض / مشروط CAB / معتمد)
PYTHONDONTWRITEBYTECODE=1 python3 examples/governance_audit_scorer.py

# 2. تدقيق ملف JSON واحد مع رمز خروج حتمي (0=APPROVED, 1=REJECTED, 2=CONDITIONAL)
PYTHONDONTWRITEBYTECODE=1 python3 examples/governance_audit_scorer.py --artifact examples/artifacts/credit_risk_v1_2_approved.json --json

# 3. تشغيل بوابة اختبارات إثبات البناء
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_ml_governance_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع الحوكمة والامتثال التنظيمي
- [NIST — AI Risk Management Framework (AI RMF 1.0)](https://www.nist.gov/itl/ai-risk-management-framework) — الإطار المعياري العالمي لإدارة مخاطر أنظمة الذكاء الاصطناعي عبر الوظائف الأربع (`Govern` و`Map` و`Measure` و`Manage`).
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — المرجع الوطني الرسمي لمبادئ وأخلاقيات وحوكمة الذكاء الاصطناعي في المملكة العربية السعودية.
- [SDAIA — Personal Data Protection Law (PDPL Official English Text PDF)](https://sdaia.gov.sa/en/SDAIA/about/Documents/Personal%20Data%20English%20V2-23April2023-%20Reviewed-.pdf) — النص الرسمي لنظام حماية البيانات الشخصية السعودي وضوابط التقليل والإقامة والنقل.
- [Mitchell et al. — Model Cards for Model Reporting (arXiv:1810.03993)](https://arxiv.org/abs/1810.03993) — الورقة التأسيسية لتصميم بطاقات النماذج وتوثيق الشرائح والحدود والمخاطر.
- [Pydantic v2 — Official Documentation](https://docs.pydantic.dev/latest/) — التحقق الصارم من مخططات ملفات التدقيق باستخدام `ConfigDict(extra="forbid")`.

### شروحات فيديو مختارة (YouTube)
- [Smart Universe — The AI Governance Toolbox: EU AI Act, NIST AI RMF, ISO 42001 | AI Governance M1 Part 4](https://www.youtube.com/watch?v=2LVUjFeudxU) *(EN — مقارنة عملية بين أطر حوكمة الذكاء الاصطناعي القياسية وكيفية تحويلها إلى ضوابط تشغيلية)*.
- [IBM Technology — Mastering AI Risk: NIST's Risk Management Framework Explained](https://www.youtube.com/watch?v=0oeD2Wf25wY) *(EN — شرح واضح لوظائف إطار `NIST AI RMF` الأربع وربطها بمخاطر النماذج الإنتاجية)*.

---

[المحطة السابقة: التدريب الفعّال وخطوط المعالجة](../17-efficient-training-and-pipelines/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التحقق من النماذج في بيئة الإنتاج](../19-production-model-validation/README.md)
