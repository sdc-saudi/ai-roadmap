[المحطة السابقة: تحسين التكلفة والأداء](../18-cost-and-performance-optimization/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى: منصة قابلة للتوسع لتقديم النماذج](../project-scalable-model-serving-platform/README.md)

# المحطة 19 — الحوكمة وبوابات الإطلاق الإنتاجي (`Governance & Policy-as-Code Release Gates`)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المحترف (`Professional`) |
| **الصيغة** | ورقة عمل ودراسة حالة تطبيقية (`Case Study Worksheet` — بلا دفتر `notebook.ipynb`) + أداة سطر أوامر لسياسات الإطلاق ككود (`Policy-as-Code Release Gate CLI`) مبنية باستخدام `Pydantic v2` وحزم مخرجات `JSON` حقيقية |
| **الوقت الواقعي** | **120 دقيقة** (`25 د` الأطر التنظيمية العالمية والمحلية: نظام حماية البيانات الشخصية السعودي `PDPL` و`SDAIA` وقانون الذكاء الاصطناعي الأوروبي `EU AI Act` و`ISO/IEC 42001` و`NIST AI RMF` + `35 د` تشغيل وفهم بوابات الإطلاق الخمس الإلزامية في أداة `release_gate_auditor.py` برموز الخروج الحتمية `0 / 1 / 2` + `35 د` إكمال دراسة الحالة الفارغة في `worksheet.md` وصياغة قرار `CAB` + `25 د` واجب إثبات البناء `pytest`) |
| **المتطلبات السابقة** | [المحطة 18 — تحسين التكلفة والأداء](../18-cost-and-performance-optimization/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9` |
| **ملفات العمل** | [`worksheet.md`](worksheet.md) · [`examples/release_gate_auditor.py`](examples/release_gate_auditor.py) · [`examples/artifacts/`](examples/artifacts/rc_approved_v4_4.json) · [`assignment.md`](assignment.md) · [`tests/test_release_gate_checkpoint.py`](tests/test_release_gate_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تتحول حوكمة الذكاء الاصطناعي إلى عبء ورقي معطّل عندما تقتصر على قوائم مراجعة يدوية في مستندات `Word` يوقّعها الفريق بعد وقوع الحادثة، بينما تتحول إلى مخاطرة تنظيمية وأمنية جسيمة عندما تُترك الترقية للإنتاج بيد مهندس واحد بمجرد ارتفاع مقياس `F1`. الحل الهندسي المعتمد هو **سياسات الإطلاق ككود (`Policy-as-Code Release Gates`)**: أداة تدقيق حتمية في مسار `CI/CD` تفحص مخرجات البناء بصيغة `JSON` وترجع رمز خروج صارماً (`0` اعتماد تلقائي، `1` حظر فوري، `2` تصعيد إلزامي لتوقيع مجلس استشاري التغيير `CAB`).

تغطي هذه المحطة — عبر [`examples/release_gate_auditor.py`](examples/release_gate_auditor.py) وحزم المخرجات في `examples/artifacts/` — **خمس بوابات إلزامية** مرتبطة مباشرةً بالأطر التنظيمية المعاصرة:

1. **بوابة عدم تراجع التقييم على المجموعة الذهبية (`Golden Eval Regression`):** تمنع ترقية أي مرشح يتراجع فيه `F1` أو `ROC-AUC` بأكثر من `0.005` أو يفتقر لحجم عينة تقييم كافٍ (`>= 500`).
2. **بوابة سلسلة الإمداد والمنشأ (`safetensors / ONNX + SHA-256 + SLSA`):** تحظر صيغة `pickle` تماماً وتتحقق من تطابق بصمة `SHA-256` بين القرص والبيان الموقّع ومستوى بناء `SLSA >= 2`.
3. **بوابة ثغرات `Trivy` وقائمة المواد `SBOM` وصلاحية إعفاءات `VEX`:** تشترط تثبيت جميع التبعيات في `CycloneDX` أو `SPDX` وصفر ثغرات `CRITICAL` نشطة، مع فحص تاريخ انتهاء كل إعفاء `VEX` آلياً بحيث يعود الحظر فور انتهاء المهلة.
4. **بوابة الانحراف الإحصائي (`PSI / KS`) وتكافؤ العدالة بين المجموعات الفرعية (`Subgroup Fairness Parity`):** تتحقق من `baseline_psi <= 0.10` و`ks_statistic <= 0.12` وألا يتجاوز فارق معدل الإيجابية الحقيقية بين المجموعات الفرعية (`max_subgroup_tpr_gap`) حد `0.05`.
5. **بوابة اكتمال بطاقة النموذج (`Model Card`) والامتثال لنظام `PDPL`:** تفرض عبر مخطط `Pydantic v2` صارم توثيق المالك (`owner`)، الاستخدام المقصود (`intended_use`)، القيود خارج النطاق (`out_of_scope_limits`)، المسوّغ النظامي وإقامة البيانات داخل المملكة وفق **نظام حماية البيانات الشخصية السعودي (`PDPL` / `SDAIA`)**، وهدف التراجع (`rollback_target_version`). وعندما يكون النموذج مصنفاً عالي المخاطر (`high_risk` وفق `EU AI Act`) دون توقيع `CAB` مسجل، تصعّد الأداة القرار برمز الخروج **`2` (`MANUAL_CAB_REQUIRED`)**.

### خريطة الأطر التنظيمية والمعيارية (2026)

| الإطار أو التشريع | النطاق الأساسي | ما تتحقق منه بوابة الإطلاق آلياً |
| :--- | :--- | :--- |
| **نظام حماية البيانات الشخصية السعودي (`SDAIA / PDPL`)** | سيادة البيانات وإقامتها داخل المملكة، المسوّغ النظامي للمعالجة، وتنقيح البيانات الشخصية | حقول `pdpl_lawful_basis` و`data_residency_region` داخل `me-central-1` أو `sa-riyadh-1` في بطاقة النموذج |
| **قانون الذكاء الاصطناعي الأوروبي (`EU AI Act`)** | تصنيف الأنظمة حسب المخاطر، التوثيق الفني، والرقابة البشرية على الأنظمة عالية المخاطر | تصعيد أي إصدار `eu_ai_act_risk_tier = "high_risk"` إلى رمز الخروج `2` حتى يُسجل توقيع `CAB` |
| **معيار `ISO/IEC 42001` (نظام إدارة الذكاء الاصطناعي)** | الحوكمة المؤسسية القابلة للتدقيق، تحديد الملاك، وسجل التغييرات والتراجع | اكتمال `owner` و`out_of_scope_limits` و`rollback_target_version` وبصمة التدقيق `audit_digest` |
| **إطار `NIST AI RMF` (`Govern · Map · Measure · Manage`)** | إدارة مخاطر الذكاء الاصطناعي عبر القياس الكمي للانحراف والعدالة والأمن قبل النشر | بوابات التقييم الذهبي و`PSI/KS` وتكافؤ المجموعات الفرعية و`SBOM / Trivy / SLSA` |

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد التنظيمي | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تنفيذ بوابات الإطلاق** | أداة **`Policy-as-Code CLI`** في `CI/CD` (`0 / 1 / 2`) تمنع الدمج والنشر عند أي خلل | `Open Policy Agent (OPA / Rego)` عند توحيد السياسات عبر عشرات فرق `Kubernetes` بلغة سياسة واحدة | اعتماد استثناءات شفهية أو إطلاقات طارئة (`Hotfix`) تتجاوز فحص الأمن وبطاقة النموذج |
| **توثيق بطاقة النموذج (`Model Card`)** | ملف `JSON / YAML` مُدقّق بمخطط `Pydantic` مخزّن بجوار الكود ومربوط بإصدار سجل النماذج | واجهة `Model Registry` المؤسسية مع قوالب موحدة مدمجة (`MLflow` / `Unity Catalog`) | كتابة بطاقة نموذج نصية غير مهيكلة لا تُحدّث عند تغير الإصدار أو البيانات |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تُخضع نموذجاً بحثياً أولياً (`Prototype`) يعمل على بيانات اصطناعية داخل بيئة تطوير معزولة لعملية تصعيد مجلس التغيير (`CAB`) متعددة التواقيع؛ اربط الصرامة الكاملة والتصعيد البشري (`Exit 2`) بالبيئات التي تلامس بيانات عملاء حقيقية أو تؤثر في قرارات مالية أو طبية أو تنظيمية.

---

## الآلية المعمارية لتدفق بوابات الإطلاق (`0 / 1 / 2`)

```mermaid
flowchart LR
    BND["Release Bundle JSON<br/>(Eval · Supply Chain · SBOM · Drift · Model Card)"] --> G1["1. Golden Eval<br/>F1 & AUC Delta"]
    G1 --> G2["2. Supply Chain<br/>safetensors/ONNX + SHA-256 + SLSA"]
    G2 --> G3["3. Trivy & SBOM<br/>0 Critical + VEX Expiry"]
    G3 --> G4["4. Drift & Fairness<br/>PSI · KS · TPR Gap"]
    G4 --> G5["5. Model Card & PDPL<br/>Residency + Rollback"]
    G5 --> DEC{"All 5 Passed?"}
    DEC -- "No" --> E1["Exit 1: BLOCK"]
    DEC -- "Yes + High-Risk No CAB" --> E2["Exit 2: MANUAL_CAB_REQUIRED"]
    DEC -- "Yes + Signed" --> E0["Exit 0: APPROVE"]
```

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل التنظيمي أو التشغيلي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تسرب بيانات مستخدمين سعوديين لمنطقة خارج المملكة** | تدقيق امتثال يكشف تخزين سجلات الاستدلال في `us-east-1` | غياب فحص آلي لحقل `data_residency_region` قبل الإطلاق | تفعيل بوابة `model_card_and_pdpl` وحصر المناطق المسموحة في `me-central-1` و`sa-riyadh-1` |
| **2. تسلل ثغرة حرجة بعد انتهاء استثناء مؤقت (`VEX`)** | استمرار نشر حاوية مصابة بثغرة `CRITICAL CVE` لأشهر بعد انتهاء مهلة الإعفاء | قبول قوائم استثناء ثابتة بلا تاريخ صلاحية (`expires_on`) | فحص `waiver.expires_on >= as_of_date` حتمياً في بوابة `trivy_cve_sbom_vex` |
| **3. تحيز صامت ضد شريحة جغرافية أو ديموغرافية** | تفوق متوسط `F1` العام بينما ينخفض الاستدعاء `TPR` بنسبة `8%` لشريحة فرعية | الاكتفاء بمقياس إجمالي واحد دون تفكيك الأداء على المجموعات الفرعية | فرض `max_subgroup_tpr_gap <= 0.05` في بوابة `drift_and_fairness_parity` |
| **4. قبول ملف أوزان `pickle` غير موقّع في مسار الطوارئ** | ارتفاع خطر تنفيذ شيفرة عن بُعد (`RCE`) وتعذر إثبات منشأ النموذج | عدم ربط بوابة الإطلاق بالتحقق من صيغة `safetensors/ONNX` و`SHA-256` و`SLSA` | حظر `pickle` والملفات غير الموقعة آلياً برمز الخروج `1` في `release_gate_auditor.py` |

---

## التطبيق العملي (`worksheet.md` + `Policy-as-Code CLI`)

```bash
# 1. تشغيل التدقيق التوضيحي على حزم دراسة الحالة الثلاث (v4.2 / v4.3 / v4.4)
PYTHONDONTWRITEBYTECODE=1 python3 examples/release_gate_auditor.py

# 2. تشغيل الأداة على حزمة محددة وفحص رمز الخروج (0 أو 1 أو 2)
PYTHONDONTWRITEBYTECODE=1 python3 examples/release_gate_auditor.py --bundle examples/artifacts/rc_cab_review_v4_3.json ; echo "exit_code=$?"

# 3. تشغيل بوابة إثبات البناء (8 اختبارات حتمية)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_release_gate_checkpoint.py
```

بعد تشغيل الأداة، استكمل كافة الجداول الفارغة وقرار `CAB` في ورقة العمل [`worksheet.md`](worksheet.md) وأكمل مهام [`assignment.md`](assignment.md).

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع تنظيمية ومعيارية رسمية
- [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية (`PDPL`)](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) — الإطار الوطني السعودي لحوكمة الذكاء الاصطناعي وحماية البيانات الشخصية.
- [European Commission — EU AI Act Regulatory Framework](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai) — تصنيف المخاطر والتزامات الشفافية والرقابة البشرية على الأنظمة عالية المخاطر.
- [NIST — AI Risk Management Framework (`AI RMF`)](https://www.nist.gov/itl/ai-risk-management-framework) — إطار `Govern · Map · Measure · Manage` لبناء ضوابط المخاطر والقياس الكمي.
- [Hugging Face Docs — Model Cards (`بطاقة النموذج`)](https://huggingface.co/docs/hub/en/model-cards) — هيكل توثيق بطاقة النموذج والقيود خارج النطاق والمقاييس.
- [Google Research — The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) — معيار قياس جاهزية أنظمة التعلّم الآلي للإنتاج.

### شروحات مرئية منتقاة (YouTube)
- [IBM Technology — What is Responsible AI? A Guide to AI Governance](https://www.youtube.com/watch?v=yh-3WU1FKrk) *(EN)* — مبادئ حوكمة الذكاء الاصطناعي والمساءلة والشفافية وبوابات الإطلاق المؤسسية.
- [Smart Universe — The AI Governance Toolbox: EU AI Act, NIST AI RMF, ISO 42001](https://www.youtube.com/watch?v=2LVUjFeudxU) *(EN)* — ربط عملي بين قانون الذكاء الاصطناعي الأوروبي وإطار `NIST AI RMF` ومعيار `ISO/IEC 42001`.

[المحطة السابقة: تحسين التكلفة والأداء](../18-cost-and-performance-optimization/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [مشروع المستوى: منصة قابلة للتوسع لتقديم النماذج](../project-scalable-model-serving-platform/README.md)
