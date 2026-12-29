[المحطة السابقة: مدخل إلى مخازن الخصائص](../13-feature-stores-overview/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أمن سلسلة إمداد الذكاء الاصطناعي والنماذج](../14b-ai-supply-chain-and-model-security/README.md)

# المحطة 14 — الأمن وإدارة الأسرار وهويات التشغيل (`Security, Secrets & OIDC Workload Identity`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/14-security-and-secrets-management/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتقدم (`Advanced`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + مختبر تنقيح السجلات وامتثال `PDPL` والتحقق من `OIDC` وتدوير المفاتيح المزدوج |
| **الوقت الواقعي** | **150 دقيقة** (`25 د` لماذا تفشل المفاتيح الثابتة ومرشح الإنتروبيا العشوائي في الإنتاج؟ التوصية الافتراضية لأواخر 2026 + `40 د` التنقيح البنيوي المتكرر للسجلات وامتثال نظام حماية البيانات الشخصية السعودي `PDPL` دون إتلاف معرّفات `OTel` والمسارات + `45 د` التحقق التشفيري من رموز `OIDC` بلا مفاتيح ثابتة وربط الفرع وسير العمل + `40 د` التدوير المزدوج بلا توقف وإلغاء المفاتيح المخترقة وواجب إثبات البناء `pytest`) |
| **المتطلبات السابقة** | [المحطة 13 — مدخل إلى مخازن الخصائص](../13-feature-stores-overview/README.md) |
| **الحزم الفعلية** | `pydantic>=2.9` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/secrets_and_oidc_guard.py`](examples/secrets_and_oidc_guard.py) · [`assignment.md`](assignment.md) · [`tests/test_secrets_oidc_checkpoint.py`](tests/test_secrets_oidc_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تتعرض خطوط `MLOps` وخدمات الاستدلال في الإنتاج لفشلين أمنيين متقابلين: **تسرب مفاتيح ثابتة أو بيانات شخصية سعودية (`PDPL`)** داخل سجلات `JSON` أو خطوط `CI/CD`، أو **تخريب السجلات التشغيلية عبر مرشحات إنتروبيا عشوائية (`shannon_entropy >= 3.5`)** تمسح مسارات النماذج مثل `/var/app/models/v1.onnx` ومعرّفات `UUID` ومعرّفات التتبع السداسية `OpenTelemetry` (`32-hex`) فتعمي فريق التشغيل أثناء الحوادث.

يبني [`examples/secrets_and_oidc_guard.py`](examples/secrets_and_oidc_guard.py) **ثلاث طبقات دفاعية إنتاجية** قابلة للاختبار الحتمي:

1. **التنقيح البنيوي المتكرر للسجلات وامتثال `PDPL` (`scrub_telemetry`):** يتنقل بشكل متكرر عبر القواميس والقوائم والصفوف (`tuple`) وسلاسل `JSON` المضمنة، فيحجب المفاتيح الحساسة وبادئات المفاتيح الموثّقة (`sk-proj-`، `sk-ant-`، `ghp_`، `github_pat_`، `hf_`، `AKIA`، رموز `Bearer JWT`، وروابط قواعد البيانات) إضافةً إلى **بيانات `PDPL` السعودية** (أرقام الجوال `+966`/`05`، الهوية الوطنية والإقامة `[12]\d{9}`، رقم الآيبان `SA`، والبريد الإلكتروني) بحدود آمنة ضد التداخل السداسي `(?<![A-Za-z0-9_])...(?![A-Za-z0-9_])` — مع الحفاظ الكامل على المسارات ومعرّفات `UUID` و`OTel Trace IDs` دون أي إنتروبيا عشوائية.
2. **مصادقة هويات التشغيل بلا مفاتيح ثابتة (`Keyless OIDC Verification`):** يتحقق تشفيرياً من توقيع `HMAC-SHA256` لرموز `JWT` بصيغة `OIDC` باستخدام مقارنة ثابتة الزمن (`hmac.compare_digest`) وساعة قابلة للحقن، ويرفض تلقائياً خوارزمية `alg: none`، والتوقيع المزور، والرموز منتهية الصلاحية، والجهة المُصدِرة غير الموثوقة (`iss`)، والجمهور الخاطئ (`aud`)، والفروع غير المثبّتة أو طلبات الدمج من مستودعات خارجية (`refs/pull/*/merge`).
3. **التدوير المزدوج بلا توقف (`DualKeySecretManager`):** يدير مفتاحاً نشطاً (`active_key_id`) ومفتاح مهلة سابقاً (`grace_key_id`) بالتوازي خلال نافذة التدوير، مع عدادات قياس تفصل استهلاك المفتاح النشط عن مفتاح المهلة، وقدرة إلغاء فورية (`revoke_key`) في حال الاشتباه باختراق المفتاح.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد الأمني | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **مصادقة خطوط `CI/CD` والسحابة** | **`OIDC` بلا مفاتيح ثابتة** (`GitHub Actions id-token: write` مع ربط `sub` بفرع `main` وسير عمل محدد) | `SPIFFE / SPIRE` لهويات أعباء العمل داخل عناقيد متعددة السحب | تخزين مفاتيح `AWS_SECRET_ACCESS_KEY` أو `Service Account JSON` ثابتة في المتغيرات |
| **إدارة وتدوير الأسرار الحية** | مخزن أسرار مدار (`AWS Secrets Manager` / `GCP Secret Manager` / `HashiCorp Vault`) مع تدوير مزدوج (`Active + Grace`) | `External Secrets Operator` لمزامنة الأسرار إلى `Kubernetes` دون كتابتها في `Git` | استبدال المفتاح دفعةً واحدة دون فترة مهلة مما يسقط الحاويات القديمة فوراً |
| **تنقيح السجلات وامتثال `PDPL`** | قواعد بنيوية دقيقة للمفاتيح الحساسة وبادئات الأسرار + حدود `PDPL` آمنة ضد المعرّفات السداسية | بوابة `OpenTelemetry Collector` مع معالج `redaction` مركزي قبل التخزين | استخدام مرشح `shannon_entropy >= 3.5` العشوائي الذي يطمس مسارات الملفات ومعرّفات `Trace ID` |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبنِ خادم مصادقة `JWT/OIDC` أو نظام تدوير مفاتيح مخصصاً من الصفر للعملاء الخارجيين إذا كانت البنية السحابية توفره أصلاً (`AWS IAM Roles for Service Accounts` أو `GCP Workload Identity Federation` أو `HashiCorp Vault`). استخدم أنماط هذه المحطة في **طبقة التحقق داخل خدماتك الداخلية وخطوط `CI` والتنقيح المسبق للسجلات**، واترك إصدار المفاتيح وتخزينها الجذري لمزود الهوية المدار.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    CI["CI Runner<br/>GitHub Actions OIDC JWT"] --> OIDC["1. verify_oidc_token()<br/>HMAC + iss/aud/ref/workflow"]
    OIDC -- "Denied (Fork/Expired)" --> BLK["403 Reject & Audit"]
    OIDC -- "Verified" --> ROT["2. DualKeySecretManager<br/>Active + Grace Window + Revoke"]
    ROT --> APP["ML Inference Service"]
    APP --> SCRUB["3. scrub_telemetry()<br/>Recursive JSON + PDPL (Zero Entropy)"]
    SCRUB --> LOG["Clean Logs & Preserved OTel Trace IDs"]
```

### المعادلات الحاكمة لصلاحية `OIDC` ونافذة التدوير المزدوج

1. **شرط صلاحية نافذة رمز `OIDC` مع هامش انحراف الساعة (`Clock Skew` $\delta_{\text{skew}}$):**
   يُقبل الرمز زمنياً فقط إذا وقع الوقت الحالي $t_{\text{now}}$ ضمن نافذة الإصدار والانتهاء مع سماحية الانحراف $\delta_{\text{skew}}$ وتحققت جميع قيود الهوية:

$$t_{\text{nbf}} - \delta_{\text{skew}} \le t_{\text{now}} \le t_{\text{exp}} + \delta_{\text{skew}}, \qquad \text{accept} \iff \text{sig\_ok} \land (\text{iss} \in \mathcal{I}) \land (\text{aud} = a^*) \land (\text{ref} \in \mathcal{R})$$

2. **منطق القبول المزدوج بلا توقف (`Zero-Downtime Dual-Key Window`):**
   عند لحظة التدوير $t_{\text{rot}}$ وبمدة مهلة $W_{\text{grace}}$، تظل الخدمة متاحةً دون انقطاع عبر قبول المفتاح النشط الجديد $k_{\text{new}}$ وقبول المفتاح السابق $k_{\text{old}}$ فقط ضمن نافذة المهلة قبل انتهائها أو إلغائه الفوري:

$$\text{valid}(k, t) = \mathbb{I}\!\left[k = k_{\text{active}}\right] \lor \Bigl(\mathbb{I}\!\left[k = k_{\text{grace}}\right] \land \mathbb{I}\!\left[t \le t_{\text{rot}} + W_{\text{grace}}\right]\Bigr)$$

3. **ضمان عدم التداخل السداسي في تنقيح `PDPL` (`Boundary-Safe Redaction`):**
   يُطابق معرّف الهوية الوطنية أو الجوال فقط عند غياب أي محرف ألفبائي رقمي قبله أو بعده، مما يضمن بقاء معرّفات `OTel` السداسية (`32-hex`) و`UUID` دون أي استبدال خاطئ (`False Positive Rate = 0` على المعرّفات القياسية).

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. طمس معرّفات `OTel` ومسارات النماذج في السجلات** | اختفاء `trace_id` وظهور `[REDACTED]` مكان `/var/app/models/v1.onnx` | تطبيق مرشح `shannon_entropy >= 3.5` عشوائياً على جميع السلاسل النصية | استبدال الإنتروبيا بقواعد `REDACTION_RULES` البنيوية وحدود المحارف الصارمة |
| **2. تسرب أسرار داخل سلسلة `JSON` مضمنة** | ظهور `ghp_` أو `sk-proj-` داخل حقل نصي يحمل حمولة `JSON` متداخلة | تنفيذ التنقيح على المستوى السطحي للقاموس دون فك وتنقيح سلاسل `JSON` المضمنة | استخدام `scrub_telemetry()` المتكررة التي تفك `JSON` المضمن وتعيد تسلسله منقحاً |
| **3. تسرّب بيانات هوية وجوال سعودية في سجلات الاستدلال** | مخالفة امتثال `PDPL` عند مراجعة سجلات الأخطاء | الاكتفاء بحجب مفاتيح `API` وإهمال أرقام الجوال `+966`/`05` والهوية والآيبان | تفعيل قواعد `PDPL` المدمجة مع حدود `(?<![A-Za-z0-9_])` الآمنة ضد التداخل السداسي |
| **4. سحب أسرار الإنتاج من طلب دمج خارجي (`Fork PR`)** | تنفيذ نشر غير مصرح به عبر رمز `OIDC` صالح التوقيع | التحقق من `iss` و`aud` فقط دون تقييد `ref` و`job_workflow_ref` | فرض `allowed_refs=("refs/heads/main",)` و`allowed_workflow_prefixes` في `OIDCPolicy` |
| **5. انقطاع الخدمة `401` أثناء تدوير مفاتيح `API`** | فشل جماعي للطلبات لعدة دقائق فور تحديث المفتاح | حذف المفتاح القديم فوراً قبل تحديث جميع النسخ العاملة | استخدام `DualKeySecretManager.rotate()` بنافذة مهلة ومراقبة هبوط `grace_hits` إلى الصفر |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/secrets_and_oidc_guard.py`](examples/secrets_and_oidc_guard.py) الطبقات الأمنية الثلاث بشكل حتمي بالكامل: ينقّح سجلاً متداخلاً يحتوي سلاسل `JSON` مضمنة وبيانات `PDPL` ومفاتيح `OpenAI`/`Anthropic`/`GitHub`/`HF`/`AWS`/`JWT` مع إثبات سلامة المسارات ومعرّفات `UUID` و`OTel`، ثم يختبر قبول رمز `OIDC` المثبّت ورفض رمز `Fork PR`، ثم يطبّق دورة تدوير مزدوج وإلغاء فوري باستخدام ساعة افتراضية.

```bash
# 1. تشغيل مختبر تنقيح السجلات وOIDC والتدوير المزدوج محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/secrets_and_oidc_guard.py

# 2. تشغيل بوابة إثبات البناء (13 اختباراً حتمياً في pytest)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_secrets_oidc_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **معمارية انعدام المفاتيح الثابتة وعيوب مرشح الإنتروبيا (25 دقيقة):** مقارنة `OIDC` بالمفاتيح الثابتة وفهم سبب فشل `shannon_entropy` في الإنتاج.
2. **التنقيح البنيوي المتكرر وامتثال `PDPL` في [`notebook.ipynb`](notebook.ipynb) (40 دقيقة):** اختبار حفظ `/var/app/models/v1.onnx` ومعرّفات `OTel` وتنقيح المفاتيح والهوية والجوال والآيبان.
3. **التحقق من `OIDC` وسياسات الفروع وسير العمل (45 دقيقة):** اختبار رفض `alg: none` والتوقيع المزور وانتهاء الصلاحية و`Fork PR`.
4. **التدوير المزدوج وواجب إثبات البناء (40 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `13` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [OWASP — Secrets Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html) — المرجع القياسي لتصميم دورة حياة الأسرار وتدويرها وتنقيح السجلات.
- [GitHub Actions Official Docs — Security Hardening with OpenID Connect (`OIDC`)](https://docs.github.com/en/actions/concepts/security/openid-connect) — مواصفات رموز `OIDC` وقيود `sub` و`aud` و`job_workflow_ref` للنشر بلا مفاتيح ثابتة.
- [HashiCorp Vault Official Documentation](https://developer.hashicorp.com/vault/docs) — مفاهيم الأسرار الديناميكية وسياسات التدوير والإلغاء الفوري.
- [SDAIA — Saudi Personal Data Protection Law (`PDPL`)](https://sdaia.gov.sa/en/SDAIA/about/Documents/Personal%20Data%20English%20V2-23April2023-%20Reviewed-.pdf) — الإطار التنظيمي السعودي لحماية البيانات الشخصية ومنع تسربها في السجلات.

### شروحات مرئية منتقاة (YouTube)
- [HashiCorp — Using OIDC With HashiCorp Vault and GitHub Actions](https://www.youtube.com/watch?v=lsWOx9bzAwY) *(EN)* — شرح عملي لتكوين مصادقة `OIDC` بلا مفاتيح ثابتة بين `GitHub Actions` و`Vault`.
- [TechWorld with Nana — HashiCorp Vault Tutorial for Beginners: What, Why and How](https://www.youtube.com/watch?v=klyAhaklGNU) *(EN)* — مدخل تطبيقي لإدارة الأسرار الديناميكية والتدوير الآمن في `DevSecOps`.

[المحطة السابقة: مدخل إلى مخازن الخصائص](../13-feature-stores-overview/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: أمن سلسلة إمداد الذكاء الاصطناعي والنماذج](../14b-ai-supply-chain-and-model-security/README.md)
