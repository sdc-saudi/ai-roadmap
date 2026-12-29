[المحطة السابقة: الأمن وإدارة الأسرار وهويات التشغيل](../14-security-and-secrets-management/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: محركات استدلال النماذج اللغوية وتقديمها (vLLM وSGLang)](../15a-llm-inference-engines-and-serving/README.md)

# المحطة 14b — أمن سلسلة إمداد الذكاء الاصطناعي والنماذج (`AI Supply Chain & Model Security`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/14b-ai-supply-chain-and-model-security/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتقدم (`Advanced`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + مختبر فحص شيفرات `pickle` الساكن ومقارنتها مع `safetensors` وبوابة `CycloneDX/Trivy` وتوثيق المنشأ `SLSA` وتدقيق خروج `Kubernetes` |
| **الوقت الواقعي** | **150 دقيقة** (`25 د` سطح هجوم سلسلة إمداد الذكاء الاصطناعي والتوصية الافتراضية لأواخر 2026 + `40 د` التحليل الساكن لتعليمات `pickletools.genops` بلا تنفيذ مقابل صيغة `safetensors` وتدقيق ترويسة `JSON` في $O(1)$ + `45 د` بوابة `CycloneDX SBOM` وتقارير `Trivy` مع صلاحية إعفاءات `VEX` + `40 د` التوقيع التشفيري لمنشأ النموذج `SLSA` وتدقيق `NetworkPolicy` في `Kubernetes` وواجب إثبات البناء `pytest`) |
| **المتطلبات السابقة** | [المحطة 14 — الأمن وإدارة الأسرار وهويات التشغيل](../14-security-and-secrets-management/README.md) |
| **الحزم الفعلية** | `safetensors>=0.4`، `numpy>=1.26`، `pydantic>=2.9`، `pyyaml>=6.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/supply_chain_security.py`](examples/supply_chain_security.py) · [`assignment.md`](assignment.md) · [`tests/test_supply_chain_checkpoint.py`](tests/test_supply_chain_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في أنظمة الذكاء الاصطناعي الحديثة لا يأتي الاختراق غالباً من ثغرة في خادم الويب، بل عبر **سلسلة إمداد النموذج (`AI Supply Chain`)**: ملف أوزان `.pkl`/`.pt` خبيث ينفّذ شيفرة عن بُعد (`RCE`) فور استدعاء `pickle.loads()`، أو حزمة تبعية مثبّتة بنطاق مفتوح تحمل ثغرة `CRITICAL`، أو ملف أوزان عُدّل في مخزن الكائنات دون توقيع منشأ (`SLSA Provenance`)، أو حاوية استدلال مفتوحة الخروج على الإنترنت (`0.0.0.0/0`) تسمح بتسريب الأوزان والبيانات الحساسة.

يبني [`examples/supply_chain_security.py`](examples/supply_chain_security.py) **أربع بوابات أمنية حقيقية** تعمل بالكامل دون تنفيذ أي بايتات غير موثوقة:

1. **الفاحص الساكن لتعليمات `pickle` مقابل `safetensors` (`scan_pickle_bytes` & `save_and_audit_safetensors`):** يقرأ تدفق البايتات عبر **`pickletools.genops`** دون أي استدعاء لدالة `pickle.loads()` إطلاقاً، فيرصد التعليمات الخطرة (`GLOBAL`، `STACK_GLOBAL`، `REDUCE`، `BUILD`، `INST`، `OBJ`، `NEWOBJ`، `NEWOBJ_EX`) والاستدعاءات الخبيثة مثل `os.system` و`subprocess.Popen` و`builtins.eval`؛ ويقارن ذلك عملياً مع **`safetensors`** (`safetensors.numpy.save_file` / `load_file`) مع **تدقيق ترويسة `JSON` بتعقيد $O(1)$** من أول `8` بايتات فقط — صفر شيفرة قابلة للتنفيذ.
2. **بوابة قائمة المواد `CycloneDX SBOM` وثغرات `Trivy` مع إعفاءات `VEX` (`evaluate_sbom_and_cve_gate`):** تفرض `CRITICAL = 0`، وميزانية `HIGH` محددة، وتثبيتاً صارماً لجميع الإصدارات، وتتحقق من تاريخ انتهاء إعفاءات `VEX` عبر ساعة قابلة للحقن بحيث يفشل البناء تلقائياً فور انتهاء الإعفاء.
3. **التوقيع التشفيري لمنشأ النموذج على نمط `Sigstore / Cosign` و`SLSA` (`sign_model_provenance` & `verify_model_provenance`):** يحسب بصمة `SHA-256` القياسية لملف `.safetensors` الفعلي على القرص، ويتحقق بتوقيت ثابت (`hmac.compare_digest`) من توقيع بيان المنشأ (`builder_id`، `source_commit_sha` المكون من `40` محرفاً سداسياً، ومستوى `SLSA`) مما يكشف فوراً أي تعديل ولو لبايت واحد في الأوزان.
4. **مدقق سياسات خروج الشبكة في `Kubernetes` (`audit_k8s_egress_network_policy` عبر `PyYAML`):** يحلل مستندات `NetworkPolicy` (`networking.k8s.io/v1`) ويرفض أي قاعدة خروج مفتوحة على `0.0.0.0/0` أو `::/0` أو قاعدة فارغة `{}`، بينما يجيز قوائم السماح الضيقة (`DNS` + نطاق السجل الداخلي `10.20.0.0/16:443`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد الأمني | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **صيغة حفظ أوزان النماذج** | **`safetensors`** (للشبكات العصبية) أو **`ONNX`** (لنماذج `scikit-learn` و`PyTorch` المستدلة) | `GGUF` للنماذج اللغوية المكمّمة محلياً مع التحقق من بصمة `SHA-256` | استدعاء `pickle.load` أو `torch.load(..., weights_only=False)` على ملف خارجي |
| **جرد التبعيات وفحص الثغرات** | **`CycloneDX SBOM`** + **`Trivy`** في خط `CI` مع `CRITICAL=0` وإعفاءات `VEX` مؤرخة | **`SPDX`** مع `Grype` في المنظمات المرتبطة بمعيار `ISO/IEC 5962` | نشر حاويات بلا `SBOM` أو ترك إصدارات مفتوحة (`>=` أو `latest`) في الإنتاج |
| **توثيق المنشأ والتوقيع** | **`Sigstore / Cosign`** بلا مفاتيح ثابتة (مربوط بهوية `OIDC`) + إثبات **`SLSA Level 2+`** | مفاتيح `KMS / HSM` داخلية في البيئات المعزولة تماماً عن الإنترنت (`Air-Gapped`) | الاعتماد على اسم الملف أو رقم الإصدار في السجل دون فحص `SHA-256` والتوقيع |
| **عزل الشبكة لخدمات الاستدلال** | سياسة خروج افتراضي مرفوض (`Default-Deny Egress`) + قائمة سماح صريحة عبر `NetworkPolicy` | `Cilium NetworkPolicy` عند الحاجة لقواعد خروج حسب اسم النطاق (`FQDN`) | السماح بخروج غير مقيد `0.0.0.0/0` من حاويات الاستدلال |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تفرض توقيع `SLSA Level 3` الكامل وعزل `Kubernetes NetworkPolicy` على دفتر تجربة استكشافي شخصي محلي لم يُنشر بعد لأي مستخدم أو بيانات إنتاجية؛ في مرحلة الاستكشاف يكفيك الالتزام الحازم بصيغة **`safetensors` أو `ONNX`** وتجنب `pickle` تماماً. أما فور انتقال النموذج إلى مستودع مشترك أو بيئة سحابية تخدم عملاء فعليين، تصبح البوابات الأربع إلزاميةً في خط `CI/CD`.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    ART["Model Artifact<br/>.pkl vs .safetensors"] --> SCN["1. Static Gate<br/>pickletools.genops / O(1) Header"]
    SCN -- "RCE Opcode" --> REJ["Block Build"]
    SCN -- "Safe Weights" --> SBOM["2. CycloneDX + Trivy<br/>CRITICAL=0 + VEX Expiry"]
    SBOM --> SIG["3. Cosign / SLSA Verify<br/>SHA-256 + Builder + Commit"]
    SIG --> NET["4. K8s NetworkPolicy<br/>Deny 0.0.0.0/0 Egress"]
    NET --> PROD["Verified & Isolated Serving Pod"]
```

### المعادلات الحاكمة للتدقيق التشفيري وقياس ترويسة `safetensors` وبوابة الثغرات

1. **تعقيد تدقيق ترويسة `safetensors` مقارنةً بحجم الأوزان الكلي:**
   يخزن ملف `.safetensors` طول ترويسة `JSON` في أول `8` بايتات (`uint64 little-endian`)، لذلك يستغرق فحص الأسماء والأبعاد والأنواع $O(H)$ فقط (بضعة كيلوبايتات) مستقلاً عن حجم الأوزان $W$ الذي قد يتجاوز عشرات الجيجابايتات:

$$T_{\text{audit}}(\text{safetensors}) = O(8 + H) \ll O(W), \qquad \text{CodeExec}(\text{safetensors}) = \varnothing$$

2. **بوابة `SBOM` والثغرات مع صلاحية إعفاءات `VEX` عند الزمن $t_{\text{now}}$:**
   لا تُستثنى أي ثغرة $v \in \mathcal{V}$ إلا إذا امتلكت إعفاء `VEX` نشطاً ($t_{\text{now}} \le t_{\text{exp}}(v)$)، ويمر البناء فقط عند تحقق قيود `CRITICAL` و`HIGH` وتثبيت جميع الحزم:

$$\text{active\_crit} = \sum_{v \in \mathcal{V}_{\text{CRIT}}} \mathbb{I}\!\left[\neg\,\text{waived}(v, t_{\text{now}})\right] = 0, \qquad \text{active\_high} \le B_{\text{HIGH}}, \qquad \left|\mathcal{C}_{\text{unpinned}}\right| = 0$$

3. **تكامل بصمة الأوزان وتوقيع المنشأ (`Provenance Integrity`):**
   تُقبل الأوزان للنشر فقط عند تطابق بصمة القرص المحسوبة لحظياً مع البصمة الموقعة في شهادة `SLSA` وموثوقية المُنشئ:

$$\text{SHA256}(\text{file}) = h_{\text{att}} \;\land\; \text{HMAC\_Verify}(k_{\text{id}},\, \text{canonical}(\text{att}),\, \sigma) \;\land\; (\text{SLSA} \ge L_{\min})$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تنفيذ شيفرة خبيثة عند تحميل وزن خارجي (`Pickle RCE`)** | فتح اتصال عكسي أو تنفيذ أوامر نظام لحظة استدعاء `load()` | تمرير ملف `.pkl`/`.pt` غير موثوق إلى `pickle.loads()` أو `torch.load` | حظر `pickle` نهائياً واعتماد `safetensors` مع فحص `pickletools.genops` الساكن في بوابة الإدخال |
| **2. تسلل ثغرة `CRITICAL` عبر إعفاء `VEX` منتهي الصلاحية** | مرور إصدار ضعيف إلى الإنتاج رغم انتهاء مهلة الاستثناء المؤقت | تخزين قائمة `CVE` مستثناة بشكل دائم دون حقل `expires_at_ts` | تفعيل فحص انتهاء `VEXWaiver` في `evaluate_sbom_and_cve_gate()` ورفض البناء فور انتهاء المهلة |
| **3. تبديل ملف أوزان داخل مخزن الكائنات دون اكتشاف** | تغيّر مخرجات النموذج أو حقن باب خلفي بعد البناء | تحميل النموذج بالاسم فقط دون التحقق من `SHA-256` وتوقيع `SLSA` | فرض `verify_model_provenance()` قبل تهيئة جلسة الاستدلال |
| **4. كسر قابلية التكرار بسبب تبعية غير مثبّتة** | تغير سلوك خط الإنتاج فجأة بعد إعادة بناء الحاوية | وجود حزم بإصدار `>=` أو `latest` في قائمة المواد `SBOM` | تفعيل `require_pinned_versions=True` والاعتماد على ملفات قفل مثبّتة (`uv.lock`) |
| **5. تسريب بيانات من حاوية مخترقة إلى خادم خارجي** | خروج اتصالات شبكية غير مفسّرة من عنقود الاستدلال | غياب `NetworkPolicy` أو وجود قاعدة خروج مفتوحة `0.0.0.0/0` أو `{}` | تدقيق ملفات الشبكة عبر `audit_k8s_egress_network_policy()` وفرض قائمة سماح ضيقة |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/supply_chain_security.py`](examples/supply_chain_security.py) البوابات الأربع داخل مسار مؤقت معزول: يفحص تدفق `pickle` سليم وآخر خبيثاً عبر `pickletools.genops` دون أي تنفيذ، يحفظ أوزان `NumPy` بصيغة `safetensors` ويدقق ترويستها في $O(1)$، يطبّق بوابة `CycloneDX + Trivy + VEX`، يوقّع ويتحقق من منشأ `SLSA` لملف `.safetensors`، ويدقق ملفين لسياسة خروج `Kubernetes` عبر `PyYAML`.

```bash
# 1. تشغيل مختبر أمن سلسلة إمداد الذكاء الاصطناعي محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/supply_chain_security.py

# 2. تشغيل بوابة إثبات البناء (12 اختباراً حتمياً ومعزولاً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_supply_chain_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **خريطة مخاطر سلسلة إمداد النماذج وتوصية أواخر 2026 (25 دقيقة):** استيعاب خطورة `pickle` وأهمية `safetensors` و`SBOM` و`SLSA`.
2. **التحليل الساكن لتعليمات `pickletools.genops` ومقارنة `safetensors` في [`notebook.ipynb`](notebook.ipynb) (40 دقيقة):** فحص البايتات الخبيثة بلا تنفيذ وتدقيق الترويسة في $O(1)$.
3. **بوابة `CycloneDX/Trivy/VEX` وتوثيق المنشأ `SLSA` و`NetworkPolicy` (45 دقيقة):** اختبار كشف تعديل بايت واحد وحظر `0.0.0.0/0` وانتهاء إعفاءات `VEX`.
4. **واجب إثبات البناء (40 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `12` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Hugging Face Official Docs — Safetensors](https://huggingface.co/docs/safetensors/en/index) — التوثيق الرسمي لصيغة `safetensors` الآمنة والسريعة ذات الترويسة القابلة للفحص في $O(1)$.
- [CycloneDX Official Specification Overview](https://cyclonedx.org/specification/overview/) — المعيار القياسي لقوائم مواد البرمجيات والذكاء الاصطناعي (`SBOM / ML-BOM`) وإعفاءات `VEX`.
- [Sigstore Official Docs — Cosign Signing Overview](https://docs.sigstore.dev/cosign/signing/overview/) — التوقيع التشفيري بلا مفاتيح ثابتة للحاويات ومخرجات النماذج.
- [SLSA Official Specification — Security Levels](https://slsa.dev/spec/v1.0/levels) — مستويات ضمان سلامة المنشأ وبناء المخرجات في خطوط `CI/CD`.
- [Trivy Official Documentation](https://trivy.dev/docs/latest/) — فحص الثغرات وتوليد تقارير `SBOM` للصور والتبعيات.
- [Kubernetes Official Docs — Network Policies](https://kubernetes.io/docs/concepts/services-networking/network-policies/) — تقييد حركة الدخول والخروج (`Egress`) لعزل حاويات الاستدلال.

### شروحات مرئية منتقاة (YouTube)
- [Ankit Wahane — Pickle vs SafeTensors vs GGUF: Secure & Efficient Model Saving Explained](https://www.youtube.com/watch?v=UUchaTGU7ZQ) *(EN)* — مقارنة تطبيقية بين ثغرات `pickle` وأمان `safetensors`.
- [OpenSSF — From Cosign to an Ecosystem: The Evolution of Sigstore](https://www.youtube.com/watch?v=hsHeZRFj5jc) *(EN)* — شرح معماري لتوقيع المخرجات والتحقق من سلسلة الإمداد عبر `Sigstore` و`Cosign`.

[المحطة السابقة: الأمن وإدارة الأسرار وهويات التشغيل](../14-security-and-secrets-management/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: محركات استدلال النماذج اللغوية وتقديمها (vLLM وSGLang)](../15a-llm-inference-engines-and-serving/README.md)
