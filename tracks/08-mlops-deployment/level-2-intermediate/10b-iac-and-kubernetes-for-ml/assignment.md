# الواجب العملي — البنية كشيفرة و`Kubernetes` لتعلّم الآلة (`IaC & Kubernetes for ML`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`)
> **الهدف:** التحقق من صلابة ملفات `Kubernetes` و`OpenTofu` وإضافة قاعدة تدقيق مخصصة تمنع تشغيل حاويات الاستدلال دون ربط `lifecycle.preStop` أو دون تعطيل `automountServiceAccountToken`.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1 — تشغيل المدقّق المرجعي على ملفات القرص:**
   تأكد من مرور الملفات المرجعية دون أي مخالفة (`passed: true`، صفر `findings`):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 examples/k8s_iac_policy_audit.py
   ```
2. **الخطوة 2 — اختبار مقاومة المدقّق للتخريب المتعمّد (`Mutation Checks`):**
   اطّلع على اختبارات التحوير في [`tests/test_k8s_iac_checkpoint.py`](tests/test_k8s_iac_checkpoint.py) التي تحقن أعطالاً حقيقية في الذاكرة (مثل `:latest`، وإزالة `nvidia.com/gpu`، وإزالة `/dev/shm`، وتفعيل `privileged: true`، وإزالة `PodDisruptionBudget`، ومخزن `S3` عام أو غير مشفّر، وصلاحية `IAM` مفتوحة `*`) وتأكد من اكتشاف كل عطل برمز قاعدة محدد (`K8S-*` / `IAC-*`).
3. **الخطوة 3 — تمرين التوسعة الهندسية:**
   أضف دالة مساعدة محلية أو قاعدة تدقيق إضافية تتحقق من:
   - وجود `automountServiceAccountToken: false` على مستوى `PodSpec` لتقليص مساحة الهجوم.
   - وجود `lifecycle.preStop` داخل الحاوية لتأمين نافذة انتشار تحديثات `EndpointSlice` قبل إغلاق الاتصال.
4. **الخطوة 4 — تشغيل بوابة اختبارات إثبات البناء:**
   ```bash
   PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_k8s_iac_checkpoint.py
   ```

---

## معايير القبول والتحقق الذاتي (`Self-Check`)

- [ ] ملف [`examples/k8s/ml-serving.yaml`](examples/k8s/ml-serving.yaml) يحلّل بنجاح عبر `yaml.safe_load_all` ويحتوي `Deployment` و`Service` و`PodDisruptionBudget` و`HorizontalPodAutoscaler`.
- [ ] ملفات [`examples/opentofu/`](examples/opentofu/main.tf) تعرّف مخزناً مشفّراً ومُصدَراً ومغلق الوصول العام، وهوية `OIDC` بأقل صلاحية، ومجموعة عقد `GPU` بوسم `nvidia.com/gpu`.
- [ ] المدقّق يرفض `:latest` وغياب حدود `GPU`/`CPU`/`Memory` وغياب `/dev/shm` والحاويات الجذرية/المتميزة وغياب `PDB` والمخازن غير المشفّرة أو العامة.
- [ ] اجتياز جميع `14` اختباراً في `pytest -v tests/test_k8s_iac_checkpoint.py`.

---

<details>
<summary>تلميح مساعد (افتحه عند الحاجة فقط)</summary>

- عند فحص ملفات `Kubernetes` متعددة المستندات استخدم دائماً `yaml.safe_load_all(...)` بدلاً من `yaml.safe_load(...)` لأن وجود فاصل `---` يرفع خطأ `ComposerError` في `safe_load`.
- تحقق من وجود `nvidia.com/gpu` في كلٍ من `resources.requests` و`resources.limits` معاً؛ إذ تشترط `Kubernetes` تطابق قيمتي الطلب والحد للموارد الموسّعة (`Extended Resources`).

</details>

---

[العودة إلى صفحة المحطة](README.md)
