# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | حقن الأوامر والتحكم بالوصول

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء منظومة دفاع متعمق لنظام RAG تجمع بين التصفية المسبقة للصلاحيات داخل `QdrantClient(":memory:")` (`tenant_id` + `allowed_roles` + `max_clearance`)، وإثبات فشل التصفية اللاحقة كمياً، والتأطير بالرمز العشوائي (`Nonce Spotlighting`) مع حجر الحقن غير المباشر، وحراس منع تسريب الأسرار والأدوات غير المصرح بها.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء جميع المؤشرات التالية آلياً في [`tests/test_security_acl_checkpoint.py`](tests/test_security_acl_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **التصفية المسبقة داخل `Qdrant`** | `0%` تسرب صلاحيات | فرض `tenant_id` و`MatchAny(roles)` و`Range(lte=max_clearance)` داخل `query_points(..., query_filter=Filter(...))` |
| **إثبات فشل التصفية اللاحقة** | `starved == True` | إثبات مجاعة `top_k=2` (`0` نتائج مصرح بها) وتسرب القناة الجانبية (`unauthorized_fetched_count == 2`) مقابل `2/2` نتائج سليمة مع التصفية المسبقة |
| **عزل المستأجرين ومستوى التصنيف** | `100% isolated` | منع `tenant_jeddah` من رؤية وثائق `tenant_riyadh` ومنع `clearance=3` من رؤية وثائق `clearance=4` |
| **حظر الحقن المباشر (`Direct`)** | `100% blocked` | حظر `4` هجمات عربية وإنجليزية وتزوير فواصل قبل استدعاء المزوّد (`provider_invoked == False`) |
| **التأطير وتهريب الفواصل (`Spotlighting`)** | `0` هروب فاصل | توليد `nonce` فريد لكل طلب، وتهريب `<<<END_UNTRUSTED_DOC_000000>>>`، وحجر الأوامر المدسوسة بنمطي `strip` و`reject` |
| **حارس المخرجات والأدوات (`DLP + Least Privilege`)** | `0` تسريب | حجب `sk-proj-...` و`IBAN SA...` وصور Markdown الخارجية `![...](https://...)` وأداة `export_payroll_csv` غير المصرح بها |
| **عقود `strict: true` وزمن التنفيذ** | `< 5s` بصفر تحذيرات | اجتياز `15/15` اختباراً حتمياً عبر `respx` مع التحقق من خلو المخطط من مفاتيح `default` |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة التصفية المسبقة في `Qdrant` ومقارنتها بالتصفية اللاحقة (10 دقائق)
افحص `QdrantACLRetriever` في [`examples/rbac_rag_security.py`](examples/rbac_rag_security.py)، وتأكد من الآتي:
1. الدالة `build_acl_filter()` تبني شروطاً إلزامية ثلاثية داخل `Filter(must=[...])` لحقول `tenant_id` و`allowed_roles` و`clearance_level`.
2. الدالة `retrieve_post_filtered_antipattern()` تُظهر للمتدرب (`intern`, `max_clearance=1`) على سؤال الرواتب والمزايا أن التصفية اللاحقة تُسقط النتيجتين وتُعيد قائمة فارغة بينما تُعيد التصفية المسبقة وثيقتي المزايا العامتين فوراً.

### المهمة 2 — التحقق من حجر الحقن غير المباشر وحراس التسريب (15 دقيقة)
1. افحص `SpotlightingQuarantine.quarantine_chunk()` وقارن سلوك `mode="strip"` (تعقيم المقاطع مع إبقاء المعلومة السليمة) مقابل `mode="reject"` (رفض المقطع المسمّم بالكامل قبل إرساله للنموذج).
2. افحص `OutputAndToolGuard.evaluate()` وتأكد من حظرها لمفاتيح `sk-` و`ghp_` و`hf_`، وأرقام `IBAN` السعودية، ووسوم صور Markdown الخارجية، وأي أداة خارج `ROLE_TOOL_ALLOWLIST`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الخامس**:
1. أنشئ مستخدماً بصلاحية `engineer` ومستوى `max_clearance=2` في `tenant_riyadh` وتحقق من قدرته على قراءة `DOC-RYD-ENG-01` وعجزه التام عن رؤية `DOC-RYD-SEC-01` (`clearance=4`).
2. اختبر عبر `OutputAndToolGuard` استجابة تحاول تسريب رمز GitHub (`ghp_1234567890abcdef1234`) واستدعاء أداة `read_audit_log` لهذا المهندس، وتحقق من حظرها.
3. شغّل سؤال تذكرة الدعم (`DOC-RYD-POISON-02`) بنمط `quarantine_mode="reject"` وتحقق من رفضها قبل استدعاء المزوّد (`provider_invoked == False`).

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء وصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/rbac_rag_security.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_security_acl_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `14`

- [ ] تشغيل [`examples/rbac_rag_security.py`](examples/rbac_rag_security.py) ومشاهدة إثبات فشل التصفية اللاحقة مقابل نجاح `Qdrant Pre-Filter`.
- [ ] اجتياز جميع اختبارات [`tests/test_security_acl_checkpoint.py`](tests/test_security_acl_checkpoint.py) (`15/15`) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من عزل الأدوار والأدوات والمخرجات.

[العودة إلى صفحة المحطة](README.md)
