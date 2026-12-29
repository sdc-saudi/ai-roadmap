# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | إدارة إصدارات البيانات والنماذج (`Data & Model Versioning`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من محرك تخزين معنون بالمحتوى على القرص متوافق مع بنية `DVC` (`files/md5/<ab>/<rest>` + مؤشرات `.dvc` بصيغة `YAML` عبر `PyYAML`)، مع تسلسل أوزان `NumPy` بصيغة `safetensors`، والتدقيق السكوني لتعليمات `pickle` الخطرة دون تنفيذها، وتثبيت بصمات إيداع `Hugging Face Hub` المكونة من `40` خانة.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_versioning_checkpoint.py`](tests/test_versioning_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تفريع القرص الثنائي وإزالة التكرار** | `files/md5/<ab>/<rest>` + `1` ملف للمحتوى المتطابق | التحقق من موقع الكتلة الفعلي على القرص وعدم تكرار البيانات غير المعدلة |
| **ملفات `.dvc` بصيغة `YAML` وكشف التلاعب** | تطابق `MD5` + `SHA-256` ورفض قلب البتات | قراءة ملف `.dvc` عبر `PyYAML` واكتشاف أي تعديل ببايت واحد داخل الكتلة المخزنة |
| **تثبيت بصمة `Hugging Face Hub`** | قبول `40` خانة سداسية ورفض `main`/`latest`/الوسوم | رفض المراجع القابلة للتغيير والتحقق من صيغة `org/repo` |
| **تسلسل أوزان `safetensors` وترويسته** | تطابق عددي ونوعي تام + قراءة ترويسة `JSON` | حفظ وتحميل `safetensors.numpy` ومطابقة `__metadata__` والأبعاد والأنواع |
| **التدقيق السكوني لمخاطر `pickle`** | اكتشاف `REDUCE` و`STACK_GLOBAL` دون تنفيذ | فحص تدفق `pickle` عبر `pickletools.genops` دون استدعاء `pickle.loads` إطلاقاً |
| **عدم قابلية تعديل الوسوم وتتبّع النسب** | منع استبدال وسم سابق + مقارنة `diff_manifests` | كشف الملفات المضافة والمعدلة وغير المتغيرة وتغير أعمدة المخطط وسلسلة الآباء |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — تتبع بنية ذاكرة `DVC` وكشف التلاعب (10 دقائق)
راجع صنف `DiskContentVersionStore` في [`examples/content_version_store.py`](examples/content_version_store.py) وتأكد من آلية بناء مسار `files/md5/<ab>/<rest>` وسبب التحقق من كل من `MD5` و`SHA-256` معاً داخل `verify_dvc_integrity()`.

### المهمة 2 — مقارنة `safetensors` مقابل تدقيق `pickletools` (10 دقائق)
شغّل [`examples/content_version_store.py`](examples/content_version_store.py) وتأمل قراءة ترويسة `safetensors` عبر `struct.unpack("<Q", ...)` مقارنةً بقائمة التعليمات الخطرة (`STACK_GLOBAL` و`REDUCE`) التي يكشفها `inspect_pickle_risk_opcodes()`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (15 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` (`audit_version_integrity_challenge`):
1. أنشئ مخزن `DiskContentVersionStore` داخل `tempfile.TemporaryDirectory()` والتزم بإصدار `v1.0.0` ببصمة `Hugging Face` مثبتة من `40` خانة ووزن `float32` في `safetensors`.
2. تحقق من سلامة جميع مؤشرات `.dvc` في البيان، ثم عدّل بايتاً واحداً داخل كتلة البيانات على القرص وتأكد من التقاط `ValueError` من `verify_dvc_integrity()`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/content_version_store.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_versioning_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 08

- [ ] استيعاب التخزين المعنون بالمحتوى (`files/md5/<ab>/<rest>`) وملفات `.dvc` بصيغة `YAML` وإزالة التكرار.
- [ ] التحقق من أمان `safetensors` ومخاطر `__reduce__` في `pickle` وأهمية تثبيت بصمة `40` خانة في `Hugging Face Hub`.
- [ ] اجتياز جميع `14` اختباراً في [`tests/test_versioning_checkpoint.py`](tests/test_versioning_checkpoint.py) وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
