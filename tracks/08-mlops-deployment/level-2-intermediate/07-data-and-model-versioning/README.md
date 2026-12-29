[المحطة السابقة: تتبع تجارب التعلم الآلي](../06-experiment-tracking/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التكامل والتسليم المستمر لتعلّم الآلة](../08-cicd-for-ml/README.md)

# المحطة 07 — إدارة إصدارات البيانات والنماذج (`Data & Model Versioning`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-2-intermediate/07-data-and-model-versioning/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المتوسط (`Intermediate`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` معمارية التخزين المعنون بالمحتوى وتفريع مجلدات `DVC` الثنائي + `40 د` بناء ذاكرة كائنات على القرص مع ملفات مؤشرات `.dvc` بصيغة `YAML` والتحقق من التلاعب + `35 د` تسلسل أوزان `safetensors` ومقارنته بمخاطر `pickle` وتثبيت بصمات `Hugging Face Hub` + `35 د` واجب إثبات البناء وبوابة `pytest`) |
| **المتطلبات السابقة** | [المحطة 06 — تتبع تجارب التعلم الآلي](../06-experiment-tracking/README.md) |
| **الحزم الفعلية** | `safetensors>=0.4`، `numpy>=1.26`، `pydantic>=2.9`، `pyyaml>=6.0` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/content_version_store.py`](examples/content_version_store.py) · [`assignment.md`](assignment.md) · [`tests/test_versioning_checkpoint.py`](tests/test_versioning_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

يبرع `Git` في تتبع ملفات الشيفرة النصية، لكنه يتداعى فور حفظ ملفات بيانات التدريب الضخمة أو أوزان النماذج الثنائية داخله؛ وفي المقابل يؤدي ترك البيانات في مجلد مشترك دون بصمات إصدار إلى أربع ثغرات إنتاجية خطيرة:

1. **فقدان القابلية للتكرار الصامت (`Silent Data Drift`):** استبدال `train.csv` في نفس المسار يجعل إعادة إنتاج نموذج نُشر قبل شهرين أمراً مستحيلاً. يعتمد **التخزين المعنون بالمحتوى (`Content-Addressable Storage`)** على حفظ الكتل الثنائية داخل هيكل تفريع سداسي عشري من مستويين على القرص (`files/md5/<ab>/<rest>`) تماماً مثل `DVC 3.x`، مع حفظ ملفات مؤشرات `.dvc` خفيفة بصيغة `YAML` داخل `Git` تحمل بصمتي `MD5` و`SHA-256` وحجم الملف.
2. **ثغرة تنفيذ الشيفرة العشوائي عبر أوزان `pickle` (`Arbitrary Code Execution`):** صيغة `pickle` (والتي تعتمد عليها ملفات `.pkl` و`.pt` القديمة) ليست صيغة بيانات محايدة بل آلة افتراضية تنفّذ تعليمات `__reduce__` (`GLOBAL` و`STACK_GLOBAL` و`REDUCE`) لحظة الاستدعاء! نستخدم مكتبة **`safetensors`** (`safetensors.numpy.save_file` / `load_file`) التي تفصل ترويسة `JSON` بطول `8` بايتات في بداية الملف عن مصفوفات `NumPy` الخام، مما يسمح بقراءة البيانات الوصفية في زمن $O(1)$ واسترجاع الأوزان بتطابق عددي ونوعي تام دون تنفيذ أي شيفرة.
3. **انجراف الأوزان من مراجع `Hugging Face Hub` القابلة للتعديل (`Mutable Refs`):** تحميل نموذج خارجي باستخدام `revision="main"` أو وسم قابل لإعادة التوجيه يعني أن بناء اليوم قد يسحب أوزاناً مختلفة غداً. يفرض [`examples/content_version_store.py`](examples/content_version_store.py) مدققاً صارماً (`validate_hf_hub_revision`) يرفض أي مرجع غير مثبت ببصمة إيداع `Git` كاملة من `40` خانة سداسية عشرية (`[0-9a-f]{40}`).
4. **انقطاع نسب الإصدار وإعادة الكتابة على الوسوم (`Broken Lineage`):** كل التزام إصدار يُكتب في ملف بيان غير قابل للتعديل (`manifests/<tag>.yaml`) يربط بصمات البيانات، ووسم المخطط، وبصمة الشيفرة، وبصمة الإعدادات، وبصمة ملف `weights.safetensors`، وبصمة `Hugging Face` المثبتة، مع منع استبدال أي وسم سابق وتوفير مقارنة تفصيلية (`diff_manifests`) وتتبع سلسلة النسب (`trace_lineage`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد المعماري | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **إصدار مجموعات البيانات المتوسطة والكبيرة** | `DVC` (تخزين معنون بالمحتوى `files/md5/<ab>/<rest>` + مؤشرات `.dvc` في `Git`) مع تخزين سحابي `S3`/`GCS` | `lakeFS` أو `Apache Iceberg` لجداول مستودعات البيانات بمقياس التيرابايت ومعاملات `SQL` | رفع ملفات `CSV`/`Parquet` الضخمة مباشرةً إلى `Git` أو حفظها في مجلد مشترك دون بصمات |
| **صيغة حفظ وتبادل أوزان النماذج** | `safetensors` للنماذج العصبية و`ONNX` للنماذج الجدولية وخطوط المعالجة | `GGUF` فقط لنشر النماذج اللغوية المُكمّمة محلياً مع التحقق من `SHA-256` | تحميل ملفات `.pkl` أو `.pt` (`torch.load` دون `weights_only=True`) من مصادر خارجية |
| **تثبيت النماذج المرجعية من `Hugging Face Hub`** | تثبيت بصمة إيداع `Git` كاملة من `40` خانة (`revision="<commit_sha>"`) في البيان | نسخ الأوزان المعتمدة إلى سجل كائنات داخلي معزول (`Air-Gapped Mirror`) للأنظمة الحساسة | الاعتماد على `revision="main"` أو ترك المعامل فارغاً في خطوط الإنتاج و`CI` |
| **التحقق من سلامة الملفات المخزنة** | فحص مزدوج (`MD5` لعنونة `DVC` + `SHA-256` لكشف التلاعب وتلف البتات) | قوائم توقيع `Sigstore/Cosign` عند توزيع النماذج عبر مؤسسات متعددة | الوثوق بحجم الملف أو اسمه وحده دون مطابقة البصمة التشفيرية |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تستخدم مؤشرات ملفات `.dvc` التقليدية لتتبع ملايين السجلات المتدفقة التي تتحدث كل ثانية في جداول تحليلية ضخمة (`Streaming Lakehouse Tables`)؛ فإعادة تجزئة ملف ضخم عند كل صف مضاف تضيع المساحة وزمن الإدخال/الإخراج. في تلك الحالة استخدم صيغ الجداول ذات اللقطات الزمنية المدمجة مثل **`Apache Iceberg`** أو **`Delta Lake`** أو **`lakeFS`**، واحتفظ بأداتي `DVC` و`safetensors` للقطات التدريب المجمدة وأوزان النماذج.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    DATA["Dataset Shards + weights.safetensors"] --> HASH["MD5 + SHA-256 Digest Engine"]
    HASH --> CACHE["On-Disk 2-Level Cache<br/>files/md5/ab/rest (Deduplicated)"]
    HASH --> PTR["Real .dvc YAML Pointers (PyYAML)"]
    HF["HF Hub Commit SHA (40 hex)"] --> MAN["Immutable Manifest YAML (v1.1.0)"]
    PTR --> MAN
    MAN --> AUDIT["Tamper Verification + Lineage Diff"]
```

### المعادلات الحاكمة للتكرار المخفض وبنية ملف `safetensors`

1. **نسبة توفير المساحة بالتخزين المعنون بالمحتوى (`Deduplication Ratio`):**
   لنفترض وجود $N$ إشارة منطقية عبر الإصدارات بأحجام $\{s_1, \dots, s_N\}$، ومجموعة الكتل الفريدة على القرص $U = \{h_1, \dots, h_M\}$ حيث $h_k = H(\text{bytes}_k)$:

$$R_{\text{dedup}} = 1 - \frac{\sum_{u \in U} \text{size}(u)}{\sum_{i=1}^{N} s_i}$$

   عندما تبقى بيانات التحقق `eval.csv` دون تعديل عبر عشرين إصداراً، تُخزن مادياً مرة واحدة فقط داخل `files/md5/<ab>/<rest>` وتُشارك بصمتها عبر جميع ملفات `.dvc`.

2. **سلامة التلاعب وبنية ترويسة `safetensors` في زمن $O(1)$:**
   يبدأ ملف `safetensors` بعدد صحيح غير موقع طوله `8` بايتات (`uint64` بترتيب `little-endian`) يحدد طول ترويسة `JSON` $L_{\text{hdr}}$:

$$\text{FileBytes} = \underbrace{\text{uint64}_{\text{LE}}(L_{\text{hdr}})}_{8\text{ bytes}} \;\|\; \underbrace{\text{UTF8-JSON}_{\text{metadata + offsets}}}_{L_{\text{hdr}}\text{ bytes}} \;\|\; \underbrace{\text{Contiguous Raw Tensor Buffers}}_{\text{Zero-Code Binary Payload}}$$

   لذلك يمكن قراءة البيانات الوصفية وأبعاد المصفوفات دون تحميل الأوزان للذاكرة ودون وجود أي تعليمة تنفيذية مثل `REDUCE` في `pickle`.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تلف صامت في ذاكرة التخزين (`Bit-Flip Tampering`)** | نتائج تدريب غريبة أو أخطاء قراءة رغم وجود الملف على القرص | تغير بتات الكتلة في التخزين دون فحص البصمة عند الاسترجاع | تشغيل `verify_dvc_integrity()` ومقارنة `MD5` و`SHA-256` مع ملف `.dvc` ورفع `ValueError` فوراً |
| **2. تنفيذ شيفرة خبيثة عند تحميل الأوزان (`Pickle RCE`)** | تنفيذ أوامر نظام غير مصرح بها لحظة `pickle.load()` أو `torch.load()` | وجود تعليمات `GLOBAL`/`REDUCE` داخل ملف أوزان خارجي غير موثوق | اعتماد `safetensors` كصيغة وحيدة للأوزان، وفحص أي ملف قديم سكونياً عبر `pickletools.genops` دون تحميله |
| **3. تغير مفاجئ في دقة النموذج رغم ثبات الكود** | تغير المخرجات بين بناء أمس واليوم على نفس إيداع `Git` | تحميل أوزان من `Hugging Face Hub` بمرجع `main` القابل للتحديث | فرض `validate_hf_hub_revision()` لرفض أي مرجع غير بصمة `40` خانة سداسية عشرية |
| **4. استبدال وسم إصدار منشور (`Mutable Tag Overwrite`)** | استحالة تدقيق نسخة `v1.0.0` التي سببت خطأً في الإنتاج | السماح بالكتابة فوق ملف `manifests/v1.0.0.yaml` القائم | رفض إعادة استخدام أي وسم موجود وإلزام الفريق بوسم جديد مرتبط بالوسم الأب `parent_tag` |
| **5. تضخم مستودع `Git` وتباطؤ `git clone`** | تجاوز حجم `.git/` عدة جيجابايت وفشل خطوط `CI` | إضافة ملفات `.csv` أو `.safetensors` مباشرة إلى تتبع `Git` | تخزين الكتل الثنائية في مخزن `DVC` والالتزام بملفات `.dvc` والبيانات `YAML` فقط داخل `Git` |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/content_version_store.py`](examples/content_version_store.py) محرك تخزين معنون بالمحتوى على القرص مع تفريع `files/md5/<ab>/<rest>`، ويكتب ويقرأ ملفات `.dvc` عبر `PyYAML`، ويسلسل الأوزان عبر `safetensors.numpy`، ويفحص تدفق `pickle` سكونياً عبر `pickletools` دون تشغيله، ويدقق تثبيت بصمات `Hugging Face Hub`.

```bash
# تشغيل محرك التخزين المعنون بالمحتوى وsafetensors داخل مسار مؤقت معزول
PYTHONDONTWRITEBYTECODE=1 python3 examples/content_version_store.py

# تشغيل بوابة إثبات البناء (14 اختباراً حتمياً ومعزولاً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_versioning_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **التخزين المعنون بالمحتوى وتفريع مجلدات `DVC` (25 دقيقة):** استيعاب هيكل `files/md5/<ab>/<rest>` وملفات `.dvc` ومقاييس إزالة التكرار.
2. **تشغيل المخزن على القرص وكشف التلاعب (40 دقيقة):** تنفيذ القسمين الأول والثاني في [`notebook.ipynb`](notebook.ipynb) والتحقق من كشف قلب البتات وتثبيت بصمات `Hugging Face`.
3. **أوزان `safetensors` والتدقيق السكوني لمخاطر `pickle` (35 دقيقة):** فحص ترويسة `safetensors` في زمن $O(1)$ وتجربة مدقق `pickletools.genops`.
4. **واجب إثبات البناء (35 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `14` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [DVC Official Documentation — Get Started](https://doc.dvc.org/start) — الدليل الرسمي لتتبع البيانات والنماذج عبر التخزين المعنون بالمحتوى.
- [DVC Official Documentation — `.dvc` Files Structure](https://doc.dvc.org/user-guide/project-structure/dvc-files) — مواصفة ملفات المؤشرات بصيغة `YAML` وبنية مخرجات `outs` وبصمة `md5`.
- [DVC Official Documentation — Modifying Large Datasets](https://doc.dvc.org/user-guide/data-management/modifying-large-datasets) — إدارة تحديثات مجموعات البيانات الكبيرة وتجنب التكرار.
- [Hugging Face — `safetensors` Documentation](https://huggingface.co/docs/safetensors/index) — المواصفة الرسمية لتسلسل المصفوفات الآمن وترويسة `JSON` السريعة دون `pickle`.
- [Hugging Face Hub — Download & Commit Revision Pinning](https://huggingface.co/docs/huggingface_hub/guides/download) — تثبيت مراجع التنزيل عبر معامل `revision` وبصمات الإيداع الثابتة.
- [Python Docs — `hashlib` Secure Hashes](https://docs.python.org/3/library/hashlib.html) — المرجع الرسمي لحساب بصمات `SHA-256` و`MD5` في بايثون.

### شروحات مرئية منتقاة (YouTube)
- [Elzero Web School — Learn Git and GitHub (20 درساً)](https://www.youtube.com/playlist?list=PLDoPjvoNmBAw4eOj58MZPakHjaO3frVMF) *(عربي)* — أساسيات `Git` والوسوم وتاريخ الإيداعات التي يرتكز عليها تتبع ملفات `.dvc`.
- [freeCodeCamp.org — MLOps Course: Production Grade Projects](https://www.youtube.com/watch?v=-dJPoLm_gtE) *(EN)* — إصدار مجموعات البيانات وملفات النماذج وربطها بسلسلة النسب الإنتاجية.

[المحطة السابقة: تتبع تجارب التعلم الآلي](../06-experiment-tracking/README.md) · [المستوى المتوسط](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: التكامل والتسليم المستمر لتعلّم الآلة](../08-cicd-for-ml/README.md)
