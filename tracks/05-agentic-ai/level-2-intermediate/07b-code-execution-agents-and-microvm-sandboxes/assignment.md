# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | وكلاء تنفيذ الشيفرة وصناديق العزل الدقيقة

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتوسط (`Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء وتشغيل وكيل تنفيذ شيفرة حقيقي (`smolagents.CodeAgent`) ثنائي الوضع (`DualModeCodeActModel` + `respx` VCR) ومقارنة كفاءته مع استدعاء أدوات JSON، ثم التحقق العملي من طبقات الدفاع الثلاث (`AST + LocalPythonExecutor`، `SubprocessSandboxRunner`، ومواصفات `Docker`/`Pyodide`/`Firecracker & E2B microVMs`).

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_codeact_sandbox_checkpoint.py`](tests/test_codeact_sandbox_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **كفاءة `smolagents.CodeAgent`** | `<= 2 LLM turns` (`83.3%` خفض) | حل تجميع الفواتير الثلاثية وتحويل العملة وفحص `SLA` في دورة واحدة (`3775.0 SAR`) مقابل `6` دورات JSON |
| **الطبقة 1: `LocalPythonExecutor` + `AST`** | حظر `100%` للهجمات | رفض `os` و`subprocess` و`socket` و`open` و`eval` و`__subclasses__` والسماح لوحدتي `math`/`statistics` |
| **الطبقة 2: عزل الأسرار والمهلة الزمنية** | `0` تسرب + `timed_out=True` | مسح `DUMMY_HOST_SECRET` بفضل `env={}` وقتل حلقة `while True` ضمن المهلة المحددة |
| **الطبقة 3: رايات `Docker` المقوّاة** | `8+` رايات أمنية إلزامية | وجود `--network=none` و`--read-only` و`--cap-drop=ALL` و`--pids-limit=64` و`--user=65534:65534` |
| **توصية طبقة العزل حسب نموذج التهديد** | `3 / 3` سيناريوهات | اختيار `microvm_firecracker_e2b` لتعدد المستأجرين و`pyodide_wasm` للمتصفح و`hardened_docker` للداخل |
| **زمن التشغيل دون اتصال** | `< 5s` | اجتياز جميع `12` اختباراً حتمياً عبر شريط `respx` VCR دون مفتاح API حي |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تدقيق مسار `smolagents.CodeAgent` وشريط VCR (10 دقائق)
افحص [`examples/codeact_sandbox_lab.py`](examples/codeact_sandbox_lab.py) و[`examples/fixtures/recorded_codeact_cassette.json`](examples/fixtures/recorded_codeact_cassette.json) وتأكد من:
1. كيف يحوّل `DualModeCodeActModel` رسائل `smolagents` إلى طلب `httpx` حقيقي ويستعيد `ChatMessage` مع `TokenUsage`.
2. كيف حقق سيناريو `codeact_invoice_aggregation` المجموع `3775.0 SAR` ومتوسط الكمون `322.0 ms` في دورة استنتاج واحدة مقابل `6` دورات في وكيل JSON المتسلسل.

### المهمة 2 — اختبار طبقات العزل الثلاث عملياً (10 دقائق)
شغّل [`examples/codeact_sandbox_lab.py`](examples/codeact_sandbox_lab.py) وراجع:
1. الفرق بين الحظر الساكن في `validate_code_ast()` والحظر الفعلي داخل `LocalPythonExecutor` (`InterpreterError`).
2. كيف يضمن `SubprocessSandboxRunner` عدم رؤية `DUMMY_HOST_SECRET` حتى عند تعطيل فحص `AST`، وكيف يقتل الحلقات اللانهائية دون تعليق العملية الأم.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`build_custom_sandbox_policy_challenge`):
1. أنشئ إعداد `DockerSandboxConfig` مخصصاً بحد ذاكرة `"128m"` وحد عمليات `pids_limit=32` و`cpus=0.25` وصدّر أوامر التشغيل لتشغيل شيفرة حسابية آمنة.
2. نفّذ شيفرة إحصائية تحسب الانحراف المعياري لقياسات الكمون عبر `SubprocessSandboxRunner(timeout_seconds=1.5)` وتحقق من عودة `status == "completed"`.
3. أثبت أن محاولة استيراد `socket` تُحظر في الطبقة الأولى (`SandboxPolicyViolation`) وأن `recommend_isolation_tier(untrusted_multi_tenant=True)` يرجع `microvm_firecracker_e2b`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/codeact_sandbox_lab.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_codeact_sandbox_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة التالية

- [ ] تشغيل [`examples/codeact_sandbox_lab.py`](examples/codeact_sandbox_lab.py) والتحقق من لافتة `MODE=OFFLINE_VCR_CASSETTE` ونتائج الطبقات الثلاث.
- [ ] اجتياز جميع `12` اختباراً في [`tests/test_codeact_sandbox_checkpoint.py`](tests/test_codeact_sandbox_checkpoint.py) بنسبة `100%`.
- [ ] إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والانتقال إلى [**المحطة 08 — الذاكرة والاسترجاع**](../08-memory-and-retrieval/README.md).

[العودة إلى صفحة المحطة](README.md)
