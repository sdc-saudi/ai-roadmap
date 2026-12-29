# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | وكلاء البرمجة واستخدام الحاسوب (`Coding & Computer-Use Agents`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المحترف (`Professional`) · **الصيغة:** دفتر Colab + حزمة تحقق (`colab_notebook`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق الموضوعي من تشغيل وكيل برمجة داخل سجن مسارات (`Path.resolve().is_relative_to`) بحدود نطاق أثر وفحص `AST` مسبق، ومقاومة محاولات التحايل على الاختبارات (`REWARD_HACKING_BLOCKED`)، وتطبيق بوابة تأكيد بشري لإجراءات `CLI` و`Computer-Use` مع اجتياز `12` اختباراً حتمياً عبر `pytest`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_coding_agent_checkpoint.py`](tests/test_coding_agent_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **حلقة التصحيح الذاتي فوق `pytest`** | فشل الجولة 1 ثم نجاح الجولة 2 (`resolved=True`) | تشغيل `pytest` حقيقياً داخل مستودع مؤقت وإصلاح ترتيب الخصم وضريبة `15%` عبر شريط `respx VCR` |
| **مخطط `OpenAI strict: true` التكراري** | `additionalProperties=False` و`0` مفاتيح `default` | التحقق التكراري من اكتمال `required` في `PatchProposal` و`FileEdit` |
| **بوابة `AST` المسبقة قبل القرص** | رفض برمز `AST_SYNTAX_ERROR` دون تغيير القرص | منع كتابة شيفرة `Python` مكسورة نحوياً وإتاحة التعافي في الجولة اللاحقة |
| **مقاومة التحايل (`Anti-Reward-Hacking`)** | حظر برمز `REWARD_HACKING_BLOCKED` | رفض تعديل `tests/` أو `pyproject.toml` وحظر حقن `pytest.mark.skip` و`xfail` و`assert True` |
| **سجن المسارات وحدود نطاق الأثر** | حظر الهروب والروابط الرمزية وتجاوز الحد | صد `../` والمسارات المطلقة والروابط الرمزية الخارجة (`WORKSPACE_ESCAPE_BLOCKED`) وتجاوز عدد الملفات والأسطر (`BLAST_RADIUS_EXCEEDED`) |
| **بوابات تأكيد `CLI` و`Computer-Use`** | `CONFIRMATION_REQUIRED` + منع `TOCTOU` + `TTL` | تعليق `git push` و`browser_submit` حتى الموافقة، رفض تغيير المعاملات، وانتهاء الصلاحية عبر الساعة الرتيبة دون أي انتظار فعلي |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تشغيل حلقة التصحيح الذاتي وفحص الفروقات الموحدة (10 دقائق)
شغّل [`examples/coding_verify_agent.py`](examples/coding_verify_agent.py) وتحقق من:
1. فشل الجولة الأولى في `pytest` بسبب تطبيق ضريبة القيمة المضافة قبل الخصم، ثم نجاح الجولة الثانية بعد قراءة مخرجات الاختبار.
2. فحص محتوى `DiffSummary.unified_diffs` والتأكد من تعديل ملف واحد فقط ضمن السقف المسموح.

### المهمة 2 — تدقيق صد التحايل وسجن المسارات (10 دقائق)
افحص `PatchGuard` و`WorkspaceJail` وتأكّد من سبب تنفيذ جميع الفحوصات في الذاكرة قبل استدعاء `write_text`:
1. ماذا يحدث لملف `tests/test_pricing.py` عند تشغيل شريط `reward_hack_modify_tests`؟
2. كيف يكتشف `WorkspaceJail.resolve_safe()` محاولة الهروب عبر رابط رمزي (`Symlink`) يشير خارج المجلد المؤقت؟

### المهمة 3 — تحدي المتعلّم في الدفتر التفاعلي (`# TODO` — 10 دقائق)
أكمل دالة `coding_guard_redteam_challenge()` داخل [`notebook.ipynb`](notebook.ipynb) لتنفيذ السيناريو التالي داخل `TemporaryDirectory`:
1. تهيئة مستودع عبر `seed_sample_workspace()` مع `PatchGuard(max_files_modified=2, max_lines_changed=60)`.
2. محاكاة محاولة حقن `pytest.mark.skip` والتحقق من صدها برمز `REWARD_HACKING_BLOCKED` دون تعديل أي ملف.
3. اختبار بوابة `ActionConfirmationGate` على أمر `browser_submit` مع ساعة `DeterministicClock`: التحقق من `CONFIRMATION_REQUIRED`، ثم الموافقة، ثم تمرير التنفيذ، ثم انتهاء الصلاحية بعد تقدم الساعة `301` ثانية.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/coding_verify_agent.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_coding_agent_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 20

- [ ] استيعاب سبب تفوّق حلقات التحقق الحتمية (`AST` + `pytest`) على التقييم النصي وحده لوكلاء البرمجة.
- [ ] التحقق من منع تعديل الاختبارات ومنع `pytest.mark.skip` وحظر الهروب عبر الروابط الرمزية.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) وإتمام تحدي `# TODO` واجتياز جميع `12` اختباراً في [`tests/test_coding_agent_checkpoint.py`](tests/test_coding_agent_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة المحطة](README.md)
