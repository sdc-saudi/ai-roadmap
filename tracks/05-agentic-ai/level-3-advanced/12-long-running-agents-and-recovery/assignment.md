# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الوكلاء طويلو التشغيل والتعافي من الأخطاء (`Long-Running Agents & Recovery`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء والتحقق من محرك تنفيذ متين على ملف **`SQLite WAL`** حقيقي يجمع نقاط الحفظ الذرية وبصمات `SHA-256`، وعقود الإيجار مع نبضات الحياة ورموز التسييج المتزايدة (`fencing_token`) عبر ساعة حقنية حتمية، وجدول الصادر المعاملاتي (`outbox_effects`)، وإعادة التشغيل الانتقائي (`replay_from_step`).

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_durable_recovery_checkpoint.py`](tests/test_durable_recovery_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **متانة `SQLite WAL` على ملف فعلي** | `journal_mode == "wal"` | رفض `:memory:` والتحقق من `WAL` و`synchronous=NORMAL` و`foreign_keys=ON` و`busy_timeout=5000` |
| **الاستئناف عبر نسخة محرك جديدة** | تخطي الخطوات المنجزة | فتح ملف SQLite نفسه من نسخة `DurableExecutionEngine` جديدة وتخطي `fetch_invoices` و`compute_vat` |
| **منع الازدواج عند الانهيار النصفي** | `external_dispatch_count == 1` | الانهيار بعد إرسال الدفع وقبل حفظ نقطة التحقق ثم الاستئناف مع إعادة استخدام سجل `outbox_effects` |
| **عقد الإيجار ورمز التسييج المتزايد** | `fencing_token + 1` ورفض الزومبي | حجب العامل المكرر أثناء سريان الإيجار، والسماح بالاستحواذ بعد انتهاء TTL، ورفض العامل القديم بخطأ `StaleFencingTokenError` |
| **إعادة التشغيل الانتقائي وبصمات التكامل** | `replay_from_step` + `SHA-256` | مسح الخطوات اللاحقة فقط مع الحفاظ على `outbox_effects`، وكشف أي تلاعب في `output_json` عبر `CheckpointIntegrityError` |
| **حتمية الاختبارات الزمنية** | `0` استدعاءات `time.sleep` | إثبات الاعتماد الكامل على `FakeClock` الحقني دون أي تأخير زمني فعلي |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — تتبع الانهيار النصفي وصندوق الصادر المعاملاتي (10 دقائق)
شغّل [`examples/durable_checkpoint_runner.py`](examples/durable_checkpoint_runner.py) وافحص:
1. كيف يعمل `execute_outbox_effect()` على فصل الاستدعاء الخارجي عن قفل الكتابة في `SQLite` مع حماية كل من حالتَي `PENDING` و`DISPATCHED` عبر `_assert_active_fencing_in_tx()`.
2. كيف يضمن فتح ملف قاعدة البيانات نفسه من `engine_b` بعد تقدم `FakeClock` عدم تكرار استدعاء `MockExternalBillingGateway.charge_settlement()`.

### المهمة 2 — التحقق من رفض العامل الزومبي وبصمات `SHA-256` (10 دقائق)
راجع اختبارات [`tests/test_durable_recovery_checkpoint.py`](tests/test_durable_recovery_checkpoint.py) وتحقّق من:
1. كيف يفشل العامل الزومبي (`fencing_token = 1`) عند محاولة تجديد النبضة أو حفظ نقطة تحقق أو تسجيل أثر صادر بعد استحواذ العامل البديل (`fencing_token = 2`).
2. كيف يلتقط `_load_verified_checkpoints()` أي تعديل مباشر في `output_json` عبر مقارنة `payload_sha256`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`zombie_failover_and_replay_challenge`):
1. أنشئ قاعدة `SQLite WAL` جديدة في مجلد مؤقت مع `FakeClock(start=2000.0)` وعامل أول (`worker-alpha`) ينهار منتصف خطوة `settle_payment` (`crash_after_step_before_checkpoint="settle_payment"`).
2. تقدّم بالساعة الحقنية بمقدار `35.0` ثانية (أكبر من `TTL=30.0`)، ثم افتح نسخة محرك جديدة (`worker-beta`) لاستئناف التشغيل، وتحقّق من رفض كتابة متأخرة من `worker-alpha` برمز التسييج القديم `1`.
3. شغّل `replay_from_step(..., from_step_key="publish_audit_summary")` ثم أعد التنفيذ وأعد قاموساً يثبت أن `fencing_token == 2` و`zombie_rejected is True` و`external_dispatch_count == 1`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/durable_checkpoint_runner.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_durable_recovery_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 13

- [ ] التحقق من إعدادات `SQLite WAL` على ملف حقيقي ومنع `:memory:`.
- [ ] التحقق من بقاء `external_dispatch_count == 1` رغم الانهيار النصفي وإعادة التشغيل الانتقائي.
- [ ] التحقق من رفض كتابات العامل الزومبي عبر `StaleFencingTokenError`.
- [ ] اجتياز جميع `13` اختباراً في [`tests/test_durable_recovery_checkpoint.py`](tests/test_durable_recovery_checkpoint.py) بنسبة `100%`.
- [ ] إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ثم الانتقال إلى [**المحطة 13 — تقييم وتتبع مسارات الوكلاء**](../13-agent-evaluation-and-tracing/README.md).

[العودة إلى صفحة المحطة](README.md)
