# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الصلاحيات والعزل الأمني (`Permissions and Sandboxing`)

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المحترف (`Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات تطبيق معمارية الدفاع المتعمّق (`Defense-in-Depth`) الكاملة في [`examples/rbac_sandbox_guard.py`](examples/rbac_sandbox_guard.py): تفويض الأدوار (`RBAC`)، وتقييد المسار القانوني ضد `../` والروابط الرمزية الهاربة (`Symlink Escape`)، وصدّ هجمات `SSRF` الناتجة عن إعادة ربط `DNS` وعناوين `IPv4-Mapped IPv6` وتحويلات `HTTP 302` عبر `httpx(follow_redirects=False)` و`respx`، وتشغيل شيفرة غير موثوقة في عملية `python -I` معزولة ببيئة فارغة `env={}` وحدود `rlimit` ومهلة قتل حتمية، وتوليد مواصفات `Docker` و`gVisor` و`Firecracker`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً عند اجتياز جميع المعايير التالية آلياً في [`tests/test_permissions_sandboxing_checkpoint.py`](tests/test_permissions_sandboxing_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مصفوفة `RBAC` بالحد الأدنى** | حظر كل تصعيد دور | منع `viewer` من الكتابة والتنفيذ، ومنع `operator` من `rotate_key`، والسماح لدور `admin` فقط |
| **عزل المسار ضد `../` و`Symlink`** | حظر الهروب الفعلي على القرص | رفض `../../etc/passwd` والبايت الصفري وامتداد `.py` للكتابة، ورفض رابط رمزي داخل `workspace` يشير لخارجها |
| **حماية `SSRF` (`DNS` + `IPv6` + `::ffff:`)** | حظر `13` نطاقاً خاصاً + `Rebinding` | رفض `RFC 1918` و`127.0.0.1` و`169.254.169.254` و`::1` و`fc00::/7` و`fe80::1` و`::ffff:169.254.169.254` وإعادة ربط `DNS` |
| **رفض إعادة التوجيه `HTTP 3xx`** | رفض `301`/`302`/`303`/`307`/`308` | استخدام `httpx.Client(follow_redirects=False)` مع `respx` ورفض التحويل إلى `169.254.169.254` |
| **صندوق العملية الفرعية (`python -I`)** | `env={}` + قتل خلال `~0.25s` | التحقق من عدم تسرب سر المضيف إلى العملية الفرعية، وإنهاء حلقة `while True` بحالة `timed_out=True` |
| **مواصفات الإنتاج والحجب الآمن** | `Docker` + `gVisor` + `MicroVM` | توليد أعلام `--network=none` و`--read-only` و`--cap-drop=ALL` و`--runtime=runsc` وإعداد `Firecracker` وحجب الأسرار دون إتلاف `SHA-256` |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة دفاع `SSRF` وفك `ipv4_mapped` (8 دقائق)
افحص `is_blocked_ip` و`validate_and_pin_url` و`SSRFSafeHttpClient.fetch_get` في [`examples/rbac_sandbox_guard.py`](examples/rbac_sandbox_guard.py) وتأكد من:
1. أن `::ffff:169.254.169.254` يُفك عبر `ip.ipv4_mapped` ويُرفض قبل أي اتصال.
2. أن أي سجل خاص ضمن قائمة السجلات المختلطة أو أي تغيير في الاستعلام الثاني (`TOCTOU`) يُوقف الطلب فورياً، وأن `follow_redirects=False` يمنع متابعة تحويلات `302`.

### المهمة 2 — التحقق من عزل الرابط الرمزي وصندوق `IsolatedSubprocessSandbox` (10 دقائق)
شغّل [`examples/rbac_sandbox_guard.py`](examples/rbac_sandbox_guard.py) وراجع:
1. كيف يحظر `Path.resolve().is_relative_to(workspace_dir)` رابطاً رمزياً حقيقياً (`notes/leak.md`) يشير لملف خارج `workspace`.
2. كيف تعزل عملية `python -I` المتغير السري `SDC_S17_DEMO_SECRET` عن الابن وتقتل حلقة المعالج اللانهائية خلال `0.25s`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (12 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع** (`defense_in_depth_challenge`):
1. أنشئ مجلداً مؤقتاً يحتوي على رابط رمزي يشير لخارج `workspace` وأثبت أن `ToolSandbox.authorize("operator", "read_doc", ...)` يحظره برمز `WORKSPACE_FS`.
2. أنشئ `SSRFSafeHttpClient` بمحلّل `DNS` مخصص يختبر أولاً إعادة ربط نحو `::ffff:127.0.0.1` ثم تحويل `HTTP 307` عبر `respx.mock` نحو `http://169.254.169.254/` وأثبت رفض كليهما.
3. شغّل مقتطف بايثون داخل `IsolatedSubprocessSandbox` يطبع `2 ** 10` مع التأكد من عدم رؤية متغير سري مزروع في بيئة المضيف، ثم ابنِ مواصفة `GVisorSandboxSpec(pids_limit=32)` وأعد قاموساً منظماً يتضمن `symlink_layer` و`ipv6_mapped_allowed` و`redirect_status` و`subprocess_stdout` و`gvisor_has_runsc`.

---

## أوامر التحقق النهائي

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/rbac_sandbox_guard.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_permissions_sandboxing_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة 18

- [ ] التمييز الواضح بين التحقق التطبيقي وعزل نظام التشغيل وعزل النواة (`gVisor`/`Firecracker`).
- [ ] التحقق من صدّ هروب `Symlink` وإعادة ربط `DNS` و`::ffff:169.254.169.254` وتحويلات `302`.
- [ ] التحقق من عزل `env={}` وتطبيق حدود `rlimit` وإنهاء الحلقات اللانهائية في `IsolatedSubprocessSandbox`.
- [ ] اجتياز جميع اختبارات [`tests/test_permissions_sandboxing_checkpoint.py`](tests/test_permissions_sandboxing_checkpoint.py) بنسبة `100%` وإكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb).

[العودة إلى صفحة المحطة](README.md)
