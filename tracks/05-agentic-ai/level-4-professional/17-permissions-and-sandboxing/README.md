[⬅️ المحطة السابقة](../16-reliable-production-orchestration/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-observability-and-incident-handling/README.md)

---

# المحطة 17 — `Permissions and sandboxing` | الصلاحيات والعزل الأمني (Sandboxing)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/05-agentic-ai/level-4-professional/17-permissions-and-sandboxing/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الوكلاء الأذكياء (`Agentic AI`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 16 — التنسيق الإنتاجي الموثوق](../16-reliable-production-orchestration/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/rbac_sandbox_guard.py`](examples/rbac_sandbox_guard.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

منح الوكيل نفس صلاحيات خادم الإنتاج يفتح ثغرة خطيرة (**`Excessive Agency`**): خطأ بسيط أو حقن أمر واحد قد يحذف ملفات حساسة أو يجلب بيانات من شبكة داخلية عبر **`SSRF`**!
لذلك نحصر كل أداة داخل صندوق عزل (**`Sandbox`**) ثلاثي الدفاعات: **صلاحيات الأدوار (`RBAC`)**، **تقييد المسار القانوني لمجلد العمل (`Canonical Path Confinement`)**، و**قائمة سماح روابط الشبكة (`SSRF Allowlist`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. تطبيق التحكم بالوصول المبني على الأدوار (`RBAC`: `viewer`، `operator`، `admin`).
2. منع هجمات تجاوز المسار (`Path Traversal`: `../`، `/etc`، `\x00`) وحصر القراءة والكتابة داخل `workspace_dir`.
3. صد هجمات تزوير الطلبات من الخادم (`SSRF`) بمنع عناوين `localhost` والشبكات الخاصة والروابط غير المدرجة في Allowlist.
4. توحيد بوابة التفويض (`authorize()`) قبل استدعاء أي أداة ملفات أو شبكة.

---

## 3. الشرح المفاهيمي والتقني المركز

### طبقات العزل الثلاثية قبل تنفيذ أي أداة في الوكيل

```mermaid
flowchart LR
    CALL["Tool Call (role, tool, target)"] --> R{"1. RBAC Check"}
    R -- "Denied" --> BLK["Block: Unauthorized Role"]
    R -- "Allowed" --> P{"2. Path / SSRF Sandbox"}
    P -- "Traversal / Private IP" --> BLK2["Block: Sandbox Violation"]
    P -- "Confined / Allowlisted" --> EXEC["Safe Sandboxed Execution"]
```

### ضوابط العزل حسب نوع المورد

| نوع المورد | التهديد الرئيسي | آلية الصد الحتمية |
| :--- | :--- | :--- |
| **الأدوات (`Tools`)** | استدعاء صلاحية كتابة بواسطة مستخدم قراءة | جدول `ROLE_PERMISSIONS` بالحد الأدنى للصلاحية |
| **نظام الملفات (`FS`)** | قراءة `../../.env` أو `/etc/passwd` | فحص `..` والمسار المطلق والتحقق بدالة `relative_to(workspace)` |
| **الشبكة (`HTTP`)** | طلب `169.254.169.254` أو `127.0.0.1` (`SSRF`) | فرض `https` فقط وحظر عناوين IP الخاصة + `Allowlist` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| فحص النص بحثاً عن `../` بدون فحص المسار المطلق `Path.resolve()` | قد تنجح ترميزات أو روابط رمزية في الهروب من مجلد العمل | توحيد المسار عبر `.resolve()` والتحقق من `relative_to(workspace_dir)` |
| حظر `127.0.0.1` فقط وترك نطاق `169.254.169.254` أو `10.0.0.0/8` | تظل بيانات تعريف السحابة والخدمات الداخلية معرضة لهجمات `SSRF` | استخدام `ipaddress.ip_address()` وحظر كل العناوين الخاصة والمحلية مع Allowlist |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Agentic AI — Andrew Ng (31 videos)](https://www.deeplearning.ai/courses/agentic-ai) — تطبيق مبدأ أقل صلاحية وعزل بيئة تنفيذ الوكلاء.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — حماية البنية الخلفية من هجمات الأدوات وتجاوز الصلاحيات.

### ب) مصادر إضافية مختارة
- [OWASP LLM Top 10 — Excessive Agency](https://genai.owasp.org/llm-top-10/) — أفضل ممارسات تقليص صلاحيات الأدوات وتفويضها.
- [Python Docs — ipaddress & pathlib](https://docs.python.org/3/library/ipaddress.html) — التحقق القياسي من الشبكات الخاصة والمسارات القانونية في Python.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — *أمن الوكلاء وعزل تنفيذ الأدوات وحماية الأسرار.*
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — *فرض حدود الصلاحيات لمنع إساءة استغلال الأدوات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يختبر المثال `ToolSandbox` على 6 محاولات واقعية تشمل مخالفة RBAC، تجاوز مسار `../../etc/passwd`، وطلبي `SSRF` نحو خدمة `IMDS` وعنوان `127.0.0.1` مقابل طلبين آمنين.

1. التشغيل السحابي المباشر عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/rbac_sandbox_guard.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص الامتدادات المسموحة للكتابة وحظر نطاقات IPv6 المحلية (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فرض `RBAC` بالحد الأدنى للصلاحية لكل دور.
- [ ] حصر مسارات الملفات ومنع `SSRF` بقوائم السماح.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/rbac_sandbox_guard.py`](examples/rbac_sandbox_guard.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../16-reliable-production-orchestration/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../18-observability-and-incident-handling/README.md)
