[⬅️ المحطة السابقة](../13-feature-stores-overview/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المحطة التالية ➡️](../15-llmops-and-inference-observability/README.md)

---

# المحطة 14 — `Security and secrets management` | الأمن وإدارة الأسرار والمفاتيح

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-3-advanced/14-security-and-secrets-management/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 13 — مدخل إلى مخازن الخصائص](../13-feature-stores-overview/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/secrets_and_redaction_guard.py`](examples/secrets_and_redaction_guard.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تتصل منصات التعلّم الآلي بمخازن البيانات، سجلات الحاويات، ومزوّدي النماذج عبر مفاتيح وصول (`API Keys`) ورموز مصادقة (`Tokens`).  
تسرّب مفتاح واحد في ملف إعدادات داخل `Git` أو في سطر `print()` داخل سجلات التطبيق يعرّض البنية السحابية والفواتير للخطر الفوري؛ لذلك يفرض الأمان الإنتاجي ثلاث طبقات دفاعية: **ماسح تسريب الأسرار (`Secret Scanner`)**، **محمّل أسرار يدعم التدوير الدوري (`Vault + Rotation Policy`)**، و**وسيط تنقيح السجلات (`Log Redaction Middleware`)**.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. اكتشاف المفاتيح المسربة عبر **التعابير النمطية (`Regex`)** و**مقياس إنتروبيا شانون (`Shannon Entropy`)** لالتقاط الرموز العشوائية غير المعنونة.
2. بناء **مخزن أسرار (`SecretVault`)** يتحقق من عمر المفتاح ويرفض المفاتيح منتهية الصلاحية وفق **سياسة التدوير (`Key Rotation Age`)**.
3. تطبيق **وسيط تنقيح تلقائي للسجلات (`Log Redaction Middleware`)** يمسح أي مفتاح أو كلمة مرور من السجلات المتداخلة (`Nested JSON Logs`) قبل الكتابة.
4. حظر الإطلاق في بوابة التكامل المستمر (`CI`) عند اكتشاف أي سر مكشوف في الكود أو الإعدادات.

---

## 3. الشرح المفاهيمي والتقني المركز

### طبقات الدفاع الثلاث لإدارة الأسرار في MLOps

```mermaid
flowchart LR
    CODE["Code / Config Diff"] --> SCN["1. Regex + Entropy Scanner<br/>فحص التسريب قبل الدمج"]
    VLT["2. Env / Vault Loader<br/>التحقق من عمر التدوير <= 90d"] --> APP["ML Service Runtime"]
    APP --> MID["3. Log Redaction Middleware<br/>تنقيح الأسرار المتداخلة"]
    MID --> LOG["Safe JSON Telemetry"]
```

### مقارنة بين الفحص بالأنماط والفحص بالإنتروبيا

| الآلية | ماذا تكتشف؟ | مثال عملي |
| :--- | :--- | :--- |
| **التعابير النمطية (`Regex`)** | مفاتيح ذات بادئة قياسية معروفة | `AKIA...`، `sk-...`، `ghp_...`، روابط `postgres://user:pass@` |
| **إنتروبيا شانون (`Shannon Entropy`)** | سلاسل عشوائية عالية التعقيد بدون بادئة مميزة | رمز توقيع عشوائي بطول `>= 20` وإنتروبيا `>= 3.5` |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| طباعة كائن `config` أو `headers` كاملاً عند حدوث استثناء | ظهور `Authorization: Bearer ...` نصياً داخل نظام جمع السجلات | تمرير كل حدث سجل عبر `redact_log_record()` آلياً |
| ترك مفاتيح الخدمة دون تاريخ انتهاء أو تدوير | استمرار صلاحية مفتاح متسرب لسنوات دون اكتشاف | تطبيق سياسة `max_age_days=90` وتدوير آلي عبر Vault |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — إدارة بيئات النشر والضبط الآمن للمتغيرات والوصول في الإنتاج.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — متطلبات الاعتمادية والأمان والتكامل المستمر لخدمات التعلّم الآلي.

### ب) مصادر إضافية مختارة
- [OWASP — Secrets Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html) — المعايير الأمنية الشاملة لتخزين الأسرار وتدويرها وتنقيحها.
- [HashiCorp Vault Documentation](https://developer.hashicorp.com/vault/docs) — مفاهيم الأسرار الديناميكية وسياسات الصلاحية والتدوير.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — MCP Security Fundamentals Course](https://www.youtube.com/watch?v=gYXLRMycVMk) *(EN)* — *إدارة الأسرار والمفاتيح وحماية الخدمات من التسريب.*
- [IBM Technology — How Prompt Injection Becomes AI Malware](https://www.youtube.com/watch?v=K68sqG18270) *(EN)* — *حماية واجهات النماذج وطبقات التشغيل من الهجمات.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يجمع المثال ماسح تسريب الأسرار (Regex + Shannon Entropy)، مخزن أسرار مع سياسة تدوير 90 يوماً، ووسيط تنقيح متكرر (`Recursive Redaction`) لسجلات JSON المتداخلة.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/secrets_and_redaction_guard.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص مفاتيح JWT وتقرير الامتثال للتدوير (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم دور `Shannon Entropy` في التقاط الأسرار التي لا تطابق أنماط Regex.
- [ ] التحقق من سياسة عمر التدوير وتنقيح السجلات قبل طباعتها أو تخزينها.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/secrets_and_redaction_guard.py`](examples/secrets_and_redaction_guard.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../13-feature-stores-overview/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المحطة التالية ➡️](../15-llmops-and-inference-observability/README.md)
