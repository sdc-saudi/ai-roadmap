[📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../02-python-environments-and-packaging/README.md)

---

# المحطة 01 — `Linux and CLI for deployment` | أساسيات لينكس وسطر الأوامر للنشر

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-1-beginner/01-linux-and-cli-for-deployment/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | `Python + Git + Linux + model lifecycle` ([محطة صفر](../../../../00-station-zero/README.md)) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/linux_deploy_diag.py`](examples/linux_deploy_diag.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

تعمل الغالبية العظمى من خوادم النماذج والحاويات ومنصات التكامل والنشر المستمر (`CI/CD`) على نظام **لينكس (`Linux`)**.  
عندما يتعطل نموذج أثناء الإطلاق في بيئة التشغيل، لن يكون أمامك واجهة رسومية؛ بل سطر الأوامر (`CLI`) لفحص متغيرات البيئة (`Environment Variables`)، ومراقبة المنافذ والعمليات النشطة (`Ports & Processes`)، وتتبع سجلات الأخطاء (`Logs`)، والتحقق من أن سكربتات التشغيل تتوقف فوراً برمز خروج غير صفري (`Non-Zero Exit Code`) عند أي فشل.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. التحقق الآلي من متغيرات البيئة المطلوبة للنشر وحجب القيم الحساسة (`Secret Masking`) عن السجلات.
2. كشف تعارض المنافذ (`Port Conflicts`) والتحقق من وجود وصلاحيات ملفات الأوزان والمسارات (`Artifact Paths`).
3. تصفية سجلات التشغيل (`Logs`) لعزل أعطال الإطلاق (`ERROR` / `WARN`) وتلخيص أسبابها بسرعة.
4. فرض سياسة الأمان في سكربتات سطر الأوامر (`Shell`) عبر `set -euo pipefail` ومنع ابتلاع الأخطاء باستخدام `|| true`.

---

## 3. الشرح المفاهيمي والتقني المركز

### مسار فحص جاهزية الخادم قبل تشغيل النموذج (Pre-Flight Diagnostic Flow)

```mermaid
flowchart LR
    ENV["1. Env Validation<br/>MODEL_ENV, PORT, MODEL_PATH"] --> PORT["2. Port & Path Check<br/>No Collision + Readable Weights"]
    PORT --> LOG["3. Log Triage<br/>Filter ERROR / WARN"]
    LOG --> EXIT["4. Exit-Code Policy<br/>set -euo pipefail Gate"]
    EXIT --> READY["Ready for Serving"]
```

### أوامر لينكس الأساسية في تشخيص النشر

| المجال | الأمر القياسي | متى يُستخدم عند النشر؟ |
| :--- | :--- | :--- |
| **البيئة والإعدادات** | `env \| sort` أو `printenv PORT` | التأكد من وصول الإعدادات دون طباعة المفاتيح السرية في السجلات |
| **المنافذ والعمليات** | `ss -tulpn` و `ps aux` | اكتشاف سبب خطأ `Address already in use` قبل تشغيل الخادم |
| **الصلاحيات والمسارات** | `ls -la` و `chmod 640` | حل مشاكل `Permission denied` عند قراءة ملف النموذج |
| **السجلات والتصفية** | `grep -E "ERROR\|WARN"` و `tail -n 100` | فرز أخطاء التشغيل الحديثة عن رسائل مستوى `INFO` الكثيفة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تجاهل رموز الخروج في سكربت التشغيل أو وضع `\|\| true` بعد الاختبار | يستمر خط النشر في الترقية رغم فشل خطوة حرجة | تفعيل `set -euo pipefail` وفحص رمز الخروج غير الصفري لكل أمر |
| طباعة كل متغيرات البيئة في سجل التكامل المستمر (`CI`) للتصحيح | تسريب مفاتيح الوصول وكلمات المرور في سجلات عامة | إخفاء قيم أي متغير يحتوي على `KEY` أو `SECRET` أو `TOKEN` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — المنهج العملي الشامل لنقل نماذج تعلّم الآلة من مرحلة التجربة إلى أنظمة إنتاج موثوقة.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تغطية متكاملة لهندسة النظم، الاختبارات، التغليف، وتشغيل النماذج في الإنتاج.

### ب) مصادر إضافية مختارة
- [MIT — The Missing Semester: Shell Tools and Scripting](https://missing.csail.mit.edu/2020/shell-tools/) — شرح عملي لأدوات سطر الأوامر، المتغيرات، ورموز الخروج الآمنة.
- [GNU Bash Reference Manual — The Set Builtin](https://www.gnu.org/software/bash/manual/html_node/The-Set-Builtin.html) — المرجع الرسمي لخيارات الحماية `-e` و`-u` و`pipefail` في سكربتات التشغيل.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Introduction to Linux (Full Course)](https://www.youtube.com/watch?v=sWbUDq4S6Y8) *(EN)* — *أساسيات نظام Linux وإدارة العمليات والملفات من الطرفية.*
- [Programming with Mosh — Docker Tutorial for Beginners](https://www.youtube.com/watch?v=pTFZFxd4hOI) *(EN)* — *تهيئة بيئة الخوادم وأوامر التشغيل القياسية.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفذ التطبيق عدة أدوات تشخيصية تحاكي بيئة خادم لينكس للنشر: فحص متغيرات البيئة مع إخفاء الأسرار، اكتشاف تعارض المنافذ وصلاحيات مسارات النماذج، تصفية السجلات، وفحص التزام سكربتات الإقلاع بسياسة رمز الخروج غير الصفري.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/linux_deploy_diag.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة فحص مساحة القرص وإخفاء الأسرار في السجلات (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التحقق من متغيرات البيئة دون تسريب الأسرار في المخرجات.
- [ ] فحص تعارض المنافذ وصلاحيات القراءة لمسار النموذج قبل التشغيل.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/linux_deploy_diag.py`](examples/linux_deploy_diag.py) وإتمام [`assignment.md`](assignment.md).

---

[📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../02-python-environments-and-packaging/README.md)
