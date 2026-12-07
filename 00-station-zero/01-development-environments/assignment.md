# الواجب الخفيف — `Development environments` | بيئات التطوير

> **المدة المقترحة:** 20 دقيقة · **المستوى:** إلزامي (محطة صفر)  
> **الهدف:** إنشاء بيئة بايثون معزولة عملياً، والتفريق بين تشغيل السكربت داخل البيئة وخارجها دون المساس ببايثون النظام.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1 (فحص البيئة الحالية):** شغّل سكربت الفحص قبل تفعيل أي بيئة افتراضية ولاحظ قيمة السطر `Isolated Env`:
   ```bash
   python3 examples/check_env.py
   ```
2. **الخطوة 2 (إنشاء بيئة تجريبية مؤقتة في `/tmp`):** نفّذ الأوامر التالية لإنشاء مجلد تجريبي وبيئة افتراضية نظيفة دون تعديل مجلد المستودع:
   ```bash
   mkdir -p /tmp/sdc-env-lab && cd /tmp/sdc-env-lab
   python3 -m venv .venv
   source .venv/bin/activate
   which python3
   ```
3. **الخطوة 3 (التحقق بعد التفعيل):** ارجع إلى مجلد هذه الوحدة (مع إبقاء البيئة مفعّلة) وأعد تشغيل `check_env.py` ثم أنشئ ملف `requirements.txt` داخل `/tmp/sdc-env-lab` يثبت أن البيئة معزولة:
   ```bash
   pip freeze > /tmp/sdc-env-lab/requirements.txt
   cat /tmp/sdc-env-lab/requirements.txt
   deactivate
   ```
4. **الخطوة 4 (إنشاء ملف `.env` محلي محمي):** انسخ `examples/sample.env.example` إلى `/tmp/sdc-env-lab/.env` وعدّل `LOG_LEVEL=DEBUG`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] ظهر `Isolated Env : NO` عند التشغيل خارج `.venv` و`YES (virtualenv active)` عند التشغيل داخل `.venv`.
- [ ] أشار الأمر `which python3` داخل البيئة إلى مسار ينتهي بالمسار `/tmp/sdc-env-lab/.venv/bin/python3`.
- [ ] استُخدم `deactivate` لإغلاق البيئة والعودة للطرفية العادية.
- [ ] ملف `.env` التجريبي يحتوي على قيم محلية فقط ولا توجد فيه أسرار مرفوعة على Git.

---

## تحدٍ إضافي اختياري (Stretch Goal)

> إذا كانت أداة `uv` مثبتة على جهازك (أو ثبتّها اختيارياً): جرّب إنشاء بيئة باستخدام `uv venv /tmp/sdc-uv-lab` وقارن سرعة الإنشاء مع `python3 -m venv`.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. على نظام Windows (PowerShell)، تُفعّل البيئة الافتراضية (`venv`) عبر `.venv\Scripts\Activate.ps1` بدلاً من `source .venv/bin/activate`.
2. إذا ظهر خطأ `ensurepip is not available` على Ubuntu/Linux Mint، فهذا يعني أن حزمة `python3-venv` غير مثبتة في النظام (`sudo apt install python3-venv`).
3. لا تقم أبداً بعمل `pip install` على مستوى النظام إذا كنت تعمل على مشروع محدد؛ فعّل `.venv` أولاً.

</details>

---

[⬅️ العودة إلى صفحة الوحدة](README.md)
