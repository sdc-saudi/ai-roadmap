# الواجب الخفيف — `CI/CD and containers` | التكامل المستمر والحاويات

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** إضافة قاعدة فحص طبقة التخزين المؤقت (`Layer Caching`) في `audit_dockerfile` واختبار فشلها على ملف مبعثر الترتيب.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/ci_gate_check.py`](examples/ci_gate_check.py) وتفحّص الفحوصات الأربع على [`examples/Dockerfile.reference`](examples/Dockerfile.reference).
2. **الخطوة 2:** أضف قاعدة جديدة داخل `audit_dockerfile()` تتحقق من أن `COPY requirements.txt` يأتي **قبل** `COPY app/` أو `COPY . .` لتحسين سرعة بناء الصورة في التكامل المستمر (`CI`).
3. **الخطوة 3:** أنشئ سلسلة `Dockerfile` تجريبية تنسخ التطبيق بالكامل قبل تثبيت المتطلبات، وتأكد من كشف المدقق لهذا الخطأ.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] [`examples/Dockerfile.reference`](examples/Dockerfile.reference) يجتاز المدقق الجديد دون أي ملاحظات (`0`).
- [ ] يتم كشف وجود مفاتيح سرية أو تشغيل بصلاحية `root` أو غياب `HEALTHCHECK`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/ci_gate_check.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. يمكنك تحديد موقع أول ظهور للأمر `COPY requirements` وموقع أول `pip install` باستخدام `enumerate(lines)` والتأكد من أن فهرس `requirements` أصغر من فهرس `COPY app/` أو `COPY .`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
