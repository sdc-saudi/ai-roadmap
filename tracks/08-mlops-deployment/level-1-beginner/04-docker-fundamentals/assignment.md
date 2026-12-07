# الواجب الخفيف — `Docker fundamentals` | أساسيات الحاويات Docker

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** إضافة قاعدة تمنع تراكم ذاكرة `apt-get` المؤقتة في مدقق ملف `Dockerfile`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** افتح [`examples/Dockerfile.reference`](examples/Dockerfile.reference) وشغّل [`examples/dockerfile_linter.py`](examples/dockerfile_linter.py) لمعاينة الفحوصات وتقدير الحجم.
2. **الخطوة 2:** أضف فحصاً جديداً داخل `lint_dockerfile()` يتحقق من أنه عند وجود `apt-get install` في أي سطر، يجب وجود `rm -rf /var/lib/apt/lists/*` (أو تنظيف قائمة `apt`) في الأمر نفسه وإلا تُضاف مخالفة.
3. **الخطوة 3:** تحقق كذلك من وجود `--no-install-recommends` مع `apt-get install`.
4. **الخطوة 4:** أضف حالة اختبار لملف `Dockerfile` يستخدم `apt-get install -y curl` دون تنظيف، وتأكد من رفضه عبر `assert`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] استمرار نجاح [`examples/Dockerfile.reference`](examples/Dockerfile.reference) بصفر مخالفات.
- [ ] اكتشاف مخالفة عدم تنظيف `apt` أو غياب `--no-install-recommends`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/dockerfile_linter.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. ابحث عن السطور التي تحوي `apt-get install`:
   ```python
   for ln in lines:
       if "apt-get install" in ln:
           if "--no-install-recommends" not in ln:
               issues.append("Use --no-install-recommends with apt-get install.")
           if "/var/lib/apt/lists/*" not in ln:
               issues.append("Clean /var/lib/apt/lists/* in the same RUN layer.")
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
