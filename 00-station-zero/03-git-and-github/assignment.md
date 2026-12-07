# الواجب الخفيف — `Git & GitHub` | التحكم بالإصدارات والتعاون

> **المدة المقترحة:** 20 دقيقة · **المستوى:** إلزامي (محطة صفر)  
> **الهدف:** ممارسة إنشاء الفروع، وحفظ التعديلات، وحل تعارض دمج حقيقي (`Merge Conflict`) بأمان في مجلد تجريبي معزول.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل المثال التطبيقي وشاهد شجرة الفروع الناتجة:
   ```bash
   python3 examples/git_workflow_demo.py
   ```
2. **الخطوة 2 (تطبيق يدوي في `/tmp`):** أنشئ مستودعاً تجريبياً في `/tmp/sdc-git-lab`، وأضف ملف `notes.txt` يحتوي سطراً واحداً (`version=1`) على فرع `main` ثم نفّذ `commit`.
3. **الخطوة 3 (إحداث تعارض مقصود وحلّه):**
   - أنشئ فرعاً جديداً `feat/update-note`، عدّل نفس السطر في `notes.txt` إلى `version=2-feature` واعمل `commit`.
   - ارجع إلى `main` (`git switch main`) وعدّل نفس السطر في `notes.txt` إلى `version=2-main` واعمل `commit`.
   - شغّل `git merge feat/update-note` لتلاحظ ظهور `CONFLICT`، ثم افتح الملف، واحذف علامات التعارض (`<<<<<<<`, `=======`, `>>>>>>>`) محتفظاً بالنص النهائي الصحيح، ثم نفّذ `git add notes.txt && git commit --no-edit`.
4. **الخطوة 4:** اعرض الشجرة النهائية عبر:
   ```bash
   git log --oneline --graph --decorate
   ```

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] اختفت علامات `<<<<<<<` و`>>>>>>>` بالكامل من ملف `notes.txt` بعد الحل.
- [ ] أمر `git status` بعد الدمج يطبع `nothing to commit, working tree clean`.
- [ ] شجرة `git log --oneline --graph` تُظهر تفرّع المسارين ثم التقاءهما في Merge Commit.
- [ ] مراجعة [`examples/ml-project.gitignore`](examples/ml-project.gitignore) وفهم سبب تجاهل ملفات `.env` و`*.pt`.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. إذا أردت التراجع عن محاولة دمج قبل إكمالها في أي وقت، نفّذ `git merge --abort`.
2. تأكد من إعداد اسمك وبريدك في Git محلياً قبل أول Commit:
   ```bash
   git config user.name "Your Name"
   git config user.email "you@example.com"
   ```

</details>

---

[⬅️ العودة إلى صفحة الوحدة](README.md)
