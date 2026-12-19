[الوحدة السابقة: أساسيات لغة بايثون](../02-python/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: التوثيق والكتابة التقنية](../04-documentation-and-technical-writing/README.md)

# التحكم بالإصدارات وحل تعارضات الدمج وأمن المستودعات (`Git` و`gh` CLI و`gitleaks`)

| الخاصية | القيمة |
| :--- | :--- |
| **المجموعة والصيغة** | إلزامية لجميع المسارات (`Mandatory`) — معمل عملي (`Hands-on Lab`) |
| **الوقت الواقعي** | **105 دقيقة** (`25 د` مفاهيم الفروع وطلبات السحب (PR) وحماية الأسرار + `30 د` معمل الفروع وتعارضات الدمج + `25 د` كسر وتشخيص + `25 د` بوابة `pytest`) |
| **المتطلب السابق** | [الوحدة 01 — بيئات التطوير المعزولة](../01-development-environments/README.md) |
| **ملفات العمل** | [`examples/git_workflow_demo.py`](examples/git_workflow_demo.py) · [`examples/ml-project.gitignore`](examples/ml-project.gitignore) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_git_checkpoint.py`](tests/test_git_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

في مشاريع الذكاء الاصطناعي، تتغير النصوص الموجهة (`Prompts`) وملفات الإعدادات والاختبارات عشرات المرات أسبوعياً. العمل المباشر على فرع `main`، أو رفع أوزان النماذج (`*.safetensors` و`*.gguf` و`*.pt`) وملفات `.env` إلى تاريخ Git، يؤدي إلى كوارث تشغيلية وأمنية يصعب التراجع عنها لأن تاريخ Git غير قابل للمحو البسيط حتى لو حذفت الملف في Commit لاحق.

بنهاية هذه الوحدة ستبني وتتحقق عملياً مما يلي:
- تنفيذ دورة الفروع الآمنة (`Feature Branch`) ودمجها عبر `--no-ff` داخل مستودع مؤقت معزول دون المساس بالمستودع الحقيقي.
- إحداث تعارض دمج (`Merge Conflict`) حتمي، ورصد علامات التعارض (`<<<<<<<` و`=======` و`>>>>>>>`) برمجياً، وحلّه والتحقق من نظافة شجرة العمل (`git status --porcelain == ""`).
- إدارة طلبات السحب (`Pull Requests`) من الطرفية عبر GitHub CLI (`gh pr create` و`gh pr checks`) وضبط قواعد حماية فرع `main`.
- تطبيق حماية متعددة الطبقات ضد تسريب الأسرار والأوزان الضخمة عبر [`examples/ml-project.gitignore`](examples/ml-project.gitignore) (المتحقق منه عبر `git check-ignore`) وأداة `gitleaks` وميزة `GitHub Push Protection`.

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

اعتمد سير عمل **فروع الميزات القصيرة (`Trunk-Based / Short-Lived Feature Branches`) + مراجعة `PR` عبر `gh` CLI + حماية فرع `main` + `GitHub Push Protection` + `gitleaks`**:

| القرار الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه |
| :--- | :--- | :--- | :--- |
| **استراتيجية الدمج إلى `main`** | **`Squash & Merge`** لمشاريع الفرق والتطبيقات (سجل `main` خطي ونظيف: Commit واحد لكل PR) | اختر **`Merge --no-ff`** عندما تحتاج الاحتفاظ بسجل Commits فرعية مستقلة ومرتبة منطقياً | الدفع المباشر (`git push origin main`) دون مراجعة PR أو اختبارات CI |
| **تحديث فرعك قبل PR** | `git fetch origin && git rebase origin/main` على فرعك الشخصي غير المشترك | استخدم `git merge origin/main` إذا كان أكثر من مطور يدفع على نفس الفرع الفرعي | تنفيذ `git push --force` على `main` أو على فرع مشترك مع زميلك |
| **إدارة طلبات السحب (`PR`)** | **GitHub CLI (`gh pr create` و`gh pr checks --watch`)** من الطرفية | واجهة GitHub Web عند مراجعة الفروقات البصرية الطويلة أو التعليقات السطرية | فتح PR ضخم يحتوي `2,000` سطر بلا وصف ولا ربط باختبارات CI |
| **تخزين الأوزان والبيانات** | **`.gitignore` صارم** + `Hugging Face Hub` / `DVC` / التخزين السحابي (`S3`/`GCS`) | `Git LFS` فقط لملفات ثنائية محدودة الحجم داخل فرق تتحمل حصص `LFS` | حفظ ملفات `*.pt` أو `*.safetensors` أو `*.gguf` أو `*.parquet` داخل Git |
| **منع تسريب الأسرار** | **3 خطوط دفاع:** `.gitignore` + فحص محلي (`gitleaks`) + حجب سحابي (`GitHub Push Protection`) | تدوير المفتاح وإلغاؤه فوراً ثم تنظيف التاريخ عبر `git filter-repo` عند وقوع التسرب | الاكتفاء بحذف المفتاح في Commit جديد والظن أنه اختفى من `git log` |

> **متى لا تستخدم `git rebase` أو `git push --force` أصلاً؟**
> لا تُعد كتابة تاريخ أي فرع مشترك (`main` أو `release/*` أو فرع يعمل عليه زميل آخر) باستخدام `rebase` أو `push --force`، لأن ذلك يغيّر معرّفات SHA ويكسر مستودعات الفريق بالكامل. احصر `rebase` في فرعك الشخصي قبل الدمج، وإذا احتجت دفع فرعك الشخصي بعد `rebase` فاستخدم دائماً `--force-with-lease` بدلاً من `--force` حتى لا تمحو تحديثاً لم تره.

---

## دورة الحياة العملية للفروع وحل التعارضات وطلبات السحب

```mermaid
flowchart LR
    MAIN["Protected main (CI + Push Protection)"] -- "git switch -c feat/..." --> FEAT["Short-Lived Feature Branch"]
    FEAT -- "gitleaks + pytest" --> COMMIT["Conventional Commit"]
    COMMIT -- "gh pr create" --> PR["Pull Request + CI Checks"]
    PR -- "Conflict?" --> RESOLVE["Inspect <<<<<<< / ======= / >>>>>>> & Resolve"]
    RESOLVE --> PR
    PR -- "gh pr checks --watch (PASS)" --> MERGE["Squash / Merge to main"]
```

### أوامر يومية عملية (`Git` + `gh` CLI + `gitleaks`)

| المهمة | الأمر العملي | الغرض الهندسي |
| :--- | :--- | :--- |
| إنشاء فرع ميزة نظيف | `git switch -c feat/tune-threshold` | عزل التعديلات عن فرع `main` المستقر |
| فحص التغييرات قبل الحفظ | `git status -s && git diff` | التأكد من عدم إضافة `.env` أو ملفات مؤقتة بالخطأ |
| كشف الملفات المتعارضة | `git diff --name-only --diff-filter=U` | عرض القائمة الدقيقة للملفات التي تحوي علامات تعارض |
| التراجع الآمن عن دمج معلق | `git merge --abort` | إعادة شجرة العمل فوراً لحالتها قبل بدء الدمج |
| إنشاء PR ومتابعة CI | `gh pr create --fill && gh pr checks --watch` | فتح طلب سحب من الطرفية وانتظار نجاح اختبارات CI |
| دمج PR وتنظيف الفرع | `gh pr merge --squash --delete-branch` | دمج التعديلات بنظافة وحذف الفرع المؤقت |
| فحص الأسرار محلياً | `gitleaks detect --source . --verbose` | اكتشاف مفاتيح API قبل مغادرة جهازك |
| التحقق من قاعدة `.gitignore` | `git check-ignore -v .env weights/model.safetensors` | إثبات أن Git يتجاهل الملف فعلياً وتحديد رقم السطر المطابق |

---

## أعطال Git والأمن الشائعة ودليل التشخيص السريع

| العطل الواقعي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. ترك علامات التعارض داخل الكود** | `SyntaxError` أو `YAML parse error` على السطر `<<<<<<< HEAD` | تنفيذ `git add` بعد تعارض دون حذف علامات `<<<<<<<`/`=======`/`>>>>>>>` | افحص الملفات المتعارضة عبر `has_conflict_markers()` وشغّل `pytest` قبل كل Commit |
| **2. تسرب مفتاح API في Commit سابق** | تنبيه `GitHub Push Protection` يرفض `git push` أو تنبيه تسريب بعد الرفع | لصق مفتاح في ملف متتبّع أو غياب `.env` من `.gitignore` | ألغِ المفتاح ودوّره فوراً لدى المزود، ثم نظّف التاريخ قبل الدفع أو عبر `git filter-repo` |
| **3. تضخم حجم المستودع وبطء `git clone`** | فشل الدفع برسالة `file exceeds GitHub's file size limit of 100.00 MB` | حفظ أوزان نموذج (`*.safetensors`/`*.gguf`) أو ملف بيانات خام داخل Git | أضف الامتدادات إلى `.gitignore` وانقل الأوزان والبيانات إلى DVC أو التخزين السحابي |
| **4. استمرار تتبع `.env` بعد إضافته إلى `.gitignore`** | `git status` لا يزال يُظهر `.env` معدلاً رغم وجوده في `.gitignore` | ملف `.gitignore` لا يؤثر في ملف تمت إضافته مسبقاً إلى الفهرس (`index`) | نفّذ `git rm --cached .env` لإخراجه من تتبع Git مع إبقائه محلياً على جهازك |
| **5. الدفع القسري فوق عمل زميلك** | اختفاء Commits من الفرع البعيد وتعارضات حادة لدى الفريق | استخدام `git push --force` دون فحص حالة الفرع البعيد | فعّل **Branch Protection** على `main` لمنع Force Push، واستخدم `--force-with-lease` فقط على فروعك الشخصية |
| **6. رسائل Commit غامضة (`fix2`، `update`)** | استحالة تحديد التغيير الذي أدخل خطأً في نموذج الإنتاج | كتابة رسائل عشوائية بلا سياق ولا تصنيف | التزم بصيغة `Conventional Commits` (`feat:` و`fix:` و`docs:` و`test:`) مع سبب واضح |

---

## التطبيق العملي (`examples/`)

توفّر هذه الوحدة معملين جاهزين يعملان بالكامل في مجلدات مؤقتة معزولة دون أي تعديل على مستودعك:
- [`examples/git_workflow_demo.py`](examples/git_workflow_demo.py): ينشئ مستودعات Git حقيقية مؤقتة لتنفيذ دورة الفروع `--no-ff`، ثم يُحدث **تعارض دمج حتمي** على `model_config.yaml`، ويكشف علامات التعارض (`<<<<<<<`/`=======`/`>>>>>>>`) ويحلها برمجياً، ثم يختبر [`examples/ml-project.gitignore`](examples/ml-project.gitignore) عبر محرك `git check-ignore` الفعلي.
- [`examples/ml-project.gitignore`](examples/ml-project.gitignore): قالب `.gitignore` عملي لمشاريع الذكاء الاصطناعي يحظر `.env` والأوزان والبيانات الخام ويسمح بملفات القوالب الآمنة (`.env.example` و`sample_*.csv`).

شغّل المعمل واختبارات إثبات البناء من داخل مجلد الوحدة:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/git_workflow_demo.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_git_checkpoint.py
```

### توزيع الوقت المقترح (105 دقيقة)

1. **القراءة وقرارات سير العمل (25 دقيقة):** استيعاب فروع الميزات، و`Squash & Merge` مقابل `--no-ff`، وحماية `main`، وطبقات حماية الأسرار (`gitleaks` و`Push Protection`).
2. **تشغيل المعمل وحل تعارض يدوي (30 دقيقة):** تشغيل [`examples/git_workflow_demo.py`](examples/git_workflow_demo.py) ثم تطبيق سيناريو تعارض يدوي في `/tmp/sdc-git-lab`.
3. **التحقق من `.gitignore` وأوامر `gh` CLI (25 دقيقة):** اختبار `git check-ignore` على ملفات حساسة وآمنة ومراجعة أوامر `gh pr create` و`gh pr checks`.
4. **بوابة إثبات البناء (25 دقيقة):** إتمام [`assignment.md`](assignment.md) واجتياز [`tests/test_git_checkpoint.py`](tests/test_git_checkpoint.py) بنسبة `100%`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [Pro Git Book (v2)](https://git-scm.com/book/en/v2) — الكتاب المرجعي المفتوح لفهم بنية Git الداخلية والفروع وحل تعارضات الدمج.
- [GitHub Docs — Pull Requests & Collaboration](https://docs.github.com/en/pull-requests) — التوثيق الرسمي لإدارة المراجعات البرمجية وطلبات السحب.
- [GitHub CLI (`gh`) Manual](https://cli.github.com/manual/) — المرجع الرسمي لأوامر `gh pr create` و`gh pr checks` وإدارة المستودعات من الطرفية.
- [GitHub Docs — About Push Protection](https://docs.github.com/en/code-security/concepts/secret-security/push-protection) — كيف يحجب GitHub تلقائياً دفع مفاتيح API والأسرار قبل وصولها للمستودع.
- [Gitleaks — Secret Scanner for Git Repositories](https://github.com/gitleaks/gitleaks) — أداة مفتوحة المصدر لفحص الأسرار محلياً وداخل خطوط CI.
- [Conventional Commits Specification](https://www.conventionalcommits.org/) — المعيار القياسي لكتابة رسائل Commit واضحة وقابلة للأتمتة.
- [Learn Git Branching (Interactive)](https://learngitbranching.js.org/) — محاكاة تفاعلية بصرية لإتقان الفروع و`merge` و`rebase`.

### شروحات فيديو مختارة (YouTube)
- [Elzero Web School — Learn Git and GitHub — سلسلة Git وGitHub الكاملة (20 درساً)](https://www.youtube.com/playlist?list=PLDoPjvoNmBAw4eOj58MZPakHjaO3frVMF) *(عربي — تغطية عملية للفروع والدمج وGitHub)*.
- [freeCodeCamp.org — Git and GitHub for Beginners](https://www.youtube.com/watch?v=RGOj5yH7evk) *(EN — تطبيق سريع على الفروع وحل التعارضات وطلبات السحب)*.
- [freeCodeCamp.org — Git & GitHub Crash Course for Beginners](https://www.youtube.com/watch?v=mAFoROnOfHs) *(EN — مرجع إضافي مختصر لمراجعة أوامر GitHub الحديثة)*.

[الوحدة السابقة: أساسيات لغة بايثون](../02-python/README.md) · [محطة صفر](../README.md) · [الرئيسية](../../README.md) · [الوحدة التالية: التوثيق والكتابة التقنية](../04-documentation-and-technical-writing/README.md)
