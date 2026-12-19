[⬅️ الوحدة السابقة](../02-python/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../04-documentation-and-technical-writing/README.md)

---

# الوحدة 03 — `Git & GitHub` | التحكم بالإصدارات والتعاون البرمجي

| البند | التفاصيل |
| :--- | :--- |
| **المجموعة** | إلزامية لجميع المسارات (`Mandatory`) |
| **الصيغة** | معمل تطبيقي (`Hands-on Lab`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + معمل عملي + واجب خفيف) |
| **المتطلب السابق** | [الوحدة 01 — بيئات التطوير](../01-development-environments/README.md) |
| **ملفات التطبيق** | [`examples/git_workflow_demo.py`](examples/git_workflow_demo.py) · [`examples/ml-project.gitignore`](examples/ml-project.gitignore) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

في مشاريع الذكاء الاصطناعي والبيانات، تتراكم عشرات التعديلات على النماذج والبيانات والأوامر النصية (Prompts). بدون **Git و GitHub** يصعب الرجوع إلى النسخة المستقرة، ويتحول العمل الجماعي إلى فوضى نسخ مكررة مثل `final_v3_really_final.py`.  
كما يشكّل حساب GitHub السجل العملي الأبرز لأعمال المطور؛ فإتقان الفروع (`Branches`)، ورسائل Commit الواضحة، وفتح `Pull Requests` نظيفة يهيئ العضو فوراً للعمل في أي فريق هندسي أو المساهمة في المشاريع المفتوحة.

---

## 2. الأهداف العملية لهذه الوحدة

بنهاية هذه الوحدة تكون الحصيلة العملية:

1. فهم المناطق الأربع في Git (`Working Directory`، `Staging Area`، `Local Repo`، `Remote Repo`).
2. العمل بأسلوب الفروع الآمن (`Feature Branch Workflow`) بعيداً عن التعديل المباشر على `main`.
3. حماية المستودع من رفع الملفات الكبيرة والبيانات والأسرار باستخدام `.gitignore`.
4. تنفيذ دورة **Fork ← Branch ← Commit ← Pull Request** وحل تعارضات الدمج (`Merge Conflicts`) بهدوء.

---

## 3. الشرح المفاهيمي والتقني المركز

### أ) دورة حياة التغييرات في Git

```mermaid
flowchart LR
    W["Working Directory<br/>(ملفاتك المعدلة)"] -- "git add" --> S["Staging Area<br/>(جاهز للحفظ)"]
    S -- "git commit" --> L["Local Repo<br/>(السجل المحلي)"]
    L -- "git push" --> R["Remote (GitHub)<br/>(المستودع السحابي)"]
    R -- "Pull Request" --> M["Merge to main"]
```

### ب) أوامر Git اليومية التي تغطي 90% من عملك اليومي

| المرحلة | الأمر | متى تستخدمه؟ |
| :--- | :--- | :--- |
| فحص الوضع | `git status` و`git diff` | قبل كل `add` و`commit` للتأكد مما تغير |
| إنشاء فرع | `git switch -c feat/my-task` | عند بدء أي ميزة أو تمرين أو إصلاح |
| حفظ لقطة | `git add <file>` ثم `git commit -m "feat: ..."` | بعد إتمام خطوة منطقية واحدة متماسكة |
| مزامنة التحديثات | `git pull --rebase origin main` | قبل فتح Pull Request لتفادي التعارضات |
| فحص السجل | `git log --oneline --graph -n 10` | لعرض شجرة الفروع وتاريخ التغييرات بسرعة |

### ج) رسائل Commit احترافية (Conventional Commits)
- `feat:` إضافة ميزة أو محطة جديدة (`feat: add prompt validation helper`)
- `fix:` إصلاح خطأ برمجي أو رابط معطوب (`fix: handle empty json payload`)
- `docs:` تحسين شرح أو توثيق (`docs: clarify Colab secrets step`)

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في المشروع | كيف تتجنبه؟ |
| :--- | :--- | :--- |
| رفع ملفات أوزان النماذج (`*.pt`، `*.safetensors`) أو بيانات CSV ضخمة | يتجمد GitHub وتتضخم الذاكرة للأبد في سجل Git | استعمل `.gitignore` الصارم + Git LFS أو تخزين سحابي للبيانات |
| رفع مفتاح API داخل كود ثم حذفه في Commit تالٍ | يبقى المفتاح ظاهراً في تاريخ Git (`git log`)! | احفظ الأسرار في `.env` (المتجاهل) أو Colab Secrets، وألغِ أي مفتاح تسرّب فوراً |
| كتابة رسائل مثل `update` أو `fix2` | يستحيل تتبع سبب ظهور خطأ بعد أسبوع | اكتب رسالة قصيرة بصيغة الأمر تشرح *ماذا* ولماذا |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Pro Git Book (v2)](https://git-scm.com/book/en/v2) — الكتاب المرجعي المفتوح لإتقان Git وإدارة الفروع والدمج وتاريخ التعديلات.
- [GitHub Docs — Pull Requests & Collaboration](https://docs.github.com/en/pull-requests) — التوثيق الرسمي لتنظيم المراجعات البرمجية والعمل الجماعي عبر Pull Requests.

### ب) مصادر إضافية مختارة
- [Learn Git Branching (Interactive)](https://learngitbranching.js.org/) — محاكاة بصرية تفاعلية ممتازة لفهم الفروع والدمج (`merge` و`rebase`).
- [Conventional Commits Specification](https://www.conventionalcommits.org/) — المعيار المبسط لكتابة رسائل Commit احترافية.



### ج) شروحات فيديو مختارة (YouTube)
- [Elzero Web School — Learn Git and GitHub — سلسلة Git وGitHub الكاملة (20 درساً)](https://www.youtube.com/playlist?list=PLDoPjvoNmBAw4eOj58MZPakHjaO3frVMF) *(عربي)* — *إدارة الإصدارات والفروع والتعاون عبر Git وGitHub بالعربية.*
- [freeCodeCamp.org — Git and GitHub for Beginners (Crash Course)](https://www.youtube.com/watch?v=RGOj5yH7evk) *(EN)* — *تطبيق عملي سريع على الفروع والدمج وطلبات السحب.*
- [freeCodeCamp.org — Git & GitHub Crash Course for Beginners](https://www.youtube.com/watch?v=mAFoROnOfHs) *(EN)* — *دليل عملي محدّث لإدارة المستودعات وحل التعارضات.*

---

## 5. التطبيق العملي (`examples/`)

- [`examples/ml-project.gitignore`](examples/ml-project.gitignore) — قالب `.gitignore` جاهز لمشاريع الذكاء الاصطناعي (يتجاهل `.venv`، `.env`، نقاط حفظ Jupyter، وأوزان النماذج الكبيرة).
- [`examples/git_workflow_demo.py`](examples/git_workflow_demo.py) — سكربت آمن ينشئ مستودعاً مؤقتاً داخل مجلد `/tmp` معزول، وينفذ دورة `init → commit → branch → merge → log --graph` ويعرض المخرجات خطوة بخطوة:

```bash
python3 examples/git_workflow_demo.py
```

---

## 6. الواجب الخفيف (`assignment.md`)

تدرّب عملياً على إنشاء فرع وحل تعارض دمج بسيط في 20 دقيقة عبر:
- 📄 **[افتح ملف الواجب الخفيف هنا (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين `Working Tree` و`Staging` و`Commit` و`Remote`.
- [ ] حماية `.env` و`.venv` والبيانات الكبيرة عبر `.gitignore`.
- [ ] تشغيل [`examples/git_workflow_demo.py`](examples/git_workflow_demo.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ الوحدة السابقة](../02-python/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../04-documentation-and-technical-writing/README.md)
