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

## 1. نبذة ولماذا يهمك هذا الموضوع؟

في مشاريع الذكاء الاصطناعي والبيانات، ستجرّب عشرات التعديلات على النماذج والبيانات والـ Prompts. بدون **Git و GitHub** تفقد النسخة التي كانت تعمل قبل ساعة، ويتحول العمل الجماعي إلى إرسال ملفات باسم `final_v3_really_final.py`.  
علاوة على ذلك، حسابك على GitHub هو **سيرتك الذاتية العملية**؛ فبقدرتك على استخدام الفروع (`Branches`)، وكتابة رسائل Commit واضحة، وفتح `Pull Requests` نظيفة، تصبح جاهزاً فوراً للمساهمة في هذا المستودع وفي أي فريق هندسي.

---

## 2. أهداف التعلم (Learning Objectives)

بنهاية هذه الوحدة ستكون قادراً على:

1. فهم المناطق الأربع في Git (`Working Directory`, `Staging Area`, `Local Repo`, `Remote Repo`).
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

### ب) أوامر Git اليومية التي تكفيك لـ 90% من عملك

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
| رفع ملفات أوزان النماذج (`*.pt`, `*.safetensors`) أو بيانات CSV ضخمة | يتجمد GitHub وتتضخم الذاكرة للأبد في سجل Git | استعمل `.gitignore` الصارم + Git LFS أو تخزين سحابي للبيانات |
| رفع مفتاح API داخل كود ثم حذفه في Commit تالٍ | يبقى المفتاح ظاهراً في تاريخ Git (`git log`)! | احفظ الأسرار في `.env` (المتجاهل) أو Colab Secrets، وألغِ أي مفتاح تسرّب فوراً |
| كتابة رسائل مثل `update` أو `fix2` | يستحيل تتبع سبب ظهور خطأ بعد أسبوع | اكتب رسالة قصيرة بصيغة الأمر تشرح *ماذا* ولماذا |

---

## 4. المصادر التعليمية المنتقاة

### أ) المرجع المعتمد في خريطة SDC (PDF)
- [Pro Git Book (v2)](https://git-scm.com/book/en/v2) — راجع الفصول `1` و`2` و`3` (الأساسيات، الفروع، وحل التعارضات).

### ب) مصادر مركزة خاصة بهذه الوحدة
- [GitHub Docs — Collaborating with Pull Requests](https://docs.github.com/en/pull-requests) — الدليل الرسمي لفتح ومراجعة الـ Pull Requests.
- [Learn Git Branching (Interactive)](https://learngitbranching.js.org/) — محاكاة بصرية تفاعلية ممتازة لفهم الفروع والدمج (`merge` و`rebase`).
- [Conventional Commits Specification](https://www.conventionalcommits.org/) — المعيار المبسط لكتابة رسائل Commit احترافية.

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

- [ ] أميّز بين `Working Tree` و`Staging` و`Commit` و`Remote`.
- [ ] أعرف كيف أحمي `.env` و`.venv` والبيانات الكبيرة عبر `.gitignore`.
- [ ] شغّلت [`examples/git_workflow_demo.py`](examples/git_workflow_demo.py) وأتممت [`assignment.md`](assignment.md).

---

[⬅️ الوحدة السابقة](../02-python/README.md) · [🧭 محطة صفر](../README.md) · [🏠 الرئيسية](../../README.md) · [الوحدة التالية ➡️](../04-documentation-and-technical-writing/README.md)
