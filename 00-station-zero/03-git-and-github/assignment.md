# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | Git وحل التعارضات وحماية الأسرار

> **المدة المقترحة:** 25 دقيقة · **المجموعة:** إلزامية (محطة صفر) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تنفيذ تفرّع آمن، وإحداث تعارض دمج حتمي وحلّه دون بقايا علامات تعارض، وإثبات تغطية `.gitignore` عبر `git check-ignore` مع اجتياز حزمة `pytest` آلياً.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء جميع الشروط التالية آلياً في [`tests/test_git_checkpoint.py`](tests/test_git_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **سير عمل فرع الميزة (`--no-ff`)** | `working_tree_clean == True` | إنشاء فرع `feat/add-eval-script` ودمجه في `main` داخل مستودع مؤقت مع شجرة عمل نظيفة |
| **رصد تعارض الدمج الحتمي** | `1 block detected` | فشل الدمج التلقائي وظهور `<<<<<<<`/`=======`/`>>>>>>>` بين `threshold: 0.78` و`threshold: 0.82` |
| **الحل البرمجي النظيف للتعارض** | `has_conflict_markers == False` | نجاح استراتيجيات `ours` و`theirs` و`both` والقيمة المخصصة (`0.80`) مع إتمام Merge Commit نظيف |
| **تغطية `ml-project.gitignore` الفعلية** | `audit.ok == True` | إثبات تجاهل `.env` و`.venv/` و`*.safetensors` و`*.gguf` و`*.pt` و`data/raw/*.csv` عبر `git check-ignore` والسماح بملفي `.env.example` و`sample_orders.csv` |
| **تنفيذ السكربت المعزول دون أخطاء** | `exit 0` | تشغيل [`examples/git_workflow_demo.py`](examples/git_workflow_demo.py) بنجاح دون أي تعديل على المستودع الحقيقي |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — تشغيل معمل الفروع وحل التعارضات المؤتمت (5 دقائق)
شغّل المعمل المرفق وراجع المخرجات الثلاثة (دمج `--no-ff`، وتعارض `model_config.yaml` وحلّه، وفحص `git check-ignore`):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/git_workflow_demo.py
```

### المهمة 2 — إحداث وحل تعارض دمج يدوياً في مستودع مؤقت معزول (10 دقائق)
نفّذ التجربة التالية في `/tmp/sdc-git-lab` حتى تمارس حل التعارض بيدك:

```bash
mkdir -p /tmp/sdc-git-lab && cd /tmp/sdc-git-lab
git init -b main
printf "model: baseline\nthreshold: 0.70\n" > model_config.yaml
git add model_config.yaml && git commit -m "chore: initial config"

git switch -c feat/tune-threshold
printf "model: baseline\nthreshold: 0.82\n" > model_config.yaml
git add model_config.yaml && git commit -m "feat: raise threshold to 0.82"

git switch main
printf "model: baseline\nthreshold: 0.78\n" > model_config.yaml
git add model_config.yaml && git commit -m "fix: set main threshold to 0.78"

git merge feat/tune-threshold || true
git diff --name-only --diff-filter=U
```

افتح `model_config.yaml`، واحذف علامات `<<<<<<<` و`=======` و`>>>>>>>` مع اختيار `threshold: 0.80`، ثم أكمل الدمج وتحقق من نظافة الشجرة:

```bash
git add model_config.yaml
git commit -m "merge: calibrate final threshold to 0.80"
git status
git log --oneline --graph --decorate
```

### المهمة 3 — فحص `.gitignore` وتشغيل بوابة `pytest` (10 دقائق)
انسخ [`examples/ml-project.gitignore`](examples/ml-project.gitignore) إلى `/tmp/sdc-git-lab/.gitignore` وجرّب أمر `git check-ignore -v .env .env.example weights/model.safetensors`، ثم شغّل بوابة الاختبار الآلية من داخل مجلد الوحدة:

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_git_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للوحدة `04`

- [ ] اختفاء علامات `<<<<<<<` و`=======` و`>>>>>>>` بالكامل من `model_config.yaml` بعد الحل اليدوي والبرمجي.
- [ ] ظهور `nothing to commit, working tree clean` بعد إتمام Merge Commit.
- [ ] التحقق عبر `git check-ignore` من حجب `.env` وأوزان النماذج (`*.safetensors` و`*.gguf` و`*.pt`) والسماح بملف `.env.example`.
- [ ] اجتياز جميع اختبارات [`tests/test_git_checkpoint.py`](tests/test_git_checkpoint.py) بنسبة `100%`.

[العودة إلى صفحة الوحدة](README.md)
