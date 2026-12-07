# الواجب الخفيف — `Experiment tracking and reproducibility` | تتبع التجارب وقابلية التكرار

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المحترف (`Professional`)  
> **الهدف:** تطوير `RunManifest` لتضمين `code_version` وإضافة دالة ترشيح `filter_runs(min_acc=0.85)`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/experiment_tracker.py`](examples/experiment_tracker.py) وتفحّص أسطر `JSONL` الناتجة.
2. **الخطوة 2:** أضف حقل `code_version: str = "v1.0.0"` إلى `RunManifest` وإلى `config_sha256`.
3. **الخطوة 3:** أضف دالة `filter_runs(min_acc)` في `JSONLExperimentTracker` تعيد التجارب التي تجتاز العتبة مرتبة تنازلياً حسب `val_acc`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تتغير قيمة `config_sha256` عند تغيير `code_version`.
- [ ] ترفض `filter_runs(0.85)` التجارب الضعيفة وتُبقي التجارب الناجحة مرتّبة.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/experiment_tracker.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. مرّر `"code_version": code_version` داخل القاموس المرسل إلى `sha256_canonical(...)`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
