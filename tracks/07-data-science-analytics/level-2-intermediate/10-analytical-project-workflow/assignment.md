# الواجب الخفيف — `Analytical project workflow` | منهجية إدارة المشاريع التحليلية

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** إضافة قارئ إعدادات نصي (`from_kv_text`) ومقارنة أثر تغيير `iqr_multiplier` بين `1.5` و`2.0` في بيان التشغيل.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/reproducible_workflow_runner.py`](examples/reproducible_workflow_runner.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجاته بالتفصيل.
2. **الخطوة 2:** أضف دالة `from_kv_text(cls, text: str)` إلى `AnalysisConfig` تحلل سطور `key: value` دون مكتبات خارجية.
3. **الخطوة 3:** شغّل `run_reproducible_pipeline` مرتين بإعدادين (`iqr_multiplier=1.5` مقابل `2.0`) وتحقق من بقاء `data_hash` متطابقاً وتغير `config_hash`.
4. **الخطوة 4:** تحقق عبر `try ... except ValueError` من رفض التشغيل إذا كان `min_sample_size=200` والبيانات `150` صفاً فقط.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تطابق `data_hash` مع اختلاف `config_hash` عند تغيير معامل الـ IQR فقط.
- [ ] إطلاق `ValueError` عند الإخلال بشرط `min_sample_size`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/reproducible_workflow_runner.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لتحليل نص `key: value`: قسّم السطور واستخدم `k, v = line.split(':', 1)`.
2. تذكر أن `data_hash` يعتمد على `seed` و`n_records` ولذلك لن يتغير بتغير `iqr_multiplier`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
