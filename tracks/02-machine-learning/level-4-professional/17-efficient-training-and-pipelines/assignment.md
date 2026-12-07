# الواجب الخفيف — `Efficient training and pipelines` | التدريب الفعّال وخطوط المعالجة

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المحترف (`Professional`)  
> **الهدف:** مقارنة سرعة التقارب وزمن `p95` بين `batch_size=8` و`batch_size=64` والتحقق من سلامة ملف `JSON`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/modular_ml_pipeline.py`](examples/modular_ml_pipeline.py) ولاحظ رقم `best_epoch` وحجم ملف `JSON`.
2. **الخطوة 2:** درّب نسختين من `ModularMLPipeline` بحجم دفعة `batch_size=8` مقابل `batch_size=64` وقارن `best_epoch` ودقة الاختبار وزمن التدريب الكلي بالمللي ثانية.
3. **الخطوة 3:** اختبر تمرير صف يحتوي على كل قيمه `None` عبر `reloaded.predict_proba` وتأكد من خروجه باحتمال صالح دون خطأ.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] بقاء `max_skew == 0.0` بعد التدوير عبر `to_json` و`from_json`.
- [ ] إرجاع احتمال صالح في `[0, 1]` حتى لو كانت جميع قيم صف الاختبار مفقودة (`None`).
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/modular_ml_pipeline.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استعمل `time.perf_counter()` قبل وبعد `.fit(...)` لقياس زمن التدريب لكل قيمة `batch_size`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
