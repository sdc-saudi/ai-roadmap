# الواجب الخفيف — `Python` | أساسيات لغة بايثون الحديثة

> **المدة المقترحة:** 25 دقيقة · **المستوى:** إلزامي (محطة صفر)  
> **الهدف:** كتابة دوال نظيفة لمعالجة البيانات باستخدام **Type Hints** و**`@dataclass`** دون أخطاء القيم الافتراضية القابلة للتعديل.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** افتح وشغّل [`examples/typed_pipeline.py`](examples/typed_pipeline.py) أو افتح [`notebook.ipynb`](notebook.ipynb) على Google Colab.
2. **الخطوة 2:** أنشئ في ملف تجريبي أو في خلية التمرين داخل الدفتر دالة جديدة باسم `filter_records_by_min_words(records, min_words=3)`:
   - تقبل `list[TicketRecord]` ومعاملاً اختيارياً `min_words: int = 3`.
   - تُرجع فقط السجلات التي عدد كلماتها أكبر من أو يساوي `min_words`.
3. **الخطوة 3:** أضف دالة `append_audit_tag(record_tags=None, new_tag="reviewed")` تُرجع `list[str]` جديدة دون تعديل القائمة الأصلية ودون استخدام `record_tags=[]` في تعريف الدالة.
4. **الخطوة 4:** اختبر الدالتين على 3 حالات: قائمة طبيعية، قائمة فارغة `[]`، واستدعاء متكرر للدالة `append_audit_tag` للتأكد من عدم تسرب العناصر بين الاستدعاءات.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] جميع الدوال تحتوي على Type Hints واضحة للمدخلات والمخرجات.
- [ ] دالة `append_audit_tag` لا تستخدم قائمة افتراضية قابلة للتعديل (`[]`).
- [ ] استدعاء `append_audit_tag()` مرتين متتاليتين يُرجع `["reviewed"]` في المرتين وليس `["reviewed", "reviewed"]`.
- [ ] جميع فحوصات `assert` تعمل بنجاح عند تشغيل [`examples/typed_pipeline.py`](examples/typed_pipeline.py):
  ```bash
  python3 examples/typed_pipeline.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استخدم `tags = list(record_tags) if record_tags is not None else []` داخل الدالة حتى لا تعدّل القائمة التي مرّرها المستدعي.
2. يمكنك تصفية السجلات بسطر واحد واضح: `[r for r in records if r.word_count >= min_words]`.

</details>

---

[⬅️ العودة إلى صفحة الوحدة](README.md)
