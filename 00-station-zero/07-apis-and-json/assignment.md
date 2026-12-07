# الواجب الخفيف — `APIs & JSON` | واجهات البرمجة وتنسيق JSON

> **المدة المقترحة:** 25 دقيقة · **المستوى:** إلزامي لمسارات التطبيق (`Applied Mandatory`)  
> **الهدف:** كتابة مدقق صارم لبنية استجابة JSON (`Schema Validator`) واختبار تعامل العميل مع الأخطاء الشائعة (`401`، `422`، `429`).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/rest_client_and_schema.py`](examples/rest_client_and_schema.py) (أو افتح [`notebook.ipynb`](notebook.ipynb) على Colab) وراقب كيف تتعامل الدالة مع `401` و`429` ومعالجة النص العربي بترميز `UTF-8`.
2. **الخطوة 2:** اكتب دالة باسم `validate_chat_payload(data: dict)` تتحقق من بنية استجابة نموذج محادثة تحتوي على:
   - `"id"`: نص غير فارغ (`str`).
   - `"model"`: نص غير فارغ (`str`).
   - `"usage"`: قاموس يحتوي على مفتاحي `"prompt_tokens"` و`"completion_tokens"` كأعداد صحيحة `>= 0`.
   - `"choices"`: قائمة غير فارغة تحتوي كل عنصر فيها على `"message": {"role": ..., "content": ...}`.
3. **الخطوة 3:** اختبر `validate_chat_payload` على:
   - استجابة صحيحة كاملة (تمر دون استثناء).
   - استجابة ينقصها `"usage"` أو تحوي `choices=[]` (ترفع `ValueError` واضحة).

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] ترفض الدالة المدخلات الناقصة أو ذات الأنواع الخاطئة برسالة خطأ واضحة.
- [ ] تحافظ دالة التسلسل على الحروف العربية عند استخدام `json.dumps(..., ensure_ascii=False)`.
- [ ] تم التحقق من تشغيل المثال دون أخطاء:
  ```bash
  python3 examples/rest_client_and_schema.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. افحص `isinstance(data.get("choices"), list) and len(data["choices"]) > 0` قبل الوصول إلى `data["choices"][0]`.
2. تذكر: في بايثون `isinstance(True, int)` ترجع `True`! لذا إذا أردت التحقق الصارم من الأعداد الصحيحة استبعد `bool` عبر `isinstance(val, int) and not isinstance(val, bool)`.

</details>

---

[⬅️ العودة إلى صفحة الوحدة](README.md)
