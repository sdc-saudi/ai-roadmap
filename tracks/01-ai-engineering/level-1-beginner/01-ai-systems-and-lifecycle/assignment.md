# الواجب الخفيف — `AI systems & lifecycle` | أنظمة الذكاء الاصطناعي ودورة حياتها

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** توسيع خط المعالجة (`AISystemPipeline`) لحفظ استبدال النماذج دون كسر التطبيق وتطبيق قاعدة تحقق إضافية على المخرجات.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/ai_lifecycle_simulator.py`](examples/ai_lifecycle_simulator.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع مخرجات المراحل الخمس.
2. **الخطوة 2:** أنشئ محوّل نماذج جديداً يطبّق `ModelAdapter` باسم `StrictPriorityAdapter` يعيد أولوية `"critical"` إذا وردت كلمة `"outage"` أو `"انقطاع"`.
3. **الخطوة 3:** حدّث دالة `validate_output` بحيث ترفض أي قيمة لحقل `priority` خارج القائمة المسموحة `{"low", "medium", "high", "critical"}`.
4. **الخطوة 4:** مرّر `3` تذاكر اختبارية (إحداها فارغة والأخرى فيها `"انقطاع"`) وتحقق من تسجيل جميع المحاولات في `telemetry_log`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] استبدال `MockLLMAdapter` بالمحوّل `StrictPriorityAdapter` يتم دون تغيير سطر واحد داخل `AISystemPipeline.run()`.
- [ ] ترفض دالة `validate_output` أي قيمة أولوية غير معروفة برسالة `ValueError`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/ai_lifecycle_simulator.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. تحقق من الأولوية عبر:
   ```python
   allowed_priorities = {"low", "medium", "high", "critical"}
   if data["priority"] not in allowed_priorities:
       raise ValueError(f"Unsupported priority: {data['priority']}")
   ```
2. فكرة نمط `Adapter` هي فصل *ما يطلبه النظام* عن *مزوّد النموذج* الذي ينفذه.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
