# الواجب الخفيف — `Prompt design & structured output` | هندسة الأوامر والمخرجات المهيكلة

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** توسيع عقد JSON Schema بإضافة حقل اللغة والتأكد من صمود المدقق أمام الأخطاء الهيكلية.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/structured_extractor.py`](examples/structured_extractor.py) (أو [`notebook.ipynb`](notebook.ipynb) على Colab) وتتبع كيف انكشف الخطأ `"urgent"` ثم أُصلح في المحاولة الثانية.
2. **الخطوة 2:** وسّع `TicketExtraction` ودالة `validate_ticket_json()` في تمرين الدفتر أو ملف مستقل لإضافة حقل `"language"` يقبل فقط `{"ar", "en", "mixed"}`.
3. **الخطوة 3:** أنشئ حالتي اختبار جديدتين:
   - حالة نصها `"true"` (string بدل `bool`) لحقل `needs_human` — وتأكد أن المدقق يرفضها ولا يمررها.
   - حالة صالحة مغلّفة بعلامات ```` ```json ```` وبها نص عربي في `summary`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] المدقق يرفض `"true"` بصيغة نص (`str`) عندما يكون المطلوب `bool`.
- [ ] المدقق يقبل القيم المحددة في `{"ar", "en", "mixed"}` ويرفض أي لغة خارجها.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/structured_extractor.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لفحص `language`:
   ```python
   if data.get("language") not in {"ar", "en", "mixed"}:
       raise ValueError("language must be 'ar', 'en', or 'mixed'")
   ```
2. في Python: `isinstance(True, bool)` صحيحة، لكن احذر عند التحقق من `int` لأن `isinstance(True, int)` ترجع `True` أيضاً!

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
