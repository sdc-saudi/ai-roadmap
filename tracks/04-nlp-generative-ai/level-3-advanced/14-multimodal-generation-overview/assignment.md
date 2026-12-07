# الواجب الخفيف — `Multimodal generation overview` | مدخل إلى التوليد متعدد الوسائط

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** إضافة آلية خفض تلقائي للدقة (`auto_downgrade_detail`) عند تجاوز حد السياق وفحص تطابق التلميح البصري مع الصوت.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/multimodal_payload_fusion.py`](examples/multimodal_payload_fusion.py) وراجع تفصيل الرموز بين النص والصورة والصوت.
2. **الخطوة 2:** أضف دالة `build_adaptive_payload(...)` تحاول أولاً بناء الحزمة بوضع `high`، وإذا تجاوزت `max_context_tokens` (مثلاً `600`) تخفض تلقائياً `detail='low'` وتعيد المحاولة.
3. **الخطوة 3:** أضف فحصاً بسيطاً `cross_modal_topic_overlap(image.caption_hint, audio.transcript)` يتحقق من وجود رابط مشترك (مثل كلمة `'فاتورة'`) بين الصورة والصوت.
4. **الخطوة 4:** اختبر حالة صورة بحجم `2048x2048` تحت سقف `600` رمز وتأكد من نجاح الخفض التلقائي.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] نجاح `build_adaptive_payload` في تحويل الصورة إلى `detail='low'` عند تجاوز `600` رمز.
- [ ] تطابق عدد الرموز لصورة `2048x2048` في الوضع `high` مع `85 + 170 * 16 = 2805`.
- [ ] عدم قبول ملف ببايتات غير صالحة.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/multimodal_payload_fusion.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف دعم صيغة `WEBP` عبر التحقق من `RIFF....WEBP` داخل `detect_mime()`.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استدعِ `build_multimodal_payload` داخل `try ... except ValueError`، ثم استنسخ `ImageAttachment` بقيمة `detail='low'` في فرع `except`.
2. في صيغة `WEBP`: يبدأ الملف بتوقيع `b'RIFF'` في أول 4 بايتات وتوقيع `b'WEBP'` عند البايت `8:12`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
