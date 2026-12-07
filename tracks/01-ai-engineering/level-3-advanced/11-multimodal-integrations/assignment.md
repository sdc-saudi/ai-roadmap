# الواجب الخفيف — `Multimodal integrations` | التكامل متعدد الوسائط

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** دعم صيغة صور جديدة عبر البايتات السحرية (`RIFF....WEBP`) وإضافة حقل بصمة التحقق (`sha256`) لمنع تكرار المعالجة.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/multimodal_payload_router.py`](examples/multimodal_payload_router.py) ولاحظ كيف رفض ملف `spoofed_exe` والملف المتجاوز للحد الأقصى.
2. **الخطوة 2:** وسّع دالة `sniff_magic_mime()` لتتعرف على صيغة `image/webp` (تبدأ بالبايتات `b"RIFF"` وتحتوي على `b"WEBP"` في المواضع `8:12`).
3. **الخطوة 3:** أضف بصمة `hashlib.sha256(raw_bytes).hexdigest()[:16]` إلى المخرجات الموحدة بحيث يتجنب النظام إعادة استدعاء Vision LLM لنفس الصورة المكررة.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] الصيغة `image/webp` تمر عبر مسار `vision_llm` وتنتج `data:image/webp;base64,...`.
- [ ] الملفات المزيفة (نص عادي أو EXE أُعيدت تسميته إلى `.webp`) تُرفض برسالة خطأ واضحة.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/multimodal_payload_router.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. فحص رأس WEBP:
   ```python
   if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
       return "image/webp"
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
