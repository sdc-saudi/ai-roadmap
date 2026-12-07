# الواجب الخفيف — `Data and model versioning` | إدارة إصدارات البيانات والنماذج

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** إضافة التحقق من سلامة النسب (`verify_integrity`) لاكتشاف أي بصمة مفقودة أو تالفة في مخزن الكائنات.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/content_version_store.py`](examples/content_version_store.py) ولاحظ كيف تم التخلص من تكرار `data/eval.csv` في المخزن.
2. **الخطوة 2:** أضف دالة `verify_integrity(tag)` إلى `ContentVersionStore` تتحقق من وجود كل بصمات `manifest.files` و`manifest.model_hash` داخل `self.objects` ومن مطابقة `sha256_bytes(self.objects[h]) == h`.
3. **الخطوة 3:** أضف اختباراً إيجابياً للدالة `verify_integrity("v1.1.0")` ثم اختباراً سلبياً يحذف كائناً من `store.objects` ويتحقق من رفضه برسالة خطأ واضحة.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] التأكد من مطابقة التجزئة الفعلية لكل كائن مخزّن مع معرفه `SHA-256`.
- [ ] اكتشاف الكائنات المفقودة أو الفاسدة فوراً عبر استثناء واضح.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/content_version_store.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. افحص كل ملف ووزن نموذج داخل `verify_integrity`:
   ```python
   m = self.manifests[tag]
   for label, h in [*m.files.items(), ("model", m.model_hash)]:
       if h not in self.objects:
           raise KeyError(f"Dangling hash for {label}: {h}")
       if sha256_bytes(self.objects[h]) != h:
           raise ValueError(f"Corrupted object for {label}: {h}")
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
