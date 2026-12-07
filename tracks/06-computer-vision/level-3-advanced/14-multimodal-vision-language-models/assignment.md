# الواجب الخفيف — `Multimodal vision-language models` | نماذج الرؤية واللغة متعددة الوسائط

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** تنفيذ تجميع القوالب النصية (`Prompt Ensembling`) وبناء دالة استرجاع صور من النص (`Text-to-Image Search`).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/clip_zero_shot_vlm.py`](examples/clip_zero_shot_vlm.py) ولاحظ احتمالات التصنيف الصفري بالإنجليزية والعربية.
2. **الخطوة 2:** أضف دالة `ensemble_text_embedding(templates)` التي تحسب `encode_text_clip` لقائمة قوالب، ثم تحسب متوسطها وتعيد تطبيعه بدالة `l2_normalize`.
3. **الخطوة 3:** أضف دالة `search_images_by_text(query, image_bank)` التي تقارن متجه الاستعلام النصي بمجموعة مشاهد مفهرسة وترتبها تنازلياً حسب التشابه.
4. **الخطوة 4:** مرّر الاستعلام `"غابة green nature"` وتحقق من عودة صورة `"green_forest"` في المرتبة الأولى.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] يكون متجه التجميع النصي مطبّعاً بطول إقليدي `1.0`.
- [ ] تتطابق نتائج البحث الثنائي اللغة (`EN / AR`) مع المشهد البصري الصحيح في الصدارة.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/clip_zero_shot_vlm.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. لتجميع قائمة متجهات بطول `6`:
   ```python
   embs = [encode_text_clip(t) for t in templates]
   avg = [sum(e[i] for e in embs) / len(embs) for i in range(6)]
   return l2_normalize(avg)
   ```
2. يدعم المعجم في المثال كلمات عربية وإنجليزية معاً؛ لذا دمج اللغتين يرفع قوة التطابق.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
