# الواجب الخفيف — `Text representations and embeddings` | تمثيلات النصوص والتضمينات (Embeddings)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** تنفيذ مسافة إقليدية ومزج درجات `TF-IDF` و`Dense Embedding` لترتيب أفضل للوثائق.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/tfidf_and_embeddings_search.py`](examples/tfidf_and_embeddings_search.py) وقارن ترتيب الوثائق بين `TF-IDF` و`DenseProjectionEmbedder`.
2. **الخطوة 2:** أضف دالة `euclidean_distance(a, b)` وتحقق حسابياً من العلاقة `d^2 = 2 * (1 - cosine_similarity(a, b))` للمتجهات المطبّعة بمعيار `L2`.
3. **الخطوة 3:** اكتب دالة `hybrid_score(q, d, alpha=0.4)` تجمع `alpha * tfidf_sim + (1 - alpha) * dense_sim` واختبرها على استعلامين.
4. **الخطوة 4:** أضف اختباراً يتأكد من عدم حدوث `ZeroDivisionError` عند تمرير نص مكوّن من رموز ترقيم فقط.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تطابق المسافة الإقليدية التربيعية مع `2 * (1 - cos)` بهامش `< 1e-6`.
- [ ] نجاح `hybrid_score` في تصنيف الوثيقة الصحيحة في المركز الأول.
- [ ] معالجة النصوص الفارغة أو الخالية من الأحرف بإرجاع درجة `0.0`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/tfidf_and_embeddings_search.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- أضف قائمة كلمات توقف عربية وإنجليزية (`stopwords`) داخل `normalize_tokens` وقس أثرها على دقة `TF-IDF`.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. للتحقق من العلاقة الرياضية: `sum((x - y) ** 2 for x, y in zip(a, b))` يجب أن يساوي تقريباً `2.0 * (1.0 - cosine_similarity(a, b))`.
2. عند `norm == 0`، تعيد `l2_normalize` متجه أصفار وبالتالي يصبح حاصل الجداء القياسي `0.0` تلقائياً.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
