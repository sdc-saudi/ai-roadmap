# الواجب الخفيف — `Transformer NLP pipelines` | خطوط معالجة اللغة المعتمدة على المحولات

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Intermediate`)  
> **الهدف:** توسيع `scaled_dot_product_attention` لدعم `attention_mask` للرموز المحشوة (`<PAD>`) وحساب `Head` ثانٍ للانتباه.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/transformer_pipeline_sim.py`](examples/transformer_pipeline_sim.py) وقارن أوزان الانتباه بين `Encoder` و`Decoder`.
2. **الخطوة 2:** أضف معاملاً اختيارياً `key_padding_mask: list[int] | None = None` بحيث إذا كان `mask[j] == 0` يُحجب العمود `j` بقيمة `-1e9` قبل `softmax`.
3. **الخطوة 3:** اختبر الدالة على جملة بطول `4` رموز مع آخر رمزين `<PAD>` (`mask=[1, 1, 0, 0]`) وتأكد من أن أوزان الانتباه للرمزين الأخيرين تساوي `0.0`.
4. **الخطوة 4:** جرّب `batch_size=8` وقارن `elapsed_ms` مقابل `batch_size=1`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تصفير أوزان الانتباه على جميع مواقع `key_padding_mask == 0`.
- [ ] بقاء مجموع أوزان كل صف في مصفوفة الانتباه مساوياً `1.0`.
- [ ] انخفاض عدد الدفعات وزمن التنفيذ عند زيادة `batch_size`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/transformer_pipeline_sim.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- اكتب دالة `multi_head_attention(q, k, v, num_heads=2)` تقسّم الأبعاد `d_model` إلى رأسين وتدمج ناتجهما.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. في `scaled_dot_product_attention`: ادمج الشرط `if (causal and j > i) or (key_padding_mask and key_padding_mask[j] == 0): raw_scores.append(-1e9)`.
2. تأكد من أن `key_padding_mask[0] == 1` على الأقل لتفادي قسمة على صفر عند غياب أي رمز صالح.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
