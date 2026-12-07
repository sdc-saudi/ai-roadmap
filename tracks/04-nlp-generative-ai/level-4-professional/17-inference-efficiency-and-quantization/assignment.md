# الواجب الخفيف — `Inference efficiency and quantization` | كفاءة الاستدلال والتكميم (Quantization)

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** اختبار تأثير القيم الشاذة (`Outliers`) على التكميم بدقة `INT4` وإيجاد أقصى `batch_size` يناسب ذاكرة GPU بحجم `24 GiB`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/kv_cache_and_quantization.py`](examples/kv_cache_and_quantization.py) وراجع قيم `SQNR` ونسبة الضغط (`compression`) لكلٍّ من `INT8` و`INT4`.
2. **الخطوة 2:** عدّل صفاً واحداً في مصفوفة `weights` بوضع قيمة شاذة `weights[0][0] = 3.5` وقارن `SQNR` لتكميم `INT4` مع `group_size=64` مقابل `group_size=8`.
3. **الخطوة 3:** اكتب دالة `max_batch_for_vram(vram_gb=24.0, model_gb=4.5, seq_len=8192)` تستخدم `calculate_kv_cache_gb` لحساب أكبر `batch_size` آمن قبل تجاوز الذاكرة.
4. **الخطوة 4:** تحقق من أن `group_size=8` يعطي `SQNR` أعلى بكثير من `group_size=64` عند وجود القيمة الشاذة.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تحسّن ملحوظ في `SQNR` عند تصغير `group_size` إلى `8` في وجود القيمة الشاذة.
- [ ] إرجاع عدد صحيح موجب من دالة `max_batch_for_vram` يتوافق مع `model_gb + kv_cache <= vram_gb`.
- [ ] نجاح جميع الفحوصات الأصلية دون كسر.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/kv_cache_and_quantization.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- طبّق **التكميم غير المتماثل (`Asymmetric Quantization` مع `zero_point`)** وقارن خطأه على مصفوفة أوزان موجبة بالكامل.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. في `max_batch_for_vram`: احسب `kv_per_req = calculate_kv_cache_gb(..., batch_size=1)` ثم `int((vram_gb - model_gb) // kv_per_req)`.
2. وجود قيمة شاذة واحدة يرفع `scale` في مجموعتها فقط؛ لذا تصغير `group_size` يحمي بقية الأوزان في الصف.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
