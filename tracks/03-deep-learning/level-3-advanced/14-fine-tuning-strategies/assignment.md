# الواجب الخفيف — `Fine-tuning strategies` | استراتيجيات الضبط الدقيق (Fine-Tuning)

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتقدم (`Advanced`)  
> **الهدف:** إضافة دالة دمج الأوزان `merge_weights()` والتحقق من التطابق التام لخرج النموذج المدمج مقارنة بخرج `LoRA` المنفصل.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/lora_adapter_finetune.py`](examples/lora_adapter_finetune.py) ولاحظ بقاء `W0` دون أي تعديل وهبوط الخسارة.
2. **الخطوة 2:** أضف دالة `merge_weights()` داخل `LoRALinear` تحسب `W_merged[i][j] = W0[i][j] + scaling * sum_r(B[i][r] * A[r][j])`.
3. **الخطوة 3:** بعد `40` خطوة تدريب، احسب خرج `W_merged @ x` وقارنه مع خرج `lora.forward(x)` على `5` متجهات إدخال عشوائية.
4. **الخطوة 4:** أضف دالة `estimate_qlora_gb(params_b, lora_ratio)` تقارن ذاكرة `Full FP16+Adam` (`16B/param`) مع `QLoRA 4-bit` (`~0.5B/param + adapters`).

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] يتطابق خرج `W_merged @ x` مع خرج `lora.forward(x)` بهامش خطأ أقل من `1e-10`.
- [ ] تؤكد الحسابات انخفاض ذاكرة تدريب نموذج `7B` بأكثر من `75%` في وضع `QLoRA`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/lora_adapter_finetune.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- درّب `LoRALinear` بالرتب `r=1, 2, 4` على المهمة نفسها وقارن سرعة التقارب مقابل عدد المعاملات.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. ضرب المصفوفتين `B (out x r)` في `A (r x in)` ينتج مصفوفة مطابقة لأبعاد المصفوفة الأساسية `W0 (out x in)`.
2. تذكّر ضرب ناتج `B @ A` في `self.scaling` (`alpha / rank`) قبل إضافته إلى `W0`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
