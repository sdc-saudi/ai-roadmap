# الواجب الخفيف — `Architecture selection and benchmarking` | اختيار المعمارية والقياس المعياري

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المحترف (`Professional`)  
> **الهدف:** إضافة فحص تغيّر طول السياق (`seq_len = 128, 512, 2048`) على `profile_transformer` وضم قيد ميزانية الذاكرة (`max_mem_mb`) إلى `pareto_frontier`.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/arch_pareto_benchmark.py`](examples/arch_pareto_benchmark.py) ولاحظ استبعاد النموذج ذي الطول `1024` عند حد `25ms`.
2. **الخطوة 2:** عدّل `pareto_frontier` لتقبل أيضاً قيد `max_memory_mb: float` وترفض أي معمارية تتجاوزه.
3. **الخطوة 3:** اطبع جدولاً يقارن `profile_transformer` عند `seq_len` بقيم `128` و`512` و`2048` وراقب قفزة `act_memory_mb`.
4. **الخطوة 4:** أضف مرشحاً هجيناً (`CNN-Stem + Small-Transformer`) واحسب موقعه على منحنى `Pareto`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تتضاعف ذاكرة التفعيلات وتنمو بأكثر من `10x` عند الانتقال من `seq_len=512` إلى `2048`.
- [ ] تحترم `pareto_frontier` كلا الشرطين (`est_latency_ms <= max_latency` و`act_memory_mb <= max_memory_mb`).
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/arch_pareto_benchmark.py
  ```

---

## تحدٍ إضافي اختياري (Stretch Goal)

> لمن يرغب في تعميق المهارة (10 دقائق إضافية):
- احسب `Arithmetic Intensity` (`FLOPs / Memory_Bytes`) لكل معمارية وحدد أيهما `Compute-Bound` وأيهما `Memory-Bound`.

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. انتبه للحد `seq_len * seq_len * 4` داخل `act_memory_mb` فهو سبب النمو التربيعي في مصفوفة الانتباه.
2. في الحل الهجين تقلّص طبقة `CNN-Stem` الطول `L` إلى الربع قبل دخول المحوّل!

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
