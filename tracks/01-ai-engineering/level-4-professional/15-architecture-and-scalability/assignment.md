# الواجب الخفيف — `Architecture and scalability` | المعمارية وقابلية التوسع

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** اختبار سلوك عزل `TokenBucket` لكل مستأجر وضبط سعة الطابور لحماية زمن الاستجابة.

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/scalability_simulator.py`](examples/scalability_simulator.py) وراقب توازن الرفض السريع (`429` و`503`) مقارنة باستقرار `completed`.
2. **الخطوة 2:** أنشئ قاموس `tenant_buckets: dict[str, TokenBucket]` بحيث يحصل كل مستأجر (`tenant_a`، و`tenant_b`) على دلو رموز مستقل؛ وتأكد أن ضغط `tenant_a` لا يحرم `tenant_b` من الخدمة!
3. **الخطوة 3:** قارن مخرجات `workers=2` مقابل `workers=6` أثناء موجة من `25` طلباً في المحاكي.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] استنزاف رصيد `tenant_a` يترك رصيد `tenant_b` سليماً ومستقلاً.
- [ ] عدد الطلبات المكتملة يطابق دائماً عدد الطلبات المقبولة في الطابور المقيّد دون فقدان.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/scalability_simulator.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. دالة استرجاع دلو المستأجر:
   ```python
   def get_bucket(buckets: dict[str, TokenBucket], tenant_id: str) -> TokenBucket:
       if tenant_id not in buckets:
           buckets[tenant_id] = TokenBucket(capacity=5.0, refill_per_sec=2.0)
       return buckets[tenant_id]
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
