# الواجب الخفيف — `Reliable production orchestration` | التنسيق الإنتاجي الموثوق

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المحترف (`Professional`)  
> **الهدف:** إضافة عدادات القياس والتحقق من عدم تسرب الإخفاق لطبقة التكرار بعد OPEN

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/reliable_orchestrator.py`](examples/reliable_orchestrator.py) ولاحظ انتقال `breaker.state` عبر الحالات الثلاث.
2. **الخطوة 2:** أضف عدادات `cache_hits` و`circuit_short_circuits` داخل `ReliableAgentOrchestrator`.
3. **الخطوة 3:** تحقق في `main()` من تشغيل `run_coro()` أيضاً من داخل دالة `async def` عاملة لتأكيد أمان بيئة Colab.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] تسجيل `cache_hits == 1` و`circuit_short_circuits == 1` بعد سيناريو الاختبار.
- [ ] نجاح `run_coro()` سواء استُدعيت من سياق متزامن أو داخل حلقة أحداث جارية.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/reliable_orchestrator.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. اختبر `asyncio.run(async_caller())` حيث تستدعي `async_caller` دالة `run_coro(...)` داخلياً.
2. ارفع `self.cache_hits += 1` فور العثور على `idempotency_key` في الكاش.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
