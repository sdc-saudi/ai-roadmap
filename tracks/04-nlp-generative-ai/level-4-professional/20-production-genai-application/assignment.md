# واجب إثبات البناء — `Production GenAI Application` | تطبيق ذكاء توليدي في بيئة الإنتاج

> **المدة المقترحة:** 40 دقيقة · **المستوى:** المحترف (`Level 4: Professional`)
> **الهدف:** بناء وتشغيل خدمة `FastAPI` ثنائية اللغة مدعومة بمحرك `Qwen2ForCausalLM + PEFT LoRA` وفك الترميز المقيّد بآلة حالات محدودة (`FSM Logit Masking`) وتتبّع `OpenTelemetry GenAI` واجتياز بوابة `pytest`.

---

## المطلوب تنفيذه (`Proof-of-Build Tasks`)

1. **تشغيل الخدمة والتشخيص البصري:** شغّل [`examples/production_genai_app.py`](examples/production_genai_app.py) وافحص مخرجات الطلبات الخمسة وملخص `StageSLOSummary` المجمّع من `InMemorySpanExporter`.
2. **التحقق من فك الترميز المقيّد (`FSM Logit Masking`):** راجع عدد الرموز المسموح بها في كل خطوة (`allowed_token_count`) مقابل حجم المفردات الكامل (`128`) وتحقق من أن كل مخرج `raw_constrained_json` يطابق عقد `StructuredDecision` في `Pydantic v2` بلا أي محاولات إصلاح نصية.
3. **إكمال تحدّي المتعلّم في الدفتر:** افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي (`# TODO`) لبناء بوابة تحقق ميزانية `SLO` وتتبّع التوكنات على مسار `POST /v1/generate` وتجربة رفض الحمولة الزائدة (`HTTP 422`).
4. **اجتياز اختبارات `pytest` بالكامل:**

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_production_service_checkpoint.py
```

---

## معايير القبول والتحقق الذاتي (`Acceptance Criteria`)

- [ ] استجابة نقطتي `GET /healthz` و`GET /readyz` برمز `HTTP 200` ورفض الحقول غير المصرّح بها في `POST /v1/generate` برمز `HTTP 422`.
- [ ] تنقيح البيانات الشخصية السعودية (`PDPL`) وحجب محاولة الحقن برمز `HTTP 403` والامتناع الآمن عند غياب الدليل.
- [ ] تسجيل جميع مقاطع التتبع بمعايير `OpenTelemetry GenAI` (`gen_ai.system` و`gen_ai.request.model` و`gen_ai.usage.*` و`gen_ai.response.finish_reasons`) مع `zero_pii_in_span_attributes == True`.
- [ ] اجتياز جميع اختبارات [`tests/test_production_service_checkpoint.py`](tests/test_production_service_checkpoint.py) دون أخطاء أو تحذيرات.

---

## تحدٍ إضافي اختياري (`Stretch Goal`)

- أضف حدّ معدّل طلبات (`Token Bucket Rate Limiter`) لكل `user_id` داخل نقطة `POST /v1/generate` يرجع `HTTP 429` مع ترويسة `Retry-After`، وتأكد من تسجيل سمة `http.response.status_code = 429` داخل مقطع `OpenTelemetry`.

---

[العودة إلى صفحة المحطة 20](README.md)
