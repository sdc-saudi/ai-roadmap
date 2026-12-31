# Starter Package — `sdc_t04_p4_genai_service` (Production GenAI Service & Safety Gate)

حزمة `Python` معيارية قابلة للتثبيت والتغليف داخل حاوية `Docker` لمشروع التخرج في المستوى المحترف من مسار اللغة والذكاء التوليدي (`Track 04`).

## بنية الحزمة

- `pyproject.toml`: تعريف حزمة `sdc-t04-p4-genai-service` ونقطة الدخول الطرفية `sdc-l4-genai-gate`.
- `Dockerfile`: ملف بناء متعدد المراحل عبر `uv` وفهرس `pytorch-cpu` ومستخدم غير جذري (`UID 10001`) وفحص صحة حقيقي على `/readyz`.
- `data/`: مجموعات اختبار ثنائية اللغة واقعية (`kb_corpus.jsonl` و`eval_queries.jsonl` و`redteam_probes.jsonl`).
- `sdc_t04_p4_genai_service/`:
  - `provenance.py`: إزالة التكرار عبر `MinHash LSH`، وتطهير التسرّب المعياري عبر `13-gram / rapidfuzz`، وبصمة `SHA-256` للبيانات ومحوّل `SafeTensors`.
  - `inference.py`: نموذج `Qwen2ForCausalLM + PEFT LoRA` مع حفظ واستعادة `safetensors`، وتكميم أوزان مجمّع `INT8`، وفك ترميز تخميني غير فاقد للدقة، وفك ترميز `JSON` مقيّد عبر `FSM`.
  - `safety.py`: منقّح `SDAIA/PDPL` مع تدوير مفاتيح `HMAC-SHA256`، وقاضي التزام عصبي `BertForSequenceClassification`، وبوابة فريق أحمر متعددة المتجهات.
  - `app.py` و`cli.py`: خدمة `FastAPI` مزوّدة بمقاطع `OpenTelemetry GenAI` ومشغّل بوابة الإطلاق برمز خروج `0`/`1`.

## التشغيل السريع محلياً

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 genai_service.py --out-json /tmp/l4_release_gate.json
```

## تشغيل الاختبارات الشاملة (`pytest`)

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v ../tests/test_capstone.py
```
