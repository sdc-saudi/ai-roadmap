# Starter Kit — `sdc_t04_p3_llm_eval` (Fine-Tuned LLM with Real Evaluation Release Gate)

حزمة `Python` معيارية قابلة للتثبيت (`pyproject.toml`) لمشروع المستوى المتقدم في مسار اللغة والذكاء التوليدي، تعمل بالكامل دون اتصال على `CPU` (أو `Colab T4 GPU`) وتنفّذ ثلاث مراحل حقيقية بلا أي أرقام مصطنعة:

1. **المرحلة 1 (`curation.py`):** تنقية النصوص العربية والإنجليزية من `data/train_raw.jsonl` وإزالة النسخ شبه المكررة عبر `MinHash + LSH` وتطهير التسرّب المعياري (`13-gram` + `rapidfuzz`) أمام `data/eval_heldout.jsonl`.
2. **المرحلة 2 (`trainer.py`):** ضبط دقيق فعلي لمحوّل `PEFT / LoRA` على `Qwen2ForCausalLM` مع حجب رموز السؤال (`-100`) وحفظ المحوّل بصيغة `safetensors` وبصمة `SHA-256` والتحقق من تطابق الاستعادة (`torch.allclose`).
3. **المرحلة 3 (`evaluator.py` + `cli.py`):** مقارنة حقيقية بين النموذج الأساسي والنموذج المضبوط على مقاييس `BPB` و`sacrebleu` `chrF++` والالتزام بالمصدر وتكافؤ اللهجات (`ar_msa` و`ar_gulf` و`en_general`) وفحص `PII` ومسابير السلامة (`data/safety_probes.jsonl`)، وإصدار تقرير `JSON` حاسم برمز خروج `0` (`APPROVED`) أو `1` (`BLOCKED`).

## التشغيل السريع

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 lora_eval_pipeline.py --out-json /tmp/l3_release_gate.json
```

## اختبارات القبول (`pytest`)

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v ../tests/test_capstone.py
```
