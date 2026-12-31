# حزمة البداية — `nlp_seq_gen_pkg` (استخراج الكيانات و`CRF` والتوليد المقيّد عبر `FSM` والتقييم الموثّق)

حزمة `Python` معيارية ثنائية اللغة (`nlp_seq_gen_pkg`) لمشروع المستوى المتوسط في مسار **اللغة والذكاء التوليدي (`04-nlp-generative-ai`)**؛ تدمج قدرات المحطات الأربع (`06` و`07` و`08` و`10`) في خط تشغيل حتمي محلي بلا أي اتصال بالشبكة:

- استخراج الكيانات المسماة بالعربية والإنجليزية عبر **`BertForTokenClassification`** مع طبقة **`LinearChainCRF`** ومحاذاة المقاطع الفرعية **`-100`** (`word_ids()`) ومقياس **`Strict Entity Span F1`** مع ضمان **`0`** انتقالات `BIO` غير قانونية.
- توليد تقارير `JSON` موثّقة وصارمة عبر **`Qwen2ForCausalLM`** مدمج مع **`FSMConstrainedLogitsProcessor`** و**`MinPLogitsProcessor`** و**`KV-Cache`** (`use_cache=True`) وعقد **`Pydantic v2 (extra="forbid")`** بنسبة امتثال **`100%`**.
- تقييم التوليد عبر مقياس **`BPB` (`Bits-Per-Byte`)** العادل بين المقطّعات ومقياس **`sacrebleu` `chrF++`** الصرفي العربي.
- حفظ واستعادة أوزان النموذجين عبر **`safetensors.torch`** مع التحقق ببصمة **`SHA-256`** وتطابق الأوزان وقيم `logits` بدقة عددية (`torch.allclose`).

> **تنبيه مسار متقاطع (`Vector-DB RAG`):** لبناء خادم `RAG` إنتاجي كامل بقواعد المتجهات والاسترجاع الهجين راجع [مشروع المستوى المتوسط في المسار 01 — `project-document-qa-rag-citations`](../../../../01-ai-engineering/level-2-intermediate/project-document-qa-rag-citations/README.md).

## بنية الحزمة

- `pyproject.toml` — تعريف الحزمة وتبعياتها (`torch` و`transformers` و`tokenizers` و`safetensors` و`sacrebleu` و`pydantic` و`numpy`) ومجموعة `dev` (`PEP 735`).
- `nlp_seq_gen_pkg/ner_crf.py` — مقطّع `Rust WordPiece` ومحاذاة `-100` عبر `word_ids()` ومشفّر `BertForTokenClassification` وطبقة `LinearChainCRF` وفك فيتربي ومقياس `Strict Span F1`.
- `nlp_seq_gen_pkg/constrained_gen.py` — نموذج `Qwen2ForCausalLM` مدمج مع `FSMConstrainedLogitsProcessor` و`MinPLogitsProcessor` والتحقق من تطابق `KV-Cache` وحساب `BPB` و`chrF++`.
- `nlp_seq_gen_pkg/artifacts_and_cli.py` — حفظ واستعادة `SafeTensors` مع بصمة `SHA-256` وكشف العبث بالملفات وتقرير `L2NLPBenchmarkReport` (`Pydantic v2`) والواجهة الطرفية.

## التشغيل السريع

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 nlp_seq_gen_pkg/artifacts_and_cli.py
```

ولتشغيل حزمة اختبارات القبول الكاملة من مجلد المشروع الأب:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_capstone.py
```

---

[العودة إلى صفحة المشروع](../README.md)
