# الواجب التطبيقي — `Fine-Tuning, PEFT & QLoRA` | تنقية البيانات وتدريب محوّلات `LoRA` والتعبئة المعزولة

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** بناء بوابة جاهزية لضبط `LoRA / QLoRA` تتحقق من تطهير البيانات، وحجب رموز السؤال بالقيمة `-100`، وعزل التعبئة بقناع `4D Block-Diagonal`، وتطابق أوزان `safetensors` والدمج `merge_and_unload`.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/lora_peft_simulator.py`](examples/lora_peft_simulator.py) وافحص مخرجات مراحل تنقية البيانات الثلاث (`filter_bilingual_corpus`، `minhash_lsh_deduplicate`، `decontaminate_against_probes`) ومقارنة ميزانية `VRAM` لنموذج `7.6B`.
2. **الخطوة 2:** اختبر تغيير معاملات `MinHash LSH` إلى `(b=4, r=8)` مقابل `(b=8, r=4)` واحسب أثر التغيير على احتمالية التصادم عند $J = 0.80$ وعند $J = 0.20$، وحدّد أيهما أقل استدعاءً للنسخ شبه المكررة ولماذا.
3. **الخطوة 3:** أنشئ دالة `compare_lora_ranks(ranks=(4, 8, 16))` تستدعي `run_peft_lora_lab` لكل رتبة وتطبع جدولاً يقارن: `trainable_params`، `trainable_ratio_pct`، `final_loss`، و`merge_unload_max_diff`.
4. **الخطوة 4:** أضف مثالاً عربياً جديداً ملوّثاً بنص مقتبس من `heldout_probes` وتحقق من أن `decontaminate_against_probes` يلتقطه ويستبعده قبل وصوله إلى التدريب، ثم شغّل اختبارات `pytest`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] استبعاد وثائق `HTML` وحلقات التكرار والنسخ شبه المكررة (`MinHash LSH`) وكلتا الوثيقتين الملوّثتين (`ArabicMMLU` + `RMSNorm`).
- [ ] بقاء الأوزان الأساسية مجمدة تماماً (`base_weights_max_drift == 0.0`) وهبوط الخسارة بأكثر من `30%` مع حجب رموز السؤال بالقيمة `-100`.
- [ ] إثبات تسرّب التعبئة الساذجة (`naive_cross_doc_max_diff > 1e-3`) مقابل انعدامه في القناع رباعي الأبعاد (`isolated_4d_cross_doc_max_diff < 1e-5`).
- [ ] تطابق تحميل `safetensors` ونتائج `merge_and_unload()` بدقة `< 1e-5`، ونجاح التشغيل والاختبارات محلياً:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/lora_peft_simulator.py
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_peft_lora_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (`Stretch Goal`)

- افتح [`notebook.ipynb`](notebook.ipynb) على `Google Colab T4 GPU` وفعّل خلية `QLoRA` الاختيارية (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)`) على `Qwen/Qwen2.5-0.5B-Instruct` لمقارنة استهلاك `VRAM` الفعلي بالتقدير التحليلي.

---

[العودة إلى صفحة المحطة](README.md)
