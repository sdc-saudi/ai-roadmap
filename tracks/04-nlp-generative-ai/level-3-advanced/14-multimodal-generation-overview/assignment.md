# الواجب التطبيقي — `Multimodal Vision Patching, Log-Mel Audio & Bilingual VLM Verification`

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** بناء سياسة تحجيم ذكية للصور توازن بين `PSNR` وميزانية رموز الرؤية، وإضافة اختبار كشف تلاعب في المجاميع الضريبية ومقارنة `CER / WER` على جمل عربية خليجية وفصحى.

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/multimodal_payload_fusion.py`](examples/multimodal_payload_fusion.py) وافحص أبعاد رقَع `ViT Conv2d`، وخصائص طيف `Log-Mel`، وفارق `CER` بين النص العربي الخام والمطبّع.
2. **الخطوة 2:** اختبر تغيير `vit_patch_size` في `MultimodalLabConfig` من `32` إلى `16` وراقب كيف تتضاعف ميزانية `navit_merged_tokens` بمقدار `4x` لنفس الفاتورة.
3. **الخطوة 3:** أضف جملة تفريغ صوتي باللهجة الخليجية أو المصرية إلى `evaluate_bilingual_asr_suite` وقارن `raw_wer` مع `normalized_wer` لتشخيص أثر الهمزات والتاء المربوطة.
4. **الخطوة 4:** أكمل خلية التحدي (`# TODO`) في [`notebook.ipynb`](notebook.ipynb) لاختيار أقل دقة صورة تحقق `PSNR >= 30.0 dB` ضمن سقف رموز محدد، ثم شغّل حزمة `tests/test_multimodal_checkpoint.py`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] رفض أي بايتات مموهة لا تبدأ بتوقيع `PNG` أو `JPEG` مع فكّ ناجح للفاتورة المولّدة عبر `Pillow`.
- [ ] التحقق من أبعاد مخرج `ViTPatchProjector` وتزايد `PSNR` مع الدقة حتى المقياس الأصلي.
- [ ] إنتاج طيف `Log-Mel` ذي `80` نطاقاً ترددياً عبر `torch.stft` وإثبات التردد الأساسي المهيمن (`~220 Hz`).
- [ ] رفض أي فاتورة متلاعب بمجموعها عبر عقد `Pydantic v2` ونجاح التشغيل والاختبارات محلياً:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/multimodal_payload_fusion.py
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_multimodal_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (`Stretch Goal`)

- فعّل الوضع الحي في `Colab` باستدعاء نموذج بصري مفتوح (`Qwen2.5-VL` أو واجهة `Vision API`) على فاتورة `PNG` حقيقية ومرّر مخرج `JSON` عبر `InvoiceExtractionContract.model_validate_json`.

---

[العودة إلى صفحة المحطة](README.md)
