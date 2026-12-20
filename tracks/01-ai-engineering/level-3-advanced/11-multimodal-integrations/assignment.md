# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التكامل متعدد الوسائط

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء خط معالجة متعدد الوسائط حقيقي يجمع حارس تواقيع الملفات الثنائية (`File Signatures`)، ومعالجة الصور وتبليط `512x512` عبر `Pillow`، والتوجيه الذكي للمستندات الرقمية مقابل الممسوحة ضوئياً عبر `PyMuPDF`، والمخرجات المهيكَلة الصارمة (`strict: true`) والتفريغ الصوتي (`STT`) عبر `httpx` و`respx`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند اجتياز جميع العتبات التالية آلياً في [`tests/test_multimodal_checkpoint.py`](tests/test_multimodal_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **حارس تواقيع الملفات والتزوير** | `100% block` | التمييز الدقيق بين `PNG` و`JPEG` و`WebP` و`PDF` و`WAV` و`MP3` ورفض الملفات التنفيذية (`MZ`) وتزوير نوع الملف (`MIME Type Spoofing`) والأحجام الزائدة |
| **سلامة الصور وتصحيح `EXIF`** | `0 crashes` | رفض صورة `PNG` مبتورة عبر `Image.open().verify()` وتصحيح دوران `EXIF (Tag 274=6)` وتحويل `RGBA` إلى `RGB` |
| **دقة رياضيات تبليط `512x512`** | `exact match` | `detail="low" == 85`، و`512x512 high == 255`، و`1024x1024 high == 765`، و`4096x2048 high == 1105` |
| **توجيه `PyMuPDF` (رقمي مقابل ممسوح)** | `0 vs >85 tokens` | استخراج نص وجدول `sample_digital_policy.pdf` بصفر رموز بصرية، واكتشاف وتحويل `sample_scanned_receipt.pdf` تلقائياً إلى `scanned_pdf_vision` |
| **مخطط `strict: true` والمدقق الحسابي** | `0 default keys` | فرض `additionalProperties: false` و`required` وحذف `default` عودياً عبر الجذر و`$defs`، ورفض أي هلوسة حسابية (`subtotal + vat != total`) |
| **عقدا `VLM` و`Audio STT` عبر `respx`** | `4/4 routes pass` | معالجة العينات الثنائية الأربع وإنتاج `UnifiedMultimodalRecord` موحد ببصمة `SHA-256` فريدة لكل ملف |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — مراجعة حارس الأمان ومعالجة `Pillow` وتبليط `512x512` (10 دقائق)
افحص [`examples/multimodal_payload_router.py`](examples/multimodal_payload_router.py) وتحقق من الآتي:
1. كيف يكتشف `validate_binary_payload()` تزوير نوع الملف (`MIME Type Spoofing`) عندما يحمل ملف `PDF` حقيقي امتداداً مضللاً مثل `actually_a_pdf.png`.
2. لماذا يتطلب `Pillow` إعادة فتح الصورة بعد استدعاء `Image.open(...).verify()` قبل تطبيق `ImageOps.exif_transpose()`.
3. كيف تقلّص `calculate_vision_tokens()` صورة `4096x2048` إلى `1536x768` (`3x2` بلاطات = `1105` رمزاً) بدلاً من معالجة الدقة الخام.

### المهمة 2 — فحص توجيه `PyMuPDF` والمخطط العودي `strict: true` (10 دقائق)
راجع الدالتين `inspect_pdf_document()` و`enforce_openai_strict_schema()`، وتأكد من الآتي:
1. كيف يكتشف `inspect_pdf_document()` أن `sample_digital_policy.pdf` ملف رقمي (`scanned_page_numbers == []`) ويستخلص جدوله دون استدعاء نموذج الرؤية.
2. كيف يكتشف أن `sample_scanned_receipt.pdf` ملف ممسوح ضوئياً (`0` أحرف قابلة للاستخراج مع صورة تغطي الصفحة) ويحوّله عبر `page.get_pixmap(dpi=150)` إلى مسار الرؤية.
3. لماذا يزيل `enforce_openai_strict_schema()` المفتاح `"default": "SAR"` من مخطط `InvoiceExtraction` قبل إرساله إلى `POST /v1/responses`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل الدالة `build_hybrid_pdf_challenge()` في **القسم 3 (`# TODO`)**:
1. أنشئ باستخدام `PyMuPDF` (`fitz`) ملف `PDF` **هجيناً من صفحتين**: الصفحة الأولى تحتوي على نص رقمي صريح (`>= 80` حرفاً)، والصفحة الثانية تحتوي فقط على صورة إيصال مضمّنة (`build_sample_invoice_png_bytes()`).
2. مرر الملف عبر `inspect_pdf_document()` وتأكد أن التصنيف يساوي `"hybrid_pdf"` وأن `digital_page_numbers == [1]` و`scanned_page_numbers == [2]` وأن التحويل البصري طُبّق على الصفحة الثانية فقط!
3. قارن تكلفة الرموز البصرية بين إرسال صفحتين كاملتين للرؤية وبين المسار الهجين الذي يحوّل الصفحة الممسوحة وحدها.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء وتحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/multimodal_payload_router.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_multimodal_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `11b`

- [ ] تشغيل [`examples/multimodal_payload_router.py`](examples/multimodal_payload_router.py) والتحقق من المسارات الأربعة (`vision_llm`، و`document_parser`، و`scanned_pdf_vision`، و`audio_stt`).
- [ ] اجتياز جميع اختبارات [`tests/test_multimodal_checkpoint.py`](tests/test_multimodal_checkpoint.py) بنسبة `100%` خلال أقل من `5` ثوانٍ.
- [ ] إكمال تحدي `# TODO` (`hybrid_pdf`) في [`notebook.ipynb`](notebook.ipynb).
- [ ] استيعاب متى لا نستخدم نماذج الرؤية (`Digital PDFs` و`XML/JSON` المهيكَل) وكيف نحمي الخادم من تزوير نوع الملف وهلوسة الأرقام.

[العودة إلى صفحة المحطة](README.md)
