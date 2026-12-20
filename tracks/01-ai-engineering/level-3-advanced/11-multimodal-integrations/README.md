[المحطة السابقة: الاسترجاع المتقدم وإعادة الترتيب](../10-advanced-retrieval-and-reranking/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: هندسة السياق والأنماط طويلة السياق](../11b-context-engineering-and-long-context-patterns/README.md)

# التكامل متعدد الوسائط (`Multimodal Integrations: Vision, PDF & Audio STT`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/01-ai-engineering/level-3-advanced/11-multimodal-integrations/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | هندسة الذكاء الاصطناعي (`01-ai-engineering`) — المستوى المتقدم (`Advanced`) |
| **الوقت الواقعي** | **135 دقيقة** (`25 د` قراءة وقرارات معمارية + `50 د` بناء وتجربة Colab + `30 د` تجارب كسر وتكلفة التبليط + `30 د` بوابة اختبارات `pytest`) |
| **المتطلب السابق** | [المحطة 10: الاسترجاع المتقدم وإعادة الترتيب](../10-advanced-retrieval-and-reranking/README.md) |
| **الحزم الفعلية** | `pillow`، `pymupdf`، `pydantic>=2.9`، `httpx`، `respx`، `pytest` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/multimodal_payload_router.py`](examples/multimodal_payload_router.py) · [`assignment.md`](assignment.md) · [`tests/test_multimodal_checkpoint.py`](tests/test_multimodal_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

معظم بيانات المؤسسات ليست نصوصاً صافية؛ بل فواتير مصورة، وعقود ومستندات `PDF` (بعضها رقمي وبعضها ممسوح ضوئياً `Scanned`)، وتسجيلات صوتية لمكالمات الدعم. لكن إرسال كل ملف مرفوع مباشرة إلى نموذج رؤية (`Vision LLM`) عبر تشفير `Base64` خام يوقع النظام الإنتاجي في ثلاث كوارث فورية:

1. **ثغرات تزوير نوع الملف (`MIME Type Spoofing`) والملفات التالفة:** الوثوق بامتداد الملف (`.png` أو `.pdf`) أو بترويسة `Content-Type` من المتصفح يسمح بمرور ملفات تنفيذية أو نصوص خبيثة، كما أن الاكتفاء بفحص الترويسة الأولى لا يكتشف الصور المبتورة التي تعطل خط المعالجة لاحقاً.
2. **انفجار تكلفة الرموز البصرية (`Vision Token Explosion`):** تحويل مستند `PDF` رقمي من `40` صفحة إلى صور بدقة عالية يستهلك عشرات الآلاف من الرموز بلا مبرر بينما يستخلصه `PyMuPDF` في أجزاء من الثانية بصفر رموز بصرية. وفي المقابل، تشغيل مستخرج نصي ساذج على `PDF` ممسوح ضوئياً يعيد نصاً فارغاً بصمت دون إنذار!
3. **الهلوسة الحسابية في المخرجات الحرة:** استخراج حقول الفاتورة بنص حر يسمح للنموذج بإرجاع `subtotal + vat != total` أو حقول غير متوقعة ما لم يُفرض مخطط `OpenAI strict: true` الصارم متبوعاً بمدقق `Pydantic v2` يتحقق من التطابق الحسابي برمجياً.

بنهاية هذه المحطة ستبني وتختبر موجّهاً متعدد الوسائط متكاملاً يقوم بما يلي:
- **حارس تواقيع الملفات الثنائية (`File Signatures`) والحجم:** يفحص التواقيع الثنائية الحقيقية (`PNG`، و`JPEG`، و`WebP`، و`PDF`، و`WAV`، و`MP3`)، ويرفض تزوير نوع الملف (`MIME Type Spoofing`) وتجاوز سقف الحجم، ويولّد بصمة `SHA-256` للتعقب وإزالة التكرار.
- **معالج صور فعلي عبر `Pillow`:** يتحقق من سلامة البتات عبر `Image.open().verify()`، ويصحح دوران الكاميرا (`EXIF Orientation`) عبر `ImageOps.exif_transpose()`، ويوحد القناة اللونية إلى `RGB`، ويحسب بدقة عدد بلاطات التقطيع (`512x512 Tiling`) وتكلفة الرموز البصرية (`detail="low"` مقابل `detail="high"`).
- **مفتش `PyMuPDF` ذكي للمستندات الرقمية مقابل الممسوحة ضوئياً:** يستخرج النصوص والجداول مباشرة من ملفات `PDF` الرقمية بصفر رموز بصرية، ويكتشف تلقائياً الصفحات الممسوحة ضوئياً (كثافة نص منخفضة مع تغطية صور عالية) فيحوّلها عبر `page.get_pixmap(dpi=150)` إلى مسار الرؤية (`scanned_pdf_vision`).
- **عقدان ثنائيا الوضع عبر `httpx` و`respx`:** استخراج فواتير مهيكَل عبر `POST /v1/responses` بمخطط `strict: true` عودي (بدون أي مفتاح `default` ومع `additionalProperties: false`)، وتفريغ صوتي (`Speech-to-Text`) عبر `POST /v1/audio/transcriptions` يعيد مقاطع زمنية موثّقة (`AudioTranscriptionResult`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| طبقة النظام | التوصية الافتراضية (2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **التحقق الأمني للملفات** | فحص **تواقيع الملفات الثنائية (`File Signatures`)** + مطابقة الامتداد + سقف حجم (`<= 10 MB`) + `Image.verify()` | فحص إضافي بمضاد برمجيات خبيثة (`ClamAV`) في بوابات الرفع المفتوحة للجمهور | الوثوق بامتداد الملف أو ترويسة `Content-Type` أو تمرير بايتات خام بلا فحص |
| **معالجة الصور والتكلفة** | **`Pillow`** (`exif_transpose` + `RGB` + تصغير `<= 2048px`) + حساب بلاطات `512x512` قبل الإرسال | `detail="low"` (`85 tokens`) للتصنيف السريع والفحص الأولي، و`detail="high"` للفواتير والجداول الدقيقة | إرسال صور `4K` خام من الهواتف دون تصحيح دوران `EXIF` أو دون ضغط |
| **توجيه مستندات `PDF`** | **`PyMuPDF`** (`fitz`) للتصنيف التلقائي: استخراج نص/جدول للملفات الرقمية وتحويل الصفحات الممسوحة فقط (`dpi=150`) لنموذج الرؤية | `Docling` أو `MinerU` في خطوط الأرشفة الضخمة ذات الجداول المتداخلة المعقدة | إرسال كل صفحات `PDF` كصور للرؤية، أو افتراض أن كل `PDF` يحوي نصاً قابلاً للاستخراج |
| **الاستخراج البصري المهيكَل** | **`OpenAI Responses API`** (`gpt-4.1-mini` / `gpt-4.1`) مع `Structured Outputs` (`strict: true`) ومدقق `Pydantic v2` حسابي | نموذج رؤية محلي (`Qwen2.5-VL`) عند وجود متطلبات سيادة بيانات صارمة (`PDPL`) | طلب JSON في نص حر دون `strict: true` أو قبول مجاميع الفواتير دون تحقق حسابي |
| **معالجة الصوت (`STT`)** | **`gpt-4o-mini-transcribe` / `Whisper`** عبر `/v1/audio/transcriptions` ← فهرسة النص والطوابع الزمنية في `RAG` | `faster-whisper` (`large-v3-turbo`) محلياً على `GPU` عند أحجام صوتية عالية أو بيانات حساسة | تمرير الصوت الخام مباشرة إلى نموذج حواري عام لأغراض الأرشفة والبحث النصي |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تمرر الملفات عبر نموذج رؤية (`Vision LLM`) في الحالات التالية:
> 1. **مستندات `PDF` رقمية نقية (`Digital PDFs`):** إذا كانت النصوص والجداول قابلة للاستخراج مباشرة عبر `PyMuPDF`، فاستخدام نموذج رؤية يضاعف الكلفة والكمون دون أي مكسب دقة وقد يُدخل أخطاء قراءة بصرية على الأرقام الدقيقة.
> 2. **بيانات متاحة أصلاً بصيغة مهيكَلة (`JSON`، أو `CSV`، أو فواتير `ZATCA XML / UBL 2.1`):** استخلاص الحقول من فاتورة إلكترونية عبر قارئ `XML` حتمي أسرع بآلاف المرات ودقته `100%`؛ لا تصوّر مستنداً مهيكَلاً لتقرأه بنموذج رؤية!
> 3. **حالات فحص بصري كلاسيكي بزمن حقيقي (`< 30ms`):** مثل قراءة الباركود (`QR / Barcode`) أو اكتشاف العيوب على خط إنتاج؛ هنا تُستخدم مكتبات متخصصة أو نماذج رؤية خفيفة لا واجهات `VLM` سحابية.

---

## الآلية الأساسية والرياضيات الداعمة

```mermaid
flowchart LR
    UP["Uploaded Bytes + Filename"] --> GUARD{"1. File Signature + Size Guard"}
    GUARD -- "Spoofed / Oversized" --> REJ["Reject (MimeSpoofing / 413)"]
    GUARD -- "PNG / JPEG / WebP" --> PIL["2a. Pillow Verify + EXIF + 512x512 Tiling"]
    GUARD -- "PDF" --> FITZ{"2b. PyMuPDF Page Classifier"}
    GUARD -- "WAV / MP3" --> STT["2c. Audio STT (/v1/audio/transcriptions)"]
    FITZ -- "Digital Page" --> TXT["Extract Text & Tables (0 Vision Tokens)"]
    FITZ -- "Scanned Page" --> RAST["Rasterize 150 DPI -> Pillow Tiling"]
    PIL --> VLM["Vision LLM (strict: true Pydantic Schema)"]
    RAST --> VLM
    TXT --> UNI["UnifiedMultimodalRecord (RAG-Ready)"]
    VLM --> UNI
    STT --> UNI
```

### 1. معادلة تبليط الصور وحساب الرموز البصرية (`512x512 Vision Tiling Math`)

في نمط `detail="low"` تُحسب تكلفة ثابتة قدرها $85$ رمزاً بغض النظر عن الأبعاد. أما في نمط `detail="high"` فيُعاد تحجيم الصورة $(W, H)$ لتتسع داخل $2048 \times 2048$ مع الحفاظ على نسبة العرض إلى الارتفاع، ثم يُقلّص أقصر ضلع إلى $768$ بكسل إذا كان أكبر من ذلك لإنتاج $(W_s, H_s)$، وتُحسب الرموز كالتالي:

$$T_x = \left\lceil \frac{W_s}{512} \right\rceil, \qquad T_y = \left\lceil \frac{H_s}{512} \right\rceil, \qquad \text{Tokens}_{\text{high}} = 85 + 170 \cdot (T_x \cdot T_y)$$

فمثلاً صورة `1600x1200` تُقلّص إلى `1024x768` فتحتاج $2 \times 2 = 4$ بلاطات أي $85 + 170 \times 4 = 765$ رمزاً، بينما صورة بانورامية `4096x2048` تُقلّص إلى `1536x768` أي $3 \times 2 = 6$ بلاطات ($1105$ رموز).

### 2. قاعدة تصنيف صفحة `PDF` (رقمية مقابل ممسوحة ضوئياً)

تُصنّف كل صفحة $p$ في `PyMuPDF` تلقائياً كصفحة ممسوحة ضوئياً تستدعي التحويل البصري إذا تحقق الشرط:

$$\text{is\_scanned}(p) \iff \left(\text{chars}_{\text{non-ws}}(p) < 40\right) \;\land\; \left(\frac{\sum \text{Area}(\text{img}_i)}{\text{Area}(p)} \ge 0.35 \;\lor\; N_{\text{images}}(p) \ge 1\right)$$

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة في السجلات | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تزوير نوع الملف (`MIME Type Spoofing`)** | قبول ملف `invoice.png` يتبعه تعطل المحلل أو تنفيذ حمولة غير صالحة | الاعتماد على امتداد اسم الملف أو ترويسة `Content-Type` القادمة من العميل | فحص **تواقيع الملفات الثنائية (`File Signatures`)** ومطابقتها مع الامتداد المعلن قبل أي معالجة |
| **2. قبول صورة مبتورة بتوقيع صحيح** | الملف يبدأ بالتوقيع `\x89PNG\r\n\x1a\n` لكن طلب `VLM` يفشل بخطأ `400 invalid_image` | فحص البايتات الأولى فقط دون التحقق من سلامة بنية الصورة بالكامل | تشغيل `Image.open(io.BytesIO(raw)).verify()` عبر `Pillow` قبل التشفير أو الإرسال |
| **3. تدهور دقة القراءة بسبب دوران `EXIF`** | إيصالات ملتقطة بالهاتف تصل مقلوبة `90°` فينهار استخراج الأرقام | تجاهل وسم `EXIF Orientation (Tag 274)` عند التحويل إلى مصفوفة بكسلات | تطبيق `ImageOps.exif_transpose(img)` وتوحيد الفضاء اللوني إلى `RGB` قبل التبليط |
| **4. استنزاف الميزانية على مستندات `PDF` رقمية** | فاتورة الرؤية تتضاعف `10x` عند معالجة كتيبات سياسات متعددة الصفحات | إرسال جميع صفحات `PDF` كصور بدلاً من فحص وجود نص رقمي قابل للاستخراج | تمرير `PDF` عبر `PyMuPDF` أولاً: مسار `document_parser` بصفر رموز للصفحات الرقمية، و`get_pixmap(dpi=150)` فقط للصفحات الممسوحة |
| **5. نص فارغ صامت في فهرسة `PDF` ممسوح ضوئياً** | الوثيقة تُفهرس بنجاح في السجل لكن البحث لا يجد أي كلمة منها (`0 chars`) | الاكتفاء بدالة `page.get_text()` دون فحص نسبة تغطية الصور داخل الصفحة | تطبيق قاعدة الكشف التلقائي (`chars < 40` مع وجود صورة) لتحويل الصفحة تلقائياً إلى مسار `scanned_pdf_vision` |
| **6. رفض مخطط `strict: true` أو هلوسة المجموع** | خطأ `400` من OpenAI بسبب وجود `default` في JSON Schema، أو `subtotal + vat != total` | تصدير `model_json_schema()` من Pydantic مباشرة دون تنظيف عودي، وغياب مدقق حسابي | تمرير المخطط عبر `enforce_openai_strict_schema()` (إزالة `default`، فرض `additionalProperties: false` و`required` عودياً) وإضافة `@model_validator` حسابي |

---

## التطبيق العملي الثنائي الوضع (`Colab` + محلياً)

يعمل [`examples/multimodal_payload_router.py`](examples/multimodal_payload_router.py) بنمطين صريحين على أربع عينات ثنائية حقيقية مخزنة في `examples/fixtures/` (`sample_invoice.png`، و`sample_digital_policy.pdf`، و`sample_scanned_receipt.pdf`، و`sample_support_call.wav`):
- **الوضع الحي (`MODE=LIVE_API`):** يقرأ `OPENAI_API_KEY` (من `google.colab.userdata` في Colab أولاً ثم `os.getenv`) ويرسل طلبات فعلية عبر `httpx` إلى `POST /v1/responses` (مع `strict: true`) و`POST /v1/audio/transcriptions`.
- **الوضع الحتمي للاختبارات (`MODE=OFFLINE_VCR_CASSETTE`):** يركّب موجه `respx.MockRouter` معزولاً يعيد تشغيل استجابات OpenAI المسجلة في [`examples/fixtures/recorded_multimodal_cassette.json`](examples/fixtures/recorded_multimodal_cassette.json) فوق العينات الثنائية الحقيقية دون أي كلفة مالية.

```bash
# تشغيل الموجه متعدد الوسائط على العينات الأربع وفحص حارس التزوير
PYTHONDONTWRITEBYTECODE=1 python3 examples/multimodal_payload_router.py

# تشغيل بوابة اختبارات إثبات البناء (13 اختباراً حتمياً دون اتصال)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_multimodal_checkpoint.py
```

### توزيع الوقت المقترح (135 دقيقة)

1. **القراءة والقرارات المعمارية (25 دقيقة):** استيعاب حارس تواقيع الملفات الثنائية، ومعادلة تبليط `512x512`، والتمييز بين `PDF` الرقمي والممسوح ضوئياً، ومتى نتجنب نموذج الرؤية.
2. **البناء والتشغيل في Colab (50 دقيقة):** تشغيل خلايا [`notebook.ipynb`](notebook.ipynb) لفحص العينات الثنائية الأربع ومقارنة استهلاك الرموز البصرية عبر المسارات.
3. **تجارب الكسر والتشخيص (30 دقيقة):** اختبار تزوير امتداد `.png` بملف تنفيذي وملف `PDF`، وصورة مبتورة، وصورة مقلوبة `EXIF`، ومجموع فاتورة مهلوس، وفحص المخطط العودي `strict: true`.
4. **بوابة إثبات البناء (30 دقيقة):** إكمال تحدي `# TODO` في الدفتر و[`assignment.md`](assignment.md) واجتياز حزمة `pytest` كاملة بصفر أخطاء وتحذيرات.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية أساسية
- [OpenAI API — Images & Vision Guide](https://developers.openai.com/api/docs/guides/images-vision) — التوثيق الرسمي لحساب تبليط `512x512` وأوضاع `detail="low"` و`detail="high"` وحمولات `Base64 Data URI`.
- [OpenAI API — Structured Model Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) — قواعد `strict: true` الصارمة (`additionalProperties: false`، و`required` الشامل، ومنع `default`).
- [OpenAI API — Speech to Text Guide](https://developers.openai.com/api/docs/guides/speech-to-text) — واجهة التفريغ الصوتي `/v1/audio/transcriptions` والصيغ المدعومة.
- [Pillow (PIL Fork) Documentation](https://pillow.readthedocs.io/en/stable/) — التحقق من سلامة الصور وتصحيح `EXIF` وإعادة التحجيم الآمن.
- [PyMuPDF Documentation](https://pymupdf.readthedocs.io/en/latest/) — استخراج النصوص والجداول وتحويل الصفحات الممسوحة ضوئياً (`get_pixmap`).
- [MDN Web Docs — MIME Types Guide](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/MIME_types) — مرجع معياري لأنواع `MIME` ومخاطر الوثوق بالامتدادات.

### مرجع مرئي اختياري (خارج وقت المحطة)
- [Umar Jamil — Coding a Vision-Language Model from Scratch](https://www.youtube.com/watch?v=vAmKB7iPkWw) *(EN — تعمق اختياري في كيفية تحويل رقع الصور إلى رموز داخل النماذج متعددة الوسائط)*.

[المحطة السابقة: الاسترجاع المتقدم وإعادة الترتيب](../10-advanced-retrieval-and-reranking/README.md) · [المستوى المتقدم](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: هندسة السياق والأنماط طويلة السياق](../11b-context-engineering-and-long-context-patterns/README.md)
