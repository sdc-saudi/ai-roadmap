# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | التعرف الضوئي على النصوص ورؤية المستندات

> **المدة المقترحة:** 45 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تصحيح التشوه المنظوري لفاتورة ضريبية ثنائية اللغة (`ZATCA`) عبر `cv2.warpPerspective` وتقسيم مناطقها، وإثبات فشل التقطيع الرأسي للحروف على الخط العربي المتصل مقابل نجاح شبكة `PyTorch Conv+BiGRU+CTC`، وتطبيق تطبيع `CER`/`WER` وبوابة التحقق الحسابي الصارمة بضريبة `15%` عبر `Pydantic v2` واجتياز `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_ocr_document_vision_checkpoint.py`](tests/test_ocr_document_vision_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تصحيح المنظور وتقسيم التخطيط (`cv2`)** | `corner_rmse < 3.5 px` واستخراج `header, line_items, totals` | دقة تحديد زوايا الفاتورة وإعادة إسقاطها إلى `420×320` وعزل مناطقها الثلاث |
| **برهان فشل التقطيع الرأسي على العربية** | خطأ لاتيني `<= 1` ونقص تقطيع عربي `>= 40%` | عزل رموز `INV-2026-0842` مقابل اندماج حروف `فاتورة ضريبية مبسطة` المتصلة |
| **تقارب `Conv+BiGRU+CTC` وطي `<blank>`** | `val_cer <= 0.08` وتمييز `"11"` عن `"1"` | تدريب تسلسلي دون صناديق حروف وتطبيق المؤثر $\mathcal{B}(\pi)$ بالترتيب الصحيح |
| **تطبيع `CER`/`WER` وبوابة `ZATCA Pydantic v2`** | `norm_cer < 0.05` وكشف `100%` من فساد الإجمالي | تفوّق الاستخلاص المهيكل المدقق حسابياً على `Regex` الهش وتصدير `PNG` صالح |

---

## المهام التطبيقية المطلوبة (45 دقيقة)

### المهمة 1 — تحليل فشل التقطيع الرأسي العربي وترتيب طي `CTC` (15 دقيقة)
افحص [`examples/document_ocr_parser.py`](examples/document_ocr_parser.py) وأجب عملياً:
1. لماذا ينتج الإسقاط الرأسي `13` مقطعاً للكود `INV-2026-0842` بينما يندمج السطر العربي `فاتورة ضريبية مبسطة` (`17` حرفاً) في عدد أقل بكثير من المقاطع؟
2. ماذا يحدث للعدد `"1200.00"` لو حذفتَ الرمز الفارغ `0` (`<blank>`) **قبل** دمج الرموز المتجاورة المتطابقة في دالة `ctc_greedy_decode`؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (25 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `audit_and_repair_zatca_totals(raw_subtotal, raw_vat, raw_total, vat_rate=0.15)`:
1. طبّع السلاسل النصية الثلاث بتحويل الأرقام المشرقية (`٠-٩`) إلى أرقام غربية (`0-9`) واستخلاص القيمة العشرية لكل حقل.
2. احسب ضريبة القيمة المضافة المتوقعة `expected_vat = round(subtotal * vat_rate, 2)` والإجمالي المتوقع `expected_total = round(subtotal + expected_vat, 2)`.
3. إذا تطابق `vat` مع `expected_vat` (بهامش `<= 0.02`) بينما انحرف `total` بسبب خطأ قراءة رقمي (مثل `1880.00` بدلاً من `1380.00`)، أعد القاموس مع `is_raw_valid=False` و`repaired_total=expected_total`؛ وإذا تطابقت جميع الحقول أعد `is_raw_valid=True`.

### المهمة 3 — تشغيل بوابة `pytest` والتصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من اجتياز الاختبارات في أقل من `4` ثوانٍ وبصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 examples/document_ocr_parser.py --out /tmp/sdc_t06_s09.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_ocr_document_vision_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] فهم لماذا يفشل تقطيع الحروف الكلاسيكي على الخط العربي المتصل وكيف تعالجه خسارة `CTC` ونماذج الرؤية واللغة.
- [ ] استيعاب أثر التطبيع الإملائي العربي في عدالة قياس `CER` و`WER` عبر `rapidfuzz`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_ocr_document_vision_checkpoint.py`](tests/test_ocr_document_vision_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 10 — نقل التعلّم في الرؤية الحاسوبية**](../10-transfer-learning-for-vision/README.md).

[العودة إلى صفحة المحطة](README.md)
