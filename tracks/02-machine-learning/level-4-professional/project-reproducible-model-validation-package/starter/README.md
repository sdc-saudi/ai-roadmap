# حزمة البداية — `Reproducible model validation package`

حزمة `Python` قابلة للتثبيت (`model_validation_pkg`) تمثّل مشروع التخرج الختامي لمسار تعلّم الآلة (`Level 4 Graduation Capstone`)، وتوفّر أداة طرفية حتمية لبوابات `CI/CD` (`sdc-validate-model`) تفحص سلامة البيانات المتدفقة عبر `SHA-256` و`Polars`، وتكافؤ التصدير والاستدلال بين `scikit-learn` و`ONNX Runtime`، ومعايرة الاحتمالات (`ECE` و`Brier`)، وعدالة الشرائح عبر `Fairlearn MetricFrame`، وانحراف التوزيع عبر `10-Quantile PSI` و`scipy.stats.ks_2samp`، مع توقيع رقمي `SHA-256 / HMAC-SHA256` لتقرير `JSON` محكوم بعقد `Pydantic v2`.

## بنية الحزمة

- `pyproject.toml` — تعريف الحزمة القابلة للتثبيت، ونقطة الدخول الطرفية `sdc-validate-model = "model_validation_pkg.cli:main"`، ومجموعة التطوير `dev` (`PEP 735`).
- `model_validation_pkg/integrity.py` — التجزئة المتدفقة الكاملة لكامل صفوف وبايتات ملف البيانات عبر `SHA-256` والتحقق من المخطط والأنواع والقيم المفقودة عبر `Polars`.
- `model_validation_pkg/onnx_parity.py` — تدريب خط `scikit-learn` ومقارنة `LightGBM`، وتصدير `.onnx` عبر `skl2onnx`، وفحص تكافؤ `onnxruntime.InferenceSession` بدقة `< 1e-5`، مع محاكاة إفساد ملف `ONNX` لاختبار بوابة الانحراف.
- `model_validation_pkg/gates.py` — بوابات `ECE / Brier`، و`Fairlearn MetricFrame` (`EOD / DPD`)، و`10-Quantile PSI + ks_2samp`، وعقد `SignedValidationReport` (`Pydantic v2`) مع التوقيع والتحقق التشفيري `HMAC-SHA256`.
- `model_validation_pkg/cli.py` — واجهة الطرفية الحتمية التي تعيد رمز الخروج `0` عند القبول (`PROMOTE`) أو `1` عند فشل أي بوابة مع سرد كافة أسباب الرفض.

## التشغيل السريع

```bash
# التشغيل النظيف الكامل وإصدار تقرير JSON موقّع (رمز الخروج 0)
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m model_validation_pkg.cli --scenario clean --json

# اختبار رفض التلاعب بالصف الأخير في البيانات (رمز الخروج 1)
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m model_validation_pkg.cli --scenario tampered-tail
```

ولتشغيل حزمة اختبارات القبول الخمسة من مجلد المشروع الأب:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

## خطوات التطوير المقترحة لمعرض الأعمال

1. ثبّت الحزمة محلياً داخل بيئة `uv` عبر `uv pip install -e .` وشغّل الأمر `sdc-validate-model --scenario clean --out-json report.json` من الطرفية مباشرةً.
2. أضف التحقق من مفتاح توقيع غير متماثل (`Ed25519` أو `Sigstore`) بدلاً من المفتاح المشترك `HMAC-SHA256` في بيئات النشر المؤسسية متعددة الفرق.
3. اربط رمز الخروج الحتمي (`0 / 1`) داخل ملف سير عمل `GitHub Actions` لمنع دمج أي نموذج يكسر سلامة البيانات أو تكافؤ `ONNX` أو العدالة أو الانحراف.

---

[العودة إلى صفحة المشروع](../README.md)
