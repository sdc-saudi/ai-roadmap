# حزمة البداية — `sdc_t06_p1_vision_qc` | مشروع المستوى المبتدئ للرؤية الحاسوبية

حزمة `Python` معيارية قابلة للتثبيت (`starter/pyproject.toml`) لبناء وتدقيق مصنّف فحص جودة صناعي (`4` فئات: `ok_ring` و`crack_slash` و`pin_grid` و`notch_frame`) خالٍ تماماً من اختصارات اللون والسطوع.

## هيكل الحزمة

- `pyproject.toml`: تعريف حزمة `sdc-t06-p1-vision-qc` ونقطة التشغيل الطرفية `sdc-vision-qc`.
- `sdc_t06_p1_vision_qc/schemas.py`: نماذج بيانات `Pydantic v2` للتكوين وتقرير التسرب وبوابة الإطلاق.
- `sdc_t06_p1_vision_qc/ingestion.py`: تحميل آمن لتوجيه `EXIF` عبر `ImageOps.exif_transpose`، وتوليد بيانات `RGB` بعشوائية لونية وإضائية كاملة مع بوابة نفي اختصار اللون والسطوع وبوابة `DCT pHash` لكشف التسرب بين `Train` و`Test`.
- `sdc_t06_p1_vision_qc/models.py`: خط أساس كلاسيكي (`cv2.HOGDescriptor` + مورفولوجيا + `LogisticRegression`) مقابل شبكة `PyTorch` التفافية مدرّبة عبر `torchvision.transforms.v2` وحفظ الأوزان عبر `safetensors.torch` مع بصمة `SHA-256` وتحقق تطابق استعادة `logits` (`< 1e-6`) ومصنع هياكل `torchvision.models` (`weights=None` محلياً).
- `sdc_t06_p1_vision_qc/evaluator.py`: تدقيق `Grad-CAM` لنسبة الكتلة الأمامية، وشرائح تشوهات `cv2` (`clean` و`blur` و`low_light` و`occlusion`)، ومعايرة `ECE`، وبوابة قرار الإطلاق الآلي.
- `sdc_t06_p1_vision_qc/cli.py`: واجهة سطر الأوامر (ترجع رمز خروج `0` عند اجتياز جميع البوابات و`1` عند فشل أي عتبة).

## التشغيل السريع

```bash
# التشغيل المباشر دون تثبيت من داخل مجلد المشروع
PYTHONPATH=starter PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 -m sdc_t06_p1_vision_qc.cli --output-dir /tmp/sdc_t06_p1_artifacts

# تشغيل حزمة اختبارات القبول الكاملة
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```
