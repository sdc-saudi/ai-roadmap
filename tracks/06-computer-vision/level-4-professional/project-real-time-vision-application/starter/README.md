# دليل التشغيل السريع — `sdc_t06_p4_vision_platform`

حزمة منصة الرؤية الحاسوبية الإنتاجية لمشروع التخرّج للمستوى المحترف في المسار السادس (`06-computer-vision`). تجمع الحزمة استيعاب الصور المصحّح لوسم `EXIF`، وتوثيق أوزان `GroupNorm PyTorch` عبر `SafeTensors` (`SHA-256`)، والتصدير إلى `ONNX Runtime` مع الاستدلال المقسّم `SAHI` و`batched_nms`، والطمس الآلي غير العكوس للوجوه واللوحات وفق ضوابط `SDAIA / PDPL`، ومراقب انجراف الحدة والإضاءة (`Laplacian & PSI`) مع بيان المصدر `C2PA`، والمخزن الحلقي المحدود `drop_oldest`، وخدمة `FastAPI` المراقَبة عبر `OpenTelemetry` و`Prometheus`.

## 1. تشغيل بوابة الإطلاق من الطرفية (`CLI Release Gate`)

```bash
PYTHONPATH=starter PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 python3 -m sdc_t06_p4_vision_platform.cli --artifact-dir /tmp/sdc_t06_p4_artifacts --out-json /tmp/sdc_t06_p4_report.json
```

## 2. تشغيل حزمة اختبارات القبول (`pytest`)

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 pytest -v tests/test_capstone.py
```

## 3. بناء وتشغيل حاوية الإنتاج (`Docker`)

```bash
docker build -t sdc-t06-vision-platform:1.0.0 ./starter
docker run --rm -p 8000:8000 sdc-t06-vision-platform:1.0.0
```
