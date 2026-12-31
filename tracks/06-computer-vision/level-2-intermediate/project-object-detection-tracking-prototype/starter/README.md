# حزمة البداية — `sdc_t06_p2_det_seg_track` | مشروع المستوى المتوسط للرؤية الحاسوبية

حزمة `Python` معيارية قابلة للتثبيت (`starter/pyproject.toml`) تدمج كشف الأجسام متعدد المقاييس (`FPN` + `GIoU` + `batched_nms`) والتجزئة الدلالية الكثيفة (`U-Net` + `Soft Dice`) وتتبع الأجسام المتعددة عبر الفيديو (`7D Kalman Filter` + `Hungarian ByteTrack`) مع تدقيق التطابق العددي لأوزان `SafeTensors` ومحرك `ONNX Runtime`.

## هيكل الحزمة

- `pyproject.toml`: تعريف حزمة `sdc-t06-p2-det-seg-track` ونقطة التشغيل الطرفية `sdc-det-seg-track`.
- `sdc_t06_p2_det_seg_track/schemas.py`: عقود البيانات الصارمة في `Pydantic v2` للتكوين ومقاييس الكشف والتجزئة والتتبع وبوابات التطابق والإطلاق.
- `sdc_t06_p2_det_seg_track/dataset.py`: مولّد مشاهد فيديو `RGB` حتمي (`64×64` وقابل للضبط حتى `96×96`) يضم أجساماً متحركة بثلاثة مقاييس (`small` و`medium` و`large`) مع عائق احتجاب جزئي، ومزامنة هندسية كاملة للصورة والصناديق والأقنعة عبر `torchvision.transforms.v2` (`tv_tensors.Image` و`BoundingBoxes` و`Mask`)، وشرائح تشوهات `cv2` (`clean` و`blur` و`low_light`).
- `sdc_t06_p2_det_seg_track/models.py`: كاشف `CompactFPNDetector` المعتمد على `torchvision.ops.FeaturePyramidNetwork` وخسارة `generalized_box_iou` وتصفية `batched_nms`، ومجزئ `CompactUNetSegmenter` بوصلات التخطي، مع حفظ واستعادة `safetensors.torch` ببصمة `SHA-256` (`< 1e-6`) وتصدير وفحص `onnxruntime.InferenceSession` (`< 1e-4`).
- `sdc_t06_p2_det_seg_track/tracker.py`: متتبع `ByteTrack` ثنائي المرحلة بمرشح كالمان سباعي الأبعاد وخوارزمية هنغاريا (`scipy.optimize.linear_sum_assignment`) لحساب `MOTA` و`IDF1` وتبدلات الهوية الفعلية (`ID Switches`) عبر الاحتجاب ومقارنتها بمتتبع `SORT` أحادي العتبة.
- `sdc_t06_p2_det_seg_track/evaluator.py`: التقييم الشامل لمقياس `COCO mAP@[0.50:0.95]` وشرائح المقاييس (`S/M/L`)، ومقياسي `mIoU` الآمن من `NaN` و`Boundary F1` المورفولوجي، ومتانة شرائح التشوهات، وبوابة قرار الإطلاق.
- `sdc_t06_p2_det_seg_track/cli.py`: واجهة سطر الأوامر لإصدار تقرير `Pydantic JSON` وإرجاع رمز خروج `0` عند النجاح و`1` عند خرق أي بوابة.

## التشغيل السريع

```bash
# تشغيل خط التدريب والتقييم وبوابة الإطلاق من داخل مجلد المشروع
PYTHONPATH=starter PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 python3 -m sdc_t06_p2_det_seg_track.cli --output-dir /tmp/sdc_t06_p2_artifacts

# تشغيل حزمة اختبارات القبول الكاملة
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```
