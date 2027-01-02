# حزمة البداية — `sdc_t06_p3_vlm_pose` | مشروع المستوى المتقدم للرؤية الحاسوبية

حزمة `Python` معيارية قابلة للتثبيت (`starter/pyproject.toml`) تدمج ركائز المستوى المتقدم في الرؤية الحاسوبية ضمن خط تقييم وإطلاق واحد يعمل دون اتصال بالكامل (`HF_HUB_OFFLINE=1`):
1. تحليل الفيديو والتدفق البصري (`cv2.calcOpticalFlowFarneback`) وتقدير وضعية الجسم بالخرائط الحرارية الغاوسية (`GroupNorm` مع `PCK` و`COCO OKS`) وتصنيف الأفعال المفكك `(2+1)D` مع تدقيق تسرب تقسيم نفس الفيديو.
2. التقطيع الديناميكي لنسبة العرض وضغط `PixelShuffle 4×` داخل `Qwen2ForCausalLM` غير المتصل مع تأريض صناديق `[0..1000]` عبر `torchvision.ops.box_iou` وتدقيق هلوسة `POPE`.
3. كشف الشذوذ الصناعي عبر ميزات رقع `ViTModel` وبنك `PatchCore` (`AUROC`)، ومراقب الانجراف البصري (`Laplacian` و`PSI` و`Wasserstein`)، والرقعة الخصامية الفيزيائية (`PyTorch autograd PGD`)، وبوابة تفاوت الشرائح، وتوثيق أوزان `SafeTensors` ببصمة `SHA-256` (`< 1e-6`).

## هيكل الحزمة

- `pyproject.toml`: تعريف حزمة `sdc-t06-p3-vlm-pose` والأمر الطرفي `sdc-vlm-pose-eval`.
- `sdc_t06_p3_vlm_pose/schemas.py`: عقود `Pydantic v2` الصارمة للتكوين ومقاييس الوضعية والفيديو ونموذج `VLM` والمتانة وتطابق `SafeTensors` وبوابة الإطلاق.
- `sdc_t06_p3_vlm_pose/pose_video.py`: تركيب مقاطع الفيديو `RGB`، وحساب التدفق البصري `Farneback`، وتدريب شبكة خرائط الحرارة `GroupNorm` (`PCK`/`OKS`)، وتدريب مصنّف الأفعال `(2+1)D` مع تدقيق تسرب تقسيم الفيديو.
- `sdc_t06_p3_vlm_pose/vlm_grounding.py`: التقطيع الديناميكي (`96×192` عبر `Pillow`) وضغط `PixelShuffle` ($2\times 2 \to 4\times$) داخل `Qwen2ForCausalLM` غير المتصل مع تأريض `[0..1000]` (`box_iou`) وتدقيق `POPE`.
- `sdc_t06_p3_vlm_pose/robustness_audit.py`: ميزات `ViTModel` وبنك `PatchCore` (`AUROC`)، ومراقب الانجراف البصري، وهجوم الرقعة الخصامية `PGD` والدفاع المحصّن، وبوابة تفاوت الشرائح، وتوثيق `safetensors.torch`.
- `sdc_t06_p3_vlm_pose/cli.py`: واجهة سطر الأوامر لإصدار تقرير `Pydantic JSON` وملفات `SafeTensors` وإرجاع `0` للقبول و`1` للفشل.

## التشغيل السريع

```bash
PYTHONPATH=starter PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 -m sdc_t06_p3_vlm_pose.cli --output-dir /tmp/sdc_t06_p3_artifacts
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false pytest -v tests/test_capstone.py
```
