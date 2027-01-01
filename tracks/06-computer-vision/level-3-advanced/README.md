[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى السابق: المتوسط](../level-2-intermediate/README.md) · [المستوى التالي: المحترف](../level-4-professional/README.md)

---

# المستوى الثالث: المتقدم — `Level 3: Advanced`

> **المسار:** الرؤية الحاسوبية (`Computer Vision`) · **المحطات:** `11` – `15` · **المشروع الختامي:** [`project-vision-language-or-pose-analysis`](project-vision-language-or-pose-analysis/README.md)

يرتقي هذا المستوى إلى المعماريات والمهام البصرية الحديثة وفق المعيار الهندسي **`quality_tier: 1`** (تشغيل غير متصل بالكامل عبر `PyTorch` و`Transformers` و`OpenCV` و`SafeTensors`): **محولات الرؤية (`ViT`) والتعلّم الذاتي (`MAE`) وكشف الشذوذ الصناعي (`PatchCore`)**، و**التدفق البصري وتقدير وضعية الجسم بالخرائط الحرارية وتصنيف الأفعال `(2+1)D`**، و**الرؤية ثلاثية الأبعاد وتثليث `RANSAC` و`StereoSGBM` وخسارة `SILog`**، و**نماذج الرؤية واللغة متعددة الوسائط (`Dynamic Tiling` و`PixelShuffle` و`POPE`) مع الانتشار الكامن و`Canny ControlNet`**، وأخيراً **مراقبة الانجراف البصري والهجمات الخصامية الفيزيائية `PGD` وتدقيق تفاوت الشرائح**.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **11** | [محولات الرؤية (`ViT`) و`MAE` و`PatchCore` — **Vision Transformers**](11-vision-transformers/README.md) | Colab Notebook | [`vit_patch_attention.py`](11-vision-transformers/examples/vit_patch_attention.py) |
| **12** | [تقدير وضعية الجسم والتعرف على الأفعال — **Pose estimation and action recognition**](12-pose-estimation-and-action-recognition/README.md) | Colab Notebook | [`pose_angles_and_actions.py`](12-pose-estimation-and-action-recognition/examples/pose_angles_and_actions.py) |
| **13** | [مدخل إلى الرؤية ثلاثية الأبعاد وتقدير العمق — **3D vision and depth overview**](13-3d-vision-and-depth-overview/README.md) | Colab Notebook | [`pinhole_stereo_depth.py`](13-3d-vision-and-depth-overview/examples/pinhole_stereo_depth.py) |
| **14** | [نماذج الرؤية واللغة متعددة الوسائط (`VLMs`) والانتشار الكامن (`ControlNet`) — **Multimodal vision-language models**](14-multimodal-vision-language-models/README.md) | Colab Notebook | [`clip_zero_shot_vlm.py`](14-multimodal-vision-language-models/examples/clip_zero_shot_vlm.py) |
| **15** | [مراقبة الانجراف البصري والهجمات الخصامية وتدقيق التحيز — **Robustness and dataset bias**](15-robustness-and-dataset-bias/README.md) | Colab Notebook | [`vision_robustness_bias_audit.py`](15-robustness-and-dataset-bias/examples/vision_robustness_bias_audit.py) |
| **المشروع** | [**مشروع المستوى: حزمة تقييم الرؤية-اللغة والوضعية والمتانة — Vision-language or pose-analysis project**](project-vision-language-or-pose-analysis/README.md) | Capstone Project | [`starter/sdc_t06_p3_vlm_pose/cli.py`](project-vision-language-or-pose-analysis/starter/sdc_t06_p3_vlm_pose/cli.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 11](11-vision-transformers/README.md) · [المستوى التالي: المحترف](../level-4-professional/README.md)
