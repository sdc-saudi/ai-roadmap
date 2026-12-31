[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى التالي: المتوسط](../level-2-intermediate/README.md)

---

# المستوى الأول: المبتدئ — `Level 1: Beginner`

> **المسار:** الرؤية الحاسوبية (`Computer Vision`) · **المحطات:** `01` – `05` (`5` محطات) · **المشروع الختامي:** [`project-image-classifier-and-evaluation`](project-image-classifier-and-evaluation/README.md) · **المتطلبات السابقة:** `Python` (`00/02`) + الجبر الخطي (`00/11`) + التعلّم العميق (`03-deep-learning`)

يرسّخ هذا المستوى الركائز الهندسية والرياضية للرؤية الحاسوبية الإنتاجية باستخدام **`Pillow`** و**`OpenCV`** و**`PyTorch`** و**`Torchvision`**: تمثيل الصور وفضاءات الألوان (`BGR`/`RGB`/`CIELAB`/`HSV`) وإصلاح توجيه `EXIF` وغاما `sRGB` و`CLAHE`، والالتفاف القابل للفصل والترشيح الثنائي (`Bilateral`) والمورفولوجيا ومطابقة `ORB + RANSAC Homography`، وتكثير البيانات المتزامن مع الصناديق والأقنعة في `torchvision.transforms.v2` وواصف `2×2 L2-Hys HOG` وكشف التسرب البصري عبر `DCT pHash`، وهياكل التصنيف (`ResNet-18` و`MobileNetV3` و`ConvNeXt-Tiny`) وتجربة `Clever Hans` و`Grad-CAM`، ومقاييس التقييم الإنتاجية (`COCO mAP@[0.50:0.95]` و`mIoU`/`Boundary F1` ومعايرة `ECE` وشرائح التشوهات).

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | المدة | الصيغة والبيئة | التطبيق العملي |
| :-: | :--- | :-: | :--- | :--- |
| **01** | [صيغ الصور والعمليات على البكسلات — **Image formats and pixel operations**](01-image-formats-and-pixel-operations/README.md) | 90 د | Colab Notebook (`CPU`) | [`pixel_and_netpbm_lab.py`](01-image-formats-and-pixel-operations/examples/pixel_and_netpbm_lab.py) |
| **02** | [مكتبة OpenCV ومعالجة الصور — **OpenCV and image processing**](02-opencv-and-image-processing/README.md) | 120 د | Colab Notebook (`CPU`) | [`opencv_filters_and_morph.py`](02-opencv-and-image-processing/examples/opencv_filters_and_morph.py) |
| **03** | [استخراج الميزات وتكثير البيانات (Augmentation) — **Feature extraction and augmentation**](03-feature-extraction-and-augmentation/README.md) | 120 د | Colab Notebook (`CPU`) | [`hog_and_augmentation.py`](03-feature-extraction-and-augmentation/examples/hog_and_augmentation.py) |
| **04** | [أساسيات تصنيف الصور — **Image classification basics**](04-image-classification-basics/README.md) | 150 د | Colab Notebook (`T4 GPU`) | [`shape_classifier_basics.py`](04-image-classification-basics/examples/shape_classifier_basics.py) |
| **05** | [مقاييس التقييم في الرؤية الحاسوبية — **Vision evaluation metrics**](05-vision-evaluation-metrics/README.md) | 120 د | Colab Notebook (`CPU`) | [`vision_metrics_suite.py`](05-vision-evaluation-metrics/examples/vision_metrics_suite.py) |
| **المشروع** | [**مشروع المستوى: مصنّف صور مع تقييم متكامل — Image classifier and evaluation**](project-image-classifier-and-evaluation/README.md) | 600 د | Capstone Project (`T4 GPU`) | [`starter/sdc_t06_p1_vision_qc/cli.py`](project-image-classifier-and-evaluation/starter/sdc_t06_p1_vision_qc/cli.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 01](01-image-formats-and-pixel-operations/README.md) · [المستوى التالي: المتوسط](../level-2-intermediate/README.md)
