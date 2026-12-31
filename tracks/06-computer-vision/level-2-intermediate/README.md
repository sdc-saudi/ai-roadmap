[🏠 الرئيسية](../../../README.md) · [🗺️ فهرس المسار](../README.md) · [⬅️ المستوى المبتدئ](../level-1-beginner/README.md) · [المستوى التالي ➡️](../level-3-advanced/README.md)

---

# المستوى الثاني: المتوسط — `Level 2: Intermediate`

> **المسار:** الرؤية الحاسوبية (`Computer Vision`) · **المحطات:** `06` – `10` (تشمل `07b`) · **المشروع الختامي:** [`project-object-detection-tracking-prototype`](project-object-detection-tracking-prototype/README.md)

ينتقل هذا المستوى من تصنيف الصورة الكاملة إلى **فهم المشاهد المركبة والفيديو والمستندات**: كشف الأجسام (`GIoU`/`CIoU` و`batched_nms` و`FPN` و`DETR`)، التجزئة الدلالية وتجزئة الكائنات (`U-Net` و`Dice+Focal` و`Watershed`)، الكشف مفتوح المفردات وتجزئة الفيديو التأسيسية (`CLIP`/`SigLIP` و`SAM 2`)، تتبع الأجسام عبر الإطارات المتعاقبة، استخلاص النصوص من الوثائق (`OCR`)، وتطبيق نقل التعلّم عند محدودية البيانات.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **06** | [كشف الأجسام (Object Detection) — **Object detection**](06-object-detection/README.md) | Colab Notebook | [`detector_and_nms.py`](06-object-detection/examples/detector_and_nms.py) |
| **07** | [التجزئة الدلالية وتجزئة الكائنات — **Semantic and instance segmentation**](07-semantic-and-instance-segmentation/README.md) | Colab Notebook | [`segmentation_and_instances.py`](07-semantic-and-instance-segmentation/examples/segmentation_and_instances.py) |
| **07b** | [الكشف مفتوح المفردات وتجزئة SAM 2 — **Open-vocabulary detection and SAM 2**](07b-open-vocabulary-detection-and-sam2/README.md) | Colab Notebook | [`open_vocab_and_sam2.py`](07b-open-vocabulary-detection-and-sam2/examples/open_vocab_and_sam2.py) |
| **08** | [التتبع وخطوط معالجة الفيديو — **Tracking and video pipelines**](08-tracking-and-video-pipelines/README.md) | Colab Notebook | [`iou_video_tracker.py`](08-tracking-and-video-pipelines/examples/iou_video_tracker.py) |
| **09** | [التعرف الضوئي على النصوص ورؤية المستندات — **OCR and document vision**](09-ocr-and-document-vision/README.md) | Colab Notebook | [`document_ocr_parser.py`](09-ocr-and-document-vision/examples/document_ocr_parser.py) |
| **10** | [نقل التعلّم في الرؤية الحاسوبية — **Transfer learning for vision**](10-transfer-learning-for-vision/README.md) | Colab Notebook | [`vision_transfer_learning.py`](10-transfer-learning-for-vision/examples/vision_transfer_learning.py) |
| **🏁** | [**مشروع المستوى: نموذج أولي لكشف الأجسام وتتبعها — Object detection and tracking prototype**](project-object-detection-tracking-prototype/README.md) | Capstone Project | [`starter/detect_and_track.py`](project-object-detection-tracking-prototype/starter/detect_and_track.py) |

---

[🗺️ العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 06 ➡️](06-object-detection/README.md)
