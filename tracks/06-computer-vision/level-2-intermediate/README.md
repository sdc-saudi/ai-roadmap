[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى السابق: المبتدئ](../level-1-beginner/README.md) · [المستوى التالي: المتقدم](../level-3-advanced/README.md)

---

# المستوى الثاني: المتوسط — `Level 2: Intermediate`

> **المسار:** الرؤية الحاسوبية (`Computer Vision`) · **المحطات:** `06` – `10` (`6` محطات تشمل `07b`) · **المشروع الختامي:** [`project-object-detection-tracking-prototype`](project-object-detection-tracking-prototype/README.md) · **المتطلبات السابقة:** [مشروع المستوى المبتدئ](../level-1-beginner/project-image-classifier-and-evaluation/README.md)

ينتقل هذا المستوى من تصنيف الصورة الكاملة إلى **فهم المشاهد المركبة والفيديو والمستندات ثنائية اللغة ونقل التعلّم البصري**: كشف الأجسام متعدد المقاييس (`GIoU`/`CIoU` و`batched_nms` و`FPN` و`DETR`)، والتجزئة الدلالية وتجزئة الكائنات (`U-Net` و`Soft Dice + Focal` و`Watershed` ومقياسي `mIoU` و`Boundary F1`)، والكشف مفتوح المفردات وتجزئة الفيديو ببنك الذاكرة المتدفق (`CLIP`/`SigLIP` و`SAM 2`)، وتتبع الأجسام المتعددة بمرشح كالمان سباعي الأبعاد وخوارزمية هنغاريا وربط `ByteTrack` ثنائي المرحلة (`MOTA`/`IDF1`/`HOTA`)، وتصحيح المنظور ورؤية الفواتير الضريبية ثنائية اللغة (`ZATCA`) وشبكة `Conv+BiGRU+CTC` وتطبيع `CER`/`WER` وبوابة `Pydantic v2`، ونقل التعلّم البصري ثنائي المرحلة وقفل `BatchNorm` وتكثير `MixUp`/`CutMix` واستيفاء تضمينات موضع `ViT` ثنائي الأبعاد.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | المدة | الصيغة والبيئة | التطبيق العملي |
| :-: | :--- | :-: | :--- | :--- |
| **06** | [كشف الأجسام (Object Detection) — **Object detection**](06-object-detection/README.md) | 180 د | Colab Notebook (`T4 GPU`) | [`detector_and_nms.py`](06-object-detection/examples/detector_and_nms.py) |
| **07** | [التجزئة الدلالية وتجزئة الكائنات — **Semantic and instance segmentation**](07-semantic-and-instance-segmentation/README.md) | 180 د | Colab Notebook (`T4 GPU`) | [`segmentation_and_instances.py`](07-semantic-and-instance-segmentation/examples/segmentation_and_instances.py) |
| **07b** | [الكشف مفتوح المفردات وتجزئة SAM 2 — **Open-vocabulary detection and SAM 2**](07b-open-vocabulary-detection-and-sam2/README.md) | 165 د | Colab Notebook (`T4 GPU`) | [`open_vocab_and_sam2.py`](07b-open-vocabulary-detection-and-sam2/examples/open_vocab_and_sam2.py) |
| **08** | [التتبع وخطوط معالجة الفيديو — **Tracking and video pipelines**](08-tracking-and-video-pipelines/README.md) | 150 د | Colab Notebook (`T4 GPU`) | [`iou_video_tracker.py`](08-tracking-and-video-pipelines/examples/iou_video_tracker.py) |
| **09** | [التعرف الضوئي على النصوص ورؤية المستندات — **OCR and document vision**](09-ocr-and-document-vision/README.md) | 180 د | Colab Notebook (`T4 GPU`) | [`document_ocr_parser.py`](09-ocr-and-document-vision/examples/document_ocr_parser.py) |
| **10** | [نقل التعلّم في الرؤية الحاسوبية — **Transfer learning for vision**](10-transfer-learning-for-vision/README.md) | 150 د | Colab Notebook (`T4 GPU`) | [`vision_transfer_learning.py`](10-transfer-learning-for-vision/examples/vision_transfer_learning.py) |
| **المشروع** | [**مشروع المستوى: نموذج أولي لكشف الأجسام وتتبعها — Object detection and tracking prototype**](project-object-detection-tracking-prototype/README.md) | 750 د | Capstone Project (`T4 GPU`) | [`starter/sdc_t06_p2_det_seg_track/cli.py`](project-object-detection-tracking-prototype/starter/sdc_t06_p2_det_seg_track/cli.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 06](06-object-detection/README.md) · [المستوى التالي: المتقدم](../level-3-advanced/README.md)
