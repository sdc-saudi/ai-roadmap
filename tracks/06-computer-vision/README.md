<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 06 — الرؤية الحاسوبية | Computer Vision

> معالجة الصور والفيديو واكتشاف الأجسام والتجزئة الدلالية وOCR ونماذج الرؤية واللغة حتى النشر الفوري على الطرفية (Edge).

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + Linear Algebra & Calculus (11–12) + Deep Learning (Track 03)` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `21` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **حالة المسار** | ✅ متاح بالكامل |
| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات

```mermaid
flowchart LR
    PRE["قبل البدء: Python + Linear Algebra & Calculus (11–12) + Deep Learning (Track 03)"] --> L1["المستوى 1: المستوى المبتدئ (5 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المستوى المتوسط (6 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المستوى المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المستوى المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 01 | [صيغ الصور والعمليات على البكسلات — **Image formats and pixel operations**](level-1-beginner/01-image-formats-and-pixel-operations/README.md) | Colab Notebook | 90د | [Pillow Official Docs — ImageOps (exif_transpose)](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html) · [OpenCV Official Tutorial — Changing Colorspaces](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_colorspaces/py_colorspaces.markdown) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/01-image-formats-and-pixel-operations/notebook.ipynb) | ✅ Verified Lab (T1) |
| 02 | [مكتبة OpenCV ومعالجة الصور — **OpenCV and image processing**](level-1-beginner/02-opencv-and-image-processing/README.md) | Colab Notebook | 120د | [OpenCV Official Tutorial — Smoothing Images (Gaussian & Bilateral)](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_filtering/py_filtering.markdown) · [OpenCV Official Tutorial — Feature Matching + RANSAC Homography](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_feature2d/py_feature_homography/py_feature_homography.markdown) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/02-opencv-and-image-processing/notebook.ipynb) | ✅ Verified Lab (T1) |
| 03 | [استخراج الميزات وتكثير البيانات (Augmentation) — **Feature extraction and augmentation**](level-1-beginner/03-feature-extraction-and-augmentation/README.md) | Colab Notebook | 120د | [Torchvision Docs — Transforming and Augmenting Images (transforms.v2)](https://docs.pytorch.org/vision/stable/transforms.html) · [scikit-image — HOG Feature Extraction Guide](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/03-feature-extraction-and-augmentation/notebook.ipynb) | ✅ Verified Lab (T1) |
| 04 | [أساسيات تصنيف الصور — **Image classification basics**](level-1-beginner/04-image-classification-basics/README.md) | Colab Notebook | 150د | [Torchvision Official Docs — Classification Models](https://docs.pytorch.org/vision/stable/models.html) · [Selvaraju et al. — Grad-CAM Visual Explanations](https://arxiv.org/abs/1610.02391) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/04-image-classification-basics/notebook.ipynb) | ✅ Verified Lab (T1) |
| 05 | [مقاييس التقييم في الرؤية الحاسوبية — **Vision evaluation metrics**](level-1-beginner/05-vision-evaluation-metrics/README.md) | Colab Notebook | 120د | [COCO Detection Evaluation Metrics](https://cocodataset.org/#detection-eval) · [Torchvision Official Docs — box_iou](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.box_iou.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-1-beginner/05-vision-evaluation-metrics/notebook.ipynb) | ✅ Verified Lab (T1) |

> 🏁 **مشروع المستوى المبتدئ:** [مصنّف صور مع تقييم متكامل — **Image classifier and evaluation**](level-1-beginner/project-image-classifier-and-evaluation/README.md) (`10س` · ✅ Verified Lab (T1))  
> 🎓 **الشهادة المقترحة:** [IBM SkillsBuild AI Credential](https://skillsbuild.org/) (✅ موثّقة)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 06 | [كشف الأجسام (Object Detection) — **Object detection**](level-2-intermediate/06-object-detection/README.md) | Colab Notebook | 180د | [Torchvision Official Docs — Detection Ops (batched_nms, GIoU/CIoU, FPN)](https://docs.pytorch.org/vision/stable/ops.html) · [Carion et al. — End-to-End Object Detection with Transformers (DETR)](https://arxiv.org/abs/2005.12872) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/06-object-detection/notebook.ipynb) | ✅ Verified Lab (T1) |
| 07 | [التجزئة الدلالية وتجزئة الكائنات — **Semantic and instance segmentation**](level-2-intermediate/07-semantic-and-instance-segmentation/README.md) | Colab Notebook | 180د | [Ronneberger et al. — U-Net Paper](https://arxiv.org/abs/1505.04597) · [OpenCV Official Tutorial — Image Segmentation with Watershed Algorithm](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_watershed/py_watershed.markdown) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/07-semantic-and-instance-segmentation/notebook.ipynb) | ✅ Verified Lab (T1) |
| 07b | [الكشف مفتوح المفردات وتجزئة SAM 2 — **Open-vocabulary detection and SAM 2**](level-2-intermediate/07b-open-vocabulary-detection-and-sam2/README.md) | Colab Notebook | 165د | [Ravi et al. — SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714) · [Zhai et al. — Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343) · [Liu et al. — Grounding DINO: Marrying DINO with Grounded Pre-Training](https://arxiv.org/abs/2303.05499) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/07b-open-vocabulary-detection-and-sam2/notebook.ipynb) | ✅ Verified Lab (T1) |
| 08 | [التتبع وخطوط معالجة الفيديو — **Tracking and video pipelines**](level-2-intermediate/08-tracking-and-video-pipelines/README.md) | Colab Notebook | 150د | [Zhang et al. — ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864) · [Bewley et al. — Simple Online and Realtime Tracking (SORT)](https://arxiv.org/abs/1602.00763) · [Luiten et al. — HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking](https://arxiv.org/abs/2009.07736) · [SciPy Official Docs — scipy.optimize.linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/08-tracking-and-video-pipelines/notebook.ipynb) | ✅ Verified Lab (T1) |
| 09 | [التعرف الضوئي على النصوص ورؤية المستندات — **OCR and document vision**](level-2-intermediate/09-ocr-and-document-vision/README.md) | Colab Notebook | 180د | [Shi et al. — An End-to-End Trainable Neural Network for Image-Based Sequence Recognition (CRNN)](https://arxiv.org/abs/1507.05717) · [PyTorch Official Docs — torch.nn.CTCLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html) · [OpenCV Official Tutorial — Geometric Transformations of Images](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_geometric_transformations/py_geometric_transformations.markdown) · [ZATCA Official Portal — E-Invoicing (Fatoora) Standards](https://zatca.gov.sa/en/E-Invoicing/Pages/default.aspx) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/09-ocr-and-document-vision/notebook.ipynb) | ✅ Verified Lab (T1) |
| 10 | [نقل التعلّم في الرؤية الحاسوبية — **Transfer learning for vision**](level-2-intermediate/10-transfer-learning-for-vision/README.md) | Colab Notebook | 150د | [PyTorch Tutorials — Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) · [Hugging Face timm — PyTorch Image Models Docs](https://huggingface.co/docs/timm/index) · [Dosovitskiy et al. — An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929) · [Liu et al. — A ConvNet for the 2020s (ConvNeXt)](https://arxiv.org/abs/2201.03545) · [Torchvision Official Docs — torchvision.transforms.v2.MixUp](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.v2.MixUp.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-2-intermediate/10-transfer-learning-for-vision/notebook.ipynb) | ✅ Verified Lab (T1) |

> 🏁 **مشروع المستوى المتوسط:** [نموذج أولي لكشف الأجسام وتتبعها — **Object detection and tracking prototype**](level-2-intermediate/project-object-detection-tracking-prototype/README.md) (`12.5س` · ✅ Verified Lab (T1))  
> 🎓 **الشهادة المقترحة:** [NVIDIA DLI Computer Vision Certificate](https://www.nvidia.com/en-us/training/) (✅ موثّقة)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 11 | [محولات الرؤية (ViT) — **Vision Transformers**](level-3-advanced/11-vision-transformers/README.md) | Colab Notebook | 180د | [Dosovitskiy et al. — An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929) · [Hugging Face timm — PyTorch Image Models Docs](https://huggingface.co/docs/timm/index) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/11-vision-transformers/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 12 | [تقدير وضعية الجسم والتعرف على الأفعال — **Pose estimation and action recognition**](level-3-advanced/12-pose-estimation-and-action-recognition/README.md) | Colab Notebook | 180د | [Cao et al. — OpenPose: Realtime Multi-Person 2D Pose Estimation](https://arxiv.org/abs/1812.08008) · [Ultralytics — Pose Estimation Docs](https://docs.ultralytics.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/12-pose-estimation-and-action-recognition/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 13 | [مدخل إلى الرؤية ثلاثية الأبعاد وتقدير العمق — **3D vision and depth overview**](level-3-advanced/13-3d-vision-and-depth-overview/README.md) | Colab Notebook | 180د | [Middlebury Stereo Vision Evaluation](https://vision.middlebury.edu/stereo/) · [Stanford CS231n — Deep Learning for Computer Vision](https://cs231n.stanford.edu/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/13-3d-vision-and-depth-overview/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 14 | [نماذج الرؤية واللغة متعددة الوسائط (VLMs) — **Multimodal vision-language models**](level-3-advanced/14-multimodal-vision-language-models/README.md) | Colab Notebook | 180د | [Radford et al. — Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020) · [Hugging Face Computer Vision Course (GitHub)](https://github.com/huggingface/computer-vision-course) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/14-multimodal-vision-language-models/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 15 | [المتانة وتحيز مجموعات البيانات البصرية — **Robustness and dataset bias**](level-3-advanced/15-robustness-and-dataset-bias/README.md) | Colab Notebook | 120د | [Hendrycks & Dietterich — Benchmarking Robustness to Common Corruptions (ImageNet-C)](https://arxiv.org/abs/1903.12261) · [Stanford CS231n — Deep Learning for Computer Vision](https://cs231n.stanford.edu/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-3-advanced/15-robustness-and-dataset-bias/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتقدم:** [مشروع رؤية-لغة أو تحليل وضعية الجسم — **Vision-language or pose-analysis project**](level-3-advanced/project-vision-language-or-pose-analysis/README.md) (`14س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [NVIDIA-Certified Associate: Generative AI Multimodal (NCA-GENM)](https://www.nvidia.com/en-us/learn/certification/generative-ai-multimodal-associate/) (✅ موثّقة)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 16 | [الاستدلال على الأجهزة الطرفية والتحسين — **Edge inference and optimization**](level-4-professional/16-edge-inference-and-optimization/README.md) | Colab Notebook | 180د | [Howard et al. — MobileNets: Efficient CNNs for Mobile Vision](https://arxiv.org/abs/1704.04861) · [PyTorch torchao — Quantization & Edge Optimization](https://docs.pytorch.org/ao/stable/index.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/16-edge-inference-and-optimization/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 17 | [قياس وتحليل الأداء في الوقت الحقيقي — **Real-time performance profiling**](level-4-professional/17-real-time-performance-profiling/README.md) | Colab Notebook | 120د | [PyTorch Profiler Recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) · [PyTorch Official Tutorials](https://docs.pytorch.org/tutorials/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/17-real-time-performance-profiling/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 18 | [نشر خطوط معالجة الفيديو — **Video pipeline deployment**](level-4-professional/18-video-pipeline-deployment/README.md) | Colab Notebook | 150د | [NVIDIA DeepStream SDK — Pipeline Architecture](https://docs.nvidia.com/metropolis/deepstream/dev-guide/) · [Docker Learn — Official Container Guides](https://docs.docker.com/learn/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/18-video-pipeline-deployment/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 19 | [الخصوصية وسلامة أنظمة الرؤية — **Privacy and vision safety**](level-4-professional/19-privacy-and-vision-safety/README.md) | Case Study Worksheet | 90د | [NIST — Face Recognition Vendor Test (FRVT) & Privacy Guidance](https://www.nist.gov/programs-projects/face-recognition-vendor-test-frvt) · [SDAIA — بوابة الذكاء الاصطناعي والسياسات الوطنية](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) | Worksheet | 🔧 قيد الترقية (T3) |
| 20 | [نظام رؤية حاسوبية جاهز للإنتاج — **Production vision system**](level-4-professional/20-production-vision-system/README.md) | Colab Notebook | 180د | [Google — Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) · [Hugging Face timm — PyTorch Image Models Docs](https://huggingface.co/docs/timm/index) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/20-production-vision-system/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المحترف:** [تطبيق رؤية حاسوبية في الوقت الحقيقي — **Real-time vision application**](level-4-professional/project-real-time-vision-application/README.md) (`17.5س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [Advanced Portfolio + Specialized Vision/Edge Certification](https://www.nvidia.com/en-us/learn/certification/) (💼 ملف أعمال + شهادة تخصصية)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- [**المسار 08 — النشر وعمليات التعلّم الآلي (MLOps & AI Deployment)**](../08-mlops-deployment/README.md) — تحويل النماذج من دفاتر التجارب إلى منصات إنتاج موثوقة باستخدام FastAPI وDocker وCI/CD ومراقبة الانحراف وعمليات LLMOps.
