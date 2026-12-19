<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 03 — التعلّم العميق | Deep Learning

> فهم وتطبيق الشبكات العصبية العميقة باستخدام PyTorch من الموترات والتفاضل التلقائي إلى المحولات (Transformers) والتدريب الموزع والاستدلال الفعّال.

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + Machine Learning (Track 02)` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `20` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **حالة المسار** | ✅ متاح بالكامل |
| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات

```mermaid
flowchart LR
    PRE["قبل البدء: Python + Machine Learning (Track 02)"] --> L1["المستوى 1: المستوى المبتدئ (5 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المستوى المتوسط (5 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المستوى المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المستوى المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 01 | [الموترات والتفاضل التلقائي — **Tensors and autodiff**](level-1-beginner/01-tensors-and-autodiff/README.md) | Colab Notebook | 135د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/01-tensors-and-autodiff/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 02 | [أساسيات الشبكات العصبية — **Neural network fundamentals**](level-1-beginner/02-neural-network-fundamentals/README.md) | Colab Notebook | 135د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/02-neural-network-fundamentals/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 03 | [دوال الخسارة والمحسّنات — **Losses and optimizers**](level-1-beginner/03-losses-and-optimizers/README.md) | Colab Notebook | 135د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/03-losses-and-optimizers/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 04 | [بناء الانتشار العكسي برمجياً — **Backpropagation implementation**](level-1-beginner/04-backpropagation-implementation/README.md) | Colab Notebook | 165د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/04-backpropagation-implementation/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 05 | [حلقات التدريب في PyTorch — **Training loops**](level-1-beginner/05-training-loops/README.md) | Colab Notebook | 165د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/05-training-loops/notebook.ipynb) | 🔧 قيد الترقية (T2) |

> 🏁 **مشروع المستوى المبتدئ:** [تدريب ومقارنة شبكات عصبية أساسية — **Train and compare basic neural nets**](level-1-beginner/project-train-compare-basic-neural-nets/README.md) (`10س` · 🔧 قيد الترقية (T2))  
> 🎓 **الشهادة المقترحة:** [IBM SkillsBuild AI Credential](https://skillsbuild.org/) (✅ موثّقة)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 06 | [التنظيم والتطبيع (Regularization & Normalization) — **Regularization and normalization**](level-2-intermediate/06-regularization-and-normalization/README.md) | Colab Notebook | 135د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/06-regularization-and-normalization/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 07 | [معماريات الشبكات الالتفافية (CNNs) — **CNN architectures**](level-2-intermediate/07-cnn-architectures/README.md) | Colab Notebook | 165د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/07-cnn-architectures/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 08 | [نماذج التسلسلات الزمنية والنصية — **Sequence models**](level-2-intermediate/08-sequence-models/README.md) | Colab Notebook | 135د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/08-sequence-models/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 09 | [آلية الانتباه والمحولات (Transformers) — **Attention and Transformers**](level-2-intermediate/09-attention-and-transformers/README.md) | Colab Notebook | 210د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/09-attention-and-transformers/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 10 | [نقل التعلّم (Transfer Learning) — **Transfer learning**](level-2-intermediate/10-transfer-learning/README.md) | Colab Notebook | 135د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/10-transfer-learning/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتوسط:** [تطبيق نقل التعلّم على CNN أو Transformer — **Transfer-learn CNN or transformer**](level-2-intermediate/project-transfer-learn-cnn-or-transformer/README.md) (`14س` · ⚠️ قيد الإصلاح (T4))  
> 🎓 **الشهادة المقترحة:** [NVIDIA DLI Deep Learning Certificate](https://www.nvidia.com/en-us/training/) (✅ موثّقة)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 11 | [المعماريات التوليدية — **Generative architectures**](level-3-advanced/11-generative-architectures/README.md) | Colab Notebook | 210د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/11-generative-architectures/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 12 | [تعلّم التمثيلات والتعلّم التبايني — **Representation and contrastive learning**](level-3-advanced/12-representation-and-contrastive-learning/README.md) | Colab Notebook | 165د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/12-representation-and-contrastive-learning/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 13 | [التدريب الموزع والدقة المختلطة — **Distributed and mixed precision training**](level-3-advanced/13-distributed-and-mixed-precision-training/README.md) | Colab Notebook | 165د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/13-distributed-and-mixed-precision-training/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |
| 14 | [استراتيجيات الضبط الدقيق (Fine-Tuning) — **Fine-tuning strategies**](level-3-advanced/14-fine-tuning-strategies/README.md) | Colab Notebook | 165د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/14-fine-tuning-strategies/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 15 | [تشخيص الأخطاء وقابلية التفسير العميقة — **Debugging and interpretability**](level-3-advanced/15-debugging-and-interpretability/README.md) | Colab Notebook | 135د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/15-debugging-and-interpretability/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتقدم:** [ضبط دقيق ومقارنة معيارية لنموذج متقدم — **Fine-tune and benchmark advanced model**](level-3-advanced/project-fine-tune-benchmark-advanced-model/README.md) (`17س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [NVIDIA-Certified Associate (NCA)](https://www.nvidia.com/en-us/learn/certification/) (✅ موثّقة)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 16 | [اختيار المعمارية والقياس المعياري — **Architecture selection and benchmarking**](level-4-professional/16-architecture-selection-and-benchmarking/README.md) | Colab Notebook | 135د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/16-architecture-selection-and-benchmarking/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 17 | [الاستدلال الفعّال وضغط النماذج — **Efficient inference and compression**](level-4-professional/17-efficient-inference-and-compression/README.md) | Colab Notebook | 165د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/17-efficient-inference-and-compression/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 18 | [التدريب على نطاق واسع — **Training at scale**](level-4-professional/18-training-at-scale/README.md) | Colab Notebook | 165د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/18-training-at-scale/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 19 | [السلامة وبطاقات النماذج (Model Cards) — **Safety and model cards**](level-4-professional/19-safety-and-model-cards/README.md) | Case Study Worksheet | 105د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | Worksheet | 🔧 قيد الترقية (T3) |
| 20 | [مشروع بحثي قابل لإعادة الإنتاج — **Reproducible research project**](level-4-professional/20-reproducible-research-project/README.md) | Colab Notebook | 210د | [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) · [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) · [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/20-reproducible-research-project/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المحترف:** [تحسين وتوثيق خط تعلّم عميق قابل للتوسع — **Optimize and document scalable DL pipeline**](level-4-professional/project-optimize-document-scalable-dl-pipeline/README.md) (`25س` · ⚠️ قيد الإصلاح (T4))  
> 🎓 **الشهادة المقترحة:** [Advanced Portfolio + Specialized DL Certification](https://www.nvidia.com/en-us/learn/certification/) (💼 ملف أعمال + شهادة تخصصية)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- [**المسار 04 — اللغة والذكاء التوليدي (NLP & Generative AI)**](../04-nlp-generative-ai/README.md) — معالجة اللغات الطبيعية والنماذج اللغوية الكبيرة من التقطيع والتمثيلات النصية إلى RAG والضبط الدقيق بتقنية LoRA واختبارات الهلوسة والسلامة.
- [**المسار 06 — الرؤية الحاسوبية (Computer Vision)**](../06-computer-vision/README.md) — معالجة الصور والفيديو واكتشاف الأجسام والتجزئة الدلالية وOCR ونماذج الرؤية واللغة حتى النشر الفوري على الطرفية (Edge).
- [**المسار 08 — النشر وعمليات التعلّم الآلي (MLOps & AI Deployment)**](../08-mlops-deployment/README.md) — تحويل النماذج من دفاتر التجارب إلى منصات إنتاج موثوقة باستخدام FastAPI وDocker وCI/CD ومراقبة الانحراف وعمليات LLMOps.
