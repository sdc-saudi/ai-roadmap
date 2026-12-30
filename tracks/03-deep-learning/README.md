<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 03 — التعلّم العميق | Deep Learning

> فهم وتطبيق الشبكات العصبية العميقة باستخدام PyTorch من الموترات والتفاضل التلقائي إلى المحولات (Transformers) والتدريب الموزع والاستدلال الفعّال.

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + Math Spine (11–13) + Machine Learning (Track 02)` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `21` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **حالة المسار** | ✅ متاح بالكامل |
| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات

```mermaid
flowchart LR
    PRE["قبل البدء: Python + Math Spine (11–13) + Machine Learning (Track 02)"] --> L1["المستوى 1: المستوى المبتدئ (6 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المستوى المتوسط (5 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المستوى المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المستوى المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 01 | [الموترات والتفاضل التلقائي — **Tensors and autodiff**](level-1-beginner/01-tensors-and-autodiff/README.md) | Colab Notebook | 135د | [PyTorch Documentation — Autograd Mechanics](https://docs.pytorch.org/docs/stable/autograd.html) · [PyTorch Documentation — Tensors & Memory Layout](https://docs.pytorch.org/docs/stable/tensors.html) · [Andrej Karpathy — micrograd](https://github.com/karpathy/micrograd) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/01-tensors-and-autodiff/notebook.ipynb) | ✅ Verified Lab (T1) |
| 01b | [أساسيات PyTorch 2.x وتدفقات GPU — **PyTorch 2.x foundations & GPU workflows**](level-1-beginner/01b-pytorch-2x-foundations-and-gpu-workflows/README.md) | Colab Notebook | 135د | [PyTorch Tutorials — Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) · [PyTorch Tutorials — Introduction to torch.compile](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) · [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/01b-pytorch-2x-foundations-and-gpu-workflows/notebook.ipynb) | ✅ Verified Lab (T1) |
| 02 | [أساسيات الشبكات العصبية — **Neural network fundamentals**](level-1-beginner/02-neural-network-fundamentals/README.md) | Colab Notebook | 135د | [PyTorch Tutorials — Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) · [PyTorch Documentation — torch.nn.init](https://docs.pytorch.org/docs/stable/nn.init.html) · [He et al. — Delving Deep into Rectifiers (Kaiming Init)](https://arxiv.org/abs/1502.01852) · [Shazeer — GLU Variants Improve Transformer (SwiGLU)](https://arxiv.org/abs/2002.05202) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/02-neural-network-fundamentals/notebook.ipynb) | ✅ Verified Lab (T1) |
| 03 | [دوال الخسارة والمحسّنات — **Losses and optimizers**](level-1-beginner/03-losses-and-optimizers/README.md) | Colab Notebook | 135د | [PyTorch Documentation — torch.optim](https://docs.pytorch.org/docs/stable/optim.html) · [PyTorch Documentation — torch.optim.AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) · [PyTorch Documentation — torch.nn.CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [PyTorch Documentation — SequentialLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.SequentialLR.html) · [Loshchilov & Hutter — Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/03-losses-and-optimizers/notebook.ipynb) | ✅ Verified Lab (T1) |
| 04 | [بناء الانتشار العكسي برمجياً — **Backpropagation implementation**](level-1-beginner/04-backpropagation-implementation/README.md) | Colab Notebook | 165د | [Stanford CS231n — Backpropagation & Intuitions](https://cs231n.github.io/optimization-2/) · [PyTorch Documentation — Extending PyTorch (torch.autograd.Function)](https://docs.pytorch.org/docs/stable/notes/extending.html) · [PyTorch Documentation — torch.autograd.gradcheck](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradcheck.html) · [PyTorch Documentation — Autograd Mechanics](https://docs.pytorch.org/docs/stable/autograd.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/04-backpropagation-implementation/notebook.ipynb) | ✅ Verified Lab (T1) |
| 05 | [حلقات التدريب في PyTorch — **Training loops**](level-1-beginner/05-training-loops/README.md) | Colab Notebook | 165د | [PyTorch Tutorials — Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) · [PyTorch Tutorials — Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) · [Hugging Face SafeTensors Documentation](https://huggingface.co/docs/safetensors/en/index) · [Andrej Karpathy — A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-1-beginner/05-training-loops/notebook.ipynb) | ✅ Verified Lab (T1) |

> 🏁 **مشروع المستوى المبتدئ:** [تدريب ومقارنة شبكات عصبية أساسية — **Train and compare basic neural nets**](level-1-beginner/project-train-compare-basic-neural-nets/README.md) (`10س` · ✅ Verified Lab (T1))  
> 🎓 **الشهادة المقترحة:** [IBM SkillsBuild AI Credential](https://www.credly.com/org/ibm-skillsbuild/badge/artificial-intelligence-fundamentals) (✅ موثّقة)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 06 | [التنظيم والتطبيع (Regularization & Normalization) — **Regularization and normalization**](level-2-intermediate/06-regularization-and-normalization/README.md) | Colab Notebook | 135د | [PyTorch Documentation — torch.nn.RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html) · [PyTorch Documentation — torch.nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) · [PyTorch Documentation — torch.nn.BatchNorm1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html) · [Zhang & Sennrich — Root Mean Square Layer Normalization (RMSNorm)](https://arxiv.org/abs/1910.07467) · [Xiong et al. — On Layer Normalization in the Transformer Architecture (Pre-LN vs Post-LN)](https://arxiv.org/abs/2002.04745) · [Ioffe & Szegedy — Batch Normalization](https://arxiv.org/abs/1502.03167) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/06-regularization-and-normalization/notebook.ipynb) | ✅ Verified Lab (T1) |
| 07 | [معماريات الشبكات الالتفافية (CNNs) — **CNN architectures**](level-2-intermediate/07-cnn-architectures/README.md) | Colab Notebook | 165د | [PyTorch Documentation — torch.nn.Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) · [Stanford CS231n — Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/) · [He et al. — Deep Residual Learning for Image Recognition (ResNet)](https://arxiv.org/abs/1512.03385) · [Liu et al. — A ConvNet for the 2020s (ConvNeXt)](https://arxiv.org/abs/2201.03545) · [Howard et al. — MobileNets (Depthwise Separable Convolutions)](https://arxiv.org/abs/1704.04861) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/07-cnn-architectures/notebook.ipynb) | ✅ Verified Lab (T1) |
| 08 | [نماذج التسلسلات الزمنية والنصية — **Sequence models**](level-2-intermediate/08-sequence-models/README.md) | Colab Notebook | 135د | [PyTorch Documentation — Recurrent Layers (RNN/GRU/LSTM)](https://docs.pytorch.org/docs/stable/nn.html#recurrent-layers) · [PyTorch Documentation — pack_padded_sequence](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html) · [Christopher Olah — Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) · [Cho et al. — Learning Phrase Representations using RNN Encoder-Decoder (GRU)](https://arxiv.org/abs/1406.1078) · [Gu & Dao — Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/08-sequence-models/notebook.ipynb) | ✅ Verified Lab (T1) |
| 09 | [آلية الانتباه والمحولات (Transformers) — **Attention and Transformers**](level-2-intermediate/09-attention-and-transformers/README.md) | Colab Notebook | 210د | [Vaswani et al. — Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [Stanford CS336 — Language Modeling from Scratch](https://cs336.stanford.edu/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/09-attention-and-transformers/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 10 | [نقل التعلّم (Transfer Learning) — **Transfer learning**](level-2-intermediate/10-transfer-learning/README.md) | Colab Notebook | 135د | [PyTorch Tutorials — Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) · [PyTorch Official Tutorials](https://docs.pytorch.org/tutorials/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-2-intermediate/10-transfer-learning/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتوسط:** [تطبيق نقل التعلّم على CNN أو Transformer — **Transfer-learn CNN or transformer**](level-2-intermediate/project-transfer-learn-cnn-or-transformer/README.md) (`14س` · ⚠️ قيد الإصلاح (T4))  
> 🎓 **الشهادة المقترحة:** [NVIDIA DLI Deep Learning Certificate](https://www.nvidia.com/en-us/training/) (✅ موثّقة)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 11 | [المعماريات التوليدية — **Generative architectures**](level-3-advanced/11-generative-architectures/README.md) | Colab Notebook | 210د | [Kingma & Welling — Auto-Encoding Variational Bayes (VAE)](https://arxiv.org/abs/1312.6114) · [Deep Learning Book — Goodfellow et al.](https://www.deeplearningbook.org/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/11-generative-architectures/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 12 | [تعلّم التمثيلات والتعلّم التبايني — **Representation and contrastive learning**](level-3-advanced/12-representation-and-contrastive-learning/README.md) | Colab Notebook | 165د | [Chen et al. — SimCLR: Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709) · [Dive into Deep Learning (D2L.ai)](https://d2l.ai/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/12-representation-and-contrastive-learning/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 13 | [التدريب الموزع والدقة المختلطة — **Distributed and mixed precision training**](level-3-advanced/13-distributed-and-mixed-precision-training/README.md) | Colab Notebook | 165د | [PyTorch Documentation — Automatic Mixed Precision (AMP)](https://docs.pytorch.org/docs/stable/amp.html) · [Stanford CS336 — Language Modeling from Scratch](https://cs336.stanford.edu/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/13-distributed-and-mixed-precision-training/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |
| 14 | [استراتيجيات الضبط الدقيق (Fine-Tuning) — **Fine-tuning strategies**](level-3-advanced/14-fine-tuning-strategies/README.md) | Colab Notebook | 165د | [Hu et al. — LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) · [Hugging Face PEFT — LoRA Conceptual Guide](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/14-fine-tuning-strategies/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 15 | [تشخيص الأخطاء وقابلية التفسير العميقة — **Debugging and interpretability**](level-3-advanced/15-debugging-and-interpretability/README.md) | Colab Notebook | 135د | [Andrej Karpathy — A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) · [PyTorch Official Tutorials](https://docs.pytorch.org/tutorials/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-3-advanced/15-debugging-and-interpretability/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتقدم:** [ضبط دقيق ومقارنة معيارية لنموذج متقدم — **Fine-tune and benchmark advanced model**](level-3-advanced/project-fine-tune-benchmark-advanced-model/README.md) (`17س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [NVIDIA-Certified Associate (NCA)](https://www.nvidia.com/en-us/learn/certification/) (✅ موثّقة)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 16 | [اختيار المعمارية والقياس المعياري — **Architecture selection and benchmarking**](level-4-professional/16-architecture-selection-and-benchmarking/README.md) | Colab Notebook | 135د | [PyTorch Tutorials — PyTorch Profiler Recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) · [Stanford CS336 — Language Modeling from Scratch](https://cs336.stanford.edu/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/16-architecture-selection-and-benchmarking/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 17 | [الاستدلال الفعّال وضغط النماذج — **Efficient inference and compression**](level-4-professional/17-efficient-inference-and-compression/README.md) | Colab Notebook | 165د | [PyTorch Tutorials — Pruning Tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html) · [PyTorch torchao — Quantization & Compression Docs](https://docs.pytorch.org/ao/stable/index.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/17-efficient-inference-and-compression/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 18 | [التدريب على نطاق واسع — **Training at scale**](level-4-professional/18-training-at-scale/README.md) | Colab Notebook | 165د | [Hoffmann et al. — Training Compute-Optimal LLMs (Chinchilla)](https://arxiv.org/abs/2203.15556) · [Stanford CS336 — Language Modeling from Scratch](https://cs336.stanford.edu/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/18-training-at-scale/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 19 | [السلامة وبطاقات النماذج (Model Cards) — **Safety and model cards**](level-4-professional/19-safety-and-model-cards/README.md) | Case Study Worksheet | 105د | [Mitchell et al. — Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) · [Interpretable Machine Learning — Christoph Molnar](https://christophm.github.io/interpretable-ml-book/) | Worksheet | 🔧 قيد الترقية (T3) |
| 20 | [مشروع بحثي قابل لإعادة الإنتاج — **Reproducible research project**](level-4-professional/20-reproducible-research-project/README.md) | Colab Notebook | 210د | [PyTorch Documentation — Reproducibility Notes](https://docs.pytorch.org/docs/stable/notes/randomness.html) · [Pineau / NeurIPS — ML Reproducibility Checklist](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/03-deep-learning/level-4-professional/20-reproducible-research-project/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المحترف:** [تحسين وتوثيق خط تعلّم عميق قابل للتوسع — **Optimize and document scalable DL pipeline**](level-4-professional/project-optimize-document-scalable-dl-pipeline/README.md) (`25س` · ⚠️ قيد الإصلاح (T4))  
> 🎓 **الشهادة المقترحة:** [Advanced Portfolio + Specialized DL Certification](https://www.nvidia.com/en-us/learn/certification/) (💼 ملف أعمال + شهادة تخصصية)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- [**المسار 04 — اللغة والذكاء التوليدي (NLP & Generative AI)**](../04-nlp-generative-ai/README.md) — معالجة اللغات الطبيعية والنماذج اللغوية الكبيرة من التقطيع والتمثيلات النصية إلى RAG والضبط الدقيق بتقنية LoRA واختبارات الهلوسة والسلامة.
- [**المسار 06 — الرؤية الحاسوبية (Computer Vision)**](../06-computer-vision/README.md) — معالجة الصور والفيديو واكتشاف الأجسام والتجزئة الدلالية وOCR ونماذج الرؤية واللغة حتى النشر الفوري على الطرفية (Edge).
- [**المسار 08 — النشر وعمليات التعلّم الآلي (MLOps & AI Deployment)**](../08-mlops-deployment/README.md) — تحويل النماذج من دفاتر التجارب إلى منصات إنتاج موثوقة باستخدام FastAPI وDocker وCI/CD ومراقبة الانحراف وعمليات LLMOps.
