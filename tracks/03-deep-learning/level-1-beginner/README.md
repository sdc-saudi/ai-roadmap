[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى التالي](../level-2-intermediate/README.md)

---

# المستوى الأول: المبتدئ — `Level 1: Beginner`

> **المسار:** التعلّم العميق (`Deep Learning`) · **المحطات:** `01` – `05` (`6` محطات تشمل `01b`) · **المشروع الختامي:** [`project-train-compare-basic-neural-nets`](project-train-compare-basic-neural-nets/README.md)

يرسّخ هذا المستوى الفهم البرمجي والرياضي لأساسيات التعلّم العميق باستخدام `PyTorch 2.x`: هندسة ذاكرة الموترات (`Strides` و`einsum`) ومحرك التفاضل التلقائي (`Autograd` و`gradcheck`)، وانضباط `nn.Module` و`DataLoader` والحفظ الآمن عبر `SafeTensors`، وتصميم الطبقات الخطية وتهيئة `Xavier/Kaiming` ودوال التفعيل الحديثة (`GELU` و`SiLU` و`SwiGLU`)، واستقرار `LogSumExp` واضمحلال الوزن المفصول في `AdamW` والانتشار العكسي الدفعي (`(B, D)`) وحلقات التدريب الإنتاجية مع بوابة حفظ دفعة واحدة والتوقف المبكر الفعلي، وانتهاءً بحزمة المقارنة المعيارية `neural_bench_pkg` الخالية من تسرب $r^2$.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **01** | [الموترات والتفاضل التلقائي — **Tensors and autodiff**](01-tensors-and-autodiff/README.md) | Colab Notebook | [`tensor_autodiff_engine.py`](01-tensors-and-autodiff/examples/tensor_autodiff_engine.py) |
| **01b** | [أساسيات PyTorch 2.x وتدفقات GPU — **PyTorch 2.x foundations & GPU workflows**](01b-pytorch-2x-foundations-and-gpu-workflows/README.md) | Colab Notebook | [`pytorch2_foundations.py`](01b-pytorch-2x-foundations-and-gpu-workflows/examples/pytorch2_foundations.py) |
| **02** | [أساسيات الشبكات العصبية — **Neural network fundamentals**](02-neural-network-fundamentals/README.md) | Colab Notebook | [`mlp_forward_activations.py`](02-neural-network-fundamentals/examples/mlp_forward_activations.py) |
| **03** | [دوال الخسارة والمحسّنات — **Losses and optimizers**](03-losses-and-optimizers/README.md) | Colab Notebook | [`losses_and_optimizers.py`](03-losses-and-optimizers/examples/losses_and_optimizers.py) |
| **04** | [بناء الانتشار العكسي برمجياً — **Backpropagation implementation**](04-backpropagation-implementation/README.md) | Colab Notebook | [`manual_backprop_gradcheck.py`](04-backpropagation-implementation/examples/manual_backprop_gradcheck.py) |
| **05** | [حلقات التدريب في PyTorch — **Training loops**](05-training-loops/README.md) | Colab Notebook | [`pytorch_style_training_loop.py`](05-training-loops/examples/pytorch_style_training_loop.py) |
| **مشروع** | [**مشروع المستوى: تدريب ومقارنة شبكات عصبية أساسية — Train and compare basic neural nets**](project-train-compare-basic-neural-nets/README.md) | Capstone Project | [`starter/neural_bench_pkg/run_benchmark.py`](project-train-compare-basic-neural-nets/starter/neural_bench_pkg/run_benchmark.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 01](01-tensors-and-autodiff/README.md)
